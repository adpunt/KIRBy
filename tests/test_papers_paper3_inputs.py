"""Check that the Paper 3 experiments wait for the searches they use."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import additional_search, paper3_inputs, plan


def test_independent_similarity_calculation_only():
    settings = {'experiments_search': 'pruned'}
    for task in plan.PAPER3_DATASETS:
        keys = dict(plan.paper_units(3, task))
        assert 's01' in keys
        for key in keys:
            assert paper3_inputs.needs_search(settings, task, key) == (key != 's01')
        assert additional_search.mode('paper3', 's01', task) is None
        assert not additional_search.uses_importance('paper3', 's01')
        assert paper3_inputs.needs_search(settings, task, 'unknown')
        assert paper3_inputs.needs_search(settings, task, 'n44_variant_cleanups__gaussian')
    assert paper3_inputs.needs_search(settings, 'unknown', 's01')


def test_only_the_independent_benchmark_uses_no_main_searches():
    for key, tasks in plan.COMPARISONS.items():
        assert paper3_inputs.needs_search({}, key, key) == bool(tasks)
    for key in plan.MOLECULEACE_CHECKS:
        assert not paper3_inputs.needs_search({'paper3_smoke': True}, key, key)
        assert paper3_inputs.needs_search({}, key, key)


def test_s01_fits_features_on_training_samples_and_checks_restart(tmp_path, monkeypatch):
    import json
    import numpy as np
    import pytest
    from experiments import _shared
    from experiments.papers import paper3_results, training_views
    from experiments.similarity import similarity_helpers as helpers
    from experiments.similarity import s01_similarity_baseline as s01
    from kirby.representations import molecular

    task, entropy = 'herg_ki', 'esm2_entropy_top20'
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '0')
    monkeypatch.setitem(helpers.DATASET_REPS, task, {'general': ['a', entropy, 'graph_kernel']})
    ids = np.arange(40)
    x = np.random.default_rng(42).normal(size=(len(ids), 3))
    splits = [(ids[ids % 5 != i], ids[ids % 5 == i]) for i in range(5)]
    monkeypatch.setattr(s01, 'sim_outer_folds', lambda *a: splits)
    monkeypatch.setattr(helpers, 'sim_outer_folds', lambda *a: splits)
    monkeypatch.setattr(helpers, '_import_experiment', lambda *a: s01)
    monkeypatch.setattr(_shared, 'fold_searches', lambda *a, **kw: pytest.fail('unexpected search'))
    monkeypatch.setattr(_shared, 'search_on_fold', lambda *a, **kw: pytest.fail('unexpected search'))

    class Table:
        offset = 0

        def view(self, train):
            assert any(np.array_equal(train, tr) for tr, _ in splits)
            return x[:, :1 + train[0]] + self.offset

        def vocabulary(self, train):
            return train.tolist()

    graph = Table()
    monkeypatch.setattr(molecular, 'graph_kernel_table', lambda _: graph)
    reps = {'a': x, 'graph_kernel': np.zeros_like(x),
            entropy: training_views.TrainingView(entropy, Table(), ['synthetic'], x.shape)}
    data = dict(reps=reps, smiles=ids.tolist(), labels=x[:, 0], groups=ids,
                task_type='regression', dataset_name=task)
    monkeypatch.setattr(_shared, 'load_experiment_views', lambda *a, **kw: (data, {}))

    def run():
        return helpers.run_all(task, str(tmp_path), experiments=['s01'])['s01']

    result = run()
    assert 'error' not in result, result.get('traceback')
    result = json.loads((tmp_path / 's01_similarity_baseline' / f'{task}.json').read_text())
    paper3_results.validate_result('.', task, 's01', result, {'n_outer_folds': 5})
    for i, f in enumerate(result['folds']):
        assert f['training_view_widths'] == dict.fromkeys((entropy, 'graph_kernel'), 2 if i == 0 else 1)
    assert run() == {'resumed': True}
    graph.offset = 2
    with pytest.raises(ValueError, match='Different training features'):
        paper3_results.check_s01(task, result, data=data, splits=splits)
    scored = []
    score = s01._score_rep_fold

    def track(name, *args, **kwargs):
        scored.append(name)
        return score(name, *args, **kwargs)

    monkeypatch.setattr(s01, '_score_rep_fold', track)
    assert run()['folds'][0]['training_views'] != result['folds'][0]['training_views']
    assert scored == ['graph_kernel'] * 5
    from experiments._checkpoint import Checkpoint
    path = tmp_path / 's01_similarity_baseline' / f'{task}.json'
    current = json.loads(path.read_text())
    with monkeypatch.context() as env:
        env.delenv('KIRBY_PAPER3')
        paper3_results.validate_result('.', task, 's01', current, {'n_outer_folds': 5})
    current['by_rep']['a']['cosine']['sac_rho_mean'] = -2
    with pytest.raises(ValueError, match='S01 summary'):
        paper3_results.validate_result('.', task, 's01', current, {'n_outer_folds': 5})
    del current['folds'][0]['reps']['a']['by_distance']['cosine']
    with pytest.raises(ValueError, match='Different distances'):
        paper3_results.validate_result('.', task, 's01', current, {'n_outer_folds': 5})
    path.write_text(json.dumps(current))
    get = Checkpoint.get

    def incomplete(self, **key):
        saved = get(self, **key)
        if key['fold'] == 0 and key['rep'] == 'a':
            del saved['by_distance']['cosine']['sac_rho']
        return saved

    scored.clear()
    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, 'get', incomplete)
        assert 'error' not in run()
    assert scored == ['a']
    repaired = json.loads(path.read_text())
    paper3_results.validate_result('.', task, 's01', repaired, {'n_outer_folds': 5})
    assert run() == {'resumed': True}
    del result['folds'][0]['training_views']
    with pytest.raises(ValueError, match='training views'):
        paper3_results.validate_result('.', task, 's01', result, {'n_outer_folds': 5})


def test_s01_undefined_correlation_has_a_reason(monkeypatch):
    import numpy as np
    import pytest
    from experiments.papers import similarity_scores
    from experiments.similarity import s01_similarity_baseline as s01

    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    axes = {'metrics': ['manhattan']}
    tr, va = np.arange(3), np.arange(3, 6)
    pairs = np.triu_indices(3, k=1)
    ranks = s01.permuted_delta_ranks(va, *pairs, is_clf=False)
    saved = s01._score_rep_fold('a', np.ones((6, 2)), tr, va, tr, va, axes,
                                pairs=pairs, perm_ranks=ranks, viol_ref=None, is_classification=False)
    score = saved['by_distance']['manhattan']
    assert score['sac_rho'] is None and score['sac_undefined'] == 'constant distances'
    similarity_scores.s01_rep('a', saved, axes, 3)
    del score['sac_undefined']
    with pytest.raises(ValueError, match='Missing manhattan correlation'):
        similarity_scores.s01_rep('a', saved, axes, 3)
    for value in (float('nan'), float('inf'), True, 1.1):
        score['sac_rho'] = value
        with pytest.raises(ValueError, match='Invalid'):
            similarity_scores.s01_rep('a', saved, axes, 3)
