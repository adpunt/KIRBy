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
    del result['folds'][0]['training_views']
    with pytest.raises(ValueError, match='training views'):
        paper3_results.validate_result('.', task, 's01', result, {'n_outer_folds': 5})
