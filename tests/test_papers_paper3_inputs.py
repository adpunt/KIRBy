"""Check that the Paper 3 experiments wait for the searches they use."""
from pathlib import Path
import sys

import pytest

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

    def run(*, force=False):
        return helpers.run_all(task, str(tmp_path), experiments=['s01'], force_rerun=force)['s01']

    result = run()
    assert 'error' not in result, result.get('traceback')
    result = json.loads((tmp_path / 's01_similarity_baseline' / f'{task}.json').read_text())
    paper3_results.validate_result('.', task, 's01', result, {'n_outer_folds': 5})
    for i, f in enumerate(result['folds']):
        assert f['training_view_widths'] == dict.fromkeys((entropy, 'graph_kernel'), 2 if i == 0 else 1)
    assert run() == {'resumed': True}

    from experiments.papers import audit
    from test_papers_paper2_inputs import early_run

    root = tmp_path / 'audit'
    root.mkdir()
    _, current, _ = early_run(root, task)
    saved = plan.result_file(root, 'paper3', task, 's01')
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(result))
    assert audit.checked_result(current, task, 'paper3', 's01') == result
    saved.write_text(json.dumps({k: v for k, v in result.items() if k != 'direct_inputs'}))
    with pytest.raises(ValueError, match='Missing feature values'):
        audit.checked_result(current, task, 'paper3', 's01')
    saved.write_text(json.dumps(result))

    # The mean can still agree when the supporting measurements describe a different run.
    from copy import deepcopy
    for path, field, value, cause in (
        (('sac_sampling',), 'n_pairs', 27, 'pair counts'),
        (('sac_sampling',), 'n_permutations', 0, 'label shuffles'),
        (('reps', 'a'), 'dim', x.shape[1] + 1, 'feature count'),
        ((), 'scaler_fit_scope', 'all samples', 'scaling'),
    ):
        changed = deepcopy(result)
        part = changed['folds'][1]
        for name in path:
            part = part[name]
        part[field] = value
        with pytest.raises(ValueError, match=cause):
            paper3_results.validate_result('.', task, 's01', changed, {'n_outer_folds': 5})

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
    scored.clear()
    # One fixed view changes. The other view scores must remain available.
    reps['a'] = x[::-1].copy()
    changed = run()
    assert scored == ['a'] * 5
    assert run() == {'resumed': True}
    scored.clear()
    # A different order in one held-out fold keeps all feature widths and counts.
    original = splits[1]
    splits[1] = original[0], original[1][::-1].copy()
    with pytest.raises(ValueError, match='feature values or folds'):
        paper3_results.check_s01(task, changed, data=data, splits=splits)
    assert 'error' not in run()
    assert sorted(scored) == sorted(reps)
    scored.clear()
    assert run() == {'resumed': True} and not scored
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

    # A damaged entry should only repeat its own representation on its own fold.
    path.write_text(json.dumps(current))
    scored.clear()

    def unreadable(self, **key):
        if key['fold'] == 0 and key['rep'] == 'a':
            raise ValueError('unknown _checkpoint tag')
        return get(self, **key)

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, 'get', unreadable)
        assert 'error' not in run()
    assert scored == ['a']
    scored.clear()
    assert 'error' not in run(force=True)
    assert sorted(scored) == sorted(list(reps) * len(splits))
    assert run() == {'resumed': True}
    del result['folds'][0]['training_views']
    with pytest.raises(ValueError, match='training views'):
        paper3_results.validate_result('.', task, 's01', result, {'n_outer_folds': 5})


@pytest.mark.parametrize('change', ['score', 'copy', 'missing_digest', 'incomplete', 'truncated'])
def test_s01_resumes_only_verified_correlations(tmp_path, monkeypatch, change):
    import json

    import numpy as np
    from experiments.similarity import s01_similarity_baseline as s01
    from experiments.similarity import similarity_helpers as helpers

    task = 'logd'
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '0')
    monkeypatch.setitem(helpers.DATASET_REPS, task, {'general': ['a', 'b']})
    rng = np.random.default_rng(80)
    data = dict(reps={name: rng.normal(size=(40, 3)) for name in ('a', 'b')},
                labels=rng.normal(size=40), groups=np.arange(40), task_type='regression')
    path = tmp_path / 's01_similarity_baseline' / f'{task}.partial.jsonl'
    builds, scores = [], []
    ranks = s01.permuted_delta_ranks
    score = s01._score_rep_fold

    def make_ranks(*args, **kwargs):
        builds.append(True)
        return ranks(*args, **kwargs)

    def score_one(name, X, tr, va, *args, **kwargs):
        scores.append((name, tuple(va)))
        return score(name, X, tr, va, *args, **kwargs)

    monkeypatch.setattr(s01, 'permuted_delta_ranks', make_ranks)
    monkeypatch.setattr(s01, '_score_rep_fold', score_one)

    def run():
        scores.clear()
        builds.clear()
        result = s01.run(data, {'n_splits': 5}, str(tmp_path), task)
        return result['folds'], result['by_rep']

    first = run()
    assert len(scores) == 10 and len(builds) == 5
    last = scores[-1]
    lines = path.read_bytes().splitlines(keepends=True)
    record = json.loads(lines[-1])
    if change == 'truncated':
        lines[-1] = lines[-1][:19]
    else:
        if change == 'score':
            record['payload']['by_distance']['manhattan']['sac_rho'] = 0.375
        elif change == 'copy':
            record['payload'] = json.loads(lines[-2])['payload']
        elif change == 'missing_digest':
            record['payload'].pop('sha256', None)
        else:
            del record['payload']['by_distance']['cosine']
        lines[-1] = (json.dumps(record) + '\n').encode()
    path.write_bytes(b''.join(lines))

    assert run() == first
    assert scores == [last] and len(builds) == 1
    assert run() == first
    assert not scores and not builds


def test_s01_undefined_correlation_has_a_reason(monkeypatch):
    import numpy as np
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
