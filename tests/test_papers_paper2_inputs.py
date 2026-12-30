"""Which Paper 2 results can be fitted and checked before a main search."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import dataset_policy  # noqa: F401
from experiments.complexity import c02_complexity_grid as c02
from experiments.complexity import c04_importance_as_metric as c04
from experiments.complexity.complexity_helpers import DATASET_REPS
from experiments.papers import augmentation, ledger, paper2, paper2_inputs, pruned_winners


def test_experiments_with_their_own_inputs(monkeypatch):
    from test_papers_c21_ledger import settings

    needs = paper2_inputs.needs_search
    for key in ('c01', 'c04'):
        assert not needs({}, 'example', key)
    for key in ('c02', 'c06', 'c21', 'c23', 'c24', 'c33', 'meta_f0', 'unknown'):
        assert needs({}, 'example', key)
    assert 'capped' not in c02.ARMS_NOT_RUN
    monkeypatch.setattr(augmentation, 'views_for',
                        lambda task: dict(general=['view'], augmentation=['donor']))
    assert needs(settings('pruned_winner'), 'example', 'c21')
    fixed = settings('fixed')
    assert not needs(fixed, 'example', 'c21')
    del fixed['paper2']['c21_comparison']['example']['hybrid_budgets']
    assert needs(fixed, 'example', 'c21')


def early_run(root, task):
    settings = ledger.default_settings(root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    stage = dict(name='search_pruned', units={f'search_f{i}': dict(status='pending') for i in range(5)})
    current = ledger.PapersLedger(root)
    current.state = dict(rows={task: dict(stages=[stage])})
    current.path.write_text(json.dumps(current.state))
    return settings, current, stage


def test_c01_checks_original_fold_when_ready(tmp_path, monkeypatch):
    from test_papers_view_results import single_views

    task, name = 'buchwald_hartwig', 'onehot_components'
    settings, current, stage = early_run(tmp_path, task)
    scores = single_views(task, [10] * 5)
    original = scores[name]['profiles_by_fold'][2]['training_views'][name].copy()
    checked = []

    def load(root, options, dataset, fold, *, method):
        checked.append((fold, method))
        return dict(input_record=dict(widths={name: 64}, training_views={name: original}))

    monkeypatch.setattr(pruned_winners, 'load', load)

    def validate():
        paper2.validate(scores, task, 'c01', settings, complexity_dir=tmp_path / 'complexity')

    validate()
    assert checked == []
    stage['units']['search_f2']['status'] = 'ok'
    current.path.write_text(json.dumps(current.state))
    validate()
    assert checked == [(2, 'none')]
    original['features_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='Different onehot_components'):
        validate()


def test_c04_learns_features_on_training_rows_without_a_search(tmp_path, monkeypatch):
    from kirby.find_best_hybrid import DEFAULT_IMPORTANCE_METHODS
    from kirby.representations.reaction import create_onehot_components

    task, name = 'buchwald_hartwig', 'onehot_components'
    settings, _, _ = early_run(tmp_path, task)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    ids = np.arange(50)
    folds = [(np.setdiff1d(ids, val), val) for val in np.array_split(ids, 5)]
    components = [dict(base='R' if i == 0 else 'AB'[i % 2]) for i in ids]
    reps = {v: ids[:, None] for v in DATASET_REPS[task]['general']}
    reps[name] = create_onehot_components(components)
    data = dict(dataset_name=task, task_type='regression', domain='reaction',
                labels=np.cos(ids * .63), groups=ids, reps=reps, components=components)
    methods = list(DEFAULT_IMPORTANCE_METHODS)
    seen = []

    def importance(views, labels, method):
        seen.append((len(labels), views[name].shape[1]))
        return {v: np.arange(x.shape[1]) + 1. for v, x in views.items()}

    monkeypatch.setattr(c04, 'nested_cv_outer_folds', lambda *args: folds)
    monkeypatch.setattr(c04, 'compute_feature_importance', importance)
    neighbours = c04.make_nearest_neighbors
    counts = []

    def measure(*args, **kw):
        counts.append(kw['n_neighbors'])
        return neighbours(*args, **kw)

    monkeypatch.setattr(c04, 'make_nearest_neighbors', measure)
    result = c04.run(data, dict(n_splits=5, importance_methods=methods), str(tmp_path), task)
    assert counts == [10] * (len(folds) * (1 + len(methods) * (1 + c04.N_WEIGHT_SHUFFLES)))
    result['dataset'] = task
    assert seen == [(40, n) for n in (2, 3, 3, 3, 3) for _ in methods]
    assert [r['training_view_widths'][name] for r in result['per_fold']] == [2, 3, 3, 3, 3]

    def validate():
        paper2.validate(result, task, 'c04', settings, complexity_dir=tmp_path / 'complexity')

    validate()
    del result['per_fold'][1]['training_views']
    with pytest.raises(ValueError, match='training views'):
        validate()
    with pytest.raises(ValueError, match='Missing c04'):
        paper2.validate(dict(dataset=task, result_status='skipped'), task, 'c04', settings)


@pytest.mark.parametrize('dtype', [bool, np.uint8, np.int64, np.float32, np.float64])
def test_c04_weights_keep_fractions_for_binary_features(dtype):
    importance = np.array([0., 1., 4., 9.])
    weights = c04._importance_to_weights(importance, dtype)
    assert np.issubdtype(weights.dtype, np.floating)
    if np.issubdtype(dtype, np.floating):
        assert weights.dtype == dtype
    np.testing.assert_allclose(weights, np.sqrt(importance) / 6.)


def test_c04_must_match_importance_to_each_view_before_joining(monkeypatch):
    x = np.arange(80).reshape(20, 4)
    reps = {'first': x[:, :1], 'second': x[:, 1:]}
    folds = [(np.arange(12), np.arange(12, 20))]
    for bad in ({'first': [1]}, {'first': [1, 2], 'second': [3, 4]}):
        monkeypatch.setattr(c04, 'compute_feature_importance', lambda *a, **kw: bad)
        with pytest.raises(ValueError, match='importance.*fold 0'):
            c04._compute_fold_importance(reps, x[:, 0], folds, ['lightgbm_gain'])


def test_measurement_folds_compare_to_each_other(tmp_path, monkeypatch):
    from experiments.papers import paper2_views, view_results
    from test_paper2_vector import c02 as grid, training_details
    from test_papers_view_results import single_views

    task, name = 'herg_ic50', 'graph_kernel'
    settings, current, _ = early_run(tmp_path, task)
    del settings['searches']['pruned']['augmentation']
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    stage = dict(name='paper2', units={k: dict(status='pending') for k in ('c01', 'c02', 'c04')})
    current.row(task)['stages'].append(stage)
    current.path.write_text(json.dumps(current.state))
    monkeypatch.setattr(pruned_winners, 'load', lambda *a, **kw: pytest.fail('molecule means'))
    folder = tmp_path / 'complexity'
    single = single_views(task, [10] * 5)
    fingerprint = dict(n_samples=50, n_splits=5, labels_hash=123, groups_hash=456)
    single['input_fingerprint'] = fingerprint
    paper2.validate(single, task, 'c01', settings, complexity_dir=folder)
    path = folder / 'c01_rep_characterization' / f'{task}.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(single))
    stage['units']['c01']['status'] = 'ok'
    current.path.write_text(json.dumps(current.state))
    scores = grid(task, widths=single['_rep_dims']['per_rep'])
    scores['input_fingerprint'] = fingerprint
    paper2.validate(scores, task, 'c02', settings, complexity_dir=folder)
    partial = dict(scores, per_fold=[dict(row, training_view_sources={name: 'b' * 64})
                                     for row in scores['per_fold'][:3]])
    paper2_views.validate(partial, task, 'c06', 5, folder)
    scores['per_fold'][1]['training_views'][name]['values_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='Different measurement features'):
        paper2_views.validate(partial, task, 'c06', 5, folder)
    with pytest.raises(ValueError, match='Different measurement inputs'):
        paper2.validate(scores, task, 'c02', settings, complexity_dir=folder)
    neighbour = dict(dataset=task, input_fingerprint=fingerprint, per_fold=[
        dict(fold=i, n_held_out_rows=10, **training_details({name: 64}, i)) for i in range(5)])
    view_results.check_sources(neighbour, task, 'c04', 5, folder)
    neighbour['input_fingerprint'] = dict(fingerprint, groups_hash=567)
    with pytest.raises(ValueError, match='Different measurement inputs'):
        view_results.check_sources(neighbour, task, 'c04', 5, folder)
