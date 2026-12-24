"""Single-view and PCA coverage with synthetic scores and no real fits."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, _shared, dataset_policy  # noqa: F401
from experiments.complexity import c01_rep_characterization as c01
from experiments.complexity import c02_complexity_grid as grid
from experiments.complexity.complexity_helpers import DATASET_REPS
from experiments.decided_grid import decided_models
from experiments.papers import paper2, plan, training_views
from kirby.registry import require
from test_paper2_vector import c02, training_details


def single_views(ds, sizes):
    views = list(DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general'])
    info, models = require(ds), decided_models(ds)
    metric = dict(metric=info.metric, lower_is_better=info.lower_is_better)
    split = dict(held_out_rows_per_fold=sizes, n_folds_requested=len(sizes),
                 n_folds_used=len(sizes), splitter='nested_cv_outer_folds', seed=c01.OUTER_SEED)
    result = dict(dataset=ds, prediction_task=ds, result_status='ok',
                  input_fingerprint=dict(n_samples=sum(sizes)),
                  _rep_dims=dict(per_rep={v: 64 for v in views}),
                  _meta=dict(models_decided=list(models), models_fitted=list(models),
                             representations=views, models_skipped=[], representations_missing=[],
                             result_version=c01.RESULT_VERSION, selection_scope='no_selection',
                             fit_scope='fold_train_rows', task_type=info.task_type,
                             outer_split=split, **metric))
    if info.metric == 'auc':
        result['input_fingerprint']['auroc_predictions'] = 'binary_probabilities_v1'
    scores = [0.7 + k / 100 for k in range(len(sizes))]
    for v in views:
        result[v] = dict(baselines={m: dict(
            **metric, n_features_offered=64, n_features_fitted_per_fold=[64] * len(sizes),
            fold_scores=list(scores), score_mean=float(np.mean(scores)), score_std=float(np.std(scores)),
            per_fold=[dict(fold=k, n_train=sum(sizes) - size, n_held_out=size,
                           held_out_score=scores[k], n_features_fitted=64)
                      for k, size in enumerate(sizes)]) for m in models})
        if v in training_views.RULES:
            result[v]['profiles_by_fold'] = [
                dict(fold=k, profile=dict(intrinsic_dim=dict(nominal_dim=64)),
                     **training_details({v: 64}, k)) for k in range(len(sizes))]
            for baseline in result[v]['baselines'].values():
                baseline['n_features_offered_per_fold'] = [baseline.pop('n_features_offered')] * len(sizes)
    return result


def grid_record(ds, sizes, widths, index):
    record = c02(ds, sizes, widths)['per_fold'][index]
    record['pca'] = {int(k): value for k, value in record['pca'].items()}
    record['heatmap'] = {m: {int(k): v for k, v in group.items()}
                         for m, group in record['heatmap'].items()}
    record['best_by_model'] = {m: dict(importance='lightgbm_gain') for m in record['heatmap']}
    record['baselines'] = {m: dict(ranked_reps=list(widths), ranked_scores=[1.] * len(widths))
                           for m in record['heatmap']}
    return record


def test_training_features_in_single_views_and_pca(tmp_path, monkeypatch):
    from experiments.complexity.complexity_helpers import rep_dim_summary
    from experiments.papers import ledger, pruned_winners
    from kirby.representations.reaction import create_onehot_components

    ds, view = 'buchwald_hartwig', 'onehot_components'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', ds)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_FORCE_RERUN', raising=False)
    ids = np.arange(50)
    folds = [(np.setdiff1d(ids, val), val) for val in np.array_split(ids, 5)]
    components = [dict(base='R' if i == 0 else 'AB'[i % 2]) for i in ids]
    names = DATASET_REPS[ds]['general']
    reps = {v: ids.reshape(-1, 1) for v in names}
    reps[view] = create_onehot_components(components)
    data = dict(dataset_name=ds, task_type='regression', domain='reaction',
                labels=ids.astype(float), groups=ids, reps=reps, components=components)
    config = dict(n_splits=5, budgets=_shared.FULL_BUDGETS, models=decided_models(ds))
    for module in (grid, c01):
        monkeypatch.setattr(module, 'nested_cv_outer_folds', lambda *args: folds)

    class Model:
        def get_params(self, deep=True):
            return {}

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.arange(len(X), dtype=float)

    monkeypatch.setattr(c01, 'get_model_factories', lambda models, **kw: {m: Model for m in models})
    monkeypatch.setattr(c01, '_view_profile',
                        lambda x, y: dict(intrinsic_dim=dict(nominal_dim=x.shape[1]), samples=len(y),
                                          mutual_info=None, effective_rank=1.0))
    single = c01.run(data, config, str(tmp_path), ds)
    single.update(dataset=ds, _rep_dims=rep_dim_summary(reps))
    assert [p['profile']['samples'] for p in single[view]['profiles_by_fold']] == [40] * 5
    for m in config['models']:
        assert single[view]['baselines'][m]['n_features_fitted_per_fold'] == [2, 3, 3, 3, 3]

    calls, sources = [], {}

    def fake_fold(k, tr, va, *, reps, X_concat, **kwargs):
        calls.append(k)
        widths = {v: x.shape[1] for v, x in reps.items()}
        assert X_concat.shape[1] == sum(widths.values())
        if k == 0:
            assert widths[view] == 2
            np.testing.assert_array_equal(reps[view][0], [0, 0])
        sources[k] = dict(widths=widths, **training_views.fold_details(reps))
        return grid_record(ds, [10] * 5, widths, k)

    monkeypatch.setattr(grid, '_run_fold', fake_fold)
    result = grid.run(data, config, str(tmp_path), ds)
    result = json.loads(json.dumps(dict(result, dataset=ds)))
    assert calls == list(range(5)) and data['reps'][view].shape == (50, 3)
    monkeypatch.setattr(ledger, 'read_settings', lambda root: {})
    monkeypatch.setattr(pruned_winners, 'load', lambda *args: dict(input_record=sources[args[-1]]))
    for key, scores in [('c01', single), ('c02', result)]:
        paper2.validate(scores, ds, key, {}, complexity_dir=tmp_path)
        old = sources[1]['training_views'][view]
        sources[1]['training_views'][view] = dict(old, features_sha256='f' * 64)
        with pytest.raises(ValueError, match='Different onehot_components'):
            paper2.validate(scores, ds, key, {}, complexity_dir=tmp_path)
        sources[1]['training_views'][view] = old
    calls.clear()
    grid.run(data, config, str(tmp_path), ds)
    assert calls == []
    components[0]['base'] = 'Z'
    grid.run(data, config, str(tmp_path), ds)
    assert calls == [1, 2, 3, 4]


@pytest.mark.parametrize('ds', plan.PAPER2_DATASETS)
def test_every_single_view_and_every_model(ds):
    result = single_views(ds, [11, 10, 10, 10, 10])
    paper2.validate(result, ds, 'c01', {})
    if require(ds).metric == 'auc':
        with pytest.raises(ValueError, match='verified AUROC predictions'):
            paper2.validate(dict(result, input_fingerprint=dict(n_samples=51)), ds, 'c01', {})
    meta = result['_meta']
    last = meta['representations'].pop()
    with pytest.raises(ValueError):
        paper2.validate(result, ds, 'c01', {})
    meta['representations'].append(last)
    base = result[last]['baselines'].pop(meta['models_fitted'][-1])
    with pytest.raises(ValueError):
        paper2.validate(result, ds, 'c01', {})
    result[last]['baselines'][meta['models_fitted'][-1]] = base
    for key, bad in [('n_features_fitted', 63), ('n_held_out', 9),
                     ('held_out_score', float('nan')), ('n_train', 4000)]:
        row = base['per_fold'][-1]
        saved, row[key] = row[key], bad
        with pytest.raises(ValueError):
            paper2.validate(result, ds, 'c01', {})
        row[key] = saved
    base['score_mean'] = .12
    with pytest.raises(ValueError):
        paper2.validate(result, ds, 'c01', {})


@pytest.mark.parametrize('ds', plan.PAPER2_DATASETS)
def test_pca_needs_all_budgets_and_actual_widths(ds, monkeypatch):
    result = c02(ds)
    if require(ds).task_type == 'classification':
        with pytest.raises(ValueError, match='classification feature importance'):
            paper2.validate(dict(result, input_fingerprint={}), ds, 'c02', {})
    if require(ds).metric == 'auc':
        with pytest.raises(ValueError, match='verified AUROC predictions'):
            paper2.validate(dict(result, input_fingerprint={'feature_importance_task': 'classification'}),
                            ds, 'c02', {})
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '25')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'fast')
    paper2.validate(result, ds, 'c02', {})
    last = result['models'][-1]
    pca = result['per_fold'][-1]['pca']['2000'][last]
    for key, bad in [('n_components', 2000), ('heldout_score', None), ('heldout_score', float('inf'))]:
        saved, pca[key] = pca[key], bad
        with pytest.raises(ValueError):
            paper2.validate(result, ds, 'c02', {})
        pca[key] = saved
    result['budgets'].pop()
    for fold in result['per_fold']:
        del fold['pca']['2000']
    with pytest.raises(ValueError):
        paper2.validate(result, ds, 'c02', {})


@pytest.mark.parametrize('key', ['c01', 'c02', 'c09', 'c18'])
def test_skip_does_not_count_as_comparison(key):
    with pytest.raises(ValueError):
        paper2.validate(dict(dataset='logd', result_status='skipped'), 'logd', key, {})


@pytest.mark.parametrize('damage', ['missing', 'wrong', 'config', 'width', 'summary', 'hybrid'])
def test_secondary_scores_and_summary(damage):
    result = c02('logd')
    last = result['models'][-1]
    if damage == 'missing':
        result['configs'].pop()
    elif damage == 'wrong':
        result['configs'][1]['score_mean'] = 0.
    elif damage == 'config':
        result['per_fold'][1]['configs'].pop()
    elif damage == 'width':
        result['pca_baseline_widths']['2000'][last][4] = 2000
    elif damage == 'summary':
        result['pca_baselines']['10'][last] = .79
    else:
        sel = result['per_fold'][1]['standard_selection'][last]
        sel['hybrids'].append(dict(sel['hybrids'][0], slot='hybrid2', budget=5001))
    with pytest.raises(ValueError):
        paper2.validate(result, 'logd', 'c02', {})


def test_pca_recovery_repeats_only_damaged_fold(monkeypatch, tmp_path):
    ds = 'logd'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', ds)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_FORCE_RERUN', raising=False)
    views = DATASET_REPS[ds]['general']
    widths = {v: 4 for v in views}
    samples = np.arange(50)
    folds = [(np.setdiff1d(samples, val), val) for val in np.array_split(samples, 5)]
    data = dict(dataset_name=ds, labels=samples.astype(float), groups=samples, task_type='regression',
                reps={v: np.tile(samples[:, None], (1, 4)) for v in views})
    config = dict(n_splits=5, budgets=_shared.FULL_BUDGETS, models=decided_models(ds))
    calls, damaged = [], False

    def fake_fold(k, *args, **kwargs):
        calls.append(k)
        record = grid_record(ds, [10] * 5, widths, k)
        if damaged:
            record['pca'][2000]['svm']['error'] = 'failed'
        return record

    monkeypatch.setattr(grid, 'nested_cv_outer_folds', lambda *args: folds)
    monkeypatch.setattr(grid, '_run_fold', fake_fold)

    def check(expected):
        calls.clear()
        result = grid.run(data, config, str(tmp_path), ds)
        paper2.validate(json.loads(json.dumps(dict(result, dataset=ds))), ds, 'c02', {})
        assert calls == expected

    check(list(range(5)))
    check([])
    path = Path(_checkpoint.experiment_sidecar(str(tmp_path), grid.EXPERIMENT_DIR, ds))
    identity = json.loads(path.read_text().splitlines()[0])['identity']
    prior = _checkpoint.Checkpoint(path, identity)
    damaged_fold = prior.get(fold=3)
    del damaged_fold['pca'][2000]
    assert prior.put(damaged_fold, fold=3)
    damaged = True
    contents = path.read_bytes()
    calls.clear()
    with pytest.raises(ValueError):
        grid.run(data, config, str(tmp_path), ds)
    assert calls == [3] and path.read_bytes() == contents
    damaged = False
    check([3])
    check([])
