"""Use the C24 writer on synthetic folds. No dataset, search or model fit."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import dataset_policy  # noqa: F401
from experiments.complexity import c24_blueprint_transfer as c24
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, transfer_results
from experiments.papers.search_inputs import expected_grid
from kirby.registry import require


def _written(monkeypatch, ds, *, whole_pool=False, fail_on=None, augmented=False, varying=False):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setattr(additional_search, 'record_id', lambda task: 'verified')
    monkeypatch.setattr(additional_search, 'reduced', nullcontext)
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'herg_ki' if ds == 'herg_ic50' else ds,
                        {'general': ['left', 'right'], 'augmentation': ['extra'] if augmented else []})
    grid, _ = expected_grid(ds, 'full')
    models = grid['models']
    info = require(ds)
    classification = bool(additional_search.importance_identity(ds))
    task_type = 'classification' if classification else 'regression'
    index = np.arange(32)
    width = 1 if whole_pool else 2
    reps = {name: index[:, None] + np.arange(width) for name in ('left', 'right')}
    data = dict(labels=index % 2 if classification else index, groups=index, reps=reps, task_type=task_type)
    if varying:
        from kirby.representations.reaction import create_onehot_components
        data['components'] = [{'base': str(i % 5)} for i in index]
        reps['onehot_components'] = create_onehot_components(data['components'])
        monkeypatch.setitem(complexity_helpers.DATASET_REPS[ds], 'general', list(reps))
    if augmented:
        from experiments.papers import selected_features
        monkeypatch.setenv(selected_features.VARIABLE, json.dumps([ds, ['uncapped']]))
        data['augmentations'] = {'extra': index[:, None] + np.arange(9)}
    folds = [(index[index % 5 != k], index[index % 5 == k]) for k in range(5)]
    monkeypatch.setattr(c24, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c24, 'decided_models', lambda *a: models)
    monkeypatch.setattr(c24, 'decided_search', lambda *a: grid)
    monkeypatch.setattr(c24, 'get_domain_metric', lambda d: (
        info.metric, lambda y, p: float(np.mean(y) + np.mean(p)) / 100, info.lower_is_better))
    monkeypatch.setattr(c24, 'get_model_factories', lambda *a, **kw: dict.fromkeys(models, object))
    monkeypatch.setattr(c24, '_fit_model', lambda *a, **kw: None)
    monkeypatch.setattr(c24, '_predict_for_metric', lambda m, x, fn: x[:, 0])
    class Center:
        def fit_transform(self, x):
            self.mean = x.mean(axis=0)
            return self.transform(x)

        def transform(self, x):
            return x - self.mean

    monkeypatch.setattr(c24, 'FeatureScaler', Center)
    monkeypatch.setattr(c24, '_C24_REUSE_FOLD_WORK', False)
    monkeypatch.setattr(c24, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})

    def search(*args, **kwargs):
        if varying:
            assert args[0]['onehot_components'].shape[1] == (3 if 'cache_namespace' in kwargs else 4)
        if fail_on and 'cache_namespace' in kwargs:
            pytest.fail('a missing source fit must stop the pair searches')
        best = {}
        for i, model in enumerate(models):
            allocation = grid['allocation_methods'][(i + kwargs['fold_i']) % len(grid['allocation_methods'])]
            bp = SimpleNamespace(
                budget=grid['budgets'][i], allocation_method=allocation,
                importance_method=grid['importance_methods'][0], internal_evaluator='rf',
                rep_count=None, task_type=task_type)
            best[model] = dict(blueprint=bp, score_mean=len(kwargs['train_idx']) / 100)
        result = {'none': SimpleNamespace(best_by_model=best)}
        if augmented and 'cache_namespace' not in kwargs:
            result['uncapped'] = SimpleNamespace(best_by_model={
                m: dict(item, score_mean=0.0) for m, item in best.items()})
        return result

    def features(views, *a, **kw):
        base = np.column_stack([x[:, 0] for x in views.values()])
        return np.column_stack([base, kw['augmentations']['extra']]) if kw.get('augmentations') else base

    if fail_on:
        def failure(*args, **kwargs):
            raise RuntimeError(fail_on)
        monkeypatch.setattr(c24, '_fit_model', failure)
    monkeypatch.setattr(c24, 'fold_searches', search)
    monkeypatch.setattr(c24, 'apply_feature_selection', features)
    def build(tr, te, *a, **kw):
        info = {name: {'selected_indices': [0]} for name in reps}
        if kw.get('augmentations_train'):
            info['augmentation_info'] = {'extra': {'selected_indices': list(range(9))}}
        return (features(tr, augmentations=kw.get('augmentations_train')),
                features(te, augmentations=kw.get('augmentations_val')), info)

    monkeypatch.setattr(c24, 'build_fold_hybrid', build)
    result = c24.run(data, dict(n_splits=5), None, ds)
    result.update(dataset=ds, prediction_task=ds, result_status='ok', has_computed_results=True,
                  _rep_dims=complexity_helpers.rep_dim_summary(reps),
                  input_fingerprint=dict(n_splits=5, n_samples=len(index), n_groups=len(index),
                                         reps=sorted([name, x.shape[1]] for name, x in reps.items()),
                                         reduced_search_ids={ds: 'verified'},
                                         **additional_search.importance_identity(ds)))
    if augmented:
        result['input_fingerprint'].update(selected_features.identity())
    return json.loads(json.dumps(result))


def test_transfer_keeps_scores_when_same_column_means_different_features(monkeypatch):
    ds = 'buchwald_hartwig'
    data = _written(monkeypatch, ds, varying=True)
    transfer_results.validate(data, ds, 5)
    row = data['by_model'][data['models'][0]]
    assert len(row['transfer_matrix']) == 25
    assert row['stability']['nogueira_phi'] is None
    assert row['stability']['undefined_reason'] == c24.DIFFERENT_FEATURES
    row['stability']['nogueira_phi'] = 1.
    with pytest.raises(ValueError, match='different training features'):
        transfer_results.validate(data, ds, 5)


@pytest.mark.parametrize('ds', ['chembl_qsar_fxa', 'herg_ic50', 'herg', 'tz_her2_multiclass'])
def test_accepts_every_model_and_ordered_pair_from_writer(monkeypatch, ds):
    from experiments.papers import paper2
    data = _written(monkeypatch, ds)
    assert all(len(table['cells_by_kind']) == 20 for table in data['by_model'].values())
    assert all(table['aggregate']['mean_abs_delta'] > 0 for table in data['by_model'].values())
    if ds == 'chembl_qsar_fxa':
        assert len(data['models']) == 3
    transfer_results.validate(data, ds, 5)
    paper2.validate(data, ds, 'c24', {})
    with pytest.raises(ValueError):
        paper2.validate(dict(data, skipped=True), ds, 'c24', {})


def test_failed_source_fit_preserves_cause_and_stops_pair_searches(monkeypatch):
    with pytest.raises(ValueError, match='source failure'):
        _written(monkeypatch, 'logd', fail_on='source failure')


def test_full_pool_allows_undefined_stability_but_missing_features_do_not(monkeypatch):
    data = _written(monkeypatch, 'herg', whole_pool=True)
    table = data['by_model'][data['models'][0]]
    assert np.isnan(table['stability']['nogueira_phi'])
    transfer_results.validate(data, 'herg', 5)
    table['stability']['feature_sets_per_fold']['0'].pop()
    with pytest.raises(ValueError, match='feature indices'):
        transfer_results.validate(data, 'herg', 5)


@pytest.mark.parametrize('change', [
    lambda d, t: d['models'].pop(),
    lambda d, t: d['per_fold'].reverse(),
    lambda d, t: d['per_fold'][0]['models'].pop(d['models'][0]),
    lambda d, t: d['per_fold'][1].update(cache_namespace='ocv5f1s42'),
    lambda d, t: d['per_fold'][2]['search_failures'].append({'error': 'missing search'}),
    lambda d, t: d['fold_diagnostics'].append({'stage': 'pair_search'}),
    lambda d, t: d.update(result_identity='previous'),
    lambda d, t: d.update(reduced_search_id='different'),
    lambda d, t: d.update(skipped=True),
    lambda d, t: d['input_fingerprint'].pop('reduced_search_ids'),
    lambda d, t: t['transfer_matrix'].pop('0,0'),
    lambda d, t: t['training_molecules_per_cell'].update({'0,1': 999}),
    lambda d, t: t['cells_by_kind'].pop('1,0'),
    lambda d, t: t['cells_by_kind']['1,0'].pop('source_fold_features_fixed'),
    lambda d, t: t['cells_by_kind']['0,1']['pair_features_fixed'].update(error='failed'),
    lambda d, t: t['cells_by_kind']['0,1']['pair_settings_repicked'].update(score=float('nan')),
    lambda d, t: t['cells_by_kind']['0,1']['source_fold_settings_repicked'].update(selection_saw_target=False),
    lambda d, t: t['cells_by_kind']['0,1']['source_fold_features_fixed'].update(n_selection_molecules=1),
    lambda d, t: t['cells_by_kind']['0,1']['source_fold_features_fixed'].update(
        hybrid=t['cell_recipe_provenance']['1->2']['hybrid']),
    lambda d, t: t['cells_by_kind']['0,1']['pair_features_fixed'].update(width=1),
    lambda d, t: t['cell_recipe_provenance']['0->1'].update(cache_namespace='c24_ocv5drop0_1s42'),
    lambda d, t: t['cell_recipe_provenance']['1->0'].update(training_rows_score=2),
    lambda d, t: t['cell_recipe_provenance']['0->1'].update(folds_excluded_from_selection=[0, 2]),
    lambda d, t: t['per_target_by_kind']['pair_settings_repicked']['1']['sources'].reverse(),
    lambda d, t: t['aggregate_by_kind']['fresh_search_3folds'].update(mean_delta=99),
    lambda d, t: t['stability'].update(nogueira_phi=float('nan')),
    lambda d, t: t['stability']['feature_sets_per_fold']['0'][0].__setitem__(1, 99),
])
def test_rejects_partial_or_changed_transfer(monkeypatch, change):
    ds = 'herg_ic50'
    data = _written(monkeypatch, ds)
    transfer_results.validate(data, ds, 5)
    change(data, data['by_model'][data['models'][0]])
    with pytest.raises(ValueError, match='c24'):
        transfer_results.validate(data, ds, 5)


def test_rejects_earlier_classification_recipe(monkeypatch):
    data = _written(monkeypatch, 'herg')
    data['input_fingerprint'].pop(additional_search.IMPORTANCE_FIELD)
    with pytest.raises(ValueError, match='classification'):
        transfer_results.validate(data, 'herg', 5)


def test_transfer_preserves_the_features_that_won_the_main_fold(monkeypatch):
    from experiments.papers import paper2
    from experiments.papers import main_augmentation as aug

    # The second search excludes two folds. Its original hybrid has two
    # features. Only the main search picks the nine extra features here.
    monkeypatch.setattr(aug, 'donors', lambda ds: ('extra',))
    data = _written(monkeypatch, 'logd', augmented=True)
    settings = dict(experiments_search='pruned',
                    searches={'pruned': {'augmentation': ['uncapped']}})
    assert data['total_features'] == 13
    paper2.validate(data, 'logd', 'c24', settings)
    for table in data['by_model'].values():
        assert table['stability']['n_features_selected_per_fold'] == [11] * 5
        for group in table['cells_by_kind'].values():
            assert {v['width'] for v in group.values()} == {2, 11}
    rebuilt = next(v for k, v in group.items() if k.endswith('_repicked') and v['width'] == 11)
    rebuilt['features_by_rep']['augmentation_info/extra'] = 0
    with pytest.raises(ValueError, match='c24'):
        paper2.validate(data, 'logd', 'c24', settings)
