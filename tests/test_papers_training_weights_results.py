"""C19 with synthetic training features, searches and predictions."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import dataset_policy
from experiments.complexity import c19_importance_weighted_training as c19
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, training_weights_results as checks
from experiments.papers.search_inputs import expected_grid
from kirby.registry import require


def _prune(monkeypatch, weights, *, papers=True, width=None):
    if papers:
        monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    else:
        monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setattr(c19, '_compute_importance_weights', lambda *a, **kw: np.array(weights, float))
    monkeypatch.setattr(c19, '_predict_for_metric', lambda model, x, fn: x[:, 0])
    seen = []
    def factory():
        return SimpleNamespace(fit=lambda x, y: seen.append(x.copy()))

    train = np.eye(width or len(weights))
    out, _ = c19._score_conditions(train, train, np.arange(len(train)), np.arange(len(train)),
                                   factory, ['importance_pruned'], 'deeplift',
                                   lambda labels, p: 0.5, model_name='dnn', task_type='regression')
    return out['importance_pruned'], seen


def test_one_feature_above_median_is_fitted_alone(monkeypatch):
    fit, seen = _prune(monkeypatch, [0, 1, 1, 4, 1])
    assert fit == dict(heldout=0.5, importance_median=1, n_above_median=1, n_features_fitted=1)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.eye(5)[:, [3]])


def test_no_feature_above_median_has_no_fit(monkeypatch):
    fit, seen = _prune(monkeypatch, [0, 1, 1, 1, 1])
    assert not seen and checks.undefined_pruning('importance_pruned', fit)
    assert not checks.undefined_pruning('combined', fit)
    for changed in (dict(error='fit failed'), dict(heldout=0.1), dict(n_features_fitted=1),
                    dict(n_above_median=1), dict(importance_median=float('nan')), dict(undefined_reason='')):
        assert not checks.undefined_pruning('importance_pruned', dict(fit, **changed))


@pytest.mark.parametrize('weights', [[0, 1, float('nan'), 2], [1, 1]])
def test_incomplete_importance_is_a_failure(monkeypatch, weights):
    fit, seen = _prune(monkeypatch, weights, width=4)
    assert not seen and fit['error'] and not checks.undefined_pruning('importance_pruned', fit)


def test_earlier_runs_keep_the_rank_fallback(monkeypatch):
    fit, seen = _prune(monkeypatch, [0, 1, 1, 4, 1], papers=False)
    assert fit == dict(heldout=0.5, n_features_fitted=3)
    assert seen[0].shape[1] == 3


def _result(monkeypatch, ds, *, short=False, feature_error=False):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    info = require(ds)
    grid, _ = expected_grid(ds, 'full')
    models = grid['models']
    indices = np.arange(30)
    labels = indices % dataset_policy.MULTICLASS_DATASETS.get(ds, 2)
    reps = {'left': indices[:, None] + np.arange(4), 'right': indices[:, None] + np.arange(6)}
    data = dict(labels=labels, groups=indices, task_type=info.task_type, reps=reps)
    for name in {ds, 'herg_ki' if ds == 'herg_ic50' else ds}:
        monkeypatch.setitem(complexity_helpers.DATASET_REPS, name, {'general': list(reps)})
    folds = [(indices[indices % 5 != k], indices[indices % 5 == k]) for k in range(5)]
    monkeypatch.setattr(c19, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c19, 'decided_models', lambda *a: models)
    monkeypatch.setattr(c19, 'decided_search', lambda *a: grid)
    monkeypatch.setattr(c19, 'get_domain_metric', lambda d: (
        info.metric, lambda y, p: float(np.mean(p)), info.lower_is_better))
    monkeypatch.setattr(c19, 'get_model_factories', lambda *a, **kw: {
        m: lambda: SimpleNamespace(fit=lambda x, y, **opts: None) for m in models})
    monkeypatch.setattr(c19, '_predict_for_metric', lambda model, x, fn: np.full(len(x), x.shape[1] / 10))
    monkeypatch.setattr(c19, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(c19, 'build_fold_hybrid', lambda tr, te, y, bp, **kw: (
        tr[bp.name], te[bp.name], {bp.name: dict(selected_indices=list(range(tr[bp.name].shape[1])))}))
    monkeypatch.setattr(c19, '_compute_reliability_scores', lambda x, *a, **kw: np.ones(len(x)))
    monkeypatch.setattr(c19, '_compute_importance_weights', lambda x, *a, **kw: (
        np.ones(4) if x.shape[1] == 4 else np.array([1, 1, 1, 1, 1, 2])))

    def select(*args, **kwargs):
        assert kwargs['budget'] == 100
        assert kwargs['require_complete_search'] is True
        hybrids = [dict(label=name, allocation_method=grid['allocation_methods'][i],
                        importance_method='deeplift', internal_evaluator='rf', rep_count=None, budget=100,
                        score_mean=0.5, blueprint=SimpleNamespace(name=name, importance_method='deeplift'))
                   for i, name in enumerate(reps)]
        if short and kwargs['fold_i'] == 1:
            hybrids.pop()
        if feature_error:
            hybrids[0]['signature_error'] = 'comparison unavailable'
        selected = [dict(rep=name, score=0.5) for name in reps]
        return {m: dict(hybrids=hybrids, base_detail=dict(selected=selected)) for m in models}

    monkeypatch.setattr(c19, 'fold_standard_selection', select)
    result = c19.run(data, dict(n_splits=5), None, ds)
    fingerprint = dict(n_samples=len(indices), n_splits=5, reps=[[r, x.shape[1]] for r, x in reps.items()],
                       **additional_search.importance_identity(ds))
    if ds == 'herg_ic50':
        result['reduced_search_id'] = 'verified'
        fingerprint['reduced_search_ids'] = {ds: 'verified'}
    result.update(dataset=ds, prediction_task=ds, result_status='ok', has_computed_results=True,
                  _rep_dims=complexity_helpers.rep_dim_summary(reps), input_fingerprint=fingerprint)
    return json.loads(json.dumps(result))


def test_failed_feature_comparison_cannot_select_a_hybrid(monkeypatch):
    with pytest.raises(ValueError, match='comparison unavailable'):
        _result(monkeypatch, 'herg_ic50', feature_error=True)


@pytest.mark.parametrize('ds', ['herg_ic50', 'herg', 'chembl_qsar_fxa', 'tz_her2_multiclass', 'ginkgo_acsins'])
def test_writer_and_summary_with_undefined_folds_and_distinct_hybrid_shortfall(monkeypatch, ds, tmp_path):
    from experiments.papers import paper2

    settings = {}
    if ds == 'tz_her2_multiclass':
        settings = {'paper2': {'c19_multiclass': {ds: {'agreement': 'same_label_fraction', 'minimum': 0.1}}}}
        assert paper2.hold(settings, {'dataset': ds}, {}, 'c19') is None
        env = {}
        paper2.command('python', tmp_path, ds, 'c19', settings, env)
        monkeypatch.setenv(checks.VARIABLE, env[checks.VARIABLE])
    data = _result(monkeypatch, ds, short=True)
    checks.validate(data, ds, 5, settings=settings)
    for model in data['models']:
        assert data['per_space']['hybrid'][model]['n_folds_scored']['importance_pruned'] == 0
        assert data['per_space']['hybrid__general2'][model]['n_folds_scored']['importance_pruned'] == 4
    if ds == 'chembl_qsar_fxa':
        assert len(data['models']) == 3
    elif ds == 'tz_her2_multiclass':
        assert not data['conditions_dropped'] and len(data['conditions']) == 5
        assert data['multiclass_agreement']['neighbours'] == 10
        paper2.validate(data, ds, 'c19', settings)
        changed = copy.deepcopy(settings)
        changed['paper2']['c19_multiclass'][ds]['minimum'] = 0.2
        with pytest.raises(ValueError, match='weight rule'):
            paper2.validate(data, ds, 'c19', changed)
        data['conditions_dropped'] = ['combined', 'sample_weighted']
        with pytest.raises(ValueError, match='conditions'):
            checks.validate(data, ds, 5, settings=settings)
    elif ds == 'ginkgo_acsins':
        slot = data['per_fold'][0]['models']['gp']['slots']['hybrid']
        assert slot['conditions']['combined']['sample_weight_rejected']
        slot['conditions']['combined'].update(heldout=0.1)
        with pytest.raises(ValueError, match='GP'):
            checks.validate(data, ds, 5)


@pytest.mark.parametrize('change', [
    lambda data, block, slot: data['per_fold'].pop(),
    lambda data, block, slot: data.update(budget_selected_at=None),
    lambda data, block, slot: data.update(reduced_search_id='different'),
    lambda data, block, slot: data['models'].pop(),
    lambda data, block, slot: data['per_fold'][0].update(error='failed'),
    lambda data, block, slot: block['slots'].pop('hybrid__general2'),
    lambda data, block, slot: block['slots'].pop('base2'),
    lambda data, block, slot: slot.update(budget=250),
    lambda data, block, slot: slot['scaling'].update(pca_capped_to=1),
    lambda data, block, slot: slot['conditions'].pop('combined'),
    lambda data, block, slot: slot['conditions']['sample_weighted'].update(sample_weight_rejected=True),
    lambda data, block, slot: slot['conditions']['feature_weighted'].update(heldout=float('nan')),
    lambda data, block, slot: slot['conditions']['importance_pruned'].pop('importance_median'),
    lambda data, block, slot: slot['conditions']['importance_pruned'].update(n_above_median=2),
    lambda data, block, slot: slot['conditions']['importance_pruned'].update(n_features_fitted=3),
    lambda data, block, slot: data['per_space'].pop('base2'),
    lambda data, block, slot: data['summary'].update(most_winning_condition='stale'),
])
def test_rejects_missing_or_wrong_fits(monkeypatch, change):
    data = _result(monkeypatch, 'herg_ic50')
    checks.validate(data, 'herg_ic50', 5)
    block = data['per_fold'][0]['models'][data['models'][0]]
    change(data, block, block['slots']['hybrid__general2'])
    with pytest.raises(ValueError, match='c19'):
        checks.validate(data, 'herg_ic50', 5)


def test_neighbour_agreement_excludes_self_and_ignores_class_numbers():
    # All features coincide. Every sample has the ten others as neighbours.
    values = np.ones((11, 2))
    imp = np.ones(2)
    labels = np.array([1] + [0] * 5 + [2] * 5)
    renamed = np.array([1, 0, 2])[labels]
    rule = dict(agreement='same_label_fraction', minimum=0.1, neighbours=10)
    for y in (labels, renamed):
        weights = c19._compute_reliability_scores(values, y, imp, agreement=rule)
        np.testing.assert_allclose(weights, [0.1] + [0.4] * 10)
    binary = (labels == 2).astype(int)
    np.testing.assert_allclose(c19._compute_reliability_scores(values, binary, imp, agreement=rule),
                               c19._compute_reliability_scores(values, binary, imp))


@pytest.mark.parametrize('value', [None, '0.1', False, -0.1, 1, float('nan')])
def test_multiclass_minimum_requires_an_explicit_fraction(value):
    ds = 'tz_her2_multiclass'
    settings = {'paper2': {'c19_multiclass': {ds: {'agreement': 'same_label_fraction', 'minimum': value}}}}
    with pytest.raises(ValueError, match='minimum'):
        checks.request(settings, ds)
