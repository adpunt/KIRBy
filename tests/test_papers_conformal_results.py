"""C08 using only synthetic folds, selection records and predictions."""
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
from experiments.complexity import c08_calibration as c08
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, conformal_results as checks, plan
from experiments.papers.search_inputs import expected_grid
from kirby.registry import require


class _Model:
    def fit(self, x, y):
        self.classes_ = np.unique(y)
        self.estimators_ = [SimpleNamespace(predict=lambda x: np.zeros(len(x)))] * 2

    def predict(self, x):
        return np.zeros(len(x))

    def predict_proba(self, x):
        return np.full((len(x), len(self.classes_)), 1.0 / len(self.classes_))


def _result(monkeypatch, ds='herg_ic50', *, single=False, short=False):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    if single:
        monkeypatch.setattr(plan, '_registered_models', lambda task: ['rf'])
    info = require(ds)
    grid, _ = expected_grid(ds, 'full')
    models = grid['models']
    indices = np.arange(50)
    labels = indices % dataset_policy.MULTICLASS_DATASETS.get(ds, 2)
    if info.task_type == 'regression':
        labels = indices.astype(float)
        labels[::5] = 0.0  # The range is zero for the first held-out fold.
    reps = {'left': indices[:, None] + np.arange(4), 'right': indices[:, None] + np.arange(12)}
    data = dict(labels=labels, groups=indices, task_type=info.task_type, reps=reps)
    for name in {ds, 'herg_ki' if ds == 'herg_ic50' else ds}:
        monkeypatch.setitem(complexity_helpers.DATASET_REPS, name, {'general': list(reps)})
    folds = [(indices[indices % 5 != k], indices[indices % 5 == k]) for k in range(5)]
    monkeypatch.setattr(c08, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(c08, '_cal_split', lambda groups, n, want, i: (
        np.arange(8 + i, n), np.arange(8 + i)))
    monkeypatch.setattr(c08, 'decided_models', lambda *a: models)
    monkeypatch.setattr(c08, 'decided_search', lambda *a: grid)
    monkeypatch.setattr(c08, 'get_domain_metric', lambda d: (
        info.metric, c08.BUILTIN_METRICS[info.metric][0], info.lower_is_better))
    monkeypatch.setattr(c08, 'get_model_factories', lambda *a, **kw: {m: _Model for m in models})
    calls = []

    def searches(*args, **kwargs):
        assert kwargs['require_complete_search'] is True
        calls.append(('search', kwargs['fold_i']))
        return {'none': object()}

    monkeypatch.setattr(c08, 'fold_searches', searches)
    monkeypatch.setattr(c08, 'top_hybrids', lambda *a, **kw: dict(selected=[]))
    monkeypatch.setattr(c08, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(c08, 'build_fold_hybrid', lambda tr, te, y, bp, **kw: (
        tr[bp.name], te[bp.name], {bp.name: dict(selected_indices=list(range(tr[bp.name].shape[1])))}))

    def select(*args, **kwargs):
        assert kwargs['require_complete_search'] is True
        calls.append(('selection', kwargs['fold_i']))
        entries = [dict(label=name, allocation_method=grid['allocation_methods'][i],
                        importance_method=grid['importance_methods'][0], internal_evaluator='rf',
                        rep_count=None, budget=b, score_mean=0.5,
                        blueprint=SimpleNamespace(name=name, budget=b))
                   for i, (name, b) in enumerate(zip(reps, [min(grid['budgets']), 100]))]
        if short and kwargs['fold_i'] == 1:
            entries.pop()
        views = [dict(rep=name, score=0.5) for name in reps]
        return {m: dict(hybrids=entries, base_detail=dict(selected=views)) for m in models}

    monkeypatch.setattr(c08, 'fold_standard_selection', select)
    result = c08.run(data, dict(n_splits=5), None, ds)
    assert calls == [(step, k) for k in range(5) for step in ('selection', 'search')]
    fingerprint = dict(n_samples=len(indices), n_splits=5, reps=[[r, x.shape[1]] for r, x in reps.items()],
                       **additional_search.importance_identity(ds))
    if ds == 'herg_ic50':
        result['reduced_search_id'] = 'verified'
        fingerprint['reduced_search_ids'] = {ds: 'verified'}
    result.update(dataset=ds, prediction_task=ds, result_status='ok', has_computed_results=True,
                  _rep_dims=complexity_helpers.rep_dim_summary(reps), input_fingerprint=fingerprint)
    return json.loads(json.dumps(result))


@pytest.mark.parametrize('ds', ['herg_ic50', 'herg', 'tz_her2_multiclass', 'ginkgo_acsins'])
def test_writer_accepts_clamp_constant_ranks_and_shortfall(monkeypatch, ds):
    result = _result(monkeypatch, ds, short=True)
    checks.validate(result, ds, 5)
    first = result['summary'][result['models'][0]]['hybrid1']
    assert 'underfit' not in first
    one, two = first['optimal']['per_fold'][:2]
    assert one['conformal_level_clamped'] and not two['conformal_level_clamped']
    assert one['ue_corr_undefined'] == c08.CONSTANT_RANKS
    if result['task_type'] == 'classification':
        assert one['avg_set_size'] == one['n_classes']
    else:
        assert one['target_range'] == 0 and np.isnan(one['sharpness_ratio'])
        assert first['optimal']['n_folds_in_avg']['sharpness_ratio'] == 4


def test_single_model_keeps_same_conditions(monkeypatch):
    data = _result(monkeypatch, single=True)
    checks.validate(data, 'herg_ic50', 5)
    row = data['per_fold'][0]['models']['rf']['hybrids'][0]
    assert set(row['conditions']) == set(c08.PAPER2_CONDITIONS)


def test_incomplete_fits_fail_even_with_rebuilt_summary(monkeypatch):
    saved = _result(monkeypatch)
    checks.validate(saved, 'herg_ic50', 5)
    for change in (
        lambda d, b, c, h: d.update(reduced_search_id='stale'),
        lambda d, b, c, h: d['budget_list'].pop(),
        lambda d, b, c, h: d['per_fold'][0].update(fold=1),
        lambda d, b, c, h: d['per_fold'][0].update(model_errors={'rf': 'failed'}),
        lambda d, b, c, h: d.update(result_identity=c08.C08_RESULT_IDENTITY),
        lambda d, b, c, h: b['base'].pop(),
        lambda d, b, c, h: b['hybrids'].pop(),
        lambda d, b, c, h: c.pop('underfit'),
        lambda d, b, c, h: c['underfit'].update(budget_asked=100),
        lambda d, b, c, h: c['overfit'].update(train_row_score_note='ValueError'),
        lambda d, b, c, h: c['optimal'].update(fitted_model=d['models'][1]),
        lambda d, b, c, h: c.update(mismatched=c['overfit']),
        lambda d, b, c, h: c['optimal'].update(error='fit failed'),
        lambda d, b, c, h: h.update(val_score=float('nan')),
        lambda d, b, c, h: h.update(picp=float('nan')),
        lambda d, b, c, h: h.update(n_cal=0),
        lambda d, b, c, h: h.update(n_val=9),
        lambda d, b, c, h: h.update(conformal_level_clamped=False),
        lambda d, b, c, h: h.update(cal_error=0.9),
        lambda d, b, c, h: h.update(conformal_q=-1),
        lambda d, b, c, h: h.update(mpiw=-1),
        lambda d, b, c, h: h.update(sharpness_ratio=0.0),
        lambda d, b, c, h: h.pop('target_range'),
        lambda d, b, c, h: h.pop('ue_corr_undefined'),
    ):
        data = copy.deepcopy(saved)
        block = data['per_fold'][0]['models'][data['models'][0]]
        conditions = block['hybrids'][1]['conditions']
        change(data, block, conditions, conditions['optimal']['heldout'])
        data['summary'] = c08._summarise(data['per_fold'])
        with pytest.raises(ValueError, match='c08'):
            checks.validate(data, 'herg_ic50', 5)
    saved['summary'].clear()
    with pytest.raises(ValueError, match='summary'):
        checks.validate(saved, 'herg_ic50', 5)


def test_score_without_prediction_sets_is_incomplete(monkeypatch):
    data = _result(monkeypatch, 'herg')
    checks.validate(data, 'herg', 5)
    heldout = data['per_fold'][1]['models'][data['models'][0]]['base'][0]['conditions']['single']['heldout']
    heldout['avg_set_size'] = float('nan')
    data['summary'] = c08._summarise(data['per_fold'])
    with pytest.raises(ValueError, match='prediction set'):
        checks.validate(data, 'herg', 5)


def test_failed_class_probabilities_propagate_out_of_writer(monkeypatch):
    monkeypatch.delattr(_Model, 'predict_proba')
    with pytest.raises(ValueError, match='predict_proba'):
        _result(monkeypatch, 'herg')


def test_failed_tree_prediction_propagates_out_of_writer(monkeypatch):
    def fail(x):
        raise RuntimeError('tree failed')

    monkeypatch.setattr(_Model, 'fit', lambda self, x, y: setattr(
        self, 'estimators_', [SimpleNamespace(predict=fail)]))
    with pytest.raises(RuntimeError, match='tree failed'):
        _result(monkeypatch)


def test_undefined_cases_and_tied_ranks(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    evidence = {}
    assert np.isnan(c08._uncertainty_correlation(None, np.arange(5), evidence))
    assert evidence == {'ue_corr_undefined': c08.NO_TREES}
    assert np.isnan(c08._uncertainty_correlation(np.arange(2), np.arange(2), evidence))
    assert evidence == {'ue_corr_undefined': c08.TOO_FEW}
    assert c08._uncertainty_correlation(np.array([0., 0., 1.]), np.arange(3), {}) == pytest.approx(np.sqrt(.75))
    assert np.isnan(c08._heldout_score(c08.BUILTIN_METRICS['auc'][0], np.zeros(3), np.zeros(3), evidence))
    assert evidence['val_score_undefined'] == c08.ONE_CLASS
    assert np.isnan(c08._heldout_score(c08.BUILTIN_METRICS['spearman'][0], np.zeros(3), np.arange(3), evidence))
    assert evidence['val_score_undefined'] == c08.CONSTANT_RANKS


def test_legacy_score_only_without_probabilities(monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.delattr(_Model, 'predict_proba')
    x = np.arange(50)[:, None]
    y = np.arange(50) % 2
    heldout, reason = c08._calibrate(x[:40], x[40:], y[:40], y[40:], None,
                                     _Model, 0, lambda actual, predicted: .25, True)
    assert reason is None and heldout['val_score'] == .25 and np.isnan(heldout['picp'])


@pytest.mark.parametrize('task', ['chembl_qsar_fxa', 'chembl_qsar_mpro'])
def test_same_model_for_each_budget_without_alternatives(task, tmp_path, monkeypatch):
    from experiments.papers import paper2

    # The old setting and environment must never switch the fitted model.
    models = plan._registered_models(task)
    pairs = {m: [o for o in models if o != m] for m in models}
    previous = {'paper2': {'c08_mismatched_models': {task: pairs}}}
    assert paper2.hold({}, dict(dataset=task), {}, 'c08') is None
    env = {'KIRBY_C08_MISMATCHED_MODELS': json.dumps({task: pairs})}
    monkeypatch.setenv('KIRBY_C08_MISMATCHED_MODELS', env['KIRBY_C08_MISMATCHED_MODELS'])
    paper2.command('python', tmp_path, task, 'c08', previous, env)
    assert 'KIRBY_C08_MISMATCHED_MODELS' not in env

    data = _result(monkeypatch, task)
    paper2.validate(data, task, 'c08', {})
    assert data['conditions_requested'] == ['optimal', 'underfit', 'overfit']
    assert not any(key.startswith('mismatched') for key in data)
    assert len(models) == 3
    for fold in data['per_fold']:
        for model in models:
            for hybrid in fold['models'][model]['hybrids']:
                conditions = hybrid['conditions']
                assert set(conditions) == set(c08.PAPER2_CONDITIONS)
                assert all(fit['fitted_model'] == model for fit in conditions.values()
                           if fit['heldout'] is not None)
    first = data['per_fold'][0]['models'][models[0]]['hybrids'][0]
    first['conditions']['optimal']['fitted_model'] = models[1]
    data['summary'] = c08._summarise(data['per_fold'])
    with pytest.raises(ValueError, match='model'):
        paper2.validate(data, task, 'c08', {})
