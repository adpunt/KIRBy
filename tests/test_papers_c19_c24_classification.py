"""Check importance on synthetic fold inputs without fitting models."""
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.complexity import c19_importance_weighted_training as c19
from experiments.complexity import c24_blueprint_transfer as c24
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search


def _setup(monkeypatch, runner, task_type):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    idx = np.arange(30)
    # The same numeric labels can describe a regression or classification task.
    data = dict(labels=idx % 2, groups=idx + 100, task_type=task_type,
                reps={'a': idx[:, None] + np.arange(4), 'b': idx[:, None] + np.arange(6)})
    folds = [(idx[idx % 5 != k], idx[idx % 5 == k]) for k in range(5)]
    monkeypatch.setattr(runner, 'nested_cv_outer_folds', lambda *args: folds)
    monkeypatch.setattr(runner, 'decided_models', lambda *args: ['dnn'])
    monkeypatch.setattr(runner, 'decided_search', lambda *args: {'budgets': [100]})
    monkeypatch.setattr(runner, 'get_domain_metric',
                        lambda d: ('auroc', lambda y, p: 0.75, False) if task_type == 'classification'
                        else ('rmse', lambda y, p: 0.25, True))
    monkeypatch.setattr(runner, 'get_model_factories', lambda *a, **kw: {
        'dnn': lambda: SimpleNamespace(fit=lambda *args, **kwargs: None)})
    monkeypatch.setattr(runner, '_predict_for_metric', lambda m, X, f: np.zeros(len(X)))
    monkeypatch.setattr(runner, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(runner, 'build_fold_hybrid', lambda tr, te, *a, **kw: (
        tr['a'], te['a'], {'a': {'selected_indices': list(range(4))}}))
    bp = SimpleNamespace(budget=100, allocation_method='power_2', importance_method='deeplift',
                         internal_evaluator='dnn', rep_count=None, task_type=task_type)
    return data, bp


@pytest.mark.parametrize('task_type', ['classification', 'regression'])
def test_c19_both_hybrids_and_base_views_use_the_task_type(monkeypatch, task_type):
    data, bp = _setup(monkeypatch, c19, task_type)
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'synthetic', {'general': ['a', 'b']})
    monkeypatch.setattr(c19, '_compute_reliability_scores', lambda X, *a, **kw: np.ones(len(X)))
    selected = dict(
        hybrids=[dict(blueprint=bp, label=name, score_mean=0.4, **vars(bp))
                 for name in ['first', 'second']],
        base_detail=dict(selected=[dict(rep=name, score=0.4) for name in ['a', 'b']]))
    monkeypatch.setattr(c19, 'fold_standard_selection', lambda *a, **kw: {'dnn': selected})
    calls = []

    def importance(reps, labels, *, method, is_clf, **kwargs):
        calls.append((method, is_clf, len(labels)))
        return {'_features': np.arange(1., reps['_features'].shape[1] + 1)}

    monkeypatch.setattr(c19, 'compute_feature_importance', importance)
    result = c19.run(data, dict(n_splits=5), None, 'synthetic')
    assert calls == [('deeplift', task_type == 'classification', 24)] * 20
    for fold in result['per_fold']:
        slots = fold['models']['dnn']['slots']
        assert set(slots) == set(c19.HYBRID_SLOTS + c19.BASE_SLOTS)
        assert all(fit['heldout'] is not None for slot in slots.values()
                   for fit in slot['conditions'].values())


@pytest.mark.parametrize('task_type', ['classification', 'regression'])
def test_c24_uses_the_target_task_and_inner_training_rows_for_every_pair(monkeypatch, task_type):
    data, bp = _setup(monkeypatch, c24, task_type)
    monkeypatch.setattr(additional_search, 'record_id', lambda task: 'synthetic')
    monkeypatch.setattr(additional_search, 'reduced', nullcontext)
    monkeypatch.setattr(c24, 'fold_searches', lambda *a, **kw: {
        'none': SimpleNamespace(best_by_model={'dnn': dict(blueprint=bp, score_mean=0.4)})})
    monkeypatch.setattr(c24, 'apply_feature_selection', lambda x, *a, **kw: x['a'])
    monkeypatch.setattr(c24, '_fit_model', lambda *a, **kw: None)
    monkeypatch.setattr(c24, '_C24_REUSE_FOLD_WORK', True)
    hybrid = import_module('kirby.hybrid')
    monkeypatch.setattr(hybrid, 'internal_holdout_split',
                        lambda n, *args: (np.arange(1, n), np.array([0])))
    calls = []

    def importance(reps, labels, *, method, groups, is_clf):
        calls.append((method, is_clf, len(labels)))
        np.testing.assert_array_equal(reps['a'][:, 0] + 100, groups)
        np.testing.assert_array_equal(reps['a'][:, 0] % 2, labels)
        return {name: np.ones(X.shape[1]) for name, X in reps.items()}

    monkeypatch.setattr(hybrid, 'compute_feature_importance', importance)
    result = c24.run(data, dict(n_splits=5), None, 'synthetic')
    classification = task_type == 'classification'
    assert calls == [('deeplift', classification, 23)] * 5 + [('deeplift', classification, 17)] * 10
    assert not result['fold_diagnostics']
    cells = result['by_model']['dnn']['cells_by_kind']
    assert len(cells) == 20
    assert all(set(row) == set(c24.CELL_KINDS) for row in cells.values())


def test_c24_rejects_a_different_prediction_type_before_transferring(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    bp = SimpleNamespace(task_type='regression')
    searches = {'none': SimpleNamespace(best_by_model={'dnn': dict(blueprint=bp, score_mean=0.4)})}
    with pytest.raises(ValueError, match='classification blueprint'):
        c24._best_entry_for_model(searches, 'dnn', False, task_type='classification')
