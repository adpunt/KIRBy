"""Exercise both direct importance calls on synthetic inputs without fitting models."""
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.complexity import c16_feature_selection_as_regularization as c16
from experiments.complexity import c17_information_theoretic_decomposition as c17


@pytest.fixture
def importance(monkeypatch):
    hybrid = import_module('kirby.hybrid')
    calls = []

    def compute(reps, labels, *, method, is_clf):
        scores = {'view': object()}
        calls.append((method, is_clf, list(labels), scores))
        return scores

    monkeypatch.setattr(hybrid, 'compute_feature_importance', compute)
    monkeypatch.setattr(hybrid, 'internal_holdout_split',
                        lambda *args: (np.array([1, 3]), np.array([0, 2])))
    return calls


@pytest.mark.parametrize('task_type', ['classification', 'regression'])
def test_c16_reused_importance_follows_task_type(monkeypatch, importance, task_type):
    monkeypatch.setattr(c16, '_C16_REUSE_FOLD_WORK', True)
    bp = SimpleNamespace(importance_method='lightgbm_gain')
    monkeypatch.setattr(c16, 'fold_standard_selection', lambda *a, **kw: {
        'rf': dict(base=['view'], hybrids=[dict(blueprint=bp, budget=kw['budget'])])})
    monkeypatch.setattr(c16, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(c16, '_fit_cell', lambda *a: (0.5, 0.5))
    seen = []

    def build(train, valid, *args, **kwargs):
        seen.append(kwargs['precomputed_importance'])
        return train['view'], valid['view'], {}

    monkeypatch.setattr(c16, 'build_fold_hybrid', build)
    rows = np.arange(5)
    c16._run_fold(0, rows[:4], rows[4:], reps={'view': np.ones((5, 30))},
                  labels=np.array([0, 1, 1, 0, 1]), groups=None, augmentations=None,
                  n_folds=5, dataset_name='synthetic', families={'RF': [('max_depth', None, object)]},
                  budgets=[10, 25], searched_budgets=[10, 25], total_dim=30,
                  metric_name='synthetic', metric_fn=None, lower_is_better=False, task_type=task_type)
    assert len(importance) == 1
    method, is_clf, labels, scores = importance[0]
    assert (method, is_clf, labels) == ('lightgbm_gain', task_type == 'classification', [1, 0])
    assert seen == [scores, scores]


def _c17_scores(task_type, cache):
    return c17._hybrid_fold_importance(
        0, {'view': np.arange(4)[:, None]}, np.array([0, 1, 1, 0]), None,
        SimpleNamespace(importance_method='treeshap'), None, 'synthetic',
        task_type=task_type, fold_cache=cache)


def test_c17_classifier_never_uses_untyped_regression_scores(monkeypatch, importance):
    engine = import_module('kirby.find_best_hybrid')
    disk_reads = []
    saved = {'view': object()}
    monkeypatch.setattr(engine, '_fold_input_hash', lambda *a: 'synthetic')
    monkeypatch.setattr(engine, '_fold_score_cache_path', lambda *a: 'synthetic')

    def read(*args, **kwargs):
        disk_reads.append(True)
        return saved

    monkeypatch.setattr(engine, '_load_cache_with_meta', read)
    cache = {}
    assert _c17_scores('regression', cache) is saved
    assert importance == []
    first = _c17_scores('classification', cache)
    assert first is not saved
    assert _c17_scores('classification', cache) is first
    assert len(importance) == 1
    assert importance[0][:3] == ('treeshap', True, [1, 0])
    assert _c17_scores('classification', {}) is not first
    assert len(importance) == 2
    assert disk_reads == [True]


def test_c17_regression_cache_miss_uses_regression(monkeypatch, importance):
    engine = import_module('kirby.find_best_hybrid')
    monkeypatch.setattr(engine, '_fold_input_hash', lambda *a: 'synthetic')
    monkeypatch.setattr(engine, '_fold_score_cache_path', lambda *a: 'synthetic')
    monkeypatch.setattr(engine, '_load_cache_with_meta', lambda *a, **kw: None)
    scores = _c17_scores('regression', {})
    assert importance == [('treeshap', False, [1, 0], scores)]


def test_c17_runner_shares_classification_importance_only_within_fold(monkeypatch, importance):
    grid = import_module('experiments.decided_grid')
    monkeypatch.setattr(grid, 'decided_models', lambda *a: ['rf'])
    monkeypatch.setattr(grid, 'decided_search', lambda *a: {'budgets': [10, 25]})
    monkeypatch.setattr(c17, 'get_domain_metric', lambda data: ('auc', None, False))
    monkeypatch.setattr(c17, 'get_model_factories', lambda *a, **kw: {'rf': object})
    monkeypatch.setattr(c17, '_model_score', lambda *a, **kw: 0.5)
    monkeypatch.setattr(c17, '_feature_measures', lambda x, *a: dict(
        n_features=x.shape[1], mi=0.0, mi_density=0.0, effective_rank=1.0))
    monkeypatch.setattr(c17, '_greedy_mrmr', lambda x, y, budget, **kw: list(range(budget)))
    monkeypatch.setattr(c17, '_rfe_select', lambda x, y, budget, task: list(range(budget)))
    monkeypatch.setattr(c17, 'PCA', lambda n_components, **kw: SimpleNamespace(
        fit=lambda x: SimpleNamespace(transform=lambda a: a[:, :n_components])))
    rows = np.arange(30)
    folds = [(np.setdiff1d(rows, held), held) for held in np.array_split(rows, 5)]
    monkeypatch.setattr(c17, 'nested_cv_outer_folds', lambda *a: folds)
    bp = SimpleNamespace(importance_method='treeshap')
    monkeypatch.setattr(c17, 'fold_standard_selection', lambda *a, **kw: {
        'rf': dict(hybrids=[dict(blueprint=bp, budget=kw['budget'])])})
    monkeypatch.setattr(c17, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    seen = []

    def build(train, valid, *args, **kwargs):
        seen.append(kwargs['precomputed_importance'])
        return train['view'][:, :1], valid['view'][:, :1], {}

    monkeypatch.setattr(c17, 'build_fold_hybrid', build)
    data = dict(reps={'view': np.ones((30, 30))}, labels=rows % 2,
                task_type='classification', groups=None)
    result = c17.run(data, dict(n_splits=5), None, 'synthetic')
    assert len(importance) == len(folds)
    assert all(call[1] is True for call in importance)
    assert seen == [call[3] for call in importance for _ in range(2)]
    for budget in ('10', '25'):
        assert result['per_budget'][budget]['rf']['hybrid']['n_folds_used'] == len(folds)
