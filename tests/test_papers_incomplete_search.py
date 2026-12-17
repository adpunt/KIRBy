"""A failed fit in a Papers search must never take part in a pruning vote."""
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared, decided_grid

engine = import_module('kirby.find_best_hybrid')


@pytest.mark.parametrize('voting', [True, False])
@pytest.mark.parametrize('failure', ['exception', 'undefined'])
def test_first_failed_configuration_stops_before_pruning_or_publication(
        tmp_path, monkeypatch, voting, failure):
    grid = decided_grid.full_space_lists()
    calls = []
    saved = []

    class Store:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_rows(self, *args, **kwargs):
            return []

        def upsert_rows(self, results):
            saved.extend(results)

        def close(self):
            saved.append('closed')

    def evaluate(**kw):
        calls.append(kw['fold_indices'])
        if len(calls) == 1:
            return dict(score_mean=1.)
        if failure == 'undefined':
            return dict(score_mean=np.nan)
        raise ValueError('failed fit')

    monkeypatch.setattr(import_module('kirby.result_cache'), 'ResultCache', Store)
    monkeypatch.setattr(engine, '_result_to_db_row', lambda identity, r, *a: r['score_mean'])
    monkeypatch.setattr(engine, '_evaluate_hybrid_config', evaluate)
    with pytest.raises((RuntimeError, ValueError), match='failed fit|No finite score'):
        engine._run_search(
            base_reps={str(i): np.ones((10, 2)) for i in range(6)},
            labels=np.arange(10.), groups=None, models={'dnn': object(), 'svm': object()},
            metric_fn=None, n_folds=5, precomputed_folds=[], require_complete_search=True,
            importance_cache_override={'supplied': True}, verbose=False,
            adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE if voting else None,
            checkpoint_path=tmp_path / 'checkpoint.pkl',
            result_db_dataset='synthetic', result_db_cache_dir=tmp_path, result_db_identity={},
            **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                    'internal_evaluators', 'rep_counts')})
    assert len(calls) == 2
    assert all((folds is not None) == voting for folds in calls)
    assert saved == (['closed'] if voting else [1., 'closed'])
    assert not (tmp_path / 'checkpoint.pkl').exists()


@pytest.mark.parametrize('target', ['general', 'general_distance', 'similarity'])
@pytest.mark.parametrize('failure', ['returned', 'raised'])
def test_papers_fold_cannot_skip_incomplete_search(monkeypatch, target, failure):
    for name in ('KIRBY_PAPERS_CLEAN_READ', 'KIRBY_REDUCED_SEARCH', 'KIRBY_SEARCH_BUDGETS'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    monkeypatch.setattr(_shared, 'top_hybrids', lambda *a, **k: {'selected': []})
    monkeypatch.setattr(_shared, 'top_base_reps', lambda *a, **k: {'selected': []})
    kinds = []

    def fit(**kw):
        assert kw['require_complete_search']
        kinds.append(kw.get('objective') or kw['tier'])
        failed = kinds[-1] == target
        if failed and failure == 'raised':
            raise RuntimeError('incomplete search')
        return SimpleNamespace(lower_is_better=True,
                               config_failures=[('model', 'incomplete search')] if failed else [])

    monkeypatch.setattr(engine, 'find_best_hybrid', fit)
    with pytest.raises((RuntimeError, ValueError), match='incomplete search'):
        _shared.fold_neighbour_space_recipes(
            {'x': np.ones((15, 20))}, np.arange(15.), np.arange(15), train_idx=np.arange(12),
            fold_i=0, n_outer_folds=5, dataset_name='caco2', task_type='regression',
            metric='rmse', require_complete_search=True)
    assert kinds[-1] == target
