"""Exercise both s08 budget lists without fitting, loading data or writing checkpoints."""
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _checkpoint, _shared, decided_grid, reduction_record
from experiments.similarity import s08_optimal_dimension as s08


@pytest.fixture
def task(monkeypatch):
    task = 'logd'
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    for name in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_PAPER3_SMOKE', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(name, raising=False)
    request = dict(rule=reduction_record.RULE, folds=list(range(5)), n=5,
                   cache='unused', datasets=[task], records={task: '0123456789abcdef'})
    monkeypatch.setenv('KIRBY_PAPERS_EXTRA_SEARCH', json.dumps(request))
    grid = decided_grid.decided_search(task)
    lists = {k: grid[k][:1] for k in
             ('importance_methods', 'allocation_methods', 'internal_evaluators', 'rep_counts')}

    def record(name, req, **kwargs):
        assert name == task and req == request
        return dict(id=req['records'][name], lists=lists)

    monkeypatch.setattr(reduction_record, 'reduced_record', record)
    return task


def test_only_additional_knn_uses_reduced_settings(task, monkeypatch):
    engine = import_module('kirby.find_best_hybrid')
    calls = []

    def stub(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(lower_is_better=True)

    monkeypatch.setattr(engine, 'find_best_hybrid', stub)
    monkeypatch.setattr(_shared, '_FOLD_SEARCH_MEMO', {})
    monkeypatch.setattr(_shared, 'top_base_reps', lambda *a, **kw: dict(selected=[]))
    monkeypatch.setattr(_shared, 'top_hybrids', lambda *a, **kw: dict(selected=[]))
    train = np.array([0, 2, 4, 5])
    args = ({'a': np.ones((6, 3))}, np.arange(6.), np.arange(6))
    common = dict(dataset_name=task, fold_i=2, n_outer_folds=5, train_idx=train,
                  task_type='regression', seed=s08.SIM_FOLD_SEED)
    clean = decided_grid.decided_search(task)
    budgets = clean['budgets']
    assert budgets == [10, 25, 50, 100, 250, 500, 1000, 2000]
    distance = dict(distance=True, models=['knn'], n_hybrids=1, distinct_features=False)
    s08.fold_standard_selection(*args, **common)
    s08.fold_standard_selection(*args, **distance, **common)
    for b in budgets:
        s08._at_budget(budgets, budgets, *args, budget=b, **common)
        s08._at_budget(budgets, budgets, *args, budget=b, **distance, **common)
        assert 'KIRBY_REDUCED_SEARCH' not in os.environ
        assert os.environ['KIRBY_SEARCH_PRUNING'] == 'calibrated'
    s08.fold_searches(*args, **common, objective='similarity', tier='general')
    general, ordinary_knn, expanded, similarity = calls
    assert general['budgets'] == similarity['budgets'] == expanded['budgets'] == budgets
    assert ordinary_knn['budgets'] == budgets[:6]
    assert expanded['models'] == expanded['internal_evaluators'] == ['knn']
    assert expanded['condition_suffix'] == 's08_' + '_'.join(map(str, budgets))
    assert expanded['adaptive_pruning_schedule'] is None
    assert expanded['cache_namespace'] == 'reduced_0123456789abcdef_ocv5f2s42'
    for kwargs in calls:
        assert np.array_equal(kwargs['labels'], args[1][train])
        assert np.array_equal(kwargs['groups'], args[2][train])
    for key in ('allocation_methods', 'importance_methods', 'rep_counts'):
        assert expanded[key] == clean[key][:1]
        for original in (general, ordinary_knn, similarity):
            assert original[key] == clean[key]
            assert original['adaptive_pruning_schedule'] is not None
            assert original['cache_namespace'] == 'ocv5f2s42'


def test_result_and_checkpoint_share_reduction_id_and_ties(task, monkeypatch):
    data = dict(labels=np.arange(10.), reps={'a': np.ones((10, 3))}, task_type='regression')
    folds = [(np.arange(10)[np.arange(10) % 5 != i], np.array([i, i + 5])) for i in range(5)]
    monkeypatch.setattr(s08, 'sim_outer_folds', lambda *a: folds)
    monkeypatch.setattr(s08, 'get_domain_metric', lambda data: ('rmse', None, True))
    monkeypatch.setattr(s08, 'get_model_factories', lambda names, **kw: dict.fromkeys(names))
    monkeypatch.setattr(s08, 'knn_axes', lambda *a: dict(
        group='test', metrics=['manhattan'], ks=[5], schemes=['rank']))
    checkpoints = []
    monkeypatch.setattr(_checkpoint, 'run_identity', lambda *a, **kw: kw)
    monkeypatch.setattr(_checkpoint, 'experiment_sidecar', lambda *a: None)
    monkeypatch.setattr(_checkpoint, 'Checkpoint', lambda path, identity: (
        checkpoints.append(identity) or SimpleNamespace(done=lambda **k: False, put=lambda *a, **k: None)))

    def fold(data, task, **kw):
        assert kw['gen_budgets'] == kw['dist_budgets'] == _shared.FULL_BUDGETS
        tr, va = folds[kw['fold_i']]
        assert np.array_equal(tr, kw['train_idx']) and np.array_equal(va, kw['val_idx'])
        scores = dict(by_distance={'manhattan': dict(sac_unweighted=.5, sac_weighted=.5)})
        distances = {str(b): dict(neighbour=scores) for b in kw['dist_budgets']}
        prediction = {str(b): dict(hybrids=[dict(rank=1, held_out_score=.5, neighbour=scores)])
                      for b in kw['gen_budgets']}
        return dict(fold=kw['fold_i'], distance_family=distances,
                    prediction=dict.fromkeys(kw['models'], prediction))

    monkeypatch.setattr(s08, '_run_fold', fold)
    result = s08.run(data, {}, 'unused', task)
    assert checkpoints[0]['reduced_search_id'] == result['reduced_search_id'] == '0123456789abcdef'
    assert result['budget_grids']['both'] == _shared.FULL_BUDGETS
    for model in result['models']:
        comparison = result['optima_compare'][model]['manhattan']['sac_unweighted']
        assert comparison['prediction_tied'] and comparison['distance_tied']
        assert comparison['prediction_budget'] == comparison['distance_budget'] == _shared.FULL_BUDGETS
    with pytest.raises(ValueError, match='every general and distance budget'):
        s08.run(data, {}, 'unused', task, budgets=[500])
    monkeypatch.setattr(s08, '_run_fold', lambda *a, **kw: dict(distance_family={}))
    with pytest.raises(ValueError, match='lacks kNN budgets'):
        s08.run(data, {}, 'unused', task)
