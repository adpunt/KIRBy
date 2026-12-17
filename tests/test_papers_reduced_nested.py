"""Check the nested search requests without fitting a model or opening a cache."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, decided_grid, reduction_record
from experiments.complexity import c06_within_family_gradient as c06
from experiments.complexity import c23_evaluator_model_matching as c23
from experiments.complexity import c33_budget_overfitting as c33
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, reduced_nested


class Captured(Exception):
    """Stop before the nested search or any file access."""


@pytest.fixture
def synthetic(monkeypatch):
    def grid(*args):
        return dict(models=['dnn'], budgets=[10, 25], speed='full',
                    importance_methods=['one', 'two'], allocation_methods=['a', 'b'],
                    internal_evaluators=['rf', 'match'], rep_counts=[2, None],
                    aug_conditions=['none'])

    def record(dataset, request, **kwargs):
        assert dataset == 'toy'
        return dict(id='abc123', lists=dict(importance_methods=['two'],
                    allocation_methods=['a'], internal_evaluators=['rf'], rep_counts=[None]))

    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps({'folds': [0], 'records': {'toy': 'abc123'}}))
    monkeypatch.setattr(reduction_record, 'reduced_record', record)
    monkeypatch.setattr(decided_grid, 'decided_search', grid)
    monkeypatch.setattr(decided_grid, 'decided_aug_conditions', lambda *a: ['none'])
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'toy', {'general': ['x']})
    for experiment in (c23, c33):
        monkeypatch.setattr(experiment, 'get_domain_metric', lambda data: ('rmse', None, True))
    return dict(reps={'x': np.ones((60, 110))}, labels=np.arange(60), groups=np.arange(60),
                task_type='regression')


@pytest.mark.parametrize('problem', [None, 'missing', 'different_record', 'different_fold'])
def test_c06_uses_prepared_family_evaluator_only_in_own_database(synthetic, monkeypatch, problem):
    engine = importlib.import_module('kirby.find_best_hybrid')
    monkeypatch.delenv(additional_search.REDUCED)
    monkeypatch.setenv(additional_search.EXTRA, json.dumps(
        dict(datasets=['toy'], folds=[0], records={'toy': 'abc123'})))
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    requests = []
    def record(task, request, **kwargs):
        requests.append(task)
        return dict(id='abc123', lists=dict(importance_methods=['two'],
                    allocation_methods=['a'], internal_evaluators=['match'], rep_counts=[None]))

    monkeypatch.setattr(reduction_record, 'reduced_record', record)
    grid = c06._capacity_grid(decided_grid.decided_search('toy'), 'toy')
    family = c06._family_evaluators('DNN', grid['internal_evaluators'])
    assert family == ['dnn']
    if problem == 'missing':
        grid.pop('cache_namespace')
    elif problem == 'different_record':
        grid['cache_namespace'] = 'reduced_earlier_c06'
    elif problem == 'different_fold':
        monkeypatch.setattr(c06, '_namespace', lambda *args: 'ocv5f1s42__reduced_abc123_c06')
    captured = []
    def stop(**kw):
        captured.append(kw)
        return None

    monkeypatch.setattr(engine, 'find_best_hybrid', stop)
    result = c06._run_variant_on_fold(
        **synthetic, tr=np.arange(48), va=np.arange(48, 60), k=0, n_outer=5,
        dataset_name='toy', metric_name='rmse', metric_fn=None, lower_is_better=True,
        fam_name='DNN', var_name='small', var_factory=object, capacity_idx=1,
        grid=grid, fam_evaluators=family, aug_for_search=None)
    assert requests == ['toy']
    if problem:
        assert result['error_kind'] == 'SystemExit'
        assert 'separate reduced search' in result['error']
        assert not captured
        return
    kw, = captured
    assert kw['cache_namespace'] == 'ocv5f0s42__reduced_abc123_c06'
    assert list(kw['models']) == ['DNN:small'] and kw['internal_evaluators'] == ['dnn']
    assert kw['importance_methods'] == ['two'] and kw['allocation_methods'] == ['a']
    assert kw['budgets'] == [10, 25] and kw['rep_counts'] == [None]
    assert kw['adaptive_pruning_schedule'] is None and kw['model_pruning_aggressiveness'] is None


def test_c23_keeps_all_evaluator_conditions_and_budgets(synthetic, monkeypatch):
    evaluators = [[name] for name in c23.MATCH_TABLE['dnn']]
    evaluators.extend([['dnn_wide'], ['rf', 'match']])
    for condition in evaluators:
        kw = c23._search_kwargs('toy', 'dnn', condition, [10, 25])
        assert kw['internal_evaluators'] == condition
        assert kw['models'] == ['dnn'] and kw['budgets'] == [10, 25]
        assert kw['importance_methods'] == ['two'] and kw['allocation_methods'] == ['a']
        assert kw['rep_counts'] == [None]
        assert kw['cache_namespace'] == 'reduced_abc123_c23'
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH')
    original = c23._search_kwargs('toy', 'dnn', ['dnn'], [10, 25])
    assert 'cache_namespace' not in original and original['rep_counts'] == [2, None]


def test_c23_checkpoint_includes_verified_record(synthetic, monkeypatch):
    def stop(path, identity):
        assert identity['reduced_search_id'] == 'abc123'
        raise Captured

    monkeypatch.setattr(c23, '_arm_stack_sampler', lambda: None)
    monkeypatch.setattr(_checkpoint, 'experiment_sidecar', lambda *args: None)
    monkeypatch.setattr(_checkpoint, 'run_identity', lambda *args, **kw: kw)
    monkeypatch.setattr(_checkpoint, 'Checkpoint', stop)
    with pytest.raises(Captured):
        c23.run(synthetic, {'n_splits': 5}, None, 'toy')


def test_c33_extra_budgets_use_separate_nested_search(synthetic, monkeypatch):
    module = importlib.import_module('kirby.find_best_hybrid')
    monkeypatch.setattr(module, 'nested_cv_outer_folds',
                        lambda *a: [(np.arange(48), np.arange(48, 60))] * 5)
    monkeypatch.setattr(module, '_apply_budget_policy', lambda ds, values: values)
    monkeypatch.setattr(c33, 'first_outer_folds', lambda folds, *a: folds)
    monkeypatch.setattr(c33, 'C33_BUDGETS', c33.C33_SHIPPED_EXTRA_BUDGETS)

    def stop(**kw):
        assert kw['cache_namespace'] == 'reduced_abc123_c33'
        assert kw['budgets'] == [10, 24, 25, 36, 48, 60, 72, 96, 4000, 8000]
        assert kw['models'] == ['dnn'] and kw['internal_evaluators'] == ['rf']
        assert kw['importance_methods'] == ['two'] and kw['rep_counts'] == [None]
        raise Captured

    monkeypatch.setattr(module, 'nested_cv_evaluate', stop)
    with pytest.raises(Captured):
        c33.run(synthetic, dict(n_splits=5, interpolation_ratios=c33.C33_SHIPPED_INTERPOLATION_RATIOS),
                None, 'toy')


def test_changed_request_refused(synthetic, monkeypatch):
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps({'folds': [0], 'records': {'toy': 'older'}}))
    with pytest.raises(ValueError, match='changed'):
        reduced_nested.apply(decided_grid.decided_search('toy'), 'toy', 'c33')


def test_missing_request_record_refused_before_lookup(synthetic, monkeypatch):
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps({'folds': [0]}))
    monkeypatch.setattr(reduction_record, 'reduced_record', lambda *a, **kw: pytest.fail())
    with pytest.raises(ValueError, match='missing prepared'):
        reduced_nested.apply(decided_grid.decided_search('toy'), 'toy', 'c23')
