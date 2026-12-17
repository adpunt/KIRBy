"""Check Paper 2 search inputs with synthetic predictions and no model fits."""
from contextlib import contextmanager
from importlib import import_module
import os
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared, reduction_record
from experiments.complexity import c24_blueprint_transfer as c24
from experiments.papers import additional_search, meta_learner_own_hybrids as meta


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH', raising=False)
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)

    @contextmanager
    def reduced():
        with monkeypatch.context() as m:
            m.setenv('KIRBY_REDUCED_SEARCH', '{"folds":[0,1,2,3,4]}')
            m.setenv('KIRBY_SEARCH_PRUNING', 'none')
            yield

    monkeypatch.setattr(additional_search, 'reduced', reduced)
    monkeypatch.setattr(additional_search, 'record_id', lambda task: 'example')
    return dict(labels=np.arange(15.), groups=np.arange(15), task_type='regression',
                reps={'a': np.ones((15, 2))})


def test_meta_preserves_main_search_and_limits_extra_settings(data, monkeypatch):
    engine = import_module('kirby.find_best_hybrid')
    calls = []
    grid = meta.candidate_grid('dnn_small')
    lists = dict(allocation_methods=['power_2'], importance_methods=['deeplift'],
                 rep_counts=[None], internal_evaluators=['match'])
    monkeypatch.setattr(reduction_record, 'reduced_record',
                        lambda *a, **kw: dict(id='example', lists=lists))

    def search(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(lower_is_better=True)

    monkeypatch.setattr(engine, 'find_best_hybrid', search)
    monkeypatch.setattr(_shared, 'top_hybrids', lambda *a, **k: dict(selected=[dict(score_mean=.1)]))
    monkeypatch.setattr(_shared, 'top_base_reps', lambda *a, **k: dict(selected=[dict(score=.2, rep='a')]))
    out = meta.search_candidates(data, data['labels'], np.arange(12), 1, 5, 'logd',
                                 ['dnn_small', 'svm', 'dnn'], ['dnn', 'svm'], log=lambda *a, **k: None)
    assert all(r['score'] == .1 for r in out.values()), out
    extra, clean = calls
    assert extra['models'] == ['dnn_small'] and extra['condition_suffix'] == 'meta_dnn_small'
    assert extra['cache_namespace'] == 'reduced_example_ocv5f1s42'
    assert extra['budgets'] == clean['budgets'] == grid['budgets']
    assert extra['adaptive_pruning_schedule'] is None
    assert clean['cache_namespace'] == 'ocv5f1s42' and clean['adaptive_pruning_schedule']
    for key in lists:
        assert extra[key] == lists[key] and clean[key] == grid[key]
    assert 'KIRBY_REDUCED_SEARCH' not in os.environ


@pytest.mark.parametrize('task,measurement', [('logd', False), ('herg_ic50', True)])
def test_c24_reduces_fold_pairs_and_separate_measurement_search(data, monkeypatch, task, measurement):
    calls = []
    bp = SimpleNamespace(budget=10, allocation_method='power_2', importance_method='deeplift',
                         internal_evaluator='rf', rep_count=None)

    def search(reps, labels, groups, **kw):
        assert labels is data['labels'] and reps is data['reps'] and groups is data['groups']
        calls.append((kw.get('cache_namespace'), 'KIRBY_REDUCED_SEARCH' in os.environ,
                      len(kw['train_idx'])))
        return {'none': SimpleNamespace(best_by_model={'dnn': dict(blueprint=bp, score_mean=.2)})}

    monkeypatch.setattr(c24, 'fold_searches', search)
    monkeypatch.setattr(c24, 'decided_models', lambda *a: ['dnn'])
    monkeypatch.setattr(c24, 'get_domain_metric', lambda d: ('rmse', lambda y, p: .2, True))
    monkeypatch.setattr(c24, 'get_model_factories', lambda *a, **k: {'dnn': object})
    monkeypatch.setattr(c24, '_fit_model', lambda *a, **k: None)
    monkeypatch.setattr(c24, '_predict_for_metric', lambda m, x, fn: np.zeros(len(x)))
    monkeypatch.setattr(c24, 'FeatureScaler', lambda: SimpleNamespace(
        fit_transform=lambda x: x, transform=lambda x: x))
    monkeypatch.setattr(c24, '_C24_REUSE_FOLD_WORK', False)
    monkeypatch.setattr(c24, 'fold_hybrid_scoring_kwargs', lambda *a, **k: {})
    monkeypatch.setattr(c24, 'build_fold_hybrid', lambda tr, te, *a, **kw: (
        tr['a'], te['a'], {'a': {'selected_indices': [0]}}))
    monkeypatch.setattr(c24, 'apply_feature_selection', lambda x, *a, **k: x['a'])
    result = c24.run(data, dict(n_splits=5), None, task)
    assert result['reduced_search_id'] == 'example'
    assert calls[:5] == [(None, measurement, 12)] * 5
    assert len(calls) == 15 and all(ns and reduced and n == 9 for ns, reduced, n in calls[5:])
    assert not result['fold_diagnostics']
    assert result['per_fold'][0]['cache_namespace'] == ('reduced_example_' if measurement else '') + 'ocv5f0s42'
    assert all(p['cache_namespace'].startswith('reduced_example_c24_')
               for p in result['by_model']['dnn']['cell_recipe_provenance'].values())
    assert 'KIRBY_REDUCED_SEARCH' not in os.environ
