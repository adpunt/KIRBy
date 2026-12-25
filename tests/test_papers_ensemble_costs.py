"""Read the actual C11 costs of two small synthetic outer folds."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.complexity import c11_ensemble_vs_hybrid as c11, complexity_helpers
from experiments.papers import ensemble_costs, selected_features


def test_fold_costs_keep_selected_views_and_their_actual_widths(monkeypatch):
    from kirby.find_best_hybrid import BUILTIN_METRICS

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'example')
    monkeypatch.setenv(selected_features.VARIABLE, json.dumps(['logd', ['capped', 'uncapped']]))
    monkeypatch.setattr(selected_features.aug, 'donors', lambda task: ('extra',))
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'logd', {'general': ['a', 'b']})
    methods = ['none', 'capped', 'uncapped']
    indices = np.arange(20)
    data = dict(reps={'a': np.ones((20, 3)), 'b': np.ones((20, 2))},
                augmentations={'extra': np.ones((20, 4))}, labels=indices * .1,
                groups=indices, task_type='regression')
    monkeypatch.setattr(c11, 'get_domain_metric', lambda data: ('rmse', *BUILTIN_METRICS['rmse']))
    monkeypatch.setattr(c11, 'decided_models', lambda *a: ['rf'])
    monkeypatch.setattr(c11, 'get_model_factories', lambda *a, **kw: {'rf': object})
    monkeypatch.setattr(c11, 'decided_search', lambda *a: {'budgets': [3]})
    monkeypatch.setattr(c11, 'nested_cv_outer_folds', lambda *a: [
        (indices[:10], indices[10:]), (indices[10:], indices[:10])])
    monkeypatch.setattr(c11, 'cv_split', lambda *a, **kw: [
        (indices[:5], indices[5:10]), (indices[5:10], indices[:5])])

    def fit(factory, x, y, val, task, **kwargs):
        pred = np.full(len(val), np.mean(y))
        return factory(), pred, pred, .001, .002

    def select(*args, fold_i, **kwargs):
        bp = SimpleNamespace(fold=fold_i)
        hybrid = dict(blueprint=bp, aug_condition=methods[fold_i+1], label='hybrid',
                      budget=3, score_mean=.3)
        return {'rf': {'base_detail': {'selected': [dict(rep='a', score=.7), dict(rep='b', score=.8)]},
                       'hybrids': [hybrid]}}

    def build(train, val, y, bp, **kwargs):
        n = bp.fold + 1
        info = dict(a=dict(selected_indices=[0, 1]), b=dict(selected_indices=[]),
                    allocation={'a': 2, 'b': 1}, augmentation_info={'extra': dict(selected_indices=list(range(n)))})
        return np.ones((10, 2 + n)), np.ones((10, 2 + n)), info

    monkeypatch.setattr(c11, '_fit_predict', fit)
    monkeypatch.setattr(c11, 'fold_standard_selection', select)
    monkeypatch.setattr(c11, 'fold_searches', lambda *a, **k: {m: SimpleNamespace(
        all_results=[dict(model='rf', fold_scores=[.3, .4])]) for m in methods})
    monkeypatch.setattr(c11, 'build_fold_hybrid', build)
    monkeypatch.setattr(c11, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    result = c11.run(data, {'n_splits': 2}, None, 'logd')
    ensemble_costs.validate(result)
    costs = result['costs_per_fold']['rf']
    assert [item['hybrid']['storage_bytes_per_sample'] for item in costs] == [12, 16]
    assert [item['ensemble']['storage_bytes_per_sample'] for item in costs] == [20, 20]
    assert [item['hybrid']['views'] for item in costs] == [['a', 'extra']] * 2
    assert [item['final_score_fits'] for item in costs] == [6, 6]
    assert result['search_cost_model_fits'] == 12
    assert [item['retrains_for_final_score_fits'] for item in costs] == [6, 6]
    for broken in ('cost', 'width', 'repeated', 'over_budget'):
        changed = deepcopy(result)
        if broken == 'cost':
            changed['costs_per_fold']['rf'][0]['hybrid']['storage_bytes_per_sample'] = 16
        elif broken == 'width':
            changed['per_fold'][0]['models']['rf']['hybrids'][0]['features_by_rep']['a'] = 1
        elif broken == 'repeated':
            item = next(r for r in changed['results'] if r['method'] == 'ensemble_s1_auto')
            item['members_per_fold'][1] = ['rf:a', 'rf:a']
        else:
            changed['per_fold'][0]['models']['rf']['hybrids'][0]['budget'] = 2
        with pytest.raises(ValueError):
            ensemble_costs.validate(changed)


def test_costs_reject_changed_features_and_missing_scores():
    with pytest.raises(ValueError, match='features changed'):
        ensemble_costs.selected({}, {'a': {'selected_indices': [1]}},
                                {'feature_signature': (('a', (0,)),)}, None)
    with pytest.raises(ValueError, match='scores'):
        ensemble_costs.score_counts({'none': SimpleNamespace(all_results=[
            dict(model='rf', fold_scores=[.1, float('nan')])])}, ['rf'])


def test_three_best_members_use_the_same_order_as_prediction(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'example')
    pairs = [('rf', name) for name in 'abcd']
    weights = np.array([1., 0., 3., 2.])
    results = []
    c11._emit(results, [], 'rf', 'ensemble_s1_auto', 'auto', 'auto', [.5],
              lambda *a: (pairs, weights), {'rf': {name: (.1, .1, 5) for name in 'abcd'}},
              dict.fromkeys('abcd', 10), 'rmse', 1, [[0, 1]], list('abcd'), ['rf'],
              auto_choice=['all|top3_mean'])
    assert results[0]['members_per_fold'] == [['rf:a', 'rf:c', 'rf:d']]
    assert c11._agg_topk(np.array([2., 10., 3., 4.]), weights) == 3.
