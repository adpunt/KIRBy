"""Only synthetic scores and a fake nested search. No models or datasets."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'experiments' / 'framework'))
import compare_sequence_importance as comparison


@pytest.fixture
def settings():
    return dict(dataset='fake_task', input_kind='per_time_step', views=['view'],
                methods=['network@a', 'network@b', 'ts_flat_treeshap'],
                models=['fake'], internal_evaluators=['fake'], budgets=[1, 2],
                rep_counts=[None], allocation_methods=['fake_allocation'],
                n_outer_folds=2, n_folds=2, epochs=None, tune=False, seed=12,
                adaptive_pruning=False, loader_kwargs={})


def fake_result(**kwargs):
    method, = kwargs['importance_methods']
    blocks = {}
    for b in kwargs['budgets']:
        bp = SimpleNamespace(importance_method=method, budget=b,
                             input_kind=kwargs['input_kind'], tabular_transformation=False,
                             allocation_method='fake_allocation', internal_evaluator='fake')
        blocks[b] = dict(fold_scores=[0.2, 0.4], blueprints_per_fold=[bp, bp],
                         n_features_per_fold=[b, b])
    return SimpleNamespace(metric_name='rmse', lower_is_better=True, n_outer_folds=2,
                           by_model={'fake': dict(best_single_fold_scores=[0.3, 0.1],
                                                  best_single_reps_per_fold=['view', 'view'])},
                           by_model_budget={'fake': blocks})


def test_no_implicit_settings(settings):
    comparison.check(settings, ['fake_task'], settings['methods'])
    for k in settings:
        removed = settings.copy()
        del removed[k]
        with pytest.raises(ValueError):
            comparison.check(removed, ['fake_task'], settings['methods'])
    with pytest.raises(ValueError):
        comparison.check(settings, ['fake_task'], settings['methods'][:-1])
    with pytest.raises(ValueError):
        comparison.check(settings, ['different_task'], settings['methods'])


@pytest.mark.parametrize('kind', ['per_series', 'per_time_step'])
def test_every_method_and_restart(settings, tmp_path, kind):
    settings['input_kind'] = kind
    data = dict(dataset_name='fake_task', input_kind=kind, groups=object(),
                labels=object(), reps={'view': object()}, label_horizon=0)
    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        result = fake_result(**kwargs)
        if len(calls) == 1:
            result.by_model_budget['fake'][2]['fold_scores'][0] = None
        return result

    def run(identity='fake'):
        return comparison.compare(settings, data, 'rmse', 'regression', evaluate, tmp_path,
                                  lambda *args: identity)

    assert run() == ['network@a']
    assert len(calls) == 3
    assert run() == []
    assert len(calls) == 4
    assert run() == []
    assert len(calls) == 4
    assert len({c['cache_dir'] for c in calls}) == 3
    assert [c['importance_methods'] for c in calls] == [[m] for m in settings['methods'] + ['network@a']]
    for c in calls:
        assert c['groups'] is data['groups']
        assert c['speed'] == 'fast'
        assert ('label_horizon' in c) == (kind == 'per_time_step')
    for result_file in tmp_path.glob('*.json'):
        record = json.loads(result_file.read_text())
        assert record['status'] == 'ok'
        assert len(record['scores']) == 4
        assert record['metric'] == 'rmse'
        assert record['scores'][0]['best_single_score'] == 0.3
    assert run('changed') == []
    assert len(calls) == 7
    assert len({c['cache_dir'] for c in calls}) == 6


@pytest.mark.parametrize('field,wrong', [('importance_method', 'different'),
                                         ('budget', 99), ('input_kind', 'per_series'),
                                         ('tabular_transformation', True)])
def test_refuse_substitution(settings, field, wrong):
    method = settings['methods'][0]
    result = fake_result(importance_methods=[method], budgets=settings['budgets'],
                         input_kind=settings['input_kind'])
    bp = result.by_model_budget['fake'][2]['blueprints_per_fold'][1]
    setattr(bp, field, wrong)
    with pytest.raises(ValueError):
        comparison.scores(result, settings, method, 'rmse')


def test_rebuild_cannot_drop_explicit_network_settings(settings):
    def no_epochs():
        pass

    def with_epochs(epochs):
        pass

    settings['methods'] = ['ts_flat_lightgbm_gain', 'ts_saliency_abs@causal_fcn_dec02']
    with pytest.raises(ValueError, match='require explicit epochs'):
        comparison.check_rebuild(settings, no_epochs)
    settings['epochs'] = 10
    with pytest.raises(ValueError, match='cannot pass epochs'):
        comparison.check_rebuild(settings, no_epochs)
    comparison.check_rebuild(settings, with_epochs)
    settings['methods'].append('ts_saliency_abs@lstm_placeholder')
    with pytest.raises(ValueError, match='label horizon'):
        comparison.check_rebuild(settings, with_epochs)
    settings['methods'] = ['ts_flat_lightgbm_gain']
    comparison.check_rebuild(settings, no_epochs)
