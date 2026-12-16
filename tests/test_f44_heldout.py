"""Synthetic folds only. No datasets, model fits or importance fits."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests/experiments/framework')]
import f44_heldout as held
from kirby import registry


@pytest.fixture
def fold(monkeypatch):
    calls = []

    def prepare(views, **kwargs):
        assert all(v.shape == (12, 2, 3) for v in views.values())
        return {k: object() for k in views}, 'fake'

    def transform(views, preps, *, model_name):
        assert set(preps) == set(views)
        return {k: v + 10 for k, v in views.items()}

    def evaluate(x, y, test, labels, model, task, metric, **kwargs):
        assert np.array_equal(x[:, 0, 0] - x[0, 0, 0], np.arange(12) * 6)
        assert np.array_equal(test, x[:3] + 100)
        assert np.array_equal(kwargs['train_groups'], np.arange(12))
        assert np.array_equal(kwargs['test_groups'], np.arange(13, 16))
        calls.append((x[0, 0].tolist(), kwargs['model_settings']))
        return 0.25, {}

    def no_importance(*args, **kwargs):
        pytest.fail('Tried to recompute importance')

    def allocate(x, held_x, y, held_y, **kwargs):
        assert held.hybrid.ts_evaluator_settings()['epochs'] == 17
        return 1.0, held_y.copy()

    monkeypatch.setattr(held.fbh, 'get_model', lambda *a, **kw: object())
    monkeypatch.setattr(held.fbh, 'fit_fold_preprocessing', prepare)
    monkeypatch.setattr(held.fbh, 'transform_fold_views', transform)
    monkeypatch.setattr(held.fbh, '_outer_fit_score', evaluate)
    monkeypatch.setattr(held.hybrid, 'compute_feature_importance', no_importance)
    monkeypatch.setattr(held.hybrid, '_evaluate_allocation', allocate)
    monkeypatch.setattr(held.hybrid, '_TS_EVALUATOR_SETTINGS', {'epochs': 91})

    def make(kind='per_time_step', metric='rmse', names=('one',), allocation='power_2'):
        time = kind == 'per_time_step'
        model = 'lstm' if time else 'fcn'
        method = 'ts_saliency_abs@' + model + '_placeholder'
        settings = dict(input_kind=kind, dataset='synthetic', views=list(names), seed=7, n_folds=2,
                        methods=[method], internal_evaluators=[model], allocation_methods=[allocation],
                        models=[model], budgets=[1, 2], rep_counts=[None], tune=False, epochs=17)
        x = np.arange(72, dtype=float).reshape(12, 2, 3)
        train = {name: x + i for i, name in enumerate(names)}
        winners = {}
        for budget in settings['budgets']:
            choices = dict(allocation_method=allocation, importance_method=method,
                           budget=budget, internal_evaluator=model)
            bp = held.fbh.Blueprint(reps=list(names), metric=metric, lower_is_better=metric == 'rmse',
                                    input_kind=kind, seed=7, n_folds=2,
                                    augmentation_strategy='none', **choices)
            winners[budget] = dict(blueprint=bp, model=model, score_mean=0.2,
                                   fold_scores=[0.1, 0.3], n_folds_asked=2, n_folds_scored=2, **choices)
        inner = held.fbh.SearchResult(
            best_by_model={}, best_by_dimension={}, performance_matrix={}, all_results=[],
            best_by_model_budget={model: winners}, dataset_name='synthetic',
            metric_name=metric, lower_is_better=metric == 'rmse', input_kind=kind,
            baselines={name: {model: i + 0.1} for i, name in enumerate(names)},
            baseline_fold_scores={name: {model: [i, i + 0.2]} for i, name in enumerate(names)})
        return dict(inner=inner, method=method, train_views=train, train_groups=np.arange(12),
                    train_labels=np.arange(12), test_labels=np.arange(3), test_groups=np.arange(13, 16),
                    test_views={k: v[:3] + 100 for k, v in train.items()},
                    importance={k: np.array([0., 1., 3.]) for k in names}, metric=metric,
                    settings=settings, task_type='regression', label_horizon=1 if time else None,
                    singles={})
    return make, calls


@pytest.mark.parametrize('kind', ['per_series', 'per_time_step'])
def test_same_features_and_one_comparator(fold, kind):
    make, calls = fold
    args = make(kind)
    results = held.score(**args)
    assert [r['features'] for r in results] == [1, 2]
    assert [x for x, _ in calls] == [[10, 11, 12], [12], [12, 11]]
    settings = {'epochs': 17}
    if kind == 'per_time_step':
        settings['label_horizon'] = 1
    assert all(actual == settings for _, actual in calls)
    assert held.hybrid.ts_evaluator_settings() == {'epochs': 91}
    args['singles'] = json.loads(json.dumps(args['singles']))
    assert held.score(**args) == results
    assert len(calls) == 5
    json.dumps(results, allow_nan=False)


def test_cached_blueprint_with_view_count(fold):
    make, calls = fold
    args = make(metric='r2', names=('one', 'two'))
    args['settings']['rep_counts'] = [1]
    winners = args['inner'].best_by_model_budget['lstm']
    for budget, winner in winners.items():
        bp = winner['blueprint']
        bp.rep_count = 1
        bp.rep_scores = {'one': 0.7, 'two': 0.4}
        winners[budget] = held.fbh._db_row_to_result(dict(
            winner, blueprint=bp.to_dict(), model='lstm#synthetic', budget=str(budget)))
        assert winners[budget]['n_folds_asked'] is None
    assert held.score(**args)[0]['best_single_view'] == 'two'
    assert [x for x, _ in calls] == [[11, 12, 13], [12], [12, 11]]


def test_daily_ic_allocation_uses_internal_validation_days(fold, monkeypatch):
    make, _ = fold
    args = make(metric='daily_ic', names=('one', 'two'))
    args['train_groups'] = np.repeat(np.arange(6), 2)
    seen = []

    def predictions(x, held_x, y, held_y, **kwargs):
        assert np.array_equal(kwargs['groups_train'], np.repeat(np.arange(4), 2))
        return 0.1, held_y

    def daily(y, pred):
        seen.append((registry.current_periods().tolist(), y.tolist()))
        return 0.9

    monkeypatch.setattr(held.hybrid, '_evaluate_allocation', predictions)
    monkeypatch.setattr(held.fbh, '_outer_fit_score', lambda *a, **kw: (0.4, {}))
    monkeypatch.setattr(registry, 'daily_rank_correlation', daily)
    assert len(held.score(**args)) == 2
    assert seen == [([5, 5], [10, 11])] * 4
    assert registry.current_periods() is None

    def failed(y, pred):
        raise ValueError('Invalid periods')

    monkeypatch.setattr(registry, 'daily_rank_correlation', failed)
    with pytest.raises(ValueError, match='Missing daily IC'):
        held.score(**args)
    assert registry.current_periods() is None


@pytest.mark.parametrize('metric,expected', [('rmse', 'one'), ('r2', 'two')])
def test_direction_and_mismatched_saved_view(fold, metric, expected):
    make, _ = fold
    args = make(metric=metric, names=('one', 'two'), allocation='fixed')
    assert held.score(**args)[0]['best_single_view'] == expected
    args['singles']['lstm']['view'] = 'other'
    with pytest.raises(ValueError, match='Best single view'):
        held.score(**args)


def test_reject_incomplete_inputs(fold):
    make, calls = fold
    for mutate in (
        lambda a: a['importance'].clear(),
        lambda a: a['importance'].update(one=np.array([0., np.nan, 1.])),
        lambda a: a['importance'].update(one=np.ones(2)),
        lambda a: a['inner'].best_by_model_budget['lstm'].pop(2),
        lambda a: a['inner'].best_by_model_budget['lstm'][2].update(fold_scores=[0.1]),
        lambda a: setattr(a['inner'].best_by_model_budget['lstm'][2]['blueprint'],
                          'augmentation_strategy', 'uncapped'),
        lambda a: a['inner'].baselines['one'].update(lstm=np.nan),
        lambda a: a.update(label_horizon=None),
        lambda a: a.update(test_groups=np.arange(3)),
        lambda a: a['singles'].update(lstm=dict(view='one', score=np.inf)),
        lambda a: a['settings'].update(allocation_methods=['fixed']),
        lambda a: a['settings'].update(n_folds=3),
        lambda a: a['settings'].update(seed=42),
        lambda a: a['settings'].update(tune=True),
    ):
        args = make()
        mutate(args)
        with pytest.raises(ValueError):
            held.score(**args)
    assert not calls


def test_bad_score_and_allocation_failure(fold, monkeypatch):
    make, _ = fold
    with pytest.raises(ValueError, match='cannot reuse'):
        held.score(**make(allocation='wglobal_power2'))
    with monkeypatch.context() as patch:
        patch.setattr(held.fbh, '_outer_fit_score', lambda *a, **kw: (np.nan, {}))
        with pytest.raises(ValueError, match='held-out score'):
            held.score(**make())

    def fail(**kwargs):
        raise RuntimeError('allocation failed')

    monkeypatch.setattr(held.hybrid, 'create_hybrid', fail)
    with pytest.raises(RuntimeError, match='allocation failed'):
        held.score(**make())
    assert held.hybrid.ts_evaluator_settings() == {'epochs': 91}
