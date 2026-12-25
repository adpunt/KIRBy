"""Exercise augmented similarity calculations on artificial values and repeat them."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _papers_similarity_fixture as example
from experiments import _shared, decided_grid
from experiments.papers import (augmentation, main_augmentation, paper3_results,
                                search_inputs, selected_features, similarity_scores)
from experiments.similarity import (s02_hybrid_similarity as s02, s05_knn_prediction as s05,
                                    s08_optimal_dimension as s08, s09_cross_dataset_summary as s09,
                                    s10_importance_downstream as s10, similarity_helpers as helpers)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    """The search favours capped at 10 features and uncapped at 25."""
    from sklearn.linear_model import LinearRegression

    task = 'logd'
    methods = ('capped', 'uncapped')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    monkeypatch.setenv('KIRBY_IMPORTANCE_EXPONENT', '0.5')
    monkeypatch.setenv('KIRBY_S10_WEIGHT_CONVENTION', 'raw')
    monkeypatch.setenv('KIRBY_S05_SELECTION', 'training')
    monkeypatch.setenv(selected_features.VARIABLE, json.dumps([task, methods]))
    views = augmentation.views_for(task)['general']
    donors = main_augmentation.donors(task)
    rng = np.random.default_rng(32)
    labels = rng.normal(size=60)
    data = dict(reps={v: rng.normal(size=(60, 25)).astype(np.float32) for v in views},
                augmentations={v: rng.normal(size=(60, 2)).astype(np.float32) for v in donors},
                labels=labels, groups=np.arange(60), task_type='regression',
                dataset=task, metric='rmse')
    splits = [(np.setdiff1d(np.arange(60), t), t) for t in np.array_split(np.arange(60), 5)]
    train, held = splits[0]
    calls = []
    original = decided_grid.decided_search
    monkeypatch.setattr(_shared, 'FULL_BUDGETS', [10, 25])
    monkeypatch.setattr(_shared, 'DISTANCE_BUDGETS', [10])

    def grid(name, tier='general', **kwargs):
        budgets = _shared.DISTANCE_BUDGETS if tier == 'general_distance' else _shared.FULL_BUDGETS
        return dict(original(name, tier, **kwargs), budgets=budgets)

    def searches(reps, y, groups, *, tier, train_idx, augmentations, objective=None, **kwargs):
        assert np.array_equal(train_idx, train)
        assert list(augmentations) == list(donors)
        sim = objective == 'similarity'
        models = ['knn'] if tier == 'general_distance' else decided_grid.decided_models(task, tier)
        records = {}
        for method in ('none', *methods):
            results = []
            for b, winner in zip([10, 25], methods):
                score = .1 if method == winner else (.2 if method != 'none' else .4)
                bp = SimpleNamespace(budget=b, objective='similarity' if sim else 'predictive',
                                     allocation_method='power_2', importance_method='lightgbm_gain',
                                     internal_evaluator='lightgbm', metric_name='rmse',
                                     lower_is_better=not sim, augmentation_strategy=method)
                for model in models:
                    results.append(dict(model=model, budget=b, score_mean=1 - score if sim else score,
                                        blueprint=bp))
            records[method] = SimpleNamespace(
                all_results=results, lower_is_better=not sim, metric_name='spearman' if sim else 'rmse',
                baselines={r: {m: i * .01 for m in models} for i, r in enumerate(reps)})
        return records

    def select(reps, y, *, augmentations, augmentation_strategy, budget, model, objective, **kwargs):
        assert np.array_equal(y, labels[train])
        assert (model is None) == (objective == 'similarity')
        assert np.array_equal(augmentations[donors[0]], data['augmentations'][donors[0]][train])
        n = 1 if augmentation_strategy == 'capped' else 2
        added = augmentations[donors[0]][:, :n]
        info = {views[0]: dict(selected_indices=list(range(budget - n))),
                'augmentation_info': {donors[0]: dict(selected_indices=list(range(n)))}}
        return np.hstack((reps[views[0]][:, :budget - n], added)), info

    build = _shared.build_fold_hybrid

    def rebuild(reps, test, y, bp, **kwargs):
        a, b, info = build(reps, test, y, bp, **kwargs)
        # Checking distinct feature sets uses a single training sample.
        if len(b) > 1:
            calls.append((a.shape[1], bp.augmentation_strategy))
            n = 1 if bp.augmentation_strategy == 'capped' else 2
            assert np.array_equal(b[:, -n:], data['augmentations'][donors[0]][held, :n])
        return a, b, info

    def importance(reps, *args, **kwargs):
        return {k: np.ones(v.shape[1]) for k, v in reps.items()}

    def factories(names, **kwargs):
        return {name: LinearRegression for name in names}

    monkeypatch.setattr(_shared, 'fold_searches', searches)
    monkeypatch.setattr(s08, 'fold_searches', searches)
    monkeypatch.setattr(_shared, 'create_hybrid', select)
    monkeypatch.setattr(_shared, 'build_fold_hybrid', rebuild)
    monkeypatch.setattr(_shared, 'get_model_factories', factories)
    monkeypatch.setattr(decided_grid, 'decided_search', grid)
    for module in (s02, s05, s08, s10):
        monkeypatch.setattr(module, 'sim_outer_folds', lambda *_: splits)
        monkeypatch.setattr(module, 'get_model_factories', factories)
        if hasattr(module, 'decided_search'):
            monkeypatch.setattr(module, 'decided_search', grid)
        if hasattr(module, 'compute_feature_importance'):
            monkeypatch.setattr(module, 'compute_feature_importance', importance)
    monkeypatch.setattr(s02, '_importance_weights', lambda x, *a, **kw: np.ones(x.shape[1]))
    monkeypatch.setattr(s10, '_task_gp', example.gp)
    monkeypatch.setattr(s10, '_task_qrasar', example.qrasar)
    monkeypatch.setattr(s10, '_gp_kernel_equivalence', lambda: 0.)
    monkeypatch.setattr(s10, '_qrasar_screen_top', lambda: 3)

    def run(module):
        key = module.__name__.split('.')[-1][:3]
        result = module.run(data, dict(n_splits=5), str(tmp_path), task)
        if key == 's05':
            result['paper3_settings'] = dict(KIRBY_S05_SELECTION='training', KIRBY_PAPER3_SMOKE='1')
        similarity_scores.check_result(task, key, result, [0])
        paper3_results.check_similarity_training(task, key, result, data=data, splits=[(train, held)])
        return result

    return SimpleNamespace(task=task, data=data, calls=calls, run=run, splits=splits[:1],
                           donor=donors[0], train=train, held=held)


@pytest.mark.parametrize('module', [s02, s05, s08, s10])
def test_augmented_folds_resume_only_for_the_same_inputs(experiment, module):
    ex = experiment
    first = ex.run(module)
    assert (10, 'capped') in ex.calls and (25, 'uncapped') in ex.calls
    ex.calls.clear()
    ex.run(module)
    assert not ex.calls
    key = module.__name__.split('.')[-1][:3]
    ex.data['augmentations'][ex.donor][ex.held[0], 0] += 1
    with pytest.raises(ValueError, match='Different training features'):
        paper3_results.check_similarity_training(ex.task, key, first, data=ex.data, splits=ex.splits)
    ex.run(module)
    assert ex.calls


def test_summary_requires_the_same_selected_conditions(experiment, monkeypatch, tmp_path):
    ex = experiment
    results = {name: ex.run(module) for name, module in (
        (s09._S02, s02), (s09._S05, s05), (s09._S08, s08))}
    saved = json.loads(json.dumps(results))
    summary = s09.run({ex.task: saved})
    assert summary['input_agreement'][ex.task]['status'] == 'agree'
    assert all(summary['per_dataset'][ex.task]['rows_by_input'][k] for k in saved)
    summary.update(selected_features.identity(), prediction_task=ex.task)
    settings = dict(n_outer_folds=5, paper3_smoke=True)
    path = tmp_path / 's09_cross_dataset_summary' / f'{ex.task}.json'
    paper3_results.validate_result(path, ex.task, 's09', summary, settings)
    summary['input_agreement'][ex.task]['status'] = 'disagree'
    with pytest.raises(ValueError, match='Different similarity inputs'):
        paper3_results.validate_result(path, ex.task, 's09', summary, settings)
    selected = saved[s09._S05]['per_fold']['0']['similarity_hybrid']
    original = selected['aug_condition']
    selected['aug_condition'] = 'uncapped' if original == 'capped' else 'capped'
    with pytest.raises(ValueError, match='matching folds and selections'):
        s09.run({ex.task: saved})
    selected['aug_condition'] = original
    monkeypatch.setitem(s09._READERS, s09._S08, lambda values: values['absent'])
    with pytest.raises(ValueError, match='could not read s08'):
        s09.run({ex.task: saved})


def test_s08_summary_uses_the_scores_for_the_selected_features(experiment):
    ex = experiment
    saved = json.loads(json.dumps(ex.run(s08)))
    paper3_results.check_similarity_training(ex.task, 's08', saved, data=ex.data, splits=ex.splits)
    model = saved['models'][0]
    saved['prediction_by_budget'][model]['10']['rank1']['fold_values'][0] += 1
    with pytest.raises(ValueError, match='S08 prediction_by_budget'):
        paper3_results.check_similarity_training(ex.task, 's08', saved, data=ex.data, splits=ex.splits)


def test_completed_comparison_matches_current_features_and_both_searches(experiment, tmp_path, monkeypatch):
    ex = experiment
    data = ex.data
    all_views = {**data['reps'], **data['augmentations']}

    def load(name, *, rep_names, **kwargs):
        assert name == ex.task
        return dict(data, reps={k: all_views[k] for k in rep_names})

    monkeypatch.setattr(helpers, 'load_data', load)
    monkeypatch.setattr(helpers, 'sim_outer_folds', lambda *_: ex.splits)

    def dispatch():
        result = helpers.run_all(ex.task, str(tmp_path), experiments=['s02'])['s02']
        assert 'error' not in result, result
        return result.get('resumed')

    assert not dispatch()
    path = tmp_path / s09._S02 / f'{ex.task}.json'
    result = json.loads(path.read_text())
    assert dispatch()
    ex.calls.clear()
    next(iter(data['reps'].values()))[ex.train[0], 0] += 1
    assert not dispatch()
    assert ex.calls

    settings = dict(n_outer_folds=5, paper3_smoke=True, experiments_search='pruned',
                    searches={'pruned': {main_augmentation.FIELD: ['capped', 'uncapped']}})
    inputs = result['folds'][0]['training_inputs']
    search = {k: v for k, v in inputs.items() if k not in ('augmentation', 'sources')}
    records = {method: dict(search, **main_augmentation.inputs(
        ex.task, method, data['augmentations'], len(data['labels'])))
        for method in ('none', 'capped', 'uncapped')}
    monkeypatch.setattr(search_inputs, '_saved', lambda s, t, k, i, method='none': (records[method], None))
    paper3_results.validate_result(path, ex.task, 's02', result, settings)
    records['uncapped']['augmentation']['values_sha256'][ex.donor] = 'f' * 64
    with pytest.raises(ValueError, match='Different inputs from the uncapped search'):
        paper3_results.validate_result(path, ex.task, 's02', result, settings)
