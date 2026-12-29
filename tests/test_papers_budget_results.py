"""Synthetic nested scores through the c33 writer and Papers completion check."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.complexity import c33_budget_overfitting as c33
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, budget_blueprints, budget_results


TASK = 'herg_ic50'
FOLDS = [0, 1, 2]


def _write(monkeypatch, task=TASK, *, duplicate=False, fail_random=False, problem=None, large=False,
           source=None, reduction=None, run='synthetic', expected_folds=None):
    for name in ('KIRBY_FIRST_FOLDS', 'KIRBY_LOCAL_GRID', 'KIRBY_SEARCH_BUDGETS',
                 'KIRBY_SEARCH_AUG', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run))
    if reduction is not None:
        monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(reduction))
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, task, {'general': ['a', 'b']})
    engine = importlib.import_module('kirby.find_best_hybrid')
    lower = task == TASK
    size = 12_008 if lower else 60
    metric = 'rmse' if lower else 'auc'
    labels = np.arange(size) if lower else np.arange(size) % 2
    data = dict(reps={'a': np.ones((size, 60)), 'b': np.zeros((size, 60))},
                labels=labels, groups=np.arange(size),
                task_type='regression' if lower else 'classification')
    if source is not None:
        source.update(data)
    monkeypatch.setattr(c33, 'get_domain_metric', lambda _: (metric, None, lower))
    calls = []

    def nested(**kw):
        assert kw['score_selected_training']
        n = kw['first_outer_folds']
        models = kw['models']
        budgets = kw['budgets']
        assert n == (expected_folds or (3 if lower else 5))
        if lower:
            assert set(models) == {'dnn', 'svm'}
        # Two exact inner ties. Pick the second, including when both
        # candidates select the same features.
        inner = {b: (0.5 if b in (10, 25) else (0.75 if lower else 0.25)) for b in budgets}
        picked = 8000 if large else 25
        if large:
            inner[picked] = .375 if lower else .625
        settings = dict(allocation_method='power_2', importance_method='lightgbm_gain',
                        internal_evaluator='lightgbm', step_size=5, rep_count=None)

        def bp(b):
            return engine.Blueprint(reps=list(data['reps']), budget=b, metric=metric,
                                    task_type=data['task_type'], lower_is_better=lower,
                                    n_folds=5, augmentation_strategy='none', **settings)

        best = {m: {b: dict(model=m, budget=b, score_mean=score, **settings,
                            blueprint=bp(b), tune=False)
                    for b, score in inner.items()} for m in models}
        if reduction is not None:
            for entries in best.values():
                for entry in entries.values():
                    entry.update(fold_scores=[entry['score_mean']] * 5, n_folds_scored=5)
        if problem == 'timed':
            for entries in best.values():
                for b, entry in entries.items():
                    entry['time_seconds'] = b / 1000
        searches = [SimpleNamespace(
            lower_is_better=lower, metric_name=metric, dataset_name=task,
            best_by_model_budget=best, best_by_model={m: best[m][picked] for m in models},
            baselines={rep: dict.fromkeys(models, 0.75) for rep in data['reps']},
            all_results=[row for per_model in best.values() for row in per_model.values()])
            for _ in range(n)]
        by_budget = {m: {b: dict(
            fold_scores=[0.625] * n, n_features_per_fold=[6] * n,
            selected_training_scores=[(.125 if lower else .9375) if b == picked else None] * n,
            n_features_mean=6., search_mean=inner[b], reselected_mean=0.625,
            reselected_std=0., bias=(0.625 - inner[b]) * (1 if lower else -1))
            for b in budgets} for m in models}
        delta = 0.125 if lower else -0.125
        by_model = {m: dict(
            blueprints_per_fold=[dict(budget=picked)] * n, n_paired_folds=n,
            best_single_fold_scores=[0.75] * n, best_single_mean=0.75,
            hybrid_fold_scores=[0.625] * n, hybrid_mean=0.625,
            per_fold_delta=[delta] * n, delta_mean_of_folds=delta,
            best_single_reps_per_fold=['a'] * n) for m in models}
        baselines = {m: {r: dict(fold_scores=[0.75] * n) for r in data['reps']} for m in models}
        if problem == 'failed':
            searches[1].config_failures = ['fit error']
        elif problem == 'missing':
            searches.pop()
        elif problem == 'metric':
            searches[0].metric_name = 'mae'
        return SimpleNamespace(lower_is_better=lower, inner_searches=searches,
                               by_model=by_model, by_model_budget=by_budget,
                               baselines_by_model=baselines)

    def build(train, test, y, bp, **kwargs):
        if problem == 'different_last':
            rep = 'b' if bp.budget == 8000 else 'a'
        else:
            rep = 'a' if duplicate or bp.budget == 10 else 'b'
        return train[rep][:, :6], test[rep][:, :6], {rep: dict(selected_indices=np.arange(6))}

    def factory(model, task_type, n_samples):
        calls.append((model, n_samples))
        return object()

    def fit(x, y, x_test, y_test, model, *args, **kwargs):
        assert len(x) == len(y) and len(y) + len(y_test) == size
        assert x.shape[1] == x_test.shape[1] == 6
        if 'tuned_model' not in kwargs:
            if fail_random:
                raise RuntimeError('random fit failed')
            return 0.875, {}
        return 0.625, {}

    monkeypatch.setattr(engine, 'nested_cv_evaluate', nested)
    monkeypatch.setattr(engine, '_outer_fit_score', fit)
    monkeypatch.setattr(engine, 'get_model', factory)
    monkeypatch.setattr(c33, 'build_fold_hybrid', build)
    monkeypatch.setattr('experiments._shared.build_fold_hybrid', build)
    result = c33.run(data, dict(n_splits=5, seed=42), None, task)
    if data['task_type'] == 'classification':
        result['input_fingerprint'] = additional_search.importance_identity(task)
    if lower:
        assert {m for m, _ in calls} == {'svm', 'dnn'}
        assert all(n in (9606, 9607) for _, n in calls)
    return json.loads(json.dumps(c33.convert_numpy(result), allow_nan=False))


@pytest.mark.parametrize('task,folds', [(TASK, FOLDS), ('tz_her2_binary', list(range(5)))])
def test_real_writer_preserves_ties_widths_and_requested_folds(monkeypatch, task, folds):
    from experiments.papers import paper2

    data = _write(monkeypatch, task)
    budget_results.validate(data, task, folds)
    monkeypatch.setenv('KIRBY_FIRST_FOLDS', '1')
    output = dict(data, prediction_task=task)
    paper2.validate(output, task, 'c33', {})
    with pytest.raises(ValueError):
        paper2.validate(dict(output, skipped=True), task, 'c33', {})
    for model in data['models']:
        assert data['summary'][model]['picked_budget_per_fold'] == [25] * len(folds)
        for pick in data['picks_per_fold'][model]:
            assert pick['training_score'] == (.125 if task == TASK else .9375)
            assert (pick['search_score'], pick['heldout'], pick['random_heldout']) == (.5, .625, .875)
        assert data['by_model_budget'][model]['8000']['random_same_width']['width_per_fold'] == (
            [6] * len(folds))
        assert len(data['standard_selection_by_model'][model]['hybrid2']['heldout_per_fold']) == 5
    if task != TASK:
        assert data['interpolation_budgets_added']


def test_training_score_uses_the_selected_fit_without_changing_held_out_scores(monkeypatch, tmp_path):
    engine = importlib.import_module('kirby.find_best_hybrid')
    for name, value in {'PAPERS_RUN': str(tmp_path), 'CACHE_DIR': str(tmp_path / 'cache'),
                        'TUNE': '0', 'RESULT_DB': '0', 'SEARCH_SPACE': 'full'}.items():
        monkeypatch.setenv('KIRBY_' + name, value)
    rng = np.random.default_rng(975)
    reps = {k: rng.normal(size=(80, 12)) for k in ('A', 'B')}
    labels = reps['A'][:, 0] + reps['B'][:, 0] + rng.normal(size=80) * .2
    options = dict(base_reps=reps, labels=labels, groups=np.repeat(np.arange(40), 2),
                   n_outer_folds=5, first_outer_folds=1, seed=42, verbose=False,
                   dataset_name='logd', task_type='regression', metric='rmse', cache=False,
                   augmentations=None, augmentation_strategy='none', models=['svm'],
                   budgets=[10, 20], allocation_methods=['power_2'],
                   importance_methods=['lightgbm_gain'], internal_evaluators=['lightgbm'],
                   rep_counts=[None])

    fit = engine._outer_fit_score
    fits = []

    def record(*args, **kwargs):
        score, metrics = fit(*args, **kwargs)
        fits.append((score, metrics.get('training_score')))
        return score, metrics

    monkeypatch.setattr(engine, '_outer_fit_score', record)
    original = engine.nested_cv_evaluate(**options)
    earlier = [s for s, _ in fits]
    assert earlier and all(t is None for _, t in fits)
    fits.clear()
    with_training = engine.nested_cv_evaluate(score_selected_training=True, **options)
    assert [s for s, _ in fits] == pytest.approx(earlier)
    selected = with_training.by_model['svm']['blueprints_per_fold'][0].budget
    assert selected == original.by_model['svm']['blueprints_per_fold'][0].budget
    [(held_out, training)] = [(s, t) for s, t in fits if t is not None]
    assert np.isfinite(training)
    for budget in options['budgets']:
        before = original.by_model_budget['svm'][budget]
        after = with_training.by_model_budget['svm'][budget]
        assert 'selected_training_scores' not in before
        assert after['fold_scores'] == pytest.approx(before['fold_scores'])
        if budget == selected:
            assert after['fold_scores'] == [held_out]
            assert after['selected_training_scores'] == [training]
        else:
            assert after['selected_training_scores'] == [None]


def test_training_auroc_uses_continuous_predictions_from_the_same_fit(monkeypatch, tmp_path):
    from sklearn.metrics import roc_auc_score

    engine = importlib.import_module('kirby.find_best_hybrid')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    train = np.array([0, 1, 0, 1, 1, 0])
    test = np.array([0, 1, 1, 0])
    # All probabilities are below 0.5. Hard labels would erase the ranking.
    probabilities = {6: np.array([.1, .2, .15, .25, .4, .3]),
                     4: np.array([.2, .25, .3, .4])}
    fits = []

    class Classifier:
        classes_ = np.array([0, 1])

        def fit(self, x, y):
            fits.append(self)
            np.testing.assert_array_equal(y, train)
            return self

        def predict_proba(self, x):
            assert fits == [self]
            p = probabilities[len(x)]
            return np.column_stack([1 - p, p])

        def predict(self, x):
            return np.zeros(len(x), dtype=int)

    score, metrics = engine._outer_fit_score(
        np.arange(12., dtype=float).reshape(6, 2), train,
        np.arange(8., dtype=float).reshape(4, 2), test,
        'rf', 'classification', engine.BUILTIN_METRICS['auc'][0],
        tuned_model=Classifier(), score_training=True)
    assert len(fits) == 1
    assert score == roc_auc_score(test, probabilities[4])
    assert metrics['training_score'] == roc_auc_score(train, probabilities[6])


def test_previous_result_cannot_supply_the_training_score(monkeypatch):
    data = _write(monkeypatch)
    data['result_identity'] = c33.RESULT_IDENTITY
    with pytest.raises(ValueError, match='c33'):
        budget_results.validate(data, TASK, FOLDS)


def test_only_identical_candidates_explain_missing_second_hybrid(monkeypatch):
    data = _write(monkeypatch, duplicate=True)
    assert 'hybrid2' not in data['standard_selection_by_model']['svm']
    budget_results.validate(data, TASK, FOLDS)
    selected = data['per_fold'][0]['models']['svm']
    assert selected['n_ranked_hybrids'] == len(data['by_model_budget']['svm']) == 10
    assert len(selected['hybrids_skipped_identical_features']) == 9
    checked = selected.pop('ranked_budgets')
    with pytest.raises(ValueError, match='c33'):
        budget_results.validate(data, TASK, FOLDS)
    selected['ranked_budgets'] = checked
    selected['hybrids_skipped_identical_features'].pop()
    with pytest.raises(ValueError, match='c33'):
        budget_results.validate(data, TASK, FOLDS)


def test_c33_keeps_searching_after_six_identical_feature_sets(monkeypatch):
    data = _write(monkeypatch, problem='different_last')
    budget_results.validate(data, TASK, FOLDS)
    for fold in data['per_fold']:
        for selected in fold['models'].values():
            first, second = selected['hybrids']
            assert first['features_by_rep'] == {'a': 6}
            assert second['features_by_rep'] == {'b': 6} and second['budget'] == 8000
            assert len(selected['hybrids_skipped_identical_features']) >= 5


def test_random_fit_failure_is_not_a_completed_budget(monkeypatch):
    data = _write(monkeypatch, fail_random=True)
    partner = data['by_model_budget']['svm']['10']['random_same_width']
    assert 'random fit failed' in partner['errors'][0]
    with pytest.raises(ValueError, match='random'):
        budget_results.validate(data, TASK, FOLDS)


@pytest.mark.parametrize('problem', ['failed', 'missing', 'metric'])
def test_invalid_search_cannot_supply_c33_comparison(monkeypatch, problem):
    with pytest.raises(ValueError, match='c33'):
        _write(monkeypatch, problem=problem)


@pytest.mark.parametrize('path,value', [
    (('per_fold', 0, 'search_failed'), 'interrupted'),
    (('per_fold', 1, 'models', 'svm', 'hybrids', 1, 'error'), 'fit failed'),
    (('per_fold', 2, 'models', 'dnn', 'base', 0, 'training_rows_score'), None),
    (('per_fold', 1, 'n_train'), 12_008),
    (('search_grid', 'aug_condition'), 'uncapped'),
    (('models',), ['dnn']),
    (('by_model', 'svm', 'hybrid_fold_scores'), [0.625] * 2),
    (('by_model_budget', 'svm', '8000', 'search_scores'), [0.75, 0.75, None]),
    (('by_model_budget', 'svm', '8000', 'fold_scores'), [0.625, False, 0.625]),
    (('by_model_budget', 'svm', '8000', 'random_same_width', 'errors'), ['failed', None, None]),
    (('by_model_budget', 'svm', '8000', 'random_same_width', 'width_per_fold'), [6, 6, 8000]),
    (('by_model_budget', 'svm', '8000', 'random_same_width', 'fold_scores'), [1., 1., np.nan]),
    (('standard_selection_by_model', 'svm', 'hybrid1', 'heldout_per_fold', 4), 0.625),
    (('summary', 'svm', 'picked_budget_per_fold', 1), 10),
    (('decided_budgets', 1), 24),
    (('budgets_outside_decided', 0), 10),
    (('picks_per_fold', 'svm', 2, 'random_heldout'), 0.625),
    (('picks_per_fold', 'svm', 1, 'search_score'), 0.75),
    (('picks_per_fold', 'svm', 1, 'training_score'), .5),
    (('picks_per_fold', 'svm', 0, 'training_score'), None),
    (('by_model_budget', 'svm', '25', 'selected_training_scores'), [.125, np.nan, .125]),
    (('by_model_budget', 'svm', '10', 'selected_training_scores'), [None, .125, None]),
    (('picks_per_fold', 'svm', 0, 'heldout'), None),
])
def test_incomplete_results_cannot_be_reused(monkeypatch, path, value):
    data = _write(monkeypatch)
    item = data
    for key in path[:-1]:
        item = item[key]
    item[path[-1]] = value
    with pytest.raises(ValueError, match='c33'):
        budget_results.validate(data, TASK, FOLDS)


@pytest.mark.parametrize('task,folds', [(TASK, FOLDS), ('tz_her2_binary', list(range(5)))])
def test_larger_request_wins_on_inner_score_even_if_fewer_features_are_used(monkeypatch, task, folds):
    data = _write(monkeypatch, task, large=True)
    budget_results.validate(data, task, folds)
    for model in data['models']:
        for index, record in enumerate(data['per_fold']):
            first = record['models'][model]['hybrids'][0]
            pick = data['picks_per_fold'][model][index]
            assert first['budget'] == pick['picked_budget'] == 8000
            assert first['n_features_built'] == pick['width_built'] == 6
            assert first['training_rows_score'] == pick['search_score']


@pytest.mark.parametrize('task,folds', [(TASK, FOLDS), ('tz_her2_binary', list(range(5)))])
@pytest.mark.parametrize('change', ['budget', 'score', 'both'])
def test_first_hybrid_must_win_at_its_own_budget_and_across_budgets(monkeypatch, task, folds, change):
    data = _write(monkeypatch, task)
    model = data['models'][0]
    first = data['per_fold'][1]['models'][model]['hybrids'][0]
    pick = data['picks_per_fold'][model][1]
    # The same best inner score can select different budgets in an exact tie.
    assert first['budget'] == 10 and pick['picked_budget'] == 25
    assert first['training_rows_score'] == pick['search_score']
    budget_results.validate(data, task, folds)
    if change in ('budget', 'both'):
        first['budget'] = 8000
    if change in ('score', 'both'):
        first['training_rows_score'] = data['by_model_budget'][model]['8000']['search_scores'][1]
    with pytest.raises(ValueError, match=f'{model} fold 1 first hybrid'):
        budget_results.validate(data, task, folds)


def _rebuild(data, source, fold=0, model=None):
    return budget_blueprints.rebuild(data, data['dataset'], source, fold=fold,
                                     model=model or data['models'][0], n_outer_folds=5, seed=42)


@pytest.mark.parametrize('large,requested,feature', [(True, 8000, 0.), (False, 10, 1.)])
def test_rebuild_uses_first_hybrid_including_ties(monkeypatch, large, requested, feature):
    source = {}
    data = _write(monkeypatch, 'tz_her2_binary', large=large, source=source)
    # Rebuilding the first hybrid needs neither a new search nor a held-out score.
    engine = importlib.import_module('kirby.find_best_hybrid')
    monkeypatch.setattr(engine, 'nested_cv_evaluate', lambda **kw: pytest.fail('repeated search'))
    monkeypatch.setattr(engine, '_outer_fit_score', lambda *a, **k: pytest.fail('scored held-out samples'))
    for fold in (0, 4):
        for model in data['models']:
            blueprint, train, test = _rebuild(data, source, fold, model)
            assert blueprint.budget == requested and train.shape[1] == test.shape[1] == 6
            assert len(train) + len(test) == len(source['labels'])
            np.testing.assert_array_equal(train, feature)
            np.testing.assert_array_equal(test, feature)


def test_older_c33_results_remain_comparable_but_cannot_supply_a_blueprint(monkeypatch):
    source = {}
    data = _write(monkeypatch, 'tz_her2_binary', source=source)
    for record in data['per_fold']:
        record.pop('training_inputs_sha256')
        for selected in record['models'].values():
            selected['hybrids'][0].pop('rebuild')
    budget_results.validate(data, data['dataset'], list(range(5)))
    with pytest.raises(ValueError, match='No saved c33 blueprint'):
        _rebuild(data, source)


@pytest.mark.parametrize('change', ['blueprint', 'missing', 'features', 'different fold', 'different model',
                                    'training inputs', 'tuning'])
def test_rejects_a_changed_first_hybrid_record(monkeypatch, change):
    data = _write(monkeypatch, 'tz_her2_binary', large=True)
    model, other = data['models']
    one, two = data['per_fold'][:2]
    first = one['models'][model]['hybrids'][0]
    saved = first['rebuild']
    if change == 'blueprint':
        saved['blueprint']['importance_method'] = 'deeplift'
    elif change == 'missing':
        first.pop('rebuild')
    elif change == 'features':
        first['features_by_rep'] = {'a': 6}
    elif change == 'different fold':
        first['rebuild'] = two['models'][model]['hybrids'][0]['rebuild']
    elif change == 'different model':
        first['rebuild'] = one['models'][other]['hybrids'][0]['rebuild']
    elif change == 'training inputs':
        one['training_inputs_sha256'] = 'e' * 64
    else:
        saved['tuned'] = True
    with pytest.raises(ValueError, match='c33'):
        budget_results.validate(data, data['dataset'], list(range(5)))


@pytest.mark.parametrize('change', ['labels', 'views', 'order', 'groups', 'fold', 'model'])
def test_different_training_data_cannot_use_first_hybrid(monkeypatch, change):
    source = {}
    data = _write(monkeypatch, 'tz_her2_binary', source=source)
    from experiments import _shared

    monkeypatch.setattr(_shared, 'build_fold_hybrid', lambda *a, **kw: pytest.fail('unexpected rebuild'))
    if change == 'labels':
        source['labels'] = 1 - source['labels']
    elif change == 'views':
        source['reps']['a'] *= 2
    elif change == 'order':
        source['reps'] = dict(reversed(list(source['reps'].items())))
    elif change == 'groups':
        source['groups'] = source['groups'][::-1]
    with pytest.raises(ValueError, match='c33'):
        _rebuild(data, source, fold=5 if change == 'fold' else 0,
                 model='unavailable' if change == 'model' else None)


@pytest.mark.parametrize('change', ['train', 'test', 'selected'])
def test_rebuilt_values_and_indices_must_agree(monkeypatch, change):
    from experiments import _shared

    source = {}
    data = _write(monkeypatch, 'tz_her2_binary', source=source)

    def changed(*args, **kw):
        train, test, features = c33.build_fold_hybrid(*args, **kw)
        if change == 'selected':
            features['a']['selected_indices'] += 1
        return train + int(change == 'train'), test + int(change == 'test'), features

    monkeypatch.setattr(_shared, 'build_fold_hybrid', changed)
    with pytest.raises(ValueError, match='Different features'):
        _rebuild(data, source)


def test_changed_inner_validation_split_cannot_supply_a_winner(monkeypatch):
    from experiments.papers import search_inputs

    source = {}
    data = _write(monkeypatch, 'tz_her2_binary', source=source)
    monkeypatch.setattr(search_inputs, '_inner_splits', lambda *a: (5, 'f' * 64))
    with pytest.raises(ValueError, match='Different c33 training'):
        _rebuild(data, source)


def test_times_include_only_settings_measured_at_both_budgets():
    from experiments._shared import top_hybrids

    def entry(budget, method, seconds, **extra):
        return dict(model='svm', budget=budget, allocation_method=method, importance_method='gain',
                    score_mean=.75, time_seconds=seconds, **extra)

    search = SimpleNamespace(lower_is_better=True, all_results=[
        entry(2000, 'a', 5.), entry(2000, 'b', 21.), entry(2000, 'c', 23.),
        entry(4000, 'a', 8.), entry(4000, 'b', None), entry(4000, 'c', 10., rep_count=2),
        entry(8000, 'b', 34.), entry(8000, 'd', 41.), entry(8000, 'e', float('nan')),
        entry(8000, 'c', 0.), entry(8000, 'e', float('nan')), entry(8000, 'a', -1.)])
    result = top_hybrids(search, 'svm', n=2, include_remaining=True)
    times = budget_results.scoring_times(result['selected'] + result['remaining'], 2000)
    assert times['2000']['measured_seconds'] == 49.
    assert times['4000'] == dict(scored=3, timed=2, measured_seconds=18., reference_budget=2000,
                                  pairs=2, timed_pairs=1, reference_seconds=5., paired_seconds=8.)
    assert times['8000'] == dict(scored=5, timed=2, measured_seconds=75., reference_budget=2000,
                                  pairs=3, timed_pairs=1, reference_seconds=21., paired_seconds=34.)


def test_report_sums_each_fold_once_and_keeps_older_results_readable(monkeypatch, capsys):
    data = _write(monkeypatch, problem='timed')
    output = capsys.readouterr().out
    assert output.count('C33 | svm | 8000 requested | 3/3 timed | 24.000 s | '
                        '3/3 pairs timed | 2000 to 8000 | 6.000 to 24.000 s') == 1
    for fold in data['per_fold']:
        for selected in fold['models'].values():
            selected.pop('scoring_times')
    budget_results.print_scoring_times(data)
    assert capsys.readouterr().out.count('budget times unavailable') == len(data['models'])


def test_per_fold_times_are_optional_for_older_results(monkeypatch):
    data = _write(monkeypatch)
    first = data['per_fold'][0]['models']['svm']
    unknown = first['scoring_times']['8000']
    assert unknown['scored'] == unknown['pairs'] == 1
    assert unknown['timed'] == unknown['timed_pairs'] == 0
    assert unknown['measured_seconds'] is unknown['reference_seconds'] is unknown['paired_seconds'] is None
    budget_results.validate(data, TASK, FOLDS)
    first.pop('scoring_times')
    with pytest.raises(ValueError, match='selection times'):
        budget_results.validate(data, TASK, FOLDS)
    for fold in data['per_fold']:
        for model in fold['models'].values():
            model.pop('scoring_times', None)
    budget_results.validate(data, TASK, FOLDS)


@pytest.mark.parametrize('key,value', [('measured_seconds', None), ('reference_seconds', -1.),
                                      ('timed', 2), ('timed_pairs', True), ('pairs', 0),
                                      ('reference_budget', 1000), ('paired_seconds', 19.), ('paired_seconds', 1.)])
def test_wrong_per_fold_time_cannot_enter_a_budget_comparison(monkeypatch, key, value):
    data = _write(monkeypatch, problem='timed')
    budget_results.validate(data, TASK, FOLDS)
    cost = data['per_fold'][2]['models']['svm']['scoring_times']['8000']
    assert cost['measured_seconds'] == cost['paired_seconds'] == 8.
    assert cost['reference_seconds'] == 2.
    cost[key] = value
    with pytest.raises(ValueError, match='selection times'):
        budget_results.validate(data, TASK, FOLDS)


def test_matching_copies_of_a_worse_inner_pick_do_not_make_it_a_winner(monkeypatch):
    data = _write(monkeypatch)
    pick = data['picks_per_fold']['svm'][1]
    row = data['by_model_budget']['svm']['8000']
    pick.update(picked_budget=8000, search_score=row['search_scores'][1])
    data['summary']['svm']['picked_budget_per_fold'][1] = 8000
    with pytest.raises(ValueError, match='selected budget'):
        budget_results.validate(data, TASK, FOLDS)


def test_random_comparison_cannot_differ_at_same_width(monkeypatch):
    data = _write(monkeypatch)
    partner = data['by_model_budget']['svm']['8000']['random_same_width']
    partner.update(fold_scores=[0.5] * 3, mean=0.5)
    with pytest.raises(ValueError, match='random'):
        budget_results.validate(data, TASK, FOLDS)


def test_spearman_uses_average_ranks_and_leaves_a_constant_undefined(monkeypatch):
    import scipy.stats
    monkeypatch.setattr(scipy.stats, 'spearmanr', lambda *a: pytest.fail('significance test'))
    rows = {10: dict(bias=1.), 25: dict(bias=1.), 50: dict(bias=2.)}
    _, summary = c33._summarise_model(rows, [], True, 50)
    assert summary['bias_vs_budget_spearman'] == pytest.approx(np.sqrt(0.75))
    rows[50]['bias'] = 1.
    _, summary = c33._summarise_model(rows, [], True, 50)
    assert summary['bias_vs_budget_spearman'] is None
