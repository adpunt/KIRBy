"""Synthetic binary predictions, including real search and noise entry points."""
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import decided_grid
from experiments.complexity import c08_calibration as c08
from experiments.noise import n07_remediation, noise_cache
from experiments.papers import additional_search, ledger, search_inputs
from experiments.reduction_record import source_path
from kirby import _ranking, hybrid

engine = import_module('kirby.find_best_hybrid')
AUC = engine.BUILTIN_METRICS['auc'][0]
Y = np.tile([0, 1], 40)
X = np.column_stack([Y, 1 - Y]).astype(float)


class _Reversed:
    classes_ = np.array([1, 0])

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x), dtype=int)

    def predict_proba(self, x):
        positive = 0.1 + 0.3 * x[:, 0]
        return np.column_stack([positive, 1 - positive])


class _Broken(_Reversed):
    def predict_proba(self, x):
        raise ValueError('fit interrupted')


class _Margin:
    classes_ = np.array([1, 0])

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x), dtype=int)

    def decision_function(self, x):
        return -x[:, 0]


@pytest.fixture(autouse=True)
def papers(monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'cache'))


@pytest.mark.parametrize('predict', [
    lambda model: engine._predict_for_metric(model, X, AUC),
    lambda model: n07_remediation._predict_for_metric(model, X, 'auc'),
    lambda model: noise_cache._predict(model, X, 'proba'),
])
def test_positive_class_and_failed_probability_fit(monkeypatch, predict):
    assert AUC(Y, predict(_Reversed())) == 1.
    with pytest.raises(_ranking.AUROCError, match='fit interrupted'):
        predict(_Broken())
    with pytest.raises(_ranking.AUROCError, match='predict_proba'):
        predict(_Margin())
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert np.array_equal(predict(_Margin()), np.zeros(len(X)))


@pytest.mark.parametrize('value', [
    np.array([.1, .9]), [[1.2, -.2]], [[.1, .1]], [[np.inf, .5]],
    [[.5, np.nan]], [[.1, .4, .5]], [[.2, .8], [.3, .7]],
])
def test_invalid_probabilities_are_not_usable(value):
    model = _Reversed()
    model.predict_proba = lambda x: value
    with pytest.raises(_ranking.AUROCError):
        engine._predict_for_metric(model, X[:1], AUC)


@pytest.mark.parametrize('model', [_Reversed, _Margin, _Broken])
def test_rebuild_uses_the_same_ranking_for_each_view(model):
    def score():
        return hybrid._score_rep_for_budget(
            X, X, Y, Y, internal_evaluator=model, metric_fn=AUC, is_clf=True)
    if model is _Broken:
        with pytest.raises(_ranking.AUROCError):
            score()
    else:
        assert score() == 1.


def test_missing_scores_never_become_accuracy(monkeypatch):
    monkeypatch.setattr(hybrid, '_evaluate_allocation', lambda *a, **kw: (.85, Y))
    with pytest.raises(_ranking.AUROCError, match='Missing'):
        hybrid._score_rep_for_budget(X, X, Y, Y, metric_fn=AUC, is_clf=True)
    assert hybrid._score_rep_for_budget(X, X, Y, Y, is_clf=True) == .85


def test_secondary_report_reuses_the_same_predictions_and_class_order():
    scores = engine._predict_for_metric(_Reversed(), X, AUC)
    metrics = engine._compute_classic_metrics(_Broken(), X, Y, scores, 'classification',
                                               primary_auc=AUC(Y, scores))
    assert metrics['roc_auc'] == 1.
    assert metrics['accuracy'] == .5


@pytest.mark.parametrize('error', ['missing', 'invalid', 'raised'])
def test_failed_precomputation_stops_before_voting_or_fitting(monkeypatch, error):
    def evaluate(*args, graded_out, **kwargs):
        assert graded_out['require_auc']
        if error == 'raised':
            raise _ranking.AUROCError('fit interrupted')
        if error == 'invalid':
            graded_out['y'] = np.full(len(args[3]), np.nan)
        return .75, np.zeros_like(args[3])

    monkeypatch.setattr(hybrid, '_evaluate_allocation', evaluate)
    monkeypatch.setattr(engine, '_evaluate_hybrid_config',
                        lambda **kw: pytest.fail('Failed AUROC entered the search'))
    grid = decided_grid.full_space_lists()
    with pytest.raises(ValueError, match='Missing AUROC|fit interrupted|NaN'):
        engine._run_search(
            base_reps={str(i): X for i in range(6)}, labels=Y, groups=np.arange(len(Y)) // 2,
            models={'lightgbm': object(), 'xgboost': object()}, task_type='classification',
            metric_name='auc', metric_fn=AUC, n_folds=5, require_complete_search=True,
            importance_cache_override={'supplied': True}, verbose=False,
            adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE,
            **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                     'internal_evaluators', 'rep_counts')})


def test_cached_view_coverage_and_finite_auroc():
    scores = {'first': .7}
    saved = dict(default_scores={'first': .8}, metric_scores={'auc': scores})
    views = ['first', 'second']
    assert _ranking.allocation_complete(saved, views, partial=True)
    assert not _ranking.allocation_complete(saved, views)
    scores['second'] = .5
    assert not _ranking.allocation_complete(saved, views, partial=True)
    saved['default_scores']['second'] = .5
    assert _ranking.allocation_complete(saved, views)
    names = ['auc', 'accuracy']
    assert not _ranking.allocation_complete(saved, views, expected_metrics=names)
    saved['metric_scores']['accuracy'] = {'first': .7}
    assert not _ranking.allocation_complete(saved, views, partial=True, expected_metrics=names)
    saved['metric_scores']['accuracy']['second'] = .5
    assert _ranking.allocation_complete(saved, views, expected_metrics=names)
    for value in [None, np.nan, 1.1, -.2, True, '0.5']:
        scores['second'] = value
        assert not _ranking.allocation_complete(saved, views, partial=True)


@pytest.mark.parametrize('problem', ['valid', 'short', 'mean', 'undefined', 'width'])
def test_baseline_resume_requires_every_original_fold(monkeypatch, problem):
    calls, saved = [], []
    cached = dict(score=.75, dimension=2, fold_scores=[.75] * 5)
    if problem == 'short':
        cached['fold_scores'].pop()
    if problem == 'mean':
        cached['score'] = .99
    if problem == 'undefined':
        cached['fold_scores'][2] = np.nan
    if problem == 'width':
        cached['dimension'] += 1

    def evaluate(*args, **kwargs):
        calls.append('fit')
        return .6, 0., [.6] * 5

    monkeypatch.setattr(engine, '_evaluate_single', evaluate)
    monkeypatch.setattr(engine, '_model_cache_name', lambda *a, **kw: 'synthetic')
    monkeypatch.setattr(engine, '_load_cache_with_meta', lambda *a, **kw: cached)
    monkeypatch.setattr(engine, '_save_cache_with_meta', lambda path, meta, data: saved.append(data))
    means, scores = engine._evaluate_baselines(
        {'a': X}, Y, {'synthetic': _Reversed()}, np.arange(len(Y)) // 2,
        5, AUC, task_type='classification', metric_name='auc',
        dataset_name='herg__ocv5f0s42__auc1', verbose=False)
    expected = .75 if problem == 'valid' else .6
    assert len(calls) == len(saved) == int(problem != 'valid')
    assert means['a']['synthetic'] == expected
    assert scores['a']['synthetic'] == [expected] * 5


def test_undefined_baseline_stops_before_publication(monkeypatch):
    monkeypatch.setattr(engine, '_evaluate_single', lambda *a, **kw: (np.nan, 0., [np.nan] * 5))
    monkeypatch.setattr(engine, '_model_cache_name', lambda *a, **kw: 'synthetic')
    monkeypatch.setattr(engine, '_load_cache_with_meta', lambda *a, **kw: None)
    monkeypatch.setattr(engine, '_save_cache_with_meta', lambda *a: pytest.fail('stored invalid AUROC'))
    with pytest.raises(_ranking.AUROCError, match='baseline'):
        engine._evaluate_baselines(
            {'a': X}, Y, {'synthetic': _Reversed()}, np.arange(len(Y)) // 2,
            5, AUC, task_type='classification', metric_name='auc',
            dataset_name='herg__ocv5f0s42__auc1', verbose=False)


def test_noise_fit_cache_separates_labels_and_probabilities(monkeypatch):
    def load(dataset, kind, key, compute):
        if key['predict_mode'] == 'predict':
            assert _ranking.FIELD not in key
        else:
            assert key[_ranking.FIELD] == _ranking.VERSION
        return compute()
    monkeypatch.setattr(noise_cache, 'cached', load)
    args = ('herg', 'model', _Reversed, X, Y, X)
    assert AUC(Y, noise_cache.cached_fit_predict(*args, predict_mode='proba')) == 1.
    assert not noise_cache.cached_fit_predict(*args).any()
    monkeypatch.setattr(noise_cache, 'cached', lambda *args: np.full(len(X), np.nan))
    with pytest.raises(_ranking.AUROCError, match='Invalid saved'):
        noise_cache.cached_fit_predict(*args, predict_mode='proba')


@pytest.mark.parametrize('task,metric', [
    ('herg', 'auc'), ('tz_her2_binary', 'auc'), ('humanness_therapeutic', 'auc'),
    ('flab_binding_adams', 'auc'), ('cdr_flexibility_h3', 'auc'), ('cdr_flexibility_l3', 'auc'),
    ('logd', 'rmse'), ('tz_her2_multiclass', 'f1_weighted'),
])
def test_only_auroc_moves_its_search_and_inputs(tmp_path, task, metric):
    settings = ledger.default_settings(tmp_path / 'private', tmp_path / 'shared')
    path, record = search_inputs._paths(settings, task, 'pruned', 0)
    namespace = f'{task}__{engine.nested_cv_cache_namespace(0, 5, 42)}'
    assert path == source_path(path.parent.parent, task, 5, 0)
    assert path.stem == record.stem == _ranking.search_key(namespace, metric)
    assert (path.stem != namespace) == (metric == 'auc')
    expected = additional_search.importance_identity(task, features=False)
    assert expected == _ranking.identity(metric)
    if metric == 'auc':
        with pytest.raises(ValueError, match='AUROC'):
            additional_search.require_importance({}, task, features=False)
    additional_search.require_importance(expected, task, features=False)


def test_c08_uses_actual_labels_in_calibration_and_heldout_scoring(monkeypatch):
    class Encoded(_Reversed):
        classes_ = np.array([0, 1])
        kirby_classes_ = np.array([7, 3])

        def predict(self, x):
            return np.where(x[:, 0] > .5, 7, 3)

        def predict_proba(self, x):
            positive = .1 + .8 * x[:, 0]
            return np.column_stack([positive, 1 - positive])

    y = np.where(Y, 7, 3)
    monkeypatch.setattr(c08, '_cal_split',
                        lambda *args: (np.arange(60), np.arange(60, 80)))
    result, reason = c08._calibrate(X, X, y, y, None, Encoded, 0, AUC, True)
    assert reason is None
    assert result['val_score'] == 1.
    assert result['picp'] == 1.
    assert result['avg_set_size'] == 1.
