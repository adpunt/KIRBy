"""AUROC checks for C11 and the per-model hybrid predictions used for stacking."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.complexity import c11_ensemble_vs_hybrid as c11
from experiments.papers import meta_learner_own_hybrids as meta
from kirby._ranking import AUROCError, identity
from kirby.find_best_hybrid import BUILTIN_METRICS


@pytest.fixture(autouse=True)
def _papers(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.delenv('KIRBY_PAPERS_EXTRA_SEARCH', raising=False)
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH', raising=False)


class _Classifier:
    classes_ = np.array([1, 0])

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.ones(len(x), dtype=int)

    def predict_proba(self, x):
        return np.tile([.75, .25], (len(x), 1))


class _Broken(_Classifier):
    classes_ = np.array([0, 1])

    def predict_proba(self, x):
        raise RuntimeError('probability failure')


X = np.arange(24, dtype=float).reshape(12, 2)
Y = np.arange(12) % 2
CLASSES = np.array([0, 1])


def _predict(path, model, *, classes=CLASSES, auc=True):
    training = classes[Y[:8]]
    if path == 'c11':
        _, matrix, _, _, _ = c11._fit_predict(
            lambda: model, X[:8], training, X[8:], 'classification',
            auroc_classes=classes if auc else None)
        return matrix
    return meta.fit_predict_fixed(X[:8], training, X[8:], lambda: model, classes, needs_proba=auc)


@pytest.mark.parametrize('path', ['c11', 'meta'])
def test_both_columns_follow_the_task_classes(path):
    expected = np.tile([.25, .75], (4, 1))
    np.testing.assert_array_equal(_predict(path, _Classifier()), expected)
    # XGBoost reports its encoded numbers separately from the task labels.
    model = _Classifier()
    model.classes_ = CLASSES
    model.kirby_classes_ = np.array([9, 3])
    np.testing.assert_array_equal(_predict(path, model, classes=np.array([3, 9])), expected)


@pytest.mark.parametrize('path', ['c11', 'meta'])
def test_probability_failures_and_missing_classes_are_not_votes(path):
    with pytest.raises(AUROCError, match='probability failure'):
        _predict(path, _Broken())
    for classes in ([1], [1, 1], [0, 2]):
        model = _Classifier()
        model.classes_ = np.asarray(classes)
        with pytest.raises(AUROCError):
            _predict(path, model)
    for values in ([1.], [.2, np.nan], [.4, .8], [-.1, 1.1]):
        model = _Classifier()
        model.predict_proba = lambda x: np.tile(values, (len(x), 1))
        with pytest.raises(AUROCError):
            _predict(path, model)


def test_missing_training_class_stops_before_a_member_is_dropped():
    training = np.zeros(8)
    with pytest.raises(AUROCError, match='training split'):
        c11._fit_predict(_Classifier, X[:8], training, X[8:], 'classification', auroc_classes=CLASSES)
    with pytest.raises(AUROCError, match='training split'):
        meta.fit_predict_fixed(X[:8], training, X[8:], _Classifier, CLASSES, needs_proba=True)
    with pytest.raises(AUROCError, match='training split'):
        meta.score_meta_learners(X[:8], Y[:8], X[8:], Y[8:], [(np.arange(0, 8, 2), np.arange(1, 8, 2))],
                                 metric_fn=lambda *a: 0., classes=CLASSES, needs_proba=True,
                                 learners={'synthetic': lambda k: meta._Sklearn(_Classifier, k)})


@pytest.mark.parametrize('path', ['c11', 'meta'])
def test_existing_label_fallback_outside_papers_auroc(monkeypatch, path):
    expected = np.ones(4) if path == 'c11' else np.tile([0, 1], (4, 1))
    np.testing.assert_array_equal(_predict(path, _Broken(), auc=False), expected)
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    np.testing.assert_array_equal(_predict(path, _Broken()), expected)


def test_c11_keeps_actual_votes_and_continuous_aggregation():
    votes = c11._agg_majority(np.array([[1, 0], [1, 1], [0, 0]]), None)
    np.testing.assert_array_equal(c11._to_metric_space(votes, 'classification', False, CLASSES), [1, 0])
    with pytest.raises(AUROCError):
        c11._to_metric_space(votes, 'classification', True, CLASSES)
    p = np.array([[[.2, .8], [.7, .3]], [[.1, .9], [.6, .4]]])
    for aggregate in c11.CONTINUOUS_AGGREGATORS.values():
        result = aggregate(p, np.array([.2, .8]))
        np.testing.assert_array_equal(c11._to_metric_space(result, 'classification', True, CLASSES),
                                      result[:, 1])


@pytest.mark.parametrize('fail_on', [1, 2])
@pytest.mark.parametrize('failure', ['probability', 'fit'])
def test_c11_cannot_drop_an_outer_or_inner_member(monkeypatch, fail_on, failure):
    from experiments.complexity import complexity_helpers

    calls = []
    class FailedFit(_Classifier):
        def fit(self, x, y):
            raise ValueError('fit failure')

    def factory():
        calls.append('fit')
        broken = FailedFit if failure == 'fit' else _Broken
        return broken() if len(calls) == fail_on else _Classifier()

    def search(*args, **kwargs):
        assert kwargs['require_complete_search'] is True
        return {'none': SimpleNamespace(all_results=[dict(model='rf', fold_scores=[.5])])}

    data = dict(reps={'synthetic': X}, labels=Y, groups=np.arange(len(Y)), task_type='classification')
    monkeypatch.setitem(complexity_helpers.DATASET_REPS, 'herg', {'general': ['synthetic']})
    monkeypatch.setattr(c11, 'get_domain_metric', lambda data: ('auc', *BUILTIN_METRICS['auc']))
    monkeypatch.setattr(c11, 'decided_models', lambda *a: ['rf'])
    monkeypatch.setattr(c11, 'get_model_factories', lambda *a, **k: {'rf': factory})
    monkeypatch.setattr(c11, 'decided_aug_conditions', lambda *a: ['none'])
    monkeypatch.setattr(c11, 'decided_search', lambda *a: {'budgets': [10, 25, 50]})
    monkeypatch.setattr(c11, 'nested_cv_outer_folds', lambda *a: [(np.arange(8), np.arange(8, 12))])
    monkeypatch.setattr(c11, 'cv_split', lambda *a, **kw: [(np.arange(4), np.arange(4, 8))])
    monkeypatch.setattr(c11, 'fold_searches', search)
    monkeypatch.setattr(c11, 'fold_standard_selection', lambda *a, **k: {'rf': {}})
    with pytest.raises(ValueError, match=f'{failure} failure'):
        c11.run(data, {'n_splits': 1}, None, 'herg')
    assert len(calls) == fail_on


def test_meta_learners_use_the_encoded_positive_class_on_outer_and_inner_folds():
    def run(model):
        return meta.score_meta_learners(
            X[:8], Y[:8], X[8:], Y[8:], [(np.arange(4), np.arange(4, 8))],
            metric_fn=lambda y, p: np.mean(p), classes=CLASSES, needs_proba=True,
            learners={'synthetic': lambda k: meta._Sklearn(model, k)})

    scores = run(_Classifier)['synthetic']
    assert scores['heldout_score'] == scores['train_rows_cv_score'] == .75
    with pytest.raises(AUROCError, match='probability failure'):
        run(_Broken)
    with pytest.raises(AUROCError):
        meta.to_metric_space(Y, CLASSES, True)


def test_meta_rejects_a_cached_vector_or_a_broadcastable_row(monkeypatch):
    monkeypatch.setattr(meta, 'Path', lambda _: SimpleNamespace(exists=lambda: True))
    for p in (np.ones(4), np.array([[.5, .5]]), np.tile([.1, .1], (4, 1))):
        monkeypatch.setattr(meta.np, 'load', lambda path: nullcontext({'pred': p, 'seconds': 0.}))
        with pytest.raises(AUROCError):
            meta.cached_predict('synthetic', lambda: pytest.fail('unexpected fit'), auroc_rows=4)


@pytest.mark.parametrize('metric', ['auc', 'mcc'])
def test_meta_base_identifies_only_papers_auroc(monkeypatch, metric):
    from importlib import import_module
    from experiments import _shared
    from experiments.noise import noise_helpers

    engine = import_module('kirby.find_best_hybrid')
    labels = np.arange(500) % 2
    data = dict(labels=labels, groups=None, task_type='classification', reps={})
    saved = []
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda ds: (data, []))
    monkeypatch.setattr(_shared, 'get_domain_metric', lambda data: (metric, *BUILTIN_METRICS[metric]))
    monkeypatch.setattr(engine, 'nested_cv_outer_folds', lambda *a: [(np.arange(400), np.arange(400, 500))])
    monkeypatch.setattr(meta, 'write_result', lambda path, result: saved.append(result))
    monkeypatch.setenv('KIRBY_PAPER2_META_LEARNERS', '["equal_weights"]')
    meta.run(SimpleNamespace(dataset='herg', fold=0, n_folds=5, candidates=['rf'],
                             inner_folds=5, min_rows=500, output='synthetic'))
    assert saved[0]['result_status'] == 'skipped'
    if metric == 'auc':
        assert identity('auc').items() <= saved[0].items()
    else:
        assert 'auroc_predictions' not in saved[0]
