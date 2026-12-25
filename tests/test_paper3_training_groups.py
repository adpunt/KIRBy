"""Synthetic training folds for the shared Paper 3 noise fits."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared
from experiments.noise import d_vs_dprime as dvd, n07_remediation as n07
from experiments.noise import n25_cliff_exemption as n25, noise_cache as nc
from kirby import _ranking
from kirby.models.dnn import _apply_sample_weight


X = np.arange(16, dtype=float).reshape(8, 2)
Y = np.array([3., 5., 2., 7., 6., 1., 8., 4.])
GROUPS = np.array([3, 1, 0, 3, 4, 1, 4, 0])
KEEP = np.array([True, False, True, True, False, False, True, True])
HELD = np.array([[.1, 1.], [.8, 2.], [.3, 3.]])
TRUTH = np.array([2., 1., 4.])
METRIC = ('rmse', lambda y, p: float(np.sqrt(np.mean((y - p) ** 2))), True)


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    calls = []

    class Model:
        def get_params(self, deep=True):
            return {}

        def fit(self, x, y, *, groups=None, sample_weight=None):
            calls.append((x, y, groups, sample_weight))
            self.number = len(calls)
            return self

        def predict(self, x):
            return self.number + x[:, 0]

    monkeypatch.setattr(_shared, 'get_model_factories',
                        lambda names, *a, **kw: dict.fromkeys(names, Model))
    monkeypatch.setenv('KIRBY_NOISE_CACHE', '1')
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setattr(nc, 'cache_root', lambda: tmp_path / 'predictions')
    monkeypatch.setattr(nc, 'process_settings', dict)
    monkeypatch.setattr(nc, '_COUNTS', defaultdict(nc._COUNTS.default_factory))
    return calls, Model


def removal(keep):
    return dict(X=X[keep], y=Y[keep], keep=keep, sample_weight=None, label_column=None)


def compare(cleaned, **kwargs):
    return dvd.score_d_dprime('synthetic', cleaned, X, Y, HELD, TRUTH,
                              metric=METRIC, task_type='regression',
                              models=('probe',), **kwargs)['probe']


def test_prediction_cache_separates_group_order_version_and_earlier_fits(recorded, monkeypatch):
    calls, model = recorded
    args = ('synthetic', 'probe', model, X, Y, HELD)
    old = nc.cached_fit_predict(*args, None, 'predict')
    grouped = nc.cached_fit_predict(*args, groups=GROUPS)
    shuffled = nc.cached_fit_predict(*args, groups=GROUPS[::-1])
    assert len(calls) == 3
    assert calls[0][2] is None
    np.testing.assert_array_equal(calls[1][2], GROUPS)
    np.testing.assert_array_equal(calls[2][2], GROUPS[::-1])
    assert not np.array_equal(old, grouped)
    assert not np.array_equal(grouped, shuffled)
    np.testing.assert_array_equal(nc.cached_fit_predict(*args, groups=GROUPS.copy()), grouped)
    np.testing.assert_array_equal(nc.cached_fit_predict(*args), old)
    assert len(calls) == 3
    monkeypatch.setattr(nc, 'FIT_GROUPS_VERSION', 99)
    nc.cached_fit_predict(*args, groups=GROUPS)
    nc.cached_fit_predict(*args, groups=None)
    assert len(calls) == 4
    np.testing.assert_array_equal(calls[-1][2], GROUPS)


@pytest.mark.parametrize('explicit', [False, True])
def test_binary_probabilities_and_key_require_explicit_group_support(monkeypatch, explicit):
    class Classifier:
        classes_ = np.array([1, 0])

        def get_params(self, deep=True):
            return {}

        def fit(self, x, y, **kwargs):
            assert set(kwargs) == {'sample_weight'}
            np.testing.assert_array_equal(kwargs['sample_weight'], weights)
            return self

        def predict_proba(self, x):
            return np.column_stack([x[:, 0], 1. - x[:, 0]])

    class GroupedClassifier(Classifier):
        def fit(self, x, y, *, groups=None, sample_weight=None):
            np.testing.assert_array_equal(groups, GROUPS)
            return super().fit(x, y, sample_weight=sample_weight)

    factory = GroupedClassifier if explicit else Classifier
    labels = (Y > 4).astype(int)
    weights = Y / 4
    monkeypatch.setenv('KIRBY_PAPERS_RUN', '1')

    def check_key(dataset, kind, key, compute):
        expected = dict(model='probe', model_signature=nc.model_signature(factory()),
                        X_tr=nc.array_hash(X), y_tr=nc.array_hash(labels),
                        X_va=nc.array_hash(HELD), sample_weight=nc.array_hash(weights),
                        predict_mode='proba', **_ranking.identity('auc'))
        if explicit:
            expected.update(groups=nc.array_hash(GROUPS), groups_version=nc.FIT_GROUPS_VERSION)
        assert key == expected
        return compute()

    monkeypatch.setattr(nc, 'cached', check_key)
    pred = nc.cached_fit_predict('synthetic', 'probe', factory, X, labels, HELD,
                                 weights, 'proba', groups=GROUPS)
    np.testing.assert_array_equal(pred, HELD[:, 0])


def test_svm_reuses_earlier_kernel_prediction(recorded, monkeypatch):
    weights = Y / 4
    calls = []

    def kernel(model, x, y, held, sample_weight):
        calls.append(sample_weight)
        return held[:, 0]

    monkeypatch.setattr(nc, 'svm_kernel_fit_predict', kernel)
    args = ('synthetic', 'svm', SVR, X, Y, HELD, weights)
    nc.cached_fit_predict(*args)
    np.testing.assert_array_equal(nc.cached_fit_predict(*args, groups=GROUPS), HELD[:, 0])
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], weights)


def test_fit_error_is_never_retried_without_groups(recorded):
    calls, model = recorded

    class Broken(model):
        def fit(self, x, y, groups=None):
            calls.append(groups)
            raise TypeError('inside fit')

    with pytest.raises(TypeError, match='inside fit'):
        nc.cached_fit_predict('synthetic', 'probe', Broken, X, Y, HELD, groups=GROUPS)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], GROUPS)


def test_full_groups_for_d_and_clean_final_mask_for_removal_and_put_back(recorded):
    calls, _ = recorded
    cleaned = removal(KEEP)
    restored = n25.put_back(cleaned, np.arange(len(Y)) == 4, X, Y)
    for result in (cleaned, restored):
        compare(result, y_tr_clean=Y + 1, groups=GROUPS)
    assert len(calls) == 4
    for (x, y, groups, w), keep, labels in zip(
            calls, (slice(None), KEEP, slice(None), KEEP | (np.arange(len(Y)) == 4)),
            (Y, Y, Y + 1, Y)):
        np.testing.assert_array_equal(x, X[keep])
        np.testing.assert_array_equal(y, labels[keep])
        np.testing.assert_array_equal(groups, GROUPS[keep])
        assert w is None


def test_only_the_groups_retained_by_the_mask_affect_the_cleaned_key(recorded):
    calls, _ = recorded
    changed = GROUPS.copy()
    changed[~KEEP] = np.roll(changed[~KEEP], 1)
    first = compare(removal(KEEP), groups=GROUPS)
    second = compare(removal(KEEP), groups=changed)
    assert len(calls) == 3
    assert first['score_D'] != second['score_D']
    assert first['score_Dprime'] == second['score_Dprime']


def test_weights_and_new_labels_keep_order_until_dnn_removes_zero_weights(recorded):
    calls, _ = recorded
    weights = np.array([1., 0., 2., 1., 0., .5, 1., 0.])
    compare(n07.cleaned_from_weights(X, Y, weights), groups=GROUPS)
    compare(n07.cleaned_from_labels(X, Y[::-1]), groups=GROUPS)
    assert len(calls) == 3
    x, y, groups, w = calls[1]
    np.testing.assert_array_equal(groups, GROUPS)
    np.testing.assert_array_equal(w, weights)
    kept = weights > 0
    filtered = _apply_sample_weight(x, y, groups, w, 'DNNRegressor')
    for actual, original in zip(filtered, (X, Y, GROUPS, weights)):
        np.testing.assert_array_equal(actual, original[kept])
    np.testing.assert_array_equal(calls[2][1], Y[::-1])
    np.testing.assert_array_equal(calls[2][2], GROUPS)


@pytest.mark.parametrize('bad', [
    GROUPS[:-1], GROUPS[:, None], np.array(0), np.ma.array(GROUPS, mask=KEEP),
])
def test_group_length_and_shape_checked_before_fit(recorded, bad):
    calls, model = recorded
    with pytest.raises(ValueError, match='groups'):
        nc.cached_fit_predict('synthetic', 'probe', model, X, Y, HELD, groups=bad)
    assert not calls


@pytest.mark.parametrize('change', [
    {'keep': KEEP.astype(int)}, {'keep': KEEP[:, None]}, {'keep': KEEP[:-1]},
    {'keep': np.ma.array(KEEP, mask=~KEEP)},
    {'keep': None}, {'keep': ~KEEP}, {'keep': np.roll(KEEP, 1)},
    {'X': X}, {'y': Y}, {'X': X[KEEP][::-1]}, removal(np.zeros_like(KEEP)),
])
def test_bad_or_missing_mask_cannot_silently_change_groups(recorded, change):
    calls, _ = recorded
    with pytest.raises(ValueError, match='keep'):
        compare(dict(removal(KEEP), **change), groups=GROUPS)
    assert not calls


def test_earlier_caller_without_groups_needs_no_mask(recorded):
    calls, _ = recorded
    compare(dict(X=X[KEEP], y=Y[KEEP]))
    assert len(calls) == 2
    assert all(call[2] is None for call in calls)


def test_controls_use_their_own_masks_and_original_seeds(recorded, tmp_path, monkeypatch):
    calls, _ = recorded
    monkeypatch.setenv('KIRBY_NOISE_CACHE', '0')
    sink = n07.RowSink(tmp_path, 'synthetic', 'artificial')
    ident = n07.row_identity(dataset_name='artificial', experiment='synthetic',
                             method='remove', method_setting='example',
                             similarity_setting=None, model_input='base_1',
                             noise_condition='gaussian', level=1., draw=0, fold=0)
    seeds = []

    def rerun(seed):
        seeds.append(seed)
        return removal(~KEEP)

    n07.dprime_rows(sink, dataset_name='artificial', cleaned=removal(KEEP),
                    X_tr=X, y_D=Y, X_va=HELD, y_va=TRUTH, metric=METRIC,
                    task_type='regression', y_clean=None, models=('probe',),
                    identity=ident, twins=True, no_random_twin=True,
                    rerun_shuffled=rerun, groups=GROUPS)
    seed = n07._twin_seed(dict(ident, method='remove__shuffled_twin'))
    shuffled = KEEP[np.random.default_rng(seed).permutation(len(Y))]
    assert seeds == [n07._twin_seed(dict(ident, method='remove__shuffled_scores_twin'))]
    assert sink.n_written == 3
    assert len(calls) == 6
    for original, cleaned, mask in zip(calls[::2], calls[1::2], (KEEP, shuffled, ~KEEP)):
        np.testing.assert_array_equal(original[2], GROUPS)
        np.testing.assert_array_equal(cleaned[0], X[mask])
        np.testing.assert_array_equal(cleaned[1], Y[mask])
        np.testing.assert_array_equal(cleaned[2], GROUPS[mask])
