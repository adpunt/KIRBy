"""c22 grouped permutation importance (2026-10-07).

A representation whose features determine y gets a large drop; a noise
representation gets about 0; the numbers are identical on a second call.
"""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ('src', 'tests', os.path.join('tests', 'experiments')):
    _full = os.path.join(_ROOT, _p)
    if _full not in sys.path:
        sys.path.insert(0, _full)


def _c22():
    import experiments.complexity.c22_explainability as c22
    return c22


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def _setup():
    from sklearn.svm import SVR
    rng = np.random.default_rng(0)
    n = 300
    signal = rng.normal(size=(n, 4))
    noise = rng.normal(size=(n, 6))
    y = signal @ np.array([1.0, -1.0, 0.5, 0.8])
    X = np.hstack([signal, noise])
    fi = {
        'signal_rep': {'selected_indices': np.arange(4), 'n_features': 4},
        'noise_rep': {'selected_indices': np.arange(6), 'n_features': 6},
        'allocation': {'signal_rep': 4, 'noise_rep': 6},
    }
    model = SVR(kernel='linear', C=10.0).fit(X[:200], y[:200])
    return model, X[200:], y[200:], fi


def test_import():
    c22 = _c22()
    assert hasattr(c22, '_grouped_permutation_drop')
    assert c22.RESULT_FORMAT == 'per_fold_standard_selection_perm_only_2026_10_31'


def test_signal_vs_noise_and_deterministic():
    c22 = _c22()
    model, Xv, yv, fi = _setup()
    out = c22._grouped_permutation_drop(model, Xv, yv, fi, _rmse,
                                        lower_is_better=True, fold=0)
    d = out['perm_drop_by_rep']
    assert d['signal_rep'] > 1.0
    assert abs(d['noise_rep']) < 0.05
    assert out['perm_repeats'] == 5
    assert out['perm_n_predict_calls'] == 1 + 2 * 5
    assert out['perm_share_by_rep']['signal_rep'] == pytest.approx(
        d['signal_rep'] / sum(v for v in d.values() if v > 0))
    again = c22._grouped_permutation_drop(model, Xv, yv, fi, _rmse,
                                          lower_is_better=True, fold=0)
    assert again == out


def test_higher_is_better_orientation():
    from scipy.stats import spearmanr
    c22 = _c22()
    model, Xv, yv, fi = _setup()
    out = c22._grouped_permutation_drop(
        model, Xv, yv, fi, lambda y, p: float(spearmanr(y, p)[0]),
        lower_is_better=False, fold=1)
    assert out['perm_drop_by_rep']['signal_rep'] > 0.5
    assert abs(out['perm_drop_by_rep']['noise_rep']) < 0.05


@pytest.mark.parametrize("lower", [True, False])
def test_donors_are_shuffled_after_original_features_in_fitted_order(lower):
    from experiments.papers import selected_features
    c22 = _c22()
    # Each pair must move together. Only the first donor changes predictions.
    a, b = selected_features.PREFIX + 'z', selected_features.PREFIX + 'a'
    info = {'x': {'selected_indices': [0], 'n_features': 1},
            'augmentation_info': {'z': {'selected_indices': [2, 0]},
                                  'empty': {'selected_indices': []},
                                  'a': {'selected_indices': [7]}},
            'replaced': {'selected_indices': [], 'n_features': 0},
            'y': {'selected_indices': [1], 'n_features': 1}}
    assert c22.rep_feature_blocks(info) == {
        'x': (0, 1), 'y': (1, 2), a: (2, 4), b: (4, 5)}
    labels = np.arange(24.)
    X = np.zeros((len(labels), 5))
    X[:, 2] = labels
    X[:, 3] = labels + 7
    before = X.copy()

    class DonorModel:
        calls = 0

        def predict(self, features):
            self.calls += 1
            np.testing.assert_equal(features[:, 2] + 7, features[:, 3])
            return features[:, 2]

    model = DonorModel()
    metric = _rmse if lower else lambda y, pred: -_rmse(y, pred)
    result = c22._grouped_permutation_drop(model, X, labels, info, metric, lower, 0)
    assert result['perm_drop_by_rep'][a] > 0
    assert result['perm_share_by_rep'] == {'x': 0., 'y': 0., a: 1., b: 0.}
    assert result['perm_drop_sd_by_rep'][a] > 0
    assert result['perm_n_predict_calls'] == model.calls == 21
    np.testing.assert_equal(X, before)


def test_unassigned_features_and_inconsistent_counts_fail():
    c22 = _c22()
    model, X, y, info = _setup()
    info.pop('noise_rep')
    with pytest.raises(ValueError, match='held-out matrix'):
        c22._grouped_permutation_drop(model, X, y, info, _rmse, True, 0)
    info['signal_rep']['n_features'] = 10
    with pytest.raises(ValueError, match='signal_rep'):
        c22.rep_feature_blocks(info)


def test_blocks_follow_feature_info_order():
    c22 = _c22()
    _, _, _, fi = _setup()
    assert c22.rep_feature_blocks(fi) == {'signal_rep': (0, 4),
                                          'noise_rep': (4, 10)}
