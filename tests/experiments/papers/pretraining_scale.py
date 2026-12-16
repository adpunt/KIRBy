"""Fit the vector feature scaler on the pretraining split in two bounded passes."""
import numpy as np
from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature

from kirby.scaling import FeatureScaler, binary_feature_mask


def fit(X, train_indices):
    """Match FeatureScaler().fit(X[train_indices].astype('float64')) for finite features.

    Preserve shuffled molecule order through both passes of scikit-learn's
    corrected variance calculation. Start each batch with the previous sum.
    Add each feature's values in the same order as NumPy on the full matrix.
    """
    indices = np.asarray(train_indices)
    if (X.ndim != 2 or not X.shape[1] or indices.ndim != 1
            or indices.dtype.kind not in 'iu' or not len(indices)
            or indices.min() < 0 or indices.max() >= len(X)):
        raise ValueError('Expected a feature matrix and indices of training molecules')
    n, width = len(indices), X.shape[1]
    scaler = FeatureScaler()
    if width == 1:
        # NumPy uses a pairwise sum for one feature.
        column = np.asarray(X[indices], dtype=np.float64)
        if not np.isfinite(column).all():
            raise ValueError('Non-finite pretraining features')
        return scaler.fit(column)

    step = max(1, (16 * 1024**2) // (8 * width))
    work = np.empty((min(n, step) + 1, width), dtype=np.float64)
    binary = np.ones(width, dtype=bool)
    total = np.zeros(width, dtype=np.float64)
    for start in range(0, n, step):
        rows = indices[start:start + step]
        batch = work[:len(rows) + 1]
        batch[0] = total
        batch[1:] = X[rows]
        if not np.isfinite(batch[1:]).all():
            raise ValueError('Non-finite pretraining features')
        binary &= binary_feature_mask(batch[1:])
        total = batch.sum(axis=0)

    mean = total / n
    correction = np.zeros(width, dtype=np.float64)
    squares = np.zeros(width, dtype=np.float64)
    for start in range(0, n, step):
        rows = indices[start:start + step]
        batch = work[:len(rows) + 1]
        batch[0] = correction
        batch[1:] = X[rows]
        batch[1:] -= mean
        correction = batch.sum(axis=0)
        batch[0] = squares
        batch[1:] **= 2
        squares = batch.sum(axis=0)

    scaler.n_features_in_ = width
    scaler.n_samples_seen_ = np.int64(n)
    scaler.var_ = (squares - correction**2 / n) / n
    constant = _is_constant_feature(scaler.var_, mean, scaler.n_samples_seen_)
    scaler.scale_ = _handle_zeros_in_scale(np.sqrt(scaler.var_), copy=False, constant_mask=constant)
    scaler.mean_ = mean
    scaler.binary_mask_ = binary
    scaler.mean_[binary] = 0.
    scaler.scale_[binary] = 1.
    return scaler
