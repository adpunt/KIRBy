"""Crop alignment measurements in the observed pixel's original time order."""
import numpy as np


def feature_names(output):
    if output == 'nearest':
        return ['mismatch', 'offset', 'squared_error']
    return [f'class_{label}_{field}' for label in range(1, 25)
            for field in ('mismatch', 'offset')]


def measurements(x, example, window):
    """Average multiple matches at the same observation before returning 46 values."""
    from aeon.distances import dtw_alignment_path

    path, cost = dtw_alignment_path(x, example, window=window)
    i, j = np.asarray(path, dtype=np.int64).T
    count = np.bincount(i, minlength=len(x))
    if np.any(count == 0):
        raise ValueError('Incomplete DTW path for Crop')
    error = x[i] - example[j]
    values = np.stack([np.bincount(i, weights=a)/count for a in (error, j-i, error**2)], axis=1)
    return cost, values


def aligned(x, examples, output, window):
    a = np.empty((len(x), 46, len(feature_names(output))))
    for i, sample in enumerate(x):
        best = np.inf
        for label, example in enumerate(examples):
            cost, values = measurements(sample, example, window)
            if output == 'nearest':
                if cost < best:
                    a[i], best = values, cost
            else:
                a[i, :, 2*label:2*label+2] = values[:, :2]
    return a
