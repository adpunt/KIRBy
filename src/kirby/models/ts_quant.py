"""QUANT, one of the two placeholder per-series models.

Her placeholder pair for per-series input is QUANT and FCN (02 line 215: "I
recommend QUANT + FCN for S and LightGBM + LSTM for T", quoted back by her).
QUANT is aeon's interval-quantile forest: it takes quantiles of each interval
of each measurement and fits extremely randomised trees on them.

The settings are the first value of every row of her per-series hyperparameter
table (00 lines 325-331): 200 trees, 10% of the features per split, interval
depth 6, quantile divisor 4. They are f41's first values too
(`tests/experiments/framework/f41_per_series_model_scores.py:471-478`, with the
constructor at 1153-1157 copied below), so the same numbers reach KIRBy.

Input: aeon's collection estimators take (samples, features, time steps) and
KIRBy's views carry the features on the LAST axis, so this wrapper transposes.
aeon fits the whole collection at once -- it has no partial fit -- so the
transposed array is built batch by batch into one array rather than transposed
in place. On a `kirby.timeseries.WindowedView` the windows are gathered in
batches for the same reason.

aeon refuses NaN ("Data seen by instance of ... has missing values"). Missing
values are filled by the loading and preprocessing step, each dataset from its
own source; nothing is filled here.
"""
from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .ts_common import (INPUT_KIND_PER_SERIES, SEED, ClassCoding,
                        batch_rows_for, channels_first, describe_input,
                        gather_rows)

__all__ = ['QUANT_TREES', 'QUANT_FEATURES_PER_SPLIT', 'QUANT_INTERVAL_DEPTH',
           'QUANT_QUANTILE_DIVISOR', 'TSQuantClassifier', 'TSQuantRegressor',
           'to_aeon_collection']

# Her per-series table's first value in each row (00 lines 325-331).
QUANT_TREES = 200                       # "200 (paper, redux, aeon)"
QUANT_FEATURES_PER_SPLIT = 0.1          # "10% (paper, aeon)"
QUANT_INTERVAL_DEPTH = 6                # "6"
QUANT_QUANTILE_DIVISOR = 4              # "4"

# aeon's own depth cap is int(log2(length)) + 1 per series, so a short window
# gets a shallower tree than the number above without anything here changing:
# on MASTER's 8 time steps the depth is at most 4 (00 line 624).


def to_aeon_collection(X, dtype=np.float64,
                       batch_size: Optional[int] = None,
                       who: str = 'QUANT') -> np.ndarray:
    """A view or array as aeon's (samples, features, time steps).

    Built batch by batch, so the peak is the finished array plus one batch of
    windows rather than two copies of everything. f41 hands the interval
    estimators `.astype(np.float64)`
    (`f41_per_series_model_scores.py:1366`); the dtype here is the same.
    """
    n_samples, n_steps, n_features = describe_input(X, who)
    out = np.empty((n_samples, n_features, n_steps), dtype=dtype)
    rows = batch_rows_for(n_steps, n_features, np.dtype(dtype).itemsize,
                          batch_size)
    for start in range(0, n_samples, rows):
        stop = min(start + rows, n_samples)
        block = gather_rows(X, np.arange(start, stop), dtype)
        out[start:stop] = channels_first(block)
    return out


class _TSQuantBase(BaseEstimator):
    """What the QUANT classifier and regressor share."""

    def __init__(self, n_estimators=QUANT_TREES,
                 max_features=QUANT_FEATURES_PER_SPLIT,
                 interval_depth=QUANT_INTERVAL_DEPTH,
                 quantile_divisor=QUANT_QUANTILE_DIVISOR,
                 random_state=SEED, n_jobs=-1, batch_size=None,
                 input_kind=INPUT_KIND_PER_SERIES):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.interval_depth = interval_depth
        self.quantile_divisor = quantile_divisor
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.batch_size = batch_size
        self.input_kind = input_kind

    def _collection(self, X):
        return to_aeon_collection(X, batch_size=self.batch_size,
                                  who=type(self).__name__)


class TSQuantClassifier(_TSQuantBase, ClassifierMixin):
    """aeon's QUANTClassifier on grid input, with her table's settings.

    The constructor copies f41's, which is her table's first value in each row:

        et = ExtraTreesClassifier(n_estimators=200, max_features=0.1,
                                  criterion='entropy', random_state=42,
                                  n_jobs=NCPU)
        QUANTClassifier(interval_depth=6, quantile_divisor=4, estimator=et,
                        random_state=42)
    """

    def fit(self, X, y, groups=None, sample_weight=None):
        from aeon.classification.interval_based import QUANTClassifier
        from sklearn.ensemble import ExtraTreesClassifier

        if sample_weight is not None:
            raise ValueError(
                'TSQuantClassifier.fit was given sample_weight; aeon\'s '
                'QUANTClassifier takes none, so the weights would be dropped '
                'silently')
        self.coding_ = ClassCoding(y)
        estimator = ExtraTreesClassifier(
            n_estimators=self.n_estimators, max_features=self.max_features,
            criterion='entropy', random_state=self.random_state,
            n_jobs=self.n_jobs)
        self.model_ = QUANTClassifier(
            interval_depth=self.interval_depth,
            quantile_divisor=self.quantile_divisor,
            estimator=estimator, random_state=self.random_state)
        self.model_.fit(self._collection(X),
                        self.coding_.encode(y))
        self.classes_ = self.coding_.classes_
        return self

    def predict(self, X):
        codes = np.asarray(self.model_.predict(self._collection(X)))
        return self.coding_.decode(codes)

    def predict_proba(self, X):
        """Probabilities in `classes_` order.

        The fit was given 0..K-1, so aeon's own `classes_` is 0..K-1 in order
        and its columns already line up with `classes_` here.
        """
        return np.asarray(self.model_.predict_proba(self._collection(X)))


class TSQuantRegressor(_TSQuantBase, RegressorMixin):
    """aeon's QUANTRegressor on grid input, with her table's settings.

    f41's regressor constructor (`f41_per_time_step_model_scores.py:1864-1868`)
    is the classifier's without `criterion='entropy'`, which
    `ExtraTreesRegressor` does not take.
    """

    def fit(self, X, y, groups=None, sample_weight=None):
        from aeon.regression.interval_based import QUANTRegressor
        from sklearn.ensemble import ExtraTreesRegressor

        if sample_weight is not None:
            raise ValueError(
                'TSQuantRegressor.fit was given sample_weight; aeon\'s '
                'QUANTRegressor takes none, so the weights would be dropped '
                'silently')
        estimator = ExtraTreesRegressor(
            n_estimators=self.n_estimators, max_features=self.max_features,
            random_state=self.random_state, n_jobs=self.n_jobs)
        self.model_ = QUANTRegressor(
            interval_depth=self.interval_depth,
            quantile_divisor=self.quantile_divisor,
            estimator=estimator, random_state=self.random_state)
        self.model_.fit(self._collection(X),
                        np.asarray(y, dtype=np.float64).ravel())
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(self._collection(X)),
                          dtype=np.float64)
