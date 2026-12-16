"""LightGBM on per-time-step input, the other placeholder of that pair.

Her placeholder pair for per-time-step input is LightGBM and LSTM (02 line
215). What this model is given is the brief's section 6: "LightGBM on T, as
downstream model and internal evaluator, gets the features at the sample's own
time step, the last step of its window (as Qlib's LightGBM and f41's fit_tree
do)." So a `kirby.timeseries.WindowedView` is read through `last_step()`, which
takes the panel cell of each sample and gathers no window at all: on FI-2010
the windows are 21.15 GiB and the own-time-step matrix is 0.21 GiB.

The settings are her per-time-step table (00 lines 487-495), which gives one
value per row: learning rate 0.2, max depth 8, 210 leaves, feature fraction
0.8879, sample fraction 0.8789, L1 205.6999, L2 580.9768, at most 1,000 rounds
stopping after 50 without gain. They are Qlib's Alpha158 LightGBM settings, and
they go through `lightgbm.train` exactly as f41's `fit_tree` sends them
(`tests/experiments/framework/f41_per_time_step_model_scores.py:1570-1594`).

This is NOT KIRBy's vector `lightgbm`, which is 100 trees at LightGBM's own
defaults. The two carry different settings, so this one has its own name; a
shared name would file both under one cache key and the settings would differ
silently.

Two properties of the source, kept as the source has them:
- the sample fraction has no effect, because no `bagging_freq` is set and
  LightGBM's default of 0 turns row sampling off. Qlib's configuration has the
  same property.
- an L1 of 205.6999 on labels as small as a daily return can stop every split
  and leave a constant prediction. Qlib trains on day-wise z-scored labels and
  f41 fits the raw ones; `rounds_run_` and `n_trees_` are recorded so a smoke
  run can see it.

Where the validation set comes from: f41 uses the source's published validation
set, which never reaches KIRBy's folds. Her decision of 2026-12-14 on the
splits inside training is "yes walk forward", so early stopping reads the last
share of the ordered periods with the label-horizon gap -- the same carve the
LSTM and the vector DNN take on this kind of input. With no `groups` the carve
falls back to the last share of the samples in their stored order.
"""
from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .ts_common import (INPUT_KIND_PER_TIME_STEP, SEED, ClassCoding,
                        last_step_matrix, validation_rows)

__all__ = ['LIGHTGBM_LEARNING_RATE', 'LIGHTGBM_MAX_DEPTH',
           'LIGHTGBM_NUM_LEAVES', 'LIGHTGBM_FEATURE_FRACTION',
           'LIGHTGBM_SAMPLE_FRACTION', 'LIGHTGBM_L1', 'LIGHTGBM_L2',
           'LIGHTGBM_ROUNDS', 'LIGHTGBM_EARLY_STOPPING_ROUNDS',
           'LIGHTGBM_VALIDATION_SPLIT',
           'LightGBMPerTimeStepClassifier', 'LightGBMPerTimeStepRegressor']

# Her per-time-step table (00 lines 487-495). One value per row.
LIGHTGBM_LEARNING_RATE = 0.2            # "0.2 (Q)"
LIGHTGBM_MAX_DEPTH = 8                  # "8, 210 (Q)"
LIGHTGBM_NUM_LEAVES = 210               # the same row
LIGHTGBM_FEATURE_FRACTION = 0.8879      # "0.8879, 0.8789 (Q)"
LIGHTGBM_SAMPLE_FRACTION = 0.8789       # the same row
# Her table prints "205.7, 581.0 (Q)" (00 line 493), and brief line 126 says
# "Settings come from her hyperparameter tables in 00", so these are the table's
# own numbers. f41 carries Qlib's full 205.6999 and 580.9768; a LightGBM L1 and
# L2 penalty moves a score, so the two cannot both be used and the table wins.
LIGHTGBM_L1 = 205.7                     # "205.7, 581.0 (Q)"
LIGHTGBM_L2 = 581.0                     # the same row
LIGHTGBM_ROUNDS = 1000                  # "1,000, stop after 50 without gain (Q)"
LIGHTGBM_EARLY_STOPPING_ROUNDS = 50     # the same row
# The share of the ordered periods early stopping reads, the same share every
# model in this package carves.
LIGHTGBM_VALIDATION_SPLIT = 0.2


def _threads() -> int:
    """KIRBy's thread count for every LightGBM fit.

    `hybrid.lgbm_n_jobs` exists because a multi-threaded LightGBM fit after
    torch has started on macOS segfaults the process. f41 passes
    `num_threads=0`; inside KIRBy one process runs both, so this one has to
    agree with the rest of the package. Imported here, not at module level,
    because `kirby.hybrid` imports this package.
    """
    from kirby.hybrid import lgbm_n_jobs
    return int(lgbm_n_jobs())


class _LightGBMPerTimeStepBase(BaseEstimator):
    """What the per-time-step LightGBM classifier and regressor share."""

    def __init__(self, learning_rate=LIGHTGBM_LEARNING_RATE,
                 max_depth=LIGHTGBM_MAX_DEPTH,
                 num_leaves=LIGHTGBM_NUM_LEAVES,
                 feature_fraction=LIGHTGBM_FEATURE_FRACTION,
                 sample_fraction=LIGHTGBM_SAMPLE_FRACTION,
                 reg_alpha=LIGHTGBM_L1, reg_lambda=LIGHTGBM_L2,
                 n_rounds=LIGHTGBM_ROUNDS,
                 early_stopping_rounds=LIGHTGBM_EARLY_STOPPING_ROUNDS,
                 validation_split=LIGHTGBM_VALIDATION_SPLIT,
                 random_state=SEED, n_jobs=None, read_batch_size=None,
                 input_kind=INPUT_KIND_PER_TIME_STEP, label_horizon=None):
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.feature_fraction = feature_fraction
        self.sample_fraction = sample_fraction
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.n_rounds = n_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_split = validation_split
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.read_batch_size = read_batch_size
        self.input_kind = input_kind
        self.label_horizon = label_horizon

    # ---- the input ----

    def own_time_step(self, X, rows=None) -> np.ndarray:
        """The features at each sample's own time step, (samples, features).

        The one place this model reads its input. On a `WindowedView` this is
        `last_step()`, so no window is ever gathered.
        """
        return last_step_matrix(X, rows, dtype=np.float32,
                                batch_size=self.read_batch_size)

    def _params(self, objective: str, n_classes: Optional[int]) -> dict:
        params = dict(objective=objective,
                      learning_rate=self.learning_rate,
                      max_depth=self.max_depth,
                      num_leaves=self.num_leaves,
                      colsample_bytree=self.feature_fraction,
                      subsample=self.sample_fraction,
                      lambda_l1=self.reg_alpha,
                      lambda_l2=self.reg_lambda,
                      verbosity=-1,
                      seed=self.random_state,
                      num_threads=_threads() if self.n_jobs is None
                      else int(self.n_jobs))
        if n_classes is not None:
            params['num_class'] = int(n_classes)
        return params

    def _carve(self, n_samples: int, groups):
        return validation_rows(n_samples, groups,
                               input_kind=self.input_kind,
                               label_horizon=self.label_horizon,
                               validation_split=self.validation_split,
                               who=type(self).__name__,
                               random_state=self.random_state)

    def _train(self, X, y_coded, groups, objective: str,
               n_classes: Optional[int], sample_weight=None):
        n_samples = int(np.asarray(y_coded).shape[0])
        # The carve first, so a fit with no label horizon is refused before
        # lightgbm is asked for.
        train_idx, holdout_idx = self._carve(n_samples, groups)

        import lightgbm as lgb

        weight = None if sample_weight is None else np.asarray(
            sample_weight, dtype=np.float64)[train_idx]
        train_set = lgb.Dataset(self.own_time_step(X, train_idx),
                                label=y_coded[train_idx], weight=weight)
        valid_sets, callbacks = [train_set], []
        if len(holdout_idx):
            valid_sets.append(lgb.Dataset(
                self.own_time_step(X, holdout_idx),
                label=y_coded[holdout_idx], reference=train_set,
                weight=None if sample_weight is None else np.asarray(
                    sample_weight, dtype=np.float64)[holdout_idx]))
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds,
                                                verbose=False))
        booster = lgb.train(self._params(objective, n_classes), train_set,
                            num_boost_round=self.n_rounds,
                            valid_sets=valid_sets, callbacks=callbacks)
        self.model_ = booster
        self.rounds_run_ = int(booster.current_iteration())
        self.best_iteration_ = int(booster.best_iteration
                                   or booster.current_iteration())
        self.n_trees_ = int(booster.num_trees())
        self.n_fit_ = int(len(train_idx))
        self.n_validation_ = int(len(holdout_idx))
        return self

    def _raw_predict(self, X) -> np.ndarray:
        # num_threads AGAIN, for the prediction. lightgbm reads it from the
        # booster's stored parameters for a fit and from the call for a
        # prediction, so a booster trained on one thread still predicts on all
        # of them. Measured 2026-12-16 on this machine: with torch imported into
        # the process, a 400-sample fit on the corporate bonds at one thread
        # returned, and `predict` on the same matrix ended the process with
        # signal 11 (the two OpenMP runtimes of hybrid.lgbm_n_jobs's note).
        return np.asarray(self.model_.predict(
            self.own_time_step(X),
            num_iteration=self.model_.best_iteration or None,
            num_threads=_threads() if self.n_jobs is None
            else int(self.n_jobs)))


class LightGBMPerTimeStepClassifier(_LightGBMPerTimeStepBase, ClassifierMixin):
    """LightGBM's `multiclass` objective on the own-time-step features."""

    def fit(self, X, y, groups=None, sample_weight=None):
        self.coding_ = ClassCoding(y)
        self.classes_ = self.coding_.classes_
        return self._train(X, self.coding_.encode(y), groups, 'multiclass',
                           self.coding_.n_classes, sample_weight)

    def predict_proba(self, X):
        proba = self._raw_predict(X)
        if proba.ndim == 1:                    # one class column, never here
            proba = np.stack([1.0 - proba, proba], axis=1)
        return proba

    def predict(self, X):
        return self.coding_.decode(np.argmax(self.predict_proba(X), axis=1))


class LightGBMPerTimeStepRegressor(_LightGBMPerTimeStepBase, RegressorMixin):
    """LightGBM's `mse` objective on the own-time-step features."""

    def fit(self, X, y, groups=None, sample_weight=None):
        y = np.asarray(y, dtype=np.float64).ravel()
        return self._train(X, y, groups, 'mse', None, sample_weight)

    def predict(self, X):
        return np.asarray(self._raw_predict(X), dtype=np.float64).reshape(-1)
