"""Per-series and per-time-step input: windows, window rules, walk-forward folds.

Per-series input has one label for each whole time series, so one sample is one
series. Per-time-step input has one label at every time step, so one sample is
one entity at one time step (one stock on one day, for example) and that
sample's input is the entity's last N time steps.

What is here:

- `WindowedView`: the per-time-step samples of one panel, held as the panel plus
  the entity and time step of each sample, and gathered in batches. The windows
  are never built all at once.
- the three gap rules of a window -- 'present', 'session_present' and
  'calendar_ffill_bfill' -- copied from framework experiment f41.
- `WalkForwardGroupSplit` and `walk_forward_holdout`: 5 walk-forward folds over
  the ordered periods, with the label-horizon gap, and the same cut for the
  splits inside training.
- `preprocessing_for`, `PerFoldPreprocessing` and `missing_policy_for_model`:
  one dataset's missing-value and scaling rule, fitted on one fold's TRAINING
  samples. `find_best_hybrid` calls it at each fold for both kinds of input, in
  place of `kirby.scaling.FeatureScaler` and the median fill inside
  `_impute_nan`, which take a 2-D matrix only.
- `label_transform_for` and `PerFoldLabelTransform`: the transform Qlib and
  MASTER apply to their own TRAINING labels, per day, in their own code. It has
  no method that touches a held-out label.

Features sit on the last axis of a view, so a view's width is `shape[-1]` and
selecting features is `view[..., idx]`.
"""
from .preprocess import (
    LABEL_RULES,
    LABEL_UNCHANGED,
    MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE,
    MISSING_AS_IS,
    MISSING_FILLED,
    MODELS_READING_MISSING_VALUES,
    PREPROCESSING_RULES,
    QLIB_LABEL_CS_RANK_NORM,
    QLIB_LABEL_CS_ZSCORE,
    QLIB_LABEL_TRANSFORM_DEFAULT,
    QLIB_LABEL_TRANSFORMS,
    LabelRule,
    PerFoldLabelTransform,
    PerFoldPreprocessing,
    PreprocessingRule,
    TrainingLabels,
    TransformedWindowedView,
    clear_stepped_panels,
    label_rule_for,
    label_transform_for,
    missing_policy_for_model,
    preprocessing_for,
    rule_for,
)
from .walk_forward import (
    DEFAULT_N_WALK_FORWARD_FOLDS,
    WalkForwardGroupSplit,
    ordered_periods,
    walk_forward_holdout,
)
from .window_rules import (
    CALENDAR_FFILL_BFILL,
    PRESENT,
    SESSION_PRESENT,
    WINDOW_RULE_NAMES,
    present_cells,
    present_index,
    window_index,
    window_index_calendar_ffill_bfill,
    window_index_present,
    window_index_session_present,
    window_rule,
)
from .windowed_view import (
    DEFAULT_BATCH_BYTES,
    MATERIALISE_WARN_BYTES,
    WindowedView,
)

__all__ = [
    'CALENDAR_FFILL_BFILL',
    'DEFAULT_BATCH_BYTES',
    'DEFAULT_N_WALK_FORWARD_FOLDS',
    'LABEL_RULES',
    'LABEL_UNCHANGED',
    'MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE',
    'MATERIALISE_WARN_BYTES',
    'MISSING_AS_IS',
    'MISSING_FILLED',
    'MODELS_READING_MISSING_VALUES',
    'PREPROCESSING_RULES',
    'PRESENT',
    'QLIB_LABEL_CS_RANK_NORM',
    'QLIB_LABEL_CS_ZSCORE',
    'QLIB_LABEL_TRANSFORM_DEFAULT',
    'QLIB_LABEL_TRANSFORMS',
    'LabelRule',
    'PerFoldLabelTransform',
    'PerFoldPreprocessing',
    'PreprocessingRule',
    'SESSION_PRESENT',
    'TrainingLabels',
    'TransformedWindowedView',
    'WINDOW_RULE_NAMES',
    'WalkForwardGroupSplit',
    'WindowedView',
    'clear_stepped_panels',
    'label_rule_for',
    'label_transform_for',
    'missing_policy_for_model',
    'ordered_periods',
    'preprocessing_for',
    'rule_for',
    'present_cells',
    'present_index',
    'walk_forward_holdout',
    'window_index',
    'window_index_calendar_ffill_bfill',
    'window_index_present',
    'window_index_session_present',
    'window_rule',
]
