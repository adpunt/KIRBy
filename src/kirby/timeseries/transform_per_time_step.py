"""Her per-time-step transformation table, one vector view per row.

With the flag for transformation into vectors on, a per-time-step dataset is a
vector dataset: "Flag on keeps the same samples and the same folds. T->V uses
walk-forward folds and the gap", and "each transformation in her S or T table is
its own vector view of the same samples. Allocation splits the budget across
those views" (brief section 5).

Her table (00_her_documentation_verbatim_2026-12-10.md, lines 60-83), one row
per feature set, with the window and the features per feature of the panel she
recorded:

One row of the table below is one row of hers. Every row but the last two reads
the last N time steps, which is the window the view already holds.

| her row                                  | features per time step | code name          |
|------------------------------------------|------------------------|--------------------|
| quantiles (QUANT)                        | depends on N           | `quant`            |
| tsfresh, all of it                       | about 780              | `tsfresh_all`      |
| TSF set: mean, standard deviation, slope | 3 per measurement      | `tsf_set`          |
| tsfresh, selected features               | about 780 before       | `tsfresh_selected` |
|                                          | selection              |                    |
| catch22                                  | 22                     | `catch22`          |
| Signatures                               | not computed           | `signatures`       |

and two rows that read something else: "lagged targets", "the labels of the last
N time steps", N features, code name `lagged_targets`; and "calendar
variables", "the time step itself", one feature per calendar field, code name
`calendar_variables`.

The four places her table and f41 differ, which brief section 5 settles her way:

- "QUANT on T: quantiles over the whole last-N window only (interval depth 1)",
  where f41 runs aeon's depth of 6;
- "TSF set on T: mean, SD and slope over the last N time steps only (3 per
  feature)", where f41 always computes its seven intervals, 21 per feature;
- "tsfresh selected features: TSFreshRelevant on the comprehensive set, fitted
  inside each fold", where f41 extracted the efficient set;
- "Signatures are included for T", where f41's own per-time-step run never
  computed them. They cannot be computed on any of the six panels: the
  signatures of corporate bonds' 81 features are 686,555,250 features per
  sample, and of MASTER's 221 features 36.6 billion (counted from the formula
  by the chat that mapped f41, and the formula is the same one this file's size
  check reads). So the signatures view is recorded as failed with its size, and
  the run goes on with the other views -- which is what brief section 5 asks
  for, and is not the same thing as cutting it.

The last two rows read something other than the window of features, so each is
built by its own file: `transform_lagged.py` and `transform_calendar.py`.

The code names above are this file's, not hers: she named no code value for a
transformation, and the first six are f41's own names
(`f41_transform_to_vector_scores.py:160`).
"""
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .transform_base import (
    KIND_CATCH22,
    KIND_QUANT,
    KIND_SIGNATURES,
    KIND_TSFRESH_ALL,
    KIND_TSFRESH_SELECTED,
    KIND_TSF_SET,
    TSFRESH_PARAMETERS,
    Transformation,
    VectorView,
    view_n_steps,
)
from .transform_calendar import CALENDAR_VIEW_NAME
from .transform_kernels import tsf_bounds_whole_window
from .transform_lagged import LAGGED_TARGET_VIEW_NAME

__all__ = [
    'PER_TIME_STEP_TRANSFORMATIONS',
    'PER_TIME_STEP_WINDOW_TRANSFORMATIONS',
    'PER_TIME_STEP_TABLE_ROW',
    'QUANT_INTERVAL_DEPTH',
    'QUANT_QUANTILE_DIVISOR',
    'per_time_step_transformation',
    'per_time_step_view_factories',
]

# The six rows that read the window of features, in her order.
PER_TIME_STEP_WINDOW_TRANSFORMATIONS = (
    KIND_QUANT,
    KIND_TSFRESH_ALL,
    KIND_TSF_SET,
    KIND_TSFRESH_SELECTED,
    KIND_CATCH22,
    KIND_SIGNATURES,
)

# Every row of her table, the two label-and-time rows included.
PER_TIME_STEP_TRANSFORMATIONS = PER_TIME_STEP_WINDOW_TRANSFORMATIONS + (
    LAGGED_TARGET_VIEW_NAME, CALENDAR_VIEW_NAME,
)

PER_TIME_STEP_TABLE_ROW: Dict[str, str] = {
    KIND_QUANT: 'quantiles (QUANT)',
    KIND_TSFRESH_ALL: 'tsfresh, all of it',
    KIND_TSF_SET: 'TSF set: mean, standard deviation, slope',
    KIND_TSFRESH_SELECTED: 'tsfresh, selected features',
    KIND_CATCH22: 'catch22',
    KIND_SIGNATURES: 'Signatures',
    LAGGED_TARGET_VIEW_NAME: 'lagged targets',
    CALENDAR_VIEW_NAME: 'calendar variables',
}

# "QUANT on T: quantiles over the whole last-N window only (interval depth 1)".
# Depth 1 is one interval per block, and aeon still builds its four blocks: the
# quantiles of the raw window, of its smoothed first difference, of its second
# difference and of its Fourier amplitudes.
QUANT_INTERVAL_DEPTH = 1
# The quantile divisor is not one of the differences brief section 5 names, so
# it stays at aeon's own value, which is also the first value of her QUANT
# hyperparameter table.
QUANT_QUANTILE_DIVISOR = 4

_TASK_TO_ML_TASK = {
    'classification': 'classification',
    'regression': 'regression',
    None: 'auto',
}


def _ml_task(task_type: Optional[str]) -> str:
    """Which test tsfresh's selection uses.

    aeon's own default is 'auto', which reads the label's dtype. Two of the six
    panels are classification (FI-2010, LOBench) and four are regression, so
    passing the task type removes the chance of class codes stored as floats
    being tested as numbers.
    """
    if task_type not in _TASK_TO_ML_TASK:
        raise ValueError(
            f"task_type is 'classification', 'regression' or None, not "
            f'{task_type!r}')
    return _TASK_TO_ML_TASK[task_type]


def per_time_step_transformation(kind: str, n_steps: int, *,
                                 n_jobs: int = 1,
                                 task_type: Optional[str] = None
                                 ) -> Transformation:
    """One window row of her per-time-step table, with that row's settings."""
    if kind not in PER_TIME_STEP_WINDOW_TRANSFORMATIONS:
        raise ValueError(
            f'{kind!r} is not a window row of her per-time-step table; the rows '
            'are ' + ', '.join(PER_TIME_STEP_WINDOW_TRANSFORMATIONS)
            + ' (the lagged targets are built by '
              'kirby.timeseries.transform_lagged and the calendar variables '
              'by kirby.timeseries.transform_calendar)')
    if kind == KIND_QUANT:
        return Transformation(kind, interval_depth=QUANT_INTERVAL_DEPTH,
                              quantile_divisor=QUANT_QUANTILE_DIVISOR,
                              n_jobs=n_jobs)
    if kind == KIND_TSF_SET:
        # "mean, SD and slope over the last N time steps only (3 per feature)".
        return Transformation(
            kind, tsf_bounds=tsf_bounds_whole_window(int(n_steps)),
            n_jobs=n_jobs)
    if kind in (KIND_TSFRESH_ALL, KIND_TSFRESH_SELECTED):
        return Transformation(kind, tsfresh_parameters=TSFRESH_PARAMETERS,
                              ml_task=_ml_task(task_type), n_jobs=n_jobs)
    return Transformation(kind, n_jobs=n_jobs)


def per_time_step_view_factories(view, *,
                                 max_feature_matrix_gb: Optional[float],
                                 transformations: Optional[Sequence[str]] = None,
                                 n_jobs: int = 1,
                                 task_type: Optional[str] = None,
                                 prepare: Optional[Callable] = None,
                                 feature_names: Optional[Sequence[str]] = None,
                                 dtype=np.float32,
                                 verbose: bool = False
                                 ) -> Dict[str, VectorView]:
    """One `VectorView` per window row of her per-time-step table.

    `view` is the task's `WindowedView` of (samples, N, features), which is what
    `kirby.datasets.per_time_step` returns under `reps['raw']`. Its own N is the
    "last N time steps" every row of her table reads, so nothing here is told
    the window length twice.

    The two rows this does not build are the ones that read a label or a date:
    `kirby.timeseries.transform_lagged.lagged_target_view` and
    `kirby.timeseries.transform_calendar.calendar_view` build those, and the
    caller puts all of them in one dict of views.

    `max_feature_matrix_gb` is f41's size check and has no default: pass a
    number of gigabytes, or None for no limit. The signatures are above any
    sensible limit on all six panels and are recorded as failed with their size.

    `prepare(view, train_idx, val_idx) -> view` is called once per fold before a
    transformation runs; pass the per-fold preprocessing through it. aeon
    refuses a missing value, so QUANT, catch22 and both tsfresh views need a
    filled view -- the kinds are listed in
    `transform_base.KINDS_REFUSING_MISSING_VALUES`.

    ⛔ `transformations` NAMES WINDOW ROWS ONLY -- the six in
    `PER_TIME_STEP_WINDOW_TRANSFORMATIONS`, or None for all six. The lagged
    targets and the calendar variables are rows of her table too, but they read
    a label and a date rather than the window of features, and each is built by
    its own file; `find_best_hybrid.tabular_transformation_views` is the one
    place that assembles all eight and it is what splits a caller's list. A
    whole list passed here raises on the first of those two names.
    """
    kinds = (tuple(PER_TIME_STEP_WINDOW_TRANSFORMATIONS)
             if transformations is None else tuple(transformations))
    n_steps = view_n_steps(view)
    out: Dict[str, VectorView] = {}
    for kind in kinds:
        transformation = per_time_step_transformation(
            kind, n_steps, n_jobs=n_jobs, task_type=task_type)
        out[kind] = VectorView(
            kind, transformation, view,
            max_feature_matrix_gb=max_feature_matrix_gb, dtype=dtype,
            prepare=prepare, feature_names=feature_names, verbose=verbose)
    return out
