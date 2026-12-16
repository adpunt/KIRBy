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

Features sit on the last axis of a view, so a view's width is `shape[-1]` and
selecting features is `view[..., idx]`.
"""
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
    'MATERIALISE_WARN_BYTES',
    'PRESENT',
    'SESSION_PRESENT',
    'WINDOW_RULE_NAMES',
    'WalkForwardGroupSplit',
    'WindowedView',
    'ordered_periods',
    'present_cells',
    'present_index',
    'walk_forward_holdout',
    'window_index',
    'window_index_calendar_ffill_bfill',
    'window_index_present',
    'window_index_session_present',
    'window_rule',
]
