"""Calendar variables: where a per-time-step sample sits in the calendar.

Her per-time-step transformation table holds a row "calendar variables", "the
time step itself", "one per calendar field (for example weekday, month)". Brief
section 5:

    Calendar variables (T, flag on only): weekday, day of month, month,
    quarter, day of year, week. No year. None for FI-2010.

and

    Lagged targets and calendar variables are listed in her T transformation
    table, so each is its own vector view with the flag on. Neither is added to
    the T input with the flag off.

The six fields are f41's `DATE_VARS`
(`tests/experiments/framework/f41_transform_to_vector_scores.py:190`, read in
the working tree on 2026-12-16) and the arithmetic is f41's `calendar_features`
(lines 513-525). The f41 scripts are not edited. f41 holds a seventh field
nowhere: neither f41 nor this file computes the year, which is her decision.

Two panels have no six-field calendar:

- FI-2010 has none at all, which is her decision and f41's: its time stamps are
  slot numbers inside a day, not clock times.
- LOBench stores seconds counted from midnight of relative trading day 1, so it
  has no date and none of the six fields can be computed from it. f41 gives
  LOBench one variable instead, the seconds since midnight, which is not one of
  the six her table names. This file computes neither: asked for LOBench's
  calendar view it raises, with that reason, and the run goes on with the other
  views.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .transform_base import (
    TransformationNotAvailable,
    feature_matrix_gigabytes,
)

__all__ = [
    'CALENDAR_VIEW_NAME',
    'DATE_VARIABLES',
    'CALENDAR_DATE_FIELDS',
    'CALENDAR_NO_DATES',
    'CALENDAR_NONE',
    'CALENDAR_BY_PANEL',
    'NO_CALENDAR_REASON',
    'CalendarView',
    'calendar_support',
    'calendar_variables',
    'calendar_view',
]

CALENDAR_VIEW_NAME = 'calendar_variables'

# Her six fields, in f41's order. No year.
DATE_VARIABLES: Tuple[str, ...] = (
    'weekday', 'day_of_month', 'month', 'quarter', 'day_of_year', 'iso_week',
)

CALENDAR_DATE_FIELDS = 'date_fields'   # the six fields can be computed
CALENDAR_NO_DATES = 'no_dates'         # the stored time axis holds no date
CALENDAR_NONE = 'none'                 # she gives this panel no calendar view

CALENDAR_BY_PANEL: Dict[str, str] = {
    'qlib_csi300_alpha158': CALENDAR_DATE_FIELDS,
    'master_last_day': CALENDAR_DATE_FIELDS,
    'corporate_bonds': CALENDAR_DATE_FIELDS,
    'option_panel': CALENDAR_DATE_FIELDS,
    'lobench': CALENDAR_NO_DATES,
    'fi2010': CALENDAR_NONE,
}

NO_CALENDAR_REASON: Dict[str, str] = {
    # f41's own reason, copied (f41_transform_to_vector_scores.py:186-189).
    'fi2010': ('time stamps are slot numbers within a day, not clock times '
               '(meta.json time_layout: "the source has no timestamps"); the '
               'day-to-date map is assumed, not given per day (meta.json '
               'dates_note)'),
    'lobench': ('the stored time axis holds seconds counted from midnight of '
                'relative trading day 1, so there is no date and none of the '
                'six calendar fields can be computed; f41 gives this panel the '
                'seconds since midnight instead, which her table does not '
                'name'),
}


def calendar_support(panel: str) -> Tuple[str, Optional[str]]:
    """Whether one panel has the six calendar fields, and why not.

    Returns `('date_fields', None)`, `('no_dates', reason)` or
    `('none', reason)`.
    """
    if panel not in CALENDAR_BY_PANEL:
        raise KeyError(
            f'{panel!r} is not one of the six per-time-step panels: '
            + ', '.join(CALENDAR_BY_PANEL))
    support = CALENDAR_BY_PANEL[panel]
    if support == CALENDAR_DATE_FIELDS:
        return support, None
    return support, NO_CALENDAR_REASON[panel]


def _fields_of_dates(dates) -> np.ndarray:
    """The six fields of an array of dates, as (dates, 6).

    Copied from `calendar_features`
    (`f41_transform_to_vector_scores.py:520-525`).
    """
    import pandas as pd
    d = pd.to_datetime(np.asarray(dates).astype(str))
    iso = d.isocalendar()
    F = np.stack([d.weekday, d.day, d.month, d.quarter, d.dayofyear,
                  np.asarray(iso['week'], dtype=np.int64)], 1)
    return F.astype(np.float64)


def calendar_variables(time_of_time_step, time_step) -> np.ndarray:
    """(samples, 6): each sample's six calendar fields.

    `time_of_time_step` is the panel's own time axis, one date per time step.
    `time_step` is the time step of each sample.

    The fields are computed once for each time step the samples use and then
    read off, rather than once per sample: the numbers are the same either way,
    and MASTER has 3,649 time steps against 1,056,888 samples.
    """
    time_of_time_step = np.asarray(time_of_time_step)
    time_step = np.asarray(time_step, dtype=np.int64)
    if time_step.size == 0:
        return np.zeros((0, len(DATE_VARIABLES)), dtype=np.float64)
    used, back = np.unique(time_step, return_inverse=True)
    return _fields_of_dates(time_of_time_step[used])[back]


class CalendarView:
    """One task's calendar variables, as a per-fold factory.

    Calling it is the hybrid search's per-fold hook:
    `factory(train_idx, val_idx, train_labels)` gives back
    `(train features, held-out features)`. Nothing here reads a label, so the
    numbers do not depend on the fold.
    """

    def __init__(self, *, time_of_time_step, time_step,
                 name: str = CALENDAR_VIEW_NAME,
                 panel: Optional[str] = None,
                 dtype=np.float32,
                 max_feature_matrix_gb: Optional[float] = None):
        self.name = str(name)
        self.kind = CALENDAR_VIEW_NAME
        self.panel = panel
        self.time_of_time_step = np.asarray(time_of_time_step)
        self.time_step = np.asarray(time_step, dtype=np.int64)
        self.dtype = np.dtype(dtype)
        self.max_feature_matrix_gb = (None if max_feature_matrix_gb is None
                                      else float(max_feature_matrix_gb))
        self.notes: Dict[str, object] = {}
        self.reads_labels = False
        self._whole: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        return (f'CalendarView(name={self.name!r}, panel={self.panel!r}, '
                f'samples={self.time_step.shape[0]}, '
                f'fields={len(DATE_VARIABLES)})')

    def settings(self) -> dict:
        return {'view': self.name, 'transformation': self.kind,
                'fields': list(DATE_VARIABLES), 'year': False}

    def n_features_expected(self) -> int:
        return len(DATE_VARIABLES)

    def check_size(self, n_samples: Optional[int] = None) -> Tuple[int, float]:
        if n_samples is None:
            n_samples = int(self.time_step.shape[0])
        n_features = len(DATE_VARIABLES)
        gigabytes = feature_matrix_gigabytes(n_features, n_samples)
        self.notes['n_features_expected'] = n_features
        self.notes['feature_matrix_gb_float64'] = gigabytes
        return n_features, gigabytes

    def whole(self) -> np.ndarray:
        if self._whole is None:
            self._whole = np.ascontiguousarray(
                calendar_variables(self.time_of_time_step, self.time_step),
                dtype=self.dtype)
        return self._whole

    def __call__(self, train_idx, val_idx, train_labels=None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        self.check_size(int(train_idx.shape[0] + val_idx.shape[0]))
        whole = self.whole()
        return whole[train_idx], whole[val_idx]

    def feature_names(self, n_features: Optional[int] = None) -> List[str]:
        return list(DATE_VARIABLES)


def calendar_view(*, panel: str, time_of_time_step, time_step,
                  name: str = CALENDAR_VIEW_NAME,
                  max_feature_matrix_gb: Optional[float] = None,
                  dtype=np.float32) -> CalendarView:
    """A `CalendarView` for one panel, or a refusal that says why there is none.

    Raises `TransformationNotAvailable` for FI-2010, which she gives no calendar
    view, and for LOBench, whose stored time axis holds no date. The per-fold
    hook records the refusal with its reason and the run goes on with the other
    views.
    """
    support, reason = calendar_support(panel)
    if support != CALENDAR_DATE_FIELDS:
        raise TransformationNotAvailable(
            f'{name}: {panel} has no calendar view -- {reason}',
            view_name=name, kind=CALENDAR_VIEW_NAME, reason=support,
            n_features=0, gigabytes=0.0)
    if time_of_time_step is None:
        raise TransformationNotAvailable(
            f'{name}: {panel} has the six calendar fields, but the panel\'s own '
            f'time axis was not given, so none of them can be computed',
            view_name=name, kind=CALENDAR_VIEW_NAME, reason='no_time_axis',
            n_features=0, gigabytes=0.0)
    return CalendarView(time_of_time_step=time_of_time_step,
                        time_step=time_step, name=name, panel=panel,
                        dtype=dtype,
                        max_feature_matrix_gb=max_feature_matrix_gb)


def panels_with_calendar_variables() -> Sequence[str]:
    """The panels whose six calendar fields can be computed."""
    return tuple(p for p, s in CALENDAR_BY_PANEL.items()
                 if s == CALENDAR_DATE_FIELDS)
