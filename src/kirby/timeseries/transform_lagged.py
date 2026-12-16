"""Lagged targets: a per-time-step sample's own earlier labels, as one view.

Her per-time-step transformation table holds a row "lagged targets", "the labels
of the last N time steps", N features per time step. Brief section 5:

    Lagged targets (T, flag on only): only labels whose known time is strictly
    before t. For bonds that is the label from two months back or earlier, as
    she approved ("that sounds good"). Use f41's LABEL_RULES for each dataset's
    known time, with the comparison changed to strictly before t.

and

    Lagged targets and calendar variables are listed in her T transformation
    table, so each is its own vector view with the flag on. Neither is added to
    the T input with the flag off.

and

    Label-reading transformations (tsfresh selected features, lagged targets)
    are computed inside each fold (per-fold hook: 03 section 7).

What "known time" is
--------------------
A label is not readable at the time step it belongs to. The label of corporate
bonds at month t is the firm's return during month t+1, so it is known at the
end of month t+1; Qlib's label at day t reads the close of day t+2. f41 wrote
one rule per dataset for that delay (`LABEL_RULES`,
`tests/experiments/framework/f41_transform_to_vector_scores.py:166-190`, read
in the working tree on 2026-12-16) and this file copies them. The f41 scripts
are not edited.

The one change from f41 is the comparison. f41 takes the labels whose known
time is at or before the sample's own time step (`side='right'`); here it is
strictly before (`side='left'`), which is her decision. On corporate bonds, a
sample at month t therefore starts from the label of month t - 2: the label of
month t - 1 becomes known at the end of month t, which is not strictly before
t.

Nothing in this file reads a held-out label through the hole that matters: a
training sample's lags are labels known strictly before that sample's own time
step, which under walk-forward folds are labels of its own period or earlier,
and the label-horizon gap already drops the training samples whose own label
reaches into the test period.
"""
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .transform_base import TransformationFailed, feature_matrix_gigabytes

__all__ = [
    'COORDINATE_RANK',
    'COORDINATE_GRID',
    'COORDINATE_DATES',
    'HORIZON_FROM_SOURCE_META',
    'LABEL_RULES',
    'LABEL_RULE_TEXT',
    'LAGGED_TARGET_VIEW_NAME',
    'LaggedTargetView',
    'label_rule_for',
    'known_time_of_labels',
    'query_coordinate',
    'lagged_target_matrix',
]

LAGGED_TARGET_VIEW_NAME = 'lagged_targets'

# Which coordinate the delay is counted in.
# 'rank': positions in the entity's own stream of present states.
# 'grid': time steps of the panel.
# 'dates': the first time step whose start date is at or after the label's end
#          date, which is the option panel's rule.
COORDINATE_RANK = 'rank'
COORDINATE_GRID = 'grid'
COORDINATE_DATES = 'dates'

# FI-2010's delay is the task's own horizon in snapshots (1, 2, 3, 5 or 10),
# which f41 reads from the source's meta.json. The brief makes each horizon its
# own dataset entry, so the horizon is passed in.
HORIZON_FROM_SOURCE_META = 'meta horizon_samples'

# Copied from `f41_transform_to_vector_scores.py:166-182`.
LABEL_RULES: Dict[str, Tuple[str, object]] = {
    'fi2010': (COORDINATE_RANK, HORIZON_FROM_SOURCE_META),
    'lobench': (COORDINATE_RANK, 5),
    'qlib_csi300_alpha158': (COORDINATE_GRID, 2),
    'master_last_day': (COORDINATE_GRID, 5),
    'corporate_bonds': (COORDINATE_GRID, 1),
    'option_panel': (COORDINATE_DATES, None),
}
LABEL_RULE_TEXT: Dict[str, str] = {
    'fi2010': ('label at sample t known horizon_samples samples later in the '
               'same stock stream'),
    'lobench': ('label known 5 present states later in the same asset stream '
                '(mean of next 5 states)'),
    'qlib_csi300_alpha158': ('label = close(t+2)/close(t+1)-1, known 2 trading '
                             'days later'),
    'master_last_day': ('label = close(t+5)/close(t+1)-1, known 5 trading days '
                        'later'),
    'corporate_bonds': 'label = next-month return, known 1 month later',
    'option_panel': ('label known at the first time step whose start date >= '
                     'the label end date (time_end.npy)'),
}

_BIG = np.int64(1) << 40


def label_rule_for(panel: str, *, horizon: Optional[int] = None
                   ) -> Tuple[str, int, str]:
    """f41's rule for one panel, with the horizon this entry needs.

    Returns `(coordinate, horizon, text)`.

    `horizon` is required where f41's own value does not name a number: FI-2010,
    where it is the task's horizon in snapshots. It also overrides the stored
    number, which is what MASTER's four entries need -- f41 holds the 5-day
    label alone and the brief makes 2, 5, 7 and 10 days four dataset entries.
    The option panel counts no horizon: its delay comes from the label's own end
    date.
    """
    if panel not in LABEL_RULES:
        raise KeyError(
            f'{panel!r} has no label rule; f41 wrote one for each of '
            + ', '.join(LABEL_RULES))
    coordinate, stored = LABEL_RULES[panel]
    if coordinate == COORDINATE_DATES:
        if horizon is not None:
            raise ValueError(
                f'{panel}: the delay comes from the label\'s end date, so there '
                f'is no horizon to pass')
        return coordinate, 0, LABEL_RULE_TEXT[panel]
    if horizon is None:
        if stored == HORIZON_FROM_SOURCE_META:
            raise ValueError(
                f'{panel}: the delay is the task\'s own horizon in snapshots, '
                f'which f41 reads from the source\'s meta.json; pass it')
        horizon = int(stored)
    return coordinate, int(horizon), LABEL_RULE_TEXT[panel]


def known_time_of_labels(coordinate: str, horizon: int,
                         entity: np.ndarray, time_step: np.ndarray, *,
                         rank: Optional[np.ndarray] = None,
                         time_begin=None, time_end=None) -> np.ndarray:
    """When each label became known, in that rule's own coordinate.

    Ported from `lagged_targets`
    (`f41_transform_to_vector_scores.py:481-497`).
    """
    if coordinate == COORDINATE_RANK:
        if rank is None:
            raise ValueError(
                'the rank rule counts positions in the entity\'s own stream of '
                'present states, so it needs the rank array from '
                'kirby.timeseries.present_index')
        return np.asarray(rank)[entity, time_step] + int(horizon)
    if coordinate == COORDINATE_GRID:
        return np.asarray(time_step, dtype=np.int64) + int(horizon)
    if coordinate == COORDINATE_DATES:
        if time_begin is None or time_end is None:
            raise ValueError(
                'the date rule needs the start date of every time step and the '
                'end date of every label')
        begin = np.asarray(time_begin).astype('datetime64[D]')
        end = np.asarray(time_end).astype('datetime64[D]')
        return np.searchsorted(begin, end[np.asarray(time_step)], side='left')
    raise ValueError(f'{coordinate!r} is not one of f41\'s three coordinates')


def query_coordinate(coordinate: str, entity: np.ndarray,
                     time_step: np.ndarray, *,
                     rank: Optional[np.ndarray] = None) -> np.ndarray:
    """A sample's own time, in the same coordinate as the known times."""
    if coordinate == COORDINATE_RANK:
        if rank is None:
            raise ValueError('the rank rule needs the rank array')
        return np.asarray(rank)[entity, time_step]
    return np.asarray(time_step, dtype=np.int64)


def lagged_target_matrix(*,
                         labelled_entity: np.ndarray,
                         labelled_time_step: np.ndarray,
                         labelled_value: np.ndarray,
                         query_entity: np.ndarray,
                         query_time_step: np.ndarray,
                         n_lags: int,
                         coordinate: str,
                         horizon: int,
                         n_entities: int,
                         rank: Optional[np.ndarray] = None,
                         time_begin=None,
                         time_end=None) -> np.ndarray:
    """(query samples, n_lags): the most recent labels known strictly before t.

    Newest first, and a missing value where the entity has fewer than `n_lags`
    of them. `labelled_*` are every labelled cell of the panel, which is what
    f41 passes (`Panel.labels(j)`); a label of a sample that was dropped for
    want of a full window was still known, so it still counts.

    Ported from `lagged_targets`
    (`f41_transform_to_vector_scores.py:476-510`). The one change: the search
    for each query time uses `side='left'`, so a label counts only where its
    known time is strictly before the sample's own time.
    """
    n_lags = int(n_lags)
    if n_lags < 1:
        raise ValueError(f'n_lags must be 1 or more, not {n_lags}')
    entity = np.asarray(labelled_entity, dtype=np.int64)
    time_step = np.asarray(labelled_time_step, dtype=np.int64)
    value = np.asarray(labelled_value)
    if not (entity.shape == time_step.shape == value.shape):
        raise ValueError(
            f'the labelled cells hold {entity.shape[0]} entities, '
            f'{time_step.shape[0]} time steps and {value.shape[0]} labels')
    order = np.lexsort((time_step, entity))
    entity, time_step = entity[order], time_step[order]
    value = value[order].astype(np.float64)

    known = known_time_of_labels(coordinate, horizon, entity, time_step,
                                 rank=rank, time_begin=time_begin,
                                 time_end=time_end)
    query_entity = np.asarray(query_entity, dtype=np.int64)
    query_time_step = np.asarray(query_time_step, dtype=np.int64)
    query = query_coordinate(coordinate, query_entity, query_time_step,
                             rank=rank)

    keys = entity * _BIG + np.asarray(known, np.int64)
    # Within one entity a label's known time rises with its time step, so the
    # keys are sorted. f41 asserts the same thing; an assertion disappears
    # under python -O, so this raises instead.
    if keys.shape[0] > 1 and np.any(np.diff(keys) < 0):
        raise ValueError(
            'the known times of the labels are not sorted inside an entity, so '
            'the search for a sample\'s earlier labels would be wrong')
    start = np.searchsorted(entity, np.arange(int(n_entities)), side='left')
    cut = np.searchsorted(keys, query_entity * _BIG
                          + np.asarray(query, np.int64), side='left')
    out = np.full((query_entity.shape[0], n_lags), np.nan)
    for i in range(1, n_lags + 1):
        pos = cut - i
        ok = pos >= start[query_entity]
        out[ok, i - 1] = value[pos[ok]]
    return out


class LaggedTargetView:
    """The lagged targets of one per-time-step task, as a per-fold factory.

    Calling it is the hybrid search's per-fold hook:
    `factory(train_idx, val_idx, train_labels)` gives back
    `(train features, held-out features)`. Both are computed inside the fold,
    as brief section 5 asks. The numbers do not depend on the fold -- the rule
    reads a label's own known time, not the fold's -- so a training row's lags
    are the same in every fold it appears in.

    Arguments
    ---------
    n_lags : N, the look-back window of this dataset. Brief section 3: "The
        same N sets the 'last N time steps' transformations and the number of
        lagged targets."
    labelled_* : every labelled cell of the panel.
    query_entity, query_time_step : the entity and time step of each sample, in
        the order the samples sit in.
    coordinate, horizon : from `label_rule_for`.
    """

    def __init__(self, *, n_lags: int, coordinate: str, horizon: int,
                 n_entities: int,
                 labelled_entity: np.ndarray,
                 labelled_time_step: np.ndarray,
                 labelled_value: np.ndarray,
                 query_entity: np.ndarray,
                 query_time_step: np.ndarray,
                 rank: Optional[np.ndarray] = None,
                 time_begin=None,
                 time_end=None,
                 rule_text: str = '',
                 name: str = LAGGED_TARGET_VIEW_NAME,
                 dtype=np.float32,
                 max_feature_matrix_gb: Optional[float] = None):
        self.name = str(name)
        self.kind = LAGGED_TARGET_VIEW_NAME
        self.n_lags = int(n_lags)
        self.coordinate = coordinate
        self.horizon = int(horizon)
        self.n_entities = int(n_entities)
        self.labelled_entity = np.asarray(labelled_entity, dtype=np.int64)
        self.labelled_time_step = np.asarray(labelled_time_step, dtype=np.int64)
        self.labelled_value = np.asarray(labelled_value)
        self.query_entity = np.asarray(query_entity, dtype=np.int64)
        self.query_time_step = np.asarray(query_time_step, dtype=np.int64)
        self.rank = rank
        self.time_begin = time_begin
        self.time_end = time_end
        self.rule_text = rule_text
        self.dtype = np.dtype(dtype)
        self.max_feature_matrix_gb = (None if max_feature_matrix_gb is None
                                      else float(max_feature_matrix_gb))
        self.notes: Dict[str, object] = {}
        self.reads_labels = True

    def __repr__(self) -> str:
        return (f'LaggedTargetView(name={self.name!r}, n_lags={self.n_lags}, '
                f'coordinate={self.coordinate!r}, horizon={self.horizon}, '
                f'samples={self.query_entity.shape[0]})')

    def settings(self) -> dict:
        return {
            'view': self.name,
            'transformation': self.kind,
            'n_lags': self.n_lags,
            'coordinate': self.coordinate,
            'horizon': self.horizon,
            'known_strictly_before_t': True,
            'rule': self.rule_text,
        }

    def n_features_expected(self) -> int:
        return self.n_lags

    def check_size(self, n_samples: Optional[int] = None) -> Tuple[int, float]:
        if n_samples is None:
            n_samples = int(self.query_entity.shape[0])
        gigabytes = feature_matrix_gigabytes(self.n_lags, n_samples)
        self.notes['n_features_expected'] = self.n_lags
        self.notes['feature_matrix_gb_float64'] = gigabytes
        if (self.max_feature_matrix_gb is not None
                and gigabytes > self.max_feature_matrix_gb):
            raise TransformationFailed(
                f'{self.name}: {self.n_lags} features x {n_samples} samples = '
                f'{gigabytes:.4g} GB as float64, above the limit of '
                f'{self.max_feature_matrix_gb:g} GB; not computed',
                view_name=self.name, kind=self.kind, reason='too_large',
                n_features=self.n_lags, gigabytes=gigabytes)
        return self.n_lags, gigabytes

    def _rows(self, index: np.ndarray) -> np.ndarray:
        index = np.asarray(index, dtype=np.int64)
        out = lagged_target_matrix(
            labelled_entity=self.labelled_entity,
            labelled_time_step=self.labelled_time_step,
            labelled_value=self.labelled_value,
            query_entity=self.query_entity[index],
            query_time_step=self.query_time_step[index],
            n_lags=self.n_lags, coordinate=self.coordinate,
            horizon=self.horizon, n_entities=self.n_entities,
            rank=self.rank, time_begin=self.time_begin,
            time_end=self.time_end)
        return np.ascontiguousarray(out, dtype=self.dtype)

    def __call__(self, train_idx, val_idx, train_labels=None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        self.check_size(int(train_idx.shape[0] + val_idx.shape[0]))
        train_features = self._rows(train_idx)
        held_out_features = self._rows(val_idx)
        self.notes['missing_share_train'] = float(
            np.isnan(train_features).mean()) if train_features.size else None
        return train_features, held_out_features

    def feature_names(self, n_features: Optional[int] = None) -> list:
        return [f'lagged_target_{i}' for i in range(1, self.n_lags + 1)]


def lagged_target_view(*, panel: str, n_lags: int, n_entities: int,
                       labelled_entity, labelled_time_step, labelled_value,
                       query_entity, query_time_step,
                       horizon: Optional[int] = None,
                       rank=None, time_begin=None, time_end=None,
                       name: str = LAGGED_TARGET_VIEW_NAME,
                       max_feature_matrix_gb: Optional[float] = None,
                       dtype=np.float32) -> LaggedTargetView:
    """A `LaggedTargetView` for one panel, with f41's rule for that panel."""
    coordinate, resolved, text = label_rule_for(panel, horizon=horizon)
    return LaggedTargetView(
        n_lags=n_lags, coordinate=coordinate, horizon=resolved,
        n_entities=n_entities, labelled_entity=labelled_entity,
        labelled_time_step=labelled_time_step, labelled_value=labelled_value,
        query_entity=query_entity, query_time_step=query_time_step,
        rank=rank, time_begin=time_begin, time_end=time_end, rule_text=text,
        name=name, dtype=dtype, max_feature_matrix_gb=max_feature_matrix_gb)


def lagged_target_rule_summary(panel: str, *, horizon: Optional[int] = None
                               ) -> dict:
    """What a run records about one panel's rule."""
    coordinate, resolved, text = label_rule_for(panel, horizon=horizon)
    return {'panel': panel, 'coordinate': coordinate, 'horizon': resolved,
            'rule': text, 'known_strictly_before_t': True}


def panels_with_lagged_targets() -> Sequence[str]:
    """The six panels f41 wrote a label rule for."""
    return tuple(LABEL_RULES)
