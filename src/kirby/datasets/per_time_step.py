"""Per-time-step datasets: one entry per task, each a lazy window of a panel.

Per-time-step input carries one label at every time step. One sample is one
entity at one time step (one stock on one day, one firm in one month), and that
sample's input is the entity's last N time steps.

Six panels are stored under `$GRID_DATA_ROOT/grid_t_data` (default
`/Volumes/seagate/grid_t_data`), each as `X.npy` of
(entities, time steps, features) float32 with labels NaN where there is none:

    panel                   entities  time steps  features  N   window rule
    fi2010                         5     147,155       144  100 present
    lobench                       50      47,410        40  100 session_present
    qlib_csi300_alpha158         682       3,011       158   20 calendar_ffill_bfill
    master_last_day              808       3,649       221    8 calendar_ffill_bfill
    corporate_bonds            1,207         218        81   12 calendar_ffill_bfill
    option_panel               7,862         323        46   12 calendar_ffill_bfill

Every shape above was read from the `.npy` headers on 2026-12-16. N per dataset
is her list of 2026-12-14 ("Yes all of that sounds okay, record it"). The three
window rules are f41's `Panel.window_index` rules, copied into
`kirby.timeseries.window_rules`; the rule per dataset is the brief's
("'present' for FI-2010, 'session_present' for LOBench,
'calendar_ffill_bfill' for the others").

A dataset with several tasks becomes one entry per task, so KIRBy runs once per
task and each task gets its own hybrid. That is 5 FI-2010 horizons, 1 LOBench
trend, 1 Qlib label, 4 MASTER horizons, 1 corporate-bond return and 10 option
targets: 22 entries. An entry's name is the panel's name, two underscores, and
the task's own name made of lower-case letters, digits and underscores, so
`fi2010__mid_price_direction_10_events` and `option_panel__ret_daily`. MASTER's
horizons 2, 7 and 10 have no task name in the source, so their task name is
written here as `horizon_<h>_days`, and so is MASTER's own 5-day label for the
same shape.

What a loader returns is a `PerTimeStepData`: the `WindowedView`, the label of
each sample, the period of each sample, the entity of each sample, the label
horizon in periods, the input kind `per_time_step`, and the window rule's name.

The windows are never built. FI-2010's windows are 21.15 GiB as float32
(394,337 labelled samples x 100 time steps x 144 features) and this machine
holds 17.18 GB of memory, so a loader that returned windows could not run at
all. `WindowedView` holds the panel plus the entity and time step of each
sample and gathers windows in batches.

The panel itself is read into memory (2.61 GB for MASTER, 0.085 GB for
corporate bonds, 0.42 GB for FI-2010), because one fancy-index read of 464,503
option-panel rows through a memory map on the Seagate drive did not finish in
minutes. Pass `mmap=True` to map it instead. That choice changes memory and
speed, never a score.

Scaling and missing values are not done here, and nothing is registered here.

Five things this data raises, each recorded where it is settled:

1. FI-2010 holds 144 features and all 144 are the raw view. "FI-2010 at 40
   features only" is one of her f41 cuts of 2026-12-09, and 02 records that
   none of those cuts applies to KIRBy.
2. The option panel's label, by its own dates, ends 3 to 5 days before the next
   month's feature date, so no option label reaches into a test month, while
   the brief's "one label horizon before each test fold" drops one month. The
   two readings cannot both be followed, so `load_option_panel` takes
   `label_horizon_periods` with no default.
3. Qlib z-scores or rank-normalises its training labels per day, and MASTER
   drops the 2.5% largest and smallest labels per day and z-scores them, in both
   sources during training only. The label files hold raw labels, and this
   module returns them as stored. No label transform happens here or anywhere
   else in KIRBy today.
4. LOBench's stored X was already scaled by the source with statistics of days
   1 to 7. Undoing or refitting it is a preprocessing question, not a loader
   question; `meta['normalization_training_only']` holds the statistics per
   asset, and this module returns X as released.
5. FI-2010 and LOBench have 10 periods each, and the first walk-forward fold
   trains on 5 of them, which is fewer than five inner walk-forward folds need.
   That is for the splitter, not for a loader.
"""
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from kirby.timeseries import (
    CALENDAR_FFILL_BFILL,
    PRESENT,
    SESSION_PRESENT,
    WindowedView,
    present_cells,
)

__all__ = [
    'INPUT_KIND',
    'PER_TIME_STEP_ENTRIES',
    'PER_TIME_STEP_PANELS',
    'PER_TIME_STEP_VIEW_NAME',
    'PerTimeStepEntry',
    'PerTimeStepData',
    'clear_panel_cache',
    'entry_names',
    'grid_t_data_root',
    'load_option_panel',
    'load_per_time_step',
]

# The code value of this kind of input (VOCABULARY.md, "Grid input").
INPUT_KIND = 'per_time_step'

# The name of the one raw view each entry carries, spelled as
# `kirby.datasets.per_series` spells its own.
PER_TIME_STEP_VIEW_NAME = 'raw'

# Where the panels sit. f41 reads the same two names, so one environment
# variable moves both (`/data/stat-ecr/scat9264/grid_data` on the server).
DEFAULT_GRID_DATA_ROOT = '/Volumes/seagate'
_GRID_T_DATA = 'grid_t_data'

# The Seagate drive drops for seconds. Every read retries, as each source's own
# load.py does.
_READ_TRIES = 5
_READ_WAIT_SECONDS = 3.0


def grid_t_data_root() -> Path:
    """The folder holding the six panels, read when a loader is called."""
    root = os.environ.get('GRID_DATA_ROOT') or DEFAULT_GRID_DATA_ROOT
    return Path(root) / _GRID_T_DATA


# ───────────────────────────── the entries ─────────────────────────────


@dataclass(frozen=True)
class PerTimeStepEntry:
    """One task of one panel: one dataset entry, one KIRBy run, one hybrid.

    name                  the entry's name, as `PER_TIME_STEP_ENTRIES` keys it
    panel                 which stored panel it reads
    folder                the folder under `grid_t_data`
    view                  the sub-folder holding the arrays, where there is one
    task                  the task's name in this module
    source_task           the task's name in the source's meta.json, checked at
                          load time; None where the source names no task
    task_axis_index       which column of a 3-axis label file this task is;
                          None where the labels have their own 2-axis file
    label_file            the label file inside the folder
    task_type             'classification' or 'regression'
    n_steps               N, how many time steps one sample's input holds
    window_rule           which of the three window rules fills the gaps
    label_horizon         the label horizon in periods, which is what the
                          walk-forward gap drops. None means no document
                          settles it and the loader takes it as an argument
                          with no default.
    label_horizon_source  where that number comes from
    period_unit           what one period is
    class_codes           the label values of a classification task, in the
                          source's own coding, or None for a regression task
    """

    name: str
    panel: str
    folder: str
    view: Optional[str]
    task: str
    source_task: Optional[str]
    task_axis_index: Optional[int]
    label_file: str
    task_type: str
    n_steps: int
    window_rule: str
    label_horizon: Optional[int]
    label_horizon_source: str
    period_unit: str
    class_codes: Optional[Tuple[int, ...]]


def _entry(panel, task, **kw) -> PerTimeStepEntry:
    return PerTimeStepEntry(name=f'{panel}__{task}', panel=panel, task=task, **kw)


# FI-2010's five tasks and the horizon of each, from meta.json 'tasks'
# (checked 2026-12-16): one snapshot is taken every 10 events, and
# horizon_samples is 1, 2, 3, 5, 10 snapshots. A trading day holds thousands of
# snapshots, so a label of at most 10 snapshots does not reach into the next
# trading day: the horizon is 0 days. It was also measured that FI-2010's
# labels do not follow the overnight price change.
_FI2010_TASKS = (
    ('mid_price_direction_10_events', 1),
    ('mid_price_direction_20_events', 2),
    ('mid_price_direction_30_events', 3),
    ('mid_price_direction_50_events', 5),
    ('mid_price_direction_100_events', 10),
)

# The option panel's ten targets, in the order of meta.json 'tasks' (checked
# 2026-12-16). `ret_long_60` and `ret_long_60m` hold the same number at every
# labelled sample; both are entries, because she wrote "10 separate tasks".
_OPTION_TASKS = (
    'ret',
    'ret_daily',
    'ret_long_60_daily',
    'ret_long_60m_daily',
    'ret_short_60_daily',
    'ret_short_60m_daily',
    'ret_long_60',
    'ret_long_60m',
    'ret_short_60',
    'ret_short_60m',
)

# MASTER's label horizons in trading days: 5 is the authors' own label in
# y.npy, and 2, 7 and 10 were rebuilt into y_h<h>.npy (meta.json
# 'label_horizons', checked 2026-12-16).
_MASTER_HORIZONS = (5, 2, 7, 10)


def _build_entries() -> Dict[str, PerTimeStepEntry]:
    entries: List[PerTimeStepEntry] = []
    for j, (task, horizon_snapshots) in enumerate(_FI2010_TASKS):
        entries.append(_entry(
            'fi2010', task,
            folder='fi2010', view=None, source_task=task, task_axis_index=j,
            label_file='y.npy', task_type='classification', n_steps=100,
            window_rule=PRESENT, label_horizon=0,
            label_horizon_source=(
                f'{horizon_snapshots} snapshot(s) of the same stock, which is '
                'less than one trading day'),
            period_unit='trading day', class_codes=(1, 2, 3)))
    entries.append(_entry(
        'lobench', 'trend_h5_th0_0003',
        folder='lobench', view=None, source_task='trend_h5_th0.0003',
        task_axis_index=None, label_file='y.npy', task_type='classification',
        n_steps=100, window_rule=SESSION_PRESENT, label_horizon=0,
        label_horizon_source=(
            'the mean of the next 5 states of the same session, which the '
            "source keeps inside the session, so the label stays in the "
            "sample's own day"),
        period_unit='trading day', class_codes=(-1, 0, 1)))
    entries.append(_entry(
        'qlib_csi300_alpha158', 'label0',
        folder='qlib_csi300_alpha158', view=None, source_task='LABEL0',
        task_axis_index=None, label_file='y.npy', task_type='regression',
        n_steps=20, window_rule=CALENDAR_FFILL_BFILL, label_horizon=2,
        label_horizon_source=(
            'Ref($close, -2)/Ref($close, -1) - 1 reads the close of day t+2'),
        period_unit='trading day', class_codes=None))
    for h in _MASTER_HORIZONS:
        entries.append(_entry(
            'master_last_day', f'horizon_{h}_days',
            folder='master', view='last_day', source_task=None,
            task_axis_index=None,
            label_file='y.npy' if h == 5 else f'y_h{h}.npy',
            task_type='regression', n_steps=8,
            window_rule=CALENDAR_FFILL_BFILL, label_horizon=h,
            label_horizon_source=(
                f'Ref($close, -{h})/Ref($close, -1) - 1 reads the close of '
                f'day t+{h}'),
            period_unit='trading day', class_codes=None))
    entries.append(_entry(
        'corporate_bonds', 'nextretexcwins',
        folder='corporate_bonds', view=None, source_task='nextretexcwins',
        task_axis_index=None, label_file='y.npy', task_type='regression',
        n_steps=12, window_rule=CALENDAR_FFILL_BFILL, label_horizon=1,
        label_horizon_source=(
            "the label at month t is the firm's return during month t+1"),
        period_unit='month', class_codes=None))
    for j, task in enumerate(_OPTION_TASKS):
        entries.append(_entry(
            'option_panel', task,
            folder='option_panel', view=None, source_task=task,
            task_axis_index=j, label_file='y.npy', task_type='regression',
            n_steps=12, window_rule=CALENDAR_FFILL_BFILL, label_horizon=None,
            label_horizon_source=(
                'not settled: by the dates in time_end.npy the label ends '
                'before the next month, which drops nothing, and the brief '
                'also says one label horizon before each test fold, which '
                'drops one month'),
            period_unit='month', class_codes=None))
    return {e.name: e for e in entries}


PER_TIME_STEP_ENTRIES: Dict[str, PerTimeStepEntry] = _build_entries()

# The stored panels, in the order the table at the top of this file lists them.
PER_TIME_STEP_PANELS: Tuple[str, ...] = (
    'fi2010', 'lobench', 'qlib_csi300_alpha158', 'master_last_day',
    'corporate_bonds', 'option_panel',
)


def entry_names(panel: Optional[str] = None) -> List[str]:
    """Every entry's name, or the names of one panel's entries."""
    if panel is None:
        return list(PER_TIME_STEP_ENTRIES)
    if panel not in PER_TIME_STEP_PANELS:
        raise ValueError(
            f'{panel!r} is not a per-time-step panel; the panels are '
            f'{", ".join(PER_TIME_STEP_PANELS)}')
    return [name for name, entry in PER_TIME_STEP_ENTRIES.items()
            if entry.panel == panel]


def _get_entry(name: str) -> PerTimeStepEntry:
    try:
        return PER_TIME_STEP_ENTRIES[name]
    except KeyError:
        raise ValueError(
            f'{name!r} is not a per-time-step dataset entry; the '
            f'{len(PER_TIME_STEP_ENTRIES)} entries are '
            f'{", ".join(PER_TIME_STEP_ENTRIES)}') from None


# ───────────────────────────── what a loader returns ─────────────────────────


@dataclass
class PerTimeStepData:
    """One task's samples: a lazy view, the labels, and what the folds need.

    view            the `WindowedView` of (samples, N, features)
    labels          one label per sample, in the source's own coding
    period          one period per sample, the unit the source splits on, which
                    the walk-forward splitter takes as its groups
    entity          one entity index per sample
    label_horizon   the label horizon in periods, which is what the
                    walk-forward gap drops
    input_kind      'per_time_step', recorded at load time
    window_rule     which of the three window rules filled the gaps
    """

    name: str
    panel: str
    task: str
    task_type: str
    view: WindowedView
    labels: np.ndarray
    period: np.ndarray
    entity: np.ndarray
    label_horizon: int
    window_rule: str
    n_steps: int
    period_unit: str
    feature_names: List[str]
    class_codes: Optional[Tuple[int, ...]] = None
    input_kind: str = INPUT_KIND
    n_dropped_without_full_window: int = 0
    label_horizon_source: str = ''

    @property
    def n_samples(self) -> int:
        return int(self.labels.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.view.shape[-1])

    @property
    def n_periods(self) -> int:
        return int(np.unique(self.period).shape[0])

    def as_dict(self) -> dict:
        """The same thing as a dict, which is how the other loaders return.

        `reps`, `labels`, `groups`, `task_type`, `input_kind` and
        `dataset_name` are spelled as `kirby.datasets.per_series` spells them,
        so one caller reads both kinds of input. `reps` holds the one raw view
        the brief wires first; extra views are added later.
        """
        return {
            'reps': {PER_TIME_STEP_VIEW_NAME: self.view},
            'dataset_name': self.name,
            'name': self.name,
            'panel': self.panel,
            'task': self.task,
            'task_type': self.task_type,
            'view': self.view,
            'labels': self.labels,
            'period': self.period,
            'groups': self.period,
            'entity': self.entity,
            'label_horizon': self.label_horizon,
            'input_kind': self.input_kind,
            'window_rule': self.window_rule,
            'n_steps': self.n_steps,
            'period_unit': self.period_unit,
            'feature_names': list(self.feature_names),
            'class_codes': self.class_codes,
            'n_dropped_without_full_window': self.n_dropped_without_full_window,
        }

    def __repr__(self) -> str:
        return (f'PerTimeStepData(name={self.name!r}, '
                f'samples={self.n_samples}, n_steps={self.n_steps}, '
                f'features={self.n_features}, periods={self.n_periods}, '
                f'label_horizon={self.label_horizon} {self.period_unit}s, '
                f'rule={self.window_rule!r})')


# ───────────────────────────── reading the files ─────────────────────────────


def _retry(fn, *args, **kwargs):
    for attempt in range(_READ_TRIES):
        try:
            return fn(*args, **kwargs)
        except OSError:
            if attempt == _READ_TRIES - 1:
                raise
            time.sleep(_READ_WAIT_SECONDS)


def _load_npy(path: Path, mmap: bool = False) -> np.ndarray:
    return _retry(np.load, str(path), mmap_mode='r' if mmap else None,
                  allow_pickle=False)


def _load_meta(folder: Path) -> dict:
    return json.loads(_retry((folder / 'meta.json').read_text))


def _panel_id(path: Path) -> str:
    """A string naming the panel file, so its content is never hashed."""
    try:
        stat = _retry(os.stat, str(path))
        return f'{path}|{stat.st_size}|{int(stat.st_mtime)}'
    except OSError:
        return str(path)


@dataclass
class _Panel:
    """One stored panel, and everything every task of it shares."""

    name: str
    folder: Path
    panel: np.ndarray
    present: np.ndarray
    period_of_time_step: np.ndarray
    feature_names: List[str]
    meta: dict
    panel_id: str
    session: Optional[np.ndarray] = None
    mmap: bool = False
    extra: dict = field(default_factory=dict)


# One panel at a time, so every task of a dataset shares one read of X.npy and
# one scan for present cells, and two datasets never sit in memory together.
_PANEL_CACHE: Dict[Tuple[str, bool], _Panel] = {}


def clear_panel_cache() -> None:
    """Forget the panel held from the last load."""
    _PANEL_CACHE.clear()


def _read_panel(entry: PerTimeStepEntry, mmap: bool) -> _Panel:
    folder = grid_t_data_root() / entry.folder
    arrays = folder / entry.view if entry.view else folder
    meta = _load_meta(arrays)
    panel = _load_npy(arrays / 'X.npy', mmap)
    if panel.ndim != 3:
        raise ValueError(
            f'{entry.panel}: X.npy is {panel.shape}, not '
            '(entities, time steps, features)')
    feature_names = [str(x) for x in meta.get('feature_names', [])]
    if feature_names and len(feature_names) != panel.shape[2]:
        raise ValueError(
            f'{entry.panel}: X.npy holds {panel.shape[2]} features and '
            f'meta.json names {len(feature_names)}')
    session = None
    extra: dict = {}
    if entry.panel == 'fi2010':
        stamps = _load_npy(folder / 'time.npy')
        if stamps.dtype.names is None or 'day' not in stamps.dtype.names:
            raise ValueError(
                'fi2010: time.npy has no day field, so the trading day of a '
                'time step cannot be read')
        period_of_time_step = np.asarray(stamps['day'], dtype=np.int64)
    elif entry.panel == 'lobench':
        # Seconds from midnight of relative trading day 1 (meta.json
        # time_encoding), so the trading day is time // 86400 + 1.
        stamps = _load_npy(folder / 'time.npy')
        period_of_time_step = (np.asarray(stamps, dtype=np.int64) // 86400) + 1
        session = np.asarray(_load_npy(folder / 'session.npy'))
    else:
        # Qlib, MASTER, corporate bonds and the option panel all split on the
        # calendar step itself: the trading day or the month that the stored
        # time axis counts. The period is that index, so a horizon counted in
        # calendar steps and a period are the same unit.
        period_of_time_step = np.arange(panel.shape[1], dtype=np.int64)
        extra['time'] = _load_npy(arrays / 'time.npy')
    present = present_cells(panel)
    return _Panel(
        name=entry.panel, folder=folder, panel=panel, present=present,
        period_of_time_step=period_of_time_step, feature_names=feature_names,
        meta=meta, panel_id=_panel_id(arrays / 'X.npy'), session=session,
        mmap=bool(mmap), extra=extra)


def _panel_of(entry: PerTimeStepEntry, mmap: bool, cache: bool) -> _Panel:
    key = (entry.panel, bool(mmap))
    if cache and key in _PANEL_CACHE:
        return _PANEL_CACHE[key]
    panel = _read_panel(entry, mmap)
    if cache:
        _PANEL_CACHE.clear()
        _PANEL_CACHE[key] = panel
    return panel


def _label_array(entry: PerTimeStepEntry, panel: _Panel) -> np.ndarray:
    arrays = panel.folder / entry.view if entry.view else panel.folder
    stored = _load_npy(arrays / entry.label_file)
    if entry.task_axis_index is None:
        if stored.ndim != 2:
            raise ValueError(
                f'{entry.name}: {entry.label_file} is {stored.shape}, not '
                '(entities, time steps)')
        labels = stored
    else:
        if stored.ndim != 3:
            raise ValueError(
                f'{entry.name}: {entry.label_file} is {stored.shape}, not '
                '(entities, time steps, tasks)')
        labels = stored[:, :, entry.task_axis_index]
    if labels.shape != panel.panel.shape[:2]:
        raise ValueError(
            f'{entry.name}: the labels are {labels.shape} and X.npy holds '
            f'{panel.panel.shape[:2]} (entity, time step) cells')
    return labels


def _check_task(entry: PerTimeStepEntry, panel: _Panel) -> None:
    """The entry's task really is the task the source's meta.json names."""
    meta = panel.meta
    if entry.panel == 'master_last_day':
        horizons = meta.get('label_horizons', {})
        horizon = entry.task.split('_')[1]
        named = horizons.get(horizon) or horizons.get(int(horizon), {})
        if not named:
            raise ValueError(
                f'{entry.name}: meta.json lists no label horizon {horizon}; it '
                f'lists {", ".join(str(k) for k in horizons)}')
        if named.get('file') != entry.label_file:
            raise ValueError(
                f'{entry.name}: meta.json holds horizon {horizon} in '
                f'{named.get("file")!r}, not {entry.label_file!r}')
        return
    if entry.source_task is None:
        return
    tasks = meta.get('tasks', [])
    names = [t if isinstance(t, str) else t.get('name') for t in tasks]
    if entry.task_axis_index is not None:
        if entry.task_axis_index >= len(names):
            raise ValueError(
                f'{entry.name}: meta.json names {len(names)} tasks, so there '
                f'is no task {entry.task_axis_index}')
        found = names[entry.task_axis_index]
        if found != entry.source_task:
            raise ValueError(
                f'{entry.name}: task {entry.task_axis_index} of meta.json is '
                f'{found!r}, not {entry.source_task!r}')
    elif entry.source_task not in names:
        raise ValueError(
            f'{entry.name}: meta.json names the tasks '
            f'{", ".join(str(n) for n in names)}, which does not include '
            f'{entry.source_task!r}')


# ───────────────────────────── building the samples ──────────────────────────


def _samples(labels: np.ndarray, present: np.ndarray
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every labelled, present cell as one sample, in time order.

    Samples with no label are dropped, which is her rule. A cell counts as
    present when any of its feature values is finite, which is f41's rule, and
    every labelled cell of all six panels was measured to be present.
    """
    labelled = np.isfinite(labels) & present
    entity, time_step = np.nonzero(labelled)
    order = np.lexsort((entity, time_step))
    entity = entity[order].astype(np.int64, copy=False)
    time_step = time_step[order].astype(np.int64, copy=False)
    return entity, time_step, labels[entity, time_step]


def _coded_labels(values: np.ndarray, entry: PerTimeStepEntry) -> np.ndarray:
    """Labels as integers in the source's coding, or as float64 for regression.

    The classes keep the source's own codes (1 up, 2 stationary, 3 down for
    FI-2010; -1 down, 0 stationary, 1 up for LOBench). XGBoost renumbers them
    to 0..K-1 itself, which is her decision of 2026-12-10.
    """
    if entry.class_codes is None:
        return np.asarray(values, dtype=np.float64)
    coded = np.rint(np.asarray(values, dtype=np.float64)).astype(np.int64)
    unknown = np.setdiff1d(np.unique(coded), np.asarray(entry.class_codes))
    if unknown.size:
        raise ValueError(
            f'{entry.name}: the labels hold the codes '
            f'{", ".join(str(int(u)) for u in unknown)}, which are not the '
            f'source codes {entry.class_codes}')
    return coded


def _build(entry: PerTimeStepEntry, label_horizon: int, *, mmap: bool,
           batch_bytes: Optional[int], cache_panel: bool,
           drop_without_full_window: bool, check_task: bool
           ) -> PerTimeStepData:
    if int(label_horizon) < 0:
        raise ValueError(
            f'{entry.name}: the label horizon is a number of '
            f'{entry.period_unit}s and cannot be {label_horizon}')
    panel = _panel_of(entry, mmap, cache_panel)
    if check_task:
        _check_task(entry, panel)
    entity, time_step, values = _samples(_label_array(entry, panel),
                                         panel.present)
    kwargs = {}
    if batch_bytes is not None:
        kwargs['batch_bytes'] = int(batch_bytes)
    view = WindowedView(panel.panel, entity, time_step, entry.n_steps,
                        entry.window_rule, present=panel.present,
                        session=panel.session, panel_id=panel.panel_id,
                        **kwargs)
    dropped = 0
    if drop_without_full_window:
        # FI-2010's first 99 present states of each stock have no 100-state
        # window, which is 495 of its samples; f41 drops them too. Dropping
        # them once here keeps every view of the dataset on the same samples.
        keep = view.valid_mask()
        dropped = int(keep.size - int(keep.sum()))
        if dropped:
            view = view.take_samples(keep)
            entity, time_step = entity[keep], time_step[keep]
            values = values[keep]
    return PerTimeStepData(
        name=entry.name, panel=entry.panel, task=entry.task,
        task_type=entry.task_type, view=view,
        labels=_coded_labels(values, entry),
        period=panel.period_of_time_step[time_step],
        entity=entity, label_horizon=int(label_horizon),
        window_rule=entry.window_rule, n_steps=entry.n_steps,
        period_unit=entry.period_unit,
        feature_names=list(panel.feature_names),
        class_codes=entry.class_codes,
        n_dropped_without_full_window=dropped,
        label_horizon_source=entry.label_horizon_source)


# ───────────────────────────── the loaders ─────────────────────────────


def load_per_time_step(name: str, *, mmap: bool = False,
                       batch_bytes: Optional[int] = None,
                       cache_panel: bool = True,
                       drop_without_full_window: bool = True,
                       check_task: bool = True,
                       **kwargs) -> PerTimeStepData:
    """One per-time-step dataset entry: one task of one panel.

    Arguments
    ---------
    name : one of `PER_TIME_STEP_ENTRIES`, for example
        `corporate_bonds__nextretexcwins`.
    mmap : map X.npy instead of reading it into memory. Memory and speed only.
    batch_bytes : how many bytes of windows the view gathers at a time.
    cache_panel : keep this panel for the next task of the same dataset.
    drop_without_full_window : drop the samples whose window rule cannot build
        a full window of N time steps.
    check_task : check the entry's task against the source's meta.json.

    The option panel's ten entries also need `label_horizon_periods`, which has
    no default; see `load_option_panel`.
    """
    entry = _get_entry(name)
    if entry.panel == 'option_panel':
        return load_option_panel(
            entry.task, mmap=mmap, batch_bytes=batch_bytes,
            cache_panel=cache_panel,
            drop_without_full_window=drop_without_full_window,
            check_task=check_task, **kwargs)
    if kwargs:
        raise TypeError(
            f'load_per_time_step got an argument it does not take for '
            f'{name}: {", ".join(sorted(kwargs))}')
    return _build(entry, entry.label_horizon, mmap=mmap,
                  batch_bytes=batch_bytes, cache_panel=cache_panel,
                  drop_without_full_window=drop_without_full_window,
                  check_task=check_task)


def load_option_panel(task: str, *, label_horizon_periods: int,
                      mmap: bool = False, batch_bytes: Optional[int] = None,
                      cache_panel: bool = True,
                      drop_without_full_window: bool = True,
                      check_task: bool = True) -> PerTimeStepData:
    """One of the option panel's ten targets.

    `label_horizon_periods` is the number of months the walk-forward gap drops
    before each test fold, and it has no default, so this loader cannot run
    until Adelaide sets it. Two readings of the brief give two numbers and no
    later line settles them:

    - 0 months. The label at month t runs from `time.npy[t]` to
      `time_end.npy[t]`, and `time_end[t]` was measured to be 3 to 5 days
      before `time[t + 1]` in every month, so no training label reaches into
      the test months. This is the brief's "drop the training samples whose
      label reaches into the test period".
    - 1 month. This is the brief's "one label horizon before each test fold",
      and it is the same code every other per-time-step dataset runs.

    The other twelve entries take their horizon from the source's own label
    definition and need no argument.
    """
    key = task if task in PER_TIME_STEP_ENTRIES else f'option_panel__{task}'
    entry = _get_entry(key)
    if entry.panel != 'option_panel':
        raise ValueError(f'{entry.name} is not an option panel task')
    return _build(entry, label_horizon_periods, mmap=mmap,
                  batch_bytes=batch_bytes, cache_panel=cache_panel,
                  drop_without_full_window=drop_without_full_window,
                  check_task=check_task)
