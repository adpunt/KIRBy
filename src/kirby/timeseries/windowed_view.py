"""A per-time-step view that is never held in memory as windows.

One sample is one entity at one time step. The sample's input is that entity's
last N time steps, so writing the samples out as an array of windows repeats
every time step up to N times. On FI-2010 that array is 21.15 GiB as float32
(394,337 samples x 100 time steps x 144 features) and the local machine holds
17.18 GB of memory, so the array cannot be built at all.

`WindowedView` holds the panel, one entity index and one time-step index per
sample, and N. It behaves like a (samples, time steps, features) array for the
things the hybrid search asks of a view -- `shape`, `ndim`, `dtype`, `len`,
indexing on the sample axis, and indexing on the feature axis -- and gathers
windows only in batches, when asked.

Features sit on the LAST axis. The width of the view is `shape[-1]`, selecting
features is `view[..., idx]`, and both return another `WindowedView`.
"""
import hashlib
import warnings
from typing import Optional, Tuple, Union

import numpy as np

from .window_rules import (
    PRESENT,
    SESSION_PRESENT,
    WINDOW_RULE_NAMES,
    present_cells,
    present_index,
    window_rule,
)

__all__ = ['WindowedView', 'DEFAULT_BATCH_BYTES', 'MATERIALISE_WARN_BYTES']

# How many bytes one gathered batch of windows may hold, when the caller gives
# no batch size. That is a batch of 1,165 samples on FI-2010 (100 time steps,
# 144 features, float32) and 17,260 on corporate bonds (12 time steps, 81
# features). Changing it changes memory and speed, never a score.
DEFAULT_BATCH_BYTES = 64 * 1024 ** 2

# Materialising more than this many bytes of windows is reported as a warning,
# so an accidental `np.asarray(view)` shows up in the log instead of filling
# the machine silently. It stops nothing.
MATERIALISE_WARN_BYTES = 1024 ** 3

_INT_KINDS = 'iu'


def _is_full_slice(key) -> bool:
    return isinstance(key, slice) and key == slice(None)


def _as_index_array(key, length: int, what: str) -> np.ndarray:
    """A list, array or slice turned into an array of positions."""
    if isinstance(key, slice):
        return np.arange(length, dtype=np.int64)[key]
    arr = np.asarray(key)
    if arr.dtype == bool:
        if arr.shape != (length,):
            raise IndexError(
                f'a boolean {what} index must have {length} entries, '
                f'not {arr.shape}')
        return np.flatnonzero(arr).astype(np.int64)
    if arr.dtype.kind not in _INT_KINDS:
        raise IndexError(f'a {what} index must be integer or boolean, '
                         f'not {arr.dtype}')
    arr = np.atleast_1d(arr.astype(np.int64, copy=False)).ravel()
    neg = arr < 0
    if neg.any():
        arr = np.where(neg, arr + length, arr)
    if arr.size and (arr.min() < 0 or arr.max() >= length):
        raise IndexError(f'{what} index out of range for length {length}')
    return arr


class _PanelSource:
    """The panel and the rule, shared by every view derived from one panel."""

    def __init__(self, panel, rule_name: str, present=None, session=None,
                 panel_id: Optional[str] = None):
        if rule_name not in WINDOW_RULE_NAMES:
            raise ValueError(
                f'unknown window rule {rule_name!r}; the rules are '
                f'{", ".join(WINDOW_RULE_NAMES)}')
        if getattr(panel, 'ndim', None) != 3:
            raise ValueError(
                'the panel must be (entities, time steps, features), '
                f'not shape {getattr(panel, "shape", None)}')
        if rule_name == SESSION_PRESENT and session is None:
            raise ValueError(
                "rule 'session_present' needs a session per time step")
        self.panel = panel
        self.rule_name = rule_name
        self.rule = window_rule(rule_name)
        self.session = None if session is None else np.asarray(session)
        if self.session is not None and self.session.shape != (panel.shape[1],):
            raise ValueError(
                f'session must hold one value per time step '
                f'({panel.shape[1]}), not {self.session.shape}')
        self._present = None if present is None else np.asarray(present, bool)
        if self._present is not None and self._present.shape != panel.shape[:2]:
            raise ValueError(
                f'present must be (entities, time steps) '
                f'{panel.shape[:2]}, not {self._present.shape}')
        self._present_idx = None
        self._panel_id = panel_id
        self._panel_identity: Optional[bytes] = None

    @property
    def present(self) -> np.ndarray:
        if self._present is None:
            self._present = present_cells(self.panel)
        return self._present

    @property
    def present_idx(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._present_idx is None:
            self._present_idx = present_index(self.present)
        return self._present_idx

    def window_index(self, entity: np.ndarray, time_step: np.ndarray,
                     n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.rule_name in (PRESENT, SESSION_PRESENT):
            return self.rule(entity, time_step, n_steps,
                             present_idx=self.present_idx,
                             session=self.session)
        return self.rule(entity, time_step, n_steps, present=self.present)

    def panel_identity(self) -> bytes:
        """Bytes that name this panel, without a copy of the windows.

        With `panel_id` given at construction (a file path, or a path plus a
        modification time), the identity is that string with the panel's shape
        and dtype. Without one the panel itself is hashed, in chunks of
        entities, once per process.
        """
        if self._panel_identity is None:
            h = hashlib.sha1()
            h.update(str(tuple(self.panel.shape)).encode())
            h.update(str(np.dtype(self.panel.dtype)).encode())
            if self._panel_id is not None:
                h.update(b'|id|')
                h.update(str(self._panel_id).encode())
            else:
                h.update(b'|content|')
                for start in range(0, int(self.panel.shape[0]), 64):
                    block = np.ascontiguousarray(
                        np.asarray(self.panel[start:start + 64]))
                    h.update(block.tobytes())
            if self.session is not None:
                h.update(b'|session|')
                h.update(np.ascontiguousarray(self.session).tobytes())
            self._panel_identity = h.digest()
        return self._panel_identity


class WindowedView:
    """Windows of a per-time-step panel, gathered in batches when asked.

    Arguments
    ---------
    panel : array or memory map of (entities, time steps, features)
    entity : the entity of each sample, one entry per sample
    time_step : the time step of each sample, one entry per sample
    n_steps : N, how many time steps one sample's input holds
    window_rule : 'present', 'session_present' or 'calendar_ffill_bfill'
    present : optional (entities, time steps) array of bool. Computed from the
        panel when not given.
    session : the session of each time step, needed by 'session_present' only
    dtype : the dtype of the gathered windows. The panel's own dtype when not
        given.
    panel_id : optional string naming the panel on disk, used by
        `kirby_identity_bytes` so the panel is not hashed.
    batch_bytes : how many bytes one gathered batch may hold by default.
    """

    def __init__(self, panel, entity, time_step, n_steps, window_rule,
                 *, present=None, session=None, dtype=None,
                 panel_id: Optional[str] = None,
                 batch_bytes: int = DEFAULT_BATCH_BYTES):
        source = _PanelSource(panel, window_rule, present=present,
                              session=session, panel_id=panel_id)
        entity = np.asarray(entity, dtype=np.int64)
        time_step = np.asarray(time_step, dtype=np.int64)
        if entity.ndim != 1 or time_step.ndim != 1:
            raise ValueError('entity and time_step must each be one entry '
                             'per sample')
        if entity.shape != time_step.shape:
            raise ValueError(
                f'entity holds {entity.shape[0]} samples and time_step holds '
                f'{time_step.shape[0]}')
        if int(n_steps) < 1:
            raise ValueError(f'n_steps must be 1 or more, not {n_steps}')
        self._init(source, entity, time_step, int(n_steps), None,
                   dtype if dtype is not None else panel.dtype,
                   int(batch_bytes))

    def _init(self, source, entity, time_step, n_steps, feature_index, dtype,
              batch_bytes):
        self._source = source
        self.entity = entity
        self.time_step = time_step
        self.n_steps = n_steps
        self._feature_index = feature_index
        self._dtype = np.dtype(dtype)
        self.batch_bytes = batch_bytes
        return self

    def _derive(self, entity, time_step, feature_index) -> 'WindowedView':
        new = WindowedView.__new__(WindowedView)
        return new._init(self._source, entity, time_step, self.n_steps,
                         feature_index, self._dtype, self.batch_bytes)

    # ---- what makes it look like an array ----

    @property
    def panel(self):
        return self._source.panel

    @property
    def window_rule(self) -> str:
        return self._source.rule_name

    @property
    def session(self):
        return self._source.session

    @property
    def present(self) -> np.ndarray:
        return self._source.present

    @property
    def n_samples(self) -> int:
        return int(self.entity.shape[0])

    @property
    def n_features(self) -> int:
        if self._feature_index is None:
            return int(self._source.panel.shape[2])
        return int(self._feature_index.shape[0])

    @property
    def feature_index(self) -> np.ndarray:
        """Which features of the panel this view holds, in view order."""
        if self._feature_index is None:
            return np.arange(self._source.panel.shape[2], dtype=np.int64)
        return self._feature_index

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.n_samples, self.n_steps, self.n_features)

    @property
    def ndim(self) -> int:
        return 3

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def nbytes(self) -> int:
        """The bytes the windows would take if they were all gathered."""
        return int(np.prod(self.shape)) * self._dtype.itemsize

    def __len__(self) -> int:
        return self.n_samples

    def __repr__(self) -> str:
        return (f'WindowedView(shape={self.shape}, dtype={self._dtype}, '
                f'rule={self.window_rule!r}, panel={tuple(self.panel.shape)})')

    # ---- windows ----

    def window_index(self, sel=None) -> Tuple[np.ndarray, np.ndarray]:
        """`(idx, valid)` for the selected samples, or for every sample.

        `idx` is (selected samples, N) time-step indices of the panel, oldest
        first. `valid` is False where the rule cannot build a full window. On
        FI-2010 `idx` for every sample is 316 MB as int64, so pass `sel`.
        """
        if sel is None:
            entity, time_step = self.entity, self.time_step
        else:
            entity, time_step = self.entity[sel], self.time_step[sel]
        return self._source.window_index(entity, time_step, self.n_steps)

    def valid_mask(self, batch_size: Optional[int] = None) -> np.ndarray:
        """Which samples have a full window, one entry per sample."""
        out = np.zeros(self.n_samples, dtype=bool)
        rows = self._batch_rows(batch_size)
        for start in range(0, self.n_samples, rows):
            stop = min(start + rows, self.n_samples)
            _, valid = self.window_index(slice(start, stop))
            out[start:stop] = valid
        return out

    def last_step(self, batch_size: Optional[int] = None) -> np.ndarray:
        """Each sample's own time step, as (samples, features).

        This is the last column of every window under all three rules, because
        a sample's own cell is present. A tree model that reads one time step
        takes this instead of the windows.
        """
        panel = self._source.panel
        out = np.empty((self.n_samples, self.n_features), dtype=self._dtype)
        if batch_size is not None:
            rows = max(1, int(batch_size))
        else:
            rows = max(1, int(self.batch_bytes
                              // max(1, self.n_features * self._dtype.itemsize)))
        for start in range(0, self.n_samples, rows):
            stop = min(start + rows, self.n_samples)
            block = np.asarray(panel[self.entity[start:stop],
                                     self.time_step[start:stop]])
            if self._feature_index is not None:
                block = block[..., self._feature_index]
            out[start:stop] = block
        return out

    def _batch_rows(self, batch_size: Optional[int] = None) -> int:
        if batch_size is not None:
            return max(1, int(batch_size))
        per_sample = max(1, self.n_steps * self.n_features
                         * self._dtype.itemsize)
        return max(1, int(self.batch_bytes // per_sample))

    def _gather(self, sel) -> np.ndarray:
        entity = self.entity[sel]
        time_step = self.time_step[sel]
        idx, _ = self._source.window_index(entity, time_step, self.n_steps)
        block = np.asarray(self._source.panel[entity[:, None], idx])
        if self._feature_index is not None:
            block = block[..., self._feature_index]
        return np.asarray(block, dtype=self._dtype)

    def batches(self, batch_size: Optional[int] = None,
                with_bounds: bool = False):
        """Gather the windows a batch at a time, in sample order.

        Yields an array of (batch samples, N, features). With
        `with_bounds=True` each item is `(start, stop, array)`, where start and
        stop are positions on the sample axis of this view.
        """
        rows = self._batch_rows(batch_size)
        for start in range(0, self.n_samples, rows):
            stop = min(start + rows, self.n_samples)
            block = self._gather(slice(start, stop))
            yield (start, stop, block) if with_bounds else block

    def materialise(self, batch_size: Optional[int] = None) -> np.ndarray:
        """Every window of this view as one array, gathered batch by batch.

        The array is the size `nbytes` reports, so this is for a view small
        enough to hold: the local machine cannot hold FI-2010, Qlib or MASTER.
        """
        if self.nbytes > MATERIALISE_WARN_BYTES:
            warnings.warn(
                f'materialising {self.nbytes / 1024 ** 3:.2f} GiB of windows '
                f'from a WindowedView of shape {self.shape}',
                RuntimeWarning, stacklevel=2)
        out = np.empty(self.shape, dtype=self._dtype)
        for start, stop, block in self.batches(batch_size, with_bounds=True):
            out[start:stop] = block
        return out

    def __array__(self, dtype=None) -> np.ndarray:
        out = self.materialise()
        return out if dtype is None else out.astype(dtype, copy=False)

    def copy(self) -> 'WindowedView':
        """Another view of the same panel, with its own index arrays."""
        return self._derive(
            self.entity.copy(), self.time_step.copy(),
            None if self._feature_index is None else self._feature_index.copy())

    # ---- indexing ----

    def take_samples(self, key) -> 'WindowedView':
        """A view of the samples `key` names, in the order it names them."""
        idx = _as_index_array(key, self.n_samples, 'sample')
        return self._derive(self.entity[idx], self.time_step[idx],
                            self._feature_index)

    def select_features(self, key) -> 'WindowedView':
        """A view of the features `key` names, in the order it names them.

        This is what `view[..., idx]` does. A single integer is refused,
        because dropping the feature axis would turn the view into a
        (samples, N) array and that cannot stay lazy; pass `[i]` instead.
        """
        if isinstance(key, (int, np.integer)):
            raise IndexError(
                'a single feature index would drop the feature axis; pass '
                f'[{int(key)}] to keep a view one feature wide')
        idx = _as_index_array(key, self.n_features, 'feature')
        return self._derive(self.entity, self.time_step,
                            self.feature_index[idx])

    def _rows(self, key) -> Union['WindowedView', np.ndarray]:
        if isinstance(key, (int, np.integer)):
            pos = int(key)
            if pos < 0:
                pos += self.n_samples
            if not 0 <= pos < self.n_samples:
                raise IndexError(
                    f'sample index {key} out of range for '
                    f'{self.n_samples} samples')
            return self._gather(slice(pos, pos + 1))[0]
        if key is Ellipsis or _is_full_slice(key):
            return self
        if isinstance(key, slice):
            return self._derive(self.entity[key], self.time_step[key],
                                self._feature_index)
        if key is None:
            raise IndexError('a WindowedView cannot grow an axis')
        return self.take_samples(key)

    def __getitem__(self, key):
        """Index the sample axis, and the feature axis through `[..., idx]`.

        An integer gives one window as an array of (N, features). A slice, an
        array of positions or a boolean mask gives another `WindowedView`. A
        feature index on the last axis gives another `WindowedView`. Anything
        that indexes the time-step axis gathers the selected samples first and
        returns an array.
        """
        if not isinstance(key, tuple):
            return self._rows(key)
        if Ellipsis in key:
            if sum(k is Ellipsis for k in key) > 1:
                raise IndexError('only one Ellipsis is allowed')
            at = key.index(Ellipsis)
            fill = 3 - (len(key) - 1)
            if fill < 0:
                raise IndexError(f'too many indices for a 3-axis view: {key}')
            key = key[:at] + (slice(None),) * fill + key[at + 1:]
        if len(key) > 3:
            raise IndexError(f'too many indices for a 3-axis view: {key}')
        key = key + (slice(None),) * (3 - len(key))
        rows, steps, feats = key
        if _is_full_slice(steps):
            taken = self._rows(rows)
            if isinstance(taken, np.ndarray):          # rows was one integer
                return taken if _is_full_slice(feats) else taken[:, feats]
            return taken if _is_full_slice(feats) else taken.select_features(feats)
        taken = self._rows(rows)
        if isinstance(taken, np.ndarray):
            return taken[steps, feats]
        return taken.materialise()[:, steps, feats]

    # ---- identity, for the search's cache keys ----

    def kirby_identity_bytes(self) -> bytes:
        """Bytes that name this view's content, without gathering a window.

        The panel's identity, the rule's name, N, the dtype, the shape, the
        entity and time step of every sample, and which features the view
        holds. Two views whose windows hold the same numbers give the same
        bytes; the gathered windows are never built.
        """
        h = hashlib.sha1()
        h.update(b'kirby.timeseries.WindowedView|v1|')
        h.update(self._source.panel_identity())
        h.update(f'|{self.window_rule}|{self.n_steps}|{self._dtype}|'
                 f'{self.shape}|'.encode())
        h.update(np.ascontiguousarray(self.entity).tobytes())
        h.update(np.ascontiguousarray(self.time_step).tobytes())
        if self._feature_index is None:
            h.update(b'|features:all')
        else:
            h.update(b'|features:')
            h.update(np.ascontiguousarray(self._feature_index).tobytes())
        return h.digest()
