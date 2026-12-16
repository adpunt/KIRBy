"""One transformation of per-series or per-time-step input into one vector view.

With the flag for transformation into vectors on, "each transformation in her S
or T table is its own vector view of the same samples. Allocation splits the
budget across those views" (brief section 5). This file holds the part every
transformation shares:

- `Transformation`: which library computes the features, and in what chunks.
  It is a port of f41's `Transformer`
  (`tests/experiments/framework/f41_transform_to_vector_scores.py`, lines
  253-368, read in the working tree on 2026-12-16), with the settings her
  tables give passed in instead of taken from f41's command line. The f41
  scripts are not edited.
- `VectorView`: one named view, as a per-fold factory. The hybrid search's
  per-fold hook calls a factory as `factory(train_idx, val_idx, train_labels)`
  and takes back `(train features, held-out features)`
  (`find_best_hybrid.py`, `_precompute_fold_reps`, the call at line 4780 of the
  working tree on 2026-12-16). A transformation that reads labels -- tsfresh's
  selected features -- is fitted on the fold's training rows and their labels
  only, so no held-out label reaches it.
- the size check f41 runs before computing anything, and the three ways a view
  is recorded as failed instead of stopping the run.

Input: a `WindowedView` of (samples, N, features) for per-time-step input, or a
(samples, time steps, features) array for per-series input. Either is read in
chunks, never whole: one chunk of windows holds at most `CHUNK_BYTES`, which is
f41's own figure. Every library here wants (samples, features, time steps), so
`iter_sample_chunks` transposes each chunk as it is gathered.

The size check, and what a failure does
---------------------------------------
Brief section 5: "Keep f41's size check before computing. A transformation too
large to compute, or one that returns 0 features (tsfresh selected on Speck),
is recorded as failed for that dataset with its size, and the run continues with
the other views."

f41's check (`f41_transform_to_vector_scores.py:664-678`) asks the
transformation how many features it would give, multiplies by the samples and
by 8 bytes, and refuses above `--max-feature-matrix-gb`. That argument has no
default and f41's own job files never pass it, so the limit is a named input
here with no default: pass a number of gigabytes, or pass None to run with no
limit, which is what f41 does when the argument is absent.

A view that fails raises, and the raise is what records it: the per-fold hook
in `find_best_hybrid._precompute_fold_reps` catches a factory's exception,
prints the view name with the error, drops that view from every fold, and goes
on with the rest. Every exception here carries the feature count and the size in
gigabytes in its message, so the record carries the size.
"""
import time
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .transform_kernels import (
    n_signature_features,
    tsf_bounds_whole_halves_quarters,
    tsf_set,
    tsf_statistic_names,
)
from .windowed_view import WindowedView

__all__ = [
    'CHUNK_BYTES',
    'KIND_QUANT',
    'KIND_TSFRESH_ALL',
    'KIND_TSF_SET',
    'KIND_TSFRESH_SELECTED',
    'KIND_CATCH22',
    'KIND_SIGNATURES',
    'TRANSFORMATION_KINDS',
    'KINDS_REFUSING_MISSING_VALUES',
    'size_limit_for_job_memory',
    'TransformationFailed',
    'TransformationTooLarge',
    'TransformationGivesNoFeatures',
    'TransformationNotAvailable',
    'Transformation',
    'VectorView',
    'feature_matrix_gigabytes',
    'gather_features_first',
    'iter_sample_chunks',
    'rows_per_chunk',
    'view_n_features',
    'view_n_samples',
    'view_n_steps',
]

# One chunk of windows, as float64, before the transformation runs:
# `f41_transform_to_vector_scores.py:154`.
CHUNK_BYTES = 256 * 2 ** 20

KIND_QUANT = 'quant'
KIND_TSFRESH_ALL = 'tsfresh_all'
KIND_TSF_SET = 'tsf_set'
KIND_TSFRESH_SELECTED = 'tsfresh_selected'
KIND_CATCH22 = 'catch22'
KIND_SIGNATURES = 'signatures'

# The six rows her per-series table holds, in its own order. Her per-time-step
# table holds the same six and two more, which are built in
# `transform_lagged.py` and `transform_calendar.py`.
TRANSFORMATION_KINDS: Tuple[str, ...] = (
    KIND_QUANT,
    KIND_TSFRESH_ALL,
    KIND_TSF_SET,
    KIND_TSFRESH_SELECTED,
    KIND_CATCH22,
    KIND_SIGNATURES,
)

# aeon refuses a missing value: QUANT, catch22 and TSFresh all raise
# "Data seen by instance of ... has missing values" (measured on 2026-12-15 by
# the chat that mapped f41). The statistic set and the signatures pass a missing
# value through, and KIRBy's own `_impute_nan` fills what is left with the
# training median. So a view of one of these three kinds has to be given a
# filled view: `PerFoldPreprocessing.transform(view, missing=MISSING_FILLED)`.
KINDS_REFUSING_MISSING_VALUES: Tuple[str, ...] = (
    KIND_QUANT, KIND_CATCH22, KIND_TSFRESH_ALL, KIND_TSFRESH_SELECTED,
)

# tsfresh's comprehensive set. Her per-series table's row is "tsfresh, all of
# it (FreshPRINCE)" and brief section 5 says "tsfresh 'all of it' is the
# comprehensive set"; the selected-features row is "TSFreshRelevant on the
# comprehensive set, fitted inside each fold". f41 extracted the efficient set
# instead, which she allowed for f41 alone ("sure do efficient for now, this is
# a basic test. make note that this has to be expanded for actual kirby").
TSFRESH_PARAMETERS = 'comprehensive'


# ───────────────────────── a view that failed ─────────────────────────


class TransformationFailed(RuntimeError):
    """One transformation that gives no usable view of one dataset.

    The message carries the feature count and the size in gigabytes where they
    are known, because brief section 5 records a failed transformation "for
    that dataset with its size".
    """

    def __init__(self, message: str, *, view_name: str, kind: str,
                 reason: str, n_features: Optional[int] = None,
                 gigabytes: Optional[float] = None):
        super().__init__(message)
        self.view_name = view_name
        self.kind = kind
        self.reason = reason
        self.n_features = n_features
        self.gigabytes = gigabytes

    def record(self) -> dict:
        """What a run writes down about this failure."""
        return {
            'view': self.view_name,
            'transformation': self.kind,
            'reason': self.reason,
            'n_features': self.n_features,
            'feature_matrix_gb_float64': self.gigabytes,
            'error': f'{type(self).__name__}: {self}',
        }


class TransformationTooLarge(TransformationFailed):
    """The feature matrix is larger than the limit in gigabytes."""


class TransformationGivesNoFeatures(TransformationFailed):
    """The transformation returned 0 features."""


class TransformationNotAvailable(TransformationFailed):
    """The transformation cannot be computed on this dataset at all."""


def feature_matrix_gigabytes(n_features: int, n_samples: int,
                             itemsize: int = 8) -> float:
    """f41's size of the feature matrix: features x samples x 8 bytes.

    `f41_transform_to_vector_scores.py:672` counts float64, which is what the
    transformation returns before it is cast down.
    """
    return float(n_features) * float(n_samples) * itemsize / 2 ** 30


def size_limit_for_job_memory(job_memory_gib: float) -> float:
    """The size check's limit for a job holding `job_memory_gib` of memory.

    The limit is the job's own memory, and the reason it is not less is the two
    units the number is counted in. `feature_matrix_gigabytes` counts float64,
    as f41 does, while `VectorView` hands back float32, so a view the check
    measures at the job's memory occupies half of it. The search holds that
    view's training block and its held-out block, which together are the whole
    sample count, so half the job is what the view needs and the other half is
    what the importance methods and the downstream model fit inside.

    A job's memory is what `--mem` asks for. Nothing here reads Slurm.
    """
    if not (job_memory_gib > 0):
        raise ValueError(f'job memory must be above 0, not {job_memory_gib}')
    return float(job_memory_gib)


# ───────────────────────── reading a view in chunks ─────────────────────────


def view_n_samples(view) -> int:
    return int(view.shape[0])


def view_n_steps(view) -> int:
    return int(view.shape[1])


def view_n_features(view) -> int:
    """The width of a view. Features sit on the last axis."""
    return int(view.shape[-1])


def rows_per_chunk(n_features: int, n_steps: int, *, kind: Optional[str] = None,
                   chunk_bytes: int = CHUNK_BYTES) -> int:
    """How many samples one gathered chunk holds.

    f41's `Transformer._rows_per_chunk`
    (`f41_transform_to_vector_scores.py:268-272`): one chunk of windows under
    `CHUNK_BYTES` as float64, and for the signatures the OUTPUT is what is kept
    under it instead, because the signature of one sample is far larger than its
    window.
    """
    per = int(n_features) * int(n_steps) * 8
    if kind == KIND_SIGNATURES:
        per = max(per, n_signature_features(n_features) * 8 * 3,
                  (int(n_features) + 1) ** 4 * 8 * 6)
    return max(1, int(chunk_bytes // max(1, per)))


def gather_features_first(view, index, dtype=np.float64) -> np.ndarray:
    """The named samples of a view as (samples, features, time steps).

    A `WindowedView` gathers its windows in its own batches; an array is
    indexed. Either way the features move off the last axis, because every
    library here -- aeon, tsfresh, and the two numpy transformations -- reads
    (samples, features, time steps).
    """
    index = np.asarray(index, dtype=np.int64)
    if isinstance(view, WindowedView):
        block = view.take_samples(index).materialise()
    else:
        block = np.asarray(view)[index]
    if block.ndim != 3:
        raise ValueError(
            'a view of per-series or per-time-step input is (samples, time '
            f'steps, features); this one gathered shape {block.shape}')
    return np.ascontiguousarray(block.transpose(0, 2, 1), dtype=dtype)


def iter_sample_chunks(view, index=None, *, kind: Optional[str] = None,
                       chunk_bytes: int = CHUNK_BYTES, dtype=np.float64):
    """Gather a view chunk by chunk, as (samples, features, time steps).

    Yields `(start, stop, chunk)`, where start and stop count positions inside
    `index` (inside the view, when no index is given).
    """
    n_features = view_n_features(view)
    n_steps = view_n_steps(view)
    if index is None:
        index = np.arange(view_n_samples(view), dtype=np.int64)
    else:
        index = np.asarray(index, dtype=np.int64)
    rows = rows_per_chunk(n_features, n_steps, kind=kind,
                          chunk_bytes=chunk_bytes)
    for start in range(0, index.shape[0], rows):
        stop = min(start + rows, index.shape[0])
        yield start, stop, gather_features_first(view, index[start:stop], dtype)


def _chunk_getter(view, index, *, kind: Optional[str] = None,
                  dtype=np.float64) -> Callable[[int, int], np.ndarray]:
    """f41's `get_chunk(a, b) -> X[a:b]` as (b - a, features, time steps)."""
    index = np.asarray(index, dtype=np.int64)

    def get(a: int, b: int) -> np.ndarray:
        return gather_features_first(view, index[a:b], dtype)

    return get


# ───────────────────────── which library, and its settings ────────────────


class Transformation:
    """One transformation, and the chunked run that computes it.

    A port of f41's `Transformer`
    (`f41_transform_to_vector_scores.py:258-373`). What is different:

    - the settings her tables give are arguments, not f41's command line. QUANT
      takes its interval depth and quantile divisor, because her per-time-step
      table wants "quantiles over the whole last-N window only" (interval depth
      1) where her per-series table wants aeon's own depth of 6; the statistic
      set takes its intervals, because her per-time-step table wants 3 features
      per feature of the panel and f41 always computes 21;
    - tsfresh extracts the comprehensive set, for both the "all of it" view and
      the selected-features view, where f41 extracted the efficient set;
    - the signatures always use the numpy port, so the Mac and the server give
      the same numbers (esig does not install on the server);
    - `n_features_probe` counts the statistic set from its intervals instead of
      f41's hard-coded 21, and asks aeon for QUANT's count, which depends on
      the interval depth.

    `reads_labels` is True for the selected-features view alone. Everything else
    learns nothing from the data, so its features are the same in every fold.
    """

    def __init__(self, kind: str, *,
                 interval_depth: Optional[int] = None,
                 quantile_divisor: Optional[int] = None,
                 tsf_bounds: Optional[Sequence[Tuple[int, int]]] = None,
                 tsfresh_parameters: str = TSFRESH_PARAMETERS,
                 ml_task: str = 'auto',
                 n_jobs: int = 1,
                 chunk_bytes: int = CHUNK_BYTES):
        if kind not in TRANSFORMATION_KINDS:
            raise ValueError(
                f'{kind!r} is not one of her transformations; they are '
                + ', '.join(TRANSFORMATION_KINDS))
        if kind == KIND_QUANT and (interval_depth is None
                                   or quantile_divisor is None):
            raise ValueError(
                'QUANT needs its interval depth and quantile divisor: her '
                'per-series table gives 6 and 4, and her per-time-step table '
                'wants the quantiles of the whole last-N window only, which is '
                'interval depth 1')
        self.kind = kind
        self.interval_depth = interval_depth
        self.quantile_divisor = quantile_divisor
        self.tsf_bounds = None if tsf_bounds is None else [
            (int(a), int(b)) for a, b in tsf_bounds]
        self.tsfresh_parameters = tsfresh_parameters
        self.ml_task = ml_task
        self.n_jobs = int(n_jobs)
        self.chunk_bytes = int(chunk_bytes)
        self.backend: Optional[str] = None
        self.notes: Dict[str, object] = {}
        self.t = None
        self.rel = None
        self.sel = None

    # f41 keeps the fitted transformer on the object. One per fold is needed
    # here, because the selected-features view is fitted inside each fold.
    def fresh(self) -> 'Transformation':
        """Another transformation with the same settings and nothing fitted."""
        return type(self)(
            self.kind, interval_depth=self.interval_depth,
            quantile_divisor=self.quantile_divisor, tsf_bounds=self.tsf_bounds,
            tsfresh_parameters=self.tsfresh_parameters, ml_task=self.ml_task,
            n_jobs=self.n_jobs, chunk_bytes=self.chunk_bytes)

    @property
    def reads_labels(self) -> bool:
        return self.kind == KIND_TSFRESH_SELECTED

    def settings(self) -> dict:
        """Every setting that changes a number this transformation returns."""
        out: Dict[str, object] = {'transformation': self.kind}
        if self.kind == KIND_QUANT:
            out['interval_depth'] = self.interval_depth
            out['quantile_divisor'] = self.quantile_divisor
        if self.kind == KIND_TSF_SET:
            out['intervals'] = self.tsf_bounds
        if self.kind in (KIND_TSFRESH_ALL, KIND_TSFRESH_SELECTED):
            out['tsfresh_parameters'] = self.tsfresh_parameters
        if self.kind == KIND_TSFRESH_SELECTED:
            out['ml_task'] = self.ml_task
        return out

    # ---- the library ----

    def _make(self):
        k = self.kind
        if k == KIND_TSF_SET:
            self.backend = 'numpy (kirby.timeseries.transform_kernels.tsf_set)'
            return None
        if k == KIND_SIGNATURES:
            # f41 prefers aeon's own transformer where esig imports. The numpy
            # port is used on both machines here, because esig does not install
            # on the server and the two give the same numbers to 4e-16 on the
            # per-series data (signature_check of 2026-12-03).
            self.backend = ('numpy port of aeon SignatureTransformer '
                            '(kirby.timeseries.transform_kernels)')
            return None
        if k == KIND_QUANT:
            from aeon.transformations.collection.interval_based import (
                QUANTTransformer)
            self.backend = (f'aeon QUANTTransformer(interval_depth='
                            f'{self.interval_depth}, quantile_divisor='
                            f'{self.quantile_divisor})')
            return QUANTTransformer(interval_depth=self.interval_depth,
                                    quantile_divisor=self.quantile_divisor)
        if k == KIND_CATCH22:
            from aeon.transformations.collection.feature_based import Catch22
            self.backend = 'aeon Catch22'
            return Catch22(n_jobs=self.n_jobs)
        if k == KIND_TSFRESH_ALL:
            from aeon.transformations.collection.feature_based import TSFresh
            self.backend = f'aeon TSFresh {self.tsfresh_parameters}'
            return TSFresh(default_fc_parameters=self.tsfresh_parameters,
                           n_jobs=self.n_jobs, disable_progressbar=True)
        if k == KIND_TSFRESH_SELECTED:
            from aeon.transformations.collection.feature_based import (
                TSFresh, TSFreshRelevant)
            rel = TSFreshRelevant(
                default_fc_parameters=self.tsfresh_parameters,
                n_jobs=self.n_jobs, disable_progressbar=True,
                ml_task=self.ml_task)
            self.rel = rel
            self.backend = (f'aeon TSFreshRelevant pipeline '
                            f'({self.tsfresh_parameters}): TSFresh then '
                            f'tsfresh FeatureSelector')
            return TSFresh(default_fc_parameters=self.tsfresh_parameters,
                           n_jobs=self.n_jobs, disable_progressbar=True)
        raise ValueError(self.kind)

    def _apply(self, t, X, fit, y=None):
        if self.kind == KIND_TSF_SET:
            return tsf_set(X, self.tsf_bounds)
        if self.kind == KIND_SIGNATURES:
            from .transform_kernels import signatures_numpy
            return signatures_numpy(X)
        X = X.astype(np.float64)
        if fit:
            return np.asarray(t.fit_transform(X, y), dtype=np.float64)
        return np.asarray(t.transform(X), dtype=np.float64)

    def run(self, get_chunk: Callable[[int, int], np.ndarray], n: int, c: int,
            T: int, fit: bool, y=None) -> np.ndarray:
        """f41's `Transformer.run`: `get_chunk(a, b)` -> (b - a, c, T).

        With `fit` the transformation is built first and fitted on the first
        chunk; the rest of the chunks are transformed. The selected-features
        view extracts every chunk and then selects once, over the whole matrix,
        which is the only step that reads `y`.
        """
        if fit:
            self.t = self._make()
        rows = rows_per_chunk(c, T, kind=self.kind, chunk_bytes=self.chunk_bytes)
        bounds = [(a, min(n, a + rows)) for a in range(0, n, rows)]
        self.notes['chunks_' + ('train' if fit else 'held_out')] = len(bounds)
        parts = []
        for i, (a, b) in enumerate(bounds):
            X = get_chunk(a, b)
            if self.kind == KIND_TSFRESH_SELECTED:
                parts.append(np.asarray(
                    self.t.fit_transform(X.astype(np.float64))
                    if (fit and i == 0) else self.t.transform(X.astype(np.float64)),
                    dtype=np.float64))
            else:
                parts.append(self._apply(
                    self.t, X, fit and i == 0,
                    y[a:b] if (y is not None and fit) else None))
        if not parts:
            return np.zeros((0, 0), dtype=np.float64)
        F = np.concatenate(parts, 0) if len(parts) > 1 else parts[0]
        if self.kind == KIND_TSFRESH_SELECTED:
            from tsfresh.transformers.feature_selector import FeatureSelector
            rel = self.rel
            if fit:
                self.sel = FeatureSelector(
                    n_jobs=rel.default_fc_parameters_['n_jobs'],
                    chunksize=rel.default_fc_parameters_['chunksize'],
                    ml_task=rel.ml_task, **rel.default_fs_parameters_)
                self.notes['tsfresh_features_before_selection'] = int(F.shape[1])
                F = self.sel.fit_transform(F, y)
            else:
                F = self.sel.transform(F)
            F = np.asarray(F, dtype=np.float64)
        return F

    # ---- how many features, before any of them is computed ----

    def n_features_probe(self, X2: Optional[np.ndarray], c: int,
                         y2=None) -> int:
        """The feature count, from the formula where there is one.

        f41's `Transformer.n_features_probe`
        (`f41_transform_to_vector_scores.py:351-373`), with the two counts her
        tables change: the statistic set is 3 per feature per interval, not
        f41's 21, and QUANT's count follows the interval depth, so it is asked
        of aeon on two samples instead of assumed.

        The signatures, the statistic set and catch22 need no data at all, so
        `X2` may be None for them and the size check costs nothing.
        """
        c = int(c)
        if self.kind == KIND_SIGNATURES:
            return n_signature_features(c)
        if self.kind == KIND_TSF_SET:
            bounds = self.tsf_bounds
            if bounds is None:
                if X2 is None:
                    raise ValueError(
                        'the statistic set over f41\'s whole series, halves '
                        'and quarters needs the window length to count its '
                        'features')
                bounds = tsf_bounds_whole_halves_quarters(X2.shape[2])
            return c * 3 * len(bounds)
        if self.kind == KIND_CATCH22:
            return c * 22
        if X2 is None:
            raise ValueError(
                f'{self.kind} counts its features by running on two samples, '
                'so it needs them')
        if self.kind in (KIND_TSFRESH_ALL, KIND_TSFRESH_SELECTED):
            # tsfresh computes the same calculators on every feature of the
            # panel: one feature's count times c. For the selected-features
            # view that is the count BEFORE selection, an upper bound.
            from aeon.transformations.collection.feature_based import TSFresh
            tt = TSFresh(default_fc_parameters=self.tsfresh_parameters,
                         n_jobs=1, disable_progressbar=True)
            one = np.asarray(tt.fit_transform(
                np.asarray(X2[:, :1], np.float64)))
            return c * int(one.shape[1])
        probe = self.fresh()
        probe.t = probe._make()
        return int(probe._apply(probe.t, X2, True, y2).shape[1])


# ───────────────────────── one named vector view ─────────────────────────


def _clean(F: np.ndarray) -> Tuple[np.ndarray, int]:
    """f41's `_clean` (`f41_transform_to_vector_scores.py:539-543`).

    An infinite value becomes a missing value, which KIRBy's `_impute_nan`
    fills with the training median.
    """
    F = np.asarray(F, dtype=np.float64)
    n_inf = int(np.isinf(F).sum())
    F[~np.isfinite(F)] = np.nan
    return F, n_inf


class VectorView:
    """One transformation of one dataset's samples, as a per-fold factory.

    Calling it is the hybrid search's per-fold hook:
    `factory(train_idx, val_idx, train_labels)` gives back
    `(train features, held-out features)`, both (samples, features).

    Arguments
    ---------
    name : the view's name, which is what the blueprint and the record carry.
    transformation : a `Transformation`.
    view : a `WindowedView` of (samples, N, features), or a
        (samples, time steps, features) array.
    max_feature_matrix_gb : the limit of f41's size check, in gigabytes of
        float64. No default: pass a number, or None to compute with no limit,
        which is what f41 does when its own argument is absent. A view above the
        limit raises `TransformationTooLarge` before a window is gathered.
    dtype : the dtype of the matrix handed back. float32, as f41 saves its own
        feature matrices and as the vector path then fits on them.
    prepare : optional `prepare(view, train_idx, val_idx) -> view`, called once
        per fold before the transformation runs. This is the seam the per-fold
        preprocessing of `kirby.timeseries.preprocess` needs: with a `prepare`
        given, a transformation is computed once per fold, on that fold's
        scaled and filled view; with none, a transformation that learns nothing
        from the data is computed once for every sample and then sliced, which
        is what f41 does.
    feature_names : optional names of the panel's features, used to name the
        statistic set's output features.
    """

    def __init__(self, name: str, transformation: Transformation, view, *,
                 max_feature_matrix_gb: Optional[float],
                 dtype=np.float32,
                 prepare: Optional[Callable] = None,
                 feature_names: Optional[Sequence[str]] = None,
                 verbose: bool = False):
        self.name = str(name)
        self.transformation = transformation
        self.view = view
        self.max_feature_matrix_gb = (None if max_feature_matrix_gb is None
                                      else float(max_feature_matrix_gb))
        self.dtype = np.dtype(dtype)
        self.prepare = prepare
        self.panel_feature_names = (None if feature_names is None
                                    else [str(x) for x in feature_names])
        self.verbose = bool(verbose)
        self.notes: Dict[str, object] = {}
        self._whole: Optional[np.ndarray] = None
        self._n_features_expected: Optional[int] = None

    def __repr__(self) -> str:
        return (f'VectorView(name={self.name!r}, '
                f'transformation={self.transformation.kind!r}, '
                f'samples={view_n_samples(self.view)}, '
                f'panel_features={view_n_features(self.view)})')

    @property
    def kind(self) -> str:
        return self.transformation.kind

    @property
    def reads_labels(self) -> bool:
        return self.transformation.reads_labels

    def settings(self) -> dict:
        """Every setting of this view that changes a number it returns."""
        out = dict(self.transformation.settings())
        out['view'] = self.name
        out['n_steps'] = view_n_steps(self.view)
        out['panel_features'] = view_n_features(self.view)
        return out

    # ---- the size check, before anything is computed ----

    def n_features_expected(self, view=None) -> int:
        """How many features this view would hold.

        Free for the signatures, the statistic set and catch22. For QUANT and
        tsfresh it is two samples through the library, which is f41's own probe.

        `view` is the view the two probe samples are taken from. The default is
        the dataset's own view, which is right for a transformation with no
        per-fold preparation. With one, pass THE PREPARED view: QUANT refuses a
        missing value, and the two probe samples of the corporate bond panel
        carry them, so the probe raised "Data seen by instance of
        QUANTTransformer has missing values" and the whole QUANT row of her
        per-time-step table was recorded as not built -- on a panel whose
        missing values the per-fold preparation fills before QUANT ever sees
        them.
        """
        if self._n_features_expected is None:
            if view is None:
                view = self.view
            needs_data = self.kind not in (
                KIND_SIGNATURES, KIND_TSF_SET, KIND_CATCH22)
            if (self.kind == KIND_TSF_SET
                    and self.transformation.tsf_bounds is None):
                # Only f41's whole-series-halves-quarters form, which reads the
                # window length off the data.
                needs_data = True
            X2 = None
            if needs_data:
                take = min(2, view_n_samples(view))
                X2 = gather_features_first(view, np.arange(take))
            self._n_features_expected = int(
                self.transformation.n_features_probe(
                    X2, view_n_features(view)))
        return self._n_features_expected

    def check_size(self, n_samples: Optional[int] = None,
                   view=None) -> Tuple[int, float]:
        """f41's check: refuse above the limit, before computing.

        Returns `(features, gigabytes)`. Raises `TransformationTooLarge` with
        both numbers in its message when the matrix is above the limit.
        """
        if n_samples is None:
            n_samples = view_n_samples(self.view)
        n_features = self.n_features_expected(view)
        gigabytes = feature_matrix_gigabytes(n_features, n_samples)
        self.notes['n_features_expected'] = n_features
        self.notes['feature_matrix_gb_float64'] = gigabytes
        if (self.max_feature_matrix_gb is not None
                and gigabytes > self.max_feature_matrix_gb):
            raise TransformationTooLarge(
                f'{self.name}: {n_features} features x {n_samples} samples = '
                f'{gigabytes:.4g} GB as float64, above the limit of '
                f'{self.max_feature_matrix_gb:g} GB; not computed',
                view_name=self.name, kind=self.kind, reason='too_large',
                n_features=n_features, gigabytes=gigabytes)
        return n_features, gigabytes

    # ---- computing ----

    def _finish(self, F: np.ndarray, n_samples: int) -> np.ndarray:
        F, n_inf = _clean(F)
        if n_inf:
            self.notes['infinite_values_set_to_missing'] = int(
                self.notes.get('infinite_values_set_to_missing', 0)) + n_inf
        if F.shape[0] != n_samples:
            raise RuntimeError(
                f'{self.name}: the transformation returned {F.shape[0]} rows '
                f'for {n_samples} samples')
        if F.shape[1] == 0:
            gigabytes = feature_matrix_gigabytes(0, n_samples)
            raise TransformationGivesNoFeatures(
                f'{self.name}: the transformation returned 0 features for '
                f'{n_samples} samples ({gigabytes:.1f} GB), so there is '
                f'nothing to put in a view',
                view_name=self.name, kind=self.kind, reason='no_features',
                n_features=0, gigabytes=gigabytes)
        return np.ascontiguousarray(F, dtype=self.dtype)

    def _compute(self, view, index, fit: bool, labels,
                 transformation: Transformation) -> np.ndarray:
        n = int(np.asarray(index).shape[0])
        get_chunk = _chunk_getter(view, index, kind=self.kind)
        # One line before and one after, under verbose. tsfresh's comprehensive
        # set on 3,940 LSST light curves ran 45 minutes and printed nothing, so
        # a terminal watching a run with the flag on could not tell a
        # transformation in progress from a hang. `verbose` was stored on the
        # view and read nowhere. Her rule of 2026-10-05: post a line every few
        # minutes, because the terminal disconnects.
        _t0 = time.time()
        if self.verbose:
            print(f'    [{self.name}] {"fit+" if fit else ""}transform '
                  f'{n} samples x {view_n_steps(view)} time steps x '
                  f'{view_n_features(view)} features', flush=True)
        F = transformation.run(get_chunk, n, view_n_features(view),
                               view_n_steps(view), fit,
                               None if labels is None else np.asarray(labels))
        if self.verbose:
            print(f'    [{self.name}] {F.shape[1]} features in '
                  f'{time.time() - _t0:.1f}s', flush=True)
        self.notes.update(transformation.notes)
        self.notes['backend'] = transformation.backend
        return self._finish(F, n)

    def whole(self) -> np.ndarray:
        """Every sample's features, computed once.

        Only for a transformation that learns nothing from the data and that is
        given no `prepare`: QUANT, tsfresh's comprehensive set, the statistic
        set, catch22 and the signatures all return the same numbers in every
        fold, so one computation serves every fold.
        """
        if self.reads_labels:
            raise RuntimeError(
                f'{self.name} reads labels, so it is fitted inside each fold '
                f'and has no whole-dataset matrix')
        if self._whole is None:
            self.check_size(view_n_samples(self.view))
            index = np.arange(view_n_samples(self.view), dtype=np.int64)
            self._whole = self._compute(self.view, index, True, None,
                                        self.transformation.fresh())
        return self._whole

    def __call__(self, train_idx, val_idx, train_labels=None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """This fold's features: the training rows, then the held-out rows."""
        train_idx = np.asarray(train_idx, dtype=np.int64)
        val_idx = np.asarray(val_idx, dtype=np.int64)
        if self.prepare is None and not self.reads_labels:
            self.check_size(int(train_idx.shape[0] + val_idx.shape[0]))
            whole = self.whole()
            return whole[train_idx], whole[val_idx]
        # THE FOLD'S PREPARED VIEW, then the size check on it. The check's
        # two-sample probe reads the data for QUANT and for tsfresh, and QUANT
        # refuses a missing value, so checking the size of the raw view lost
        # the QUANT row of every panel that carries one. Nothing is computed in
        # between: `prepare` scales and fills the view and builds no feature
        # matrix, which is what the check guards against.
        view = self.view if self.prepare is None else self.prepare(
            self.view, train_idx, val_idx)
        self.check_size(int(train_idx.shape[0] + val_idx.shape[0]), view=view)
        transformation = self.transformation.fresh()
        if self.reads_labels and train_labels is None:
            raise ValueError(
                f'{self.name} selects its features with the labels, so the '
                f'fold\'s training labels are needed')
        with warnings.catch_warnings():
            # tsfresh's selection prints a warning per constant feature.
            warnings.simplefilter('ignore')
            train_features = self._compute(view, train_idx, True,
                                           train_labels, transformation)
            held_out_features = self._compute(view, val_idx, False, None,
                                              transformation)
        if held_out_features.shape[1] != train_features.shape[1]:
            raise RuntimeError(
                f'{self.name}: {train_features.shape[1]} features on the '
                f'training rows and {held_out_features.shape[1]} on the '
                f'held-out rows')
        return train_features, held_out_features

    # ---- names ----

    def feature_names(self, n_features: Optional[int] = None) -> List[str]:
        """One name per feature of this view.

        The statistic set's names say which statistic over which interval of
        which feature of the panel. Every other transformation is numbered:
        aeon and tsfresh order their output by feature of the panel, and f41
        never recorded the names.
        """
        panel_names = self.panel_feature_names
        if panel_names is None:
            panel_names = [f'f{i}' for i in range(view_n_features(self.view))]
        if self.kind == KIND_TSF_SET and self.transformation.tsf_bounds:
            return tsf_statistic_names(panel_names,
                                       self.transformation.tsf_bounds)
        if n_features is None:
            n_features = self.n_features_expected()
        return [f'{self.name}_{i}' for i in range(int(n_features))]
