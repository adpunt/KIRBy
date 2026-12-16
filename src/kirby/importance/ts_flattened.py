"""Her three candidates that make every time step a sample.

Brief section 7:

    "Three more candidate methods: each time step becomes a sample carrying its
    sample's label, with the same features, so the input is
    (samples x time steps) by features. Each of lightgbm_gain, treeshap and
    deeplift on that input is its own importance method name. Each gives one
    score per original feature."

Her words behind it, 2026-12-14: asked which conversion into vectors makes more
sense for importance scoring, "yes let's try that then" to each time step as a
sample.

So the view of (samples, time steps, features) becomes a matrix of
(samples x time steps) by features, every row carrying the label of the sample
it came from, and one of KIRBy's own vector importance methods scores it.
`kirby.hybrid.compute_feature_importance` takes that matrix unchanged and
answers one score per feature, so nothing reduces anything afterwards: the
features are the original features.

A per-time-step sample's window overlaps its neighbours', so one panel cell
appears in up to N rows of the matrix, each time with a different label. That is
what she asked for.

Two things this module does and the vector code does not:

- The matrix is built a batch at a time, never by materialising the view. On
  FI-2010 the matrix is 394,337 x 100 rows of 144 features.
- The call runs in a child process with a hard limit, because her 20-minute
  limit cannot otherwise be kept: a clock check cannot interrupt one long call
  inside LightGBM, shap or torch, and only killing the process can. The same
  separation keeps the local machine's own fault at bay -- a multi-threaded
  LightGBM fit after torch has started in one process ends in signal 11 on
  macOS, which is why f41 also runs torch and tree models apart.

Not changed here, and worth knowing before the scores are read: the
`lightgbm_gain` and `treeshap` branches of `compute_feature_importance` run
`np.nan_to_num` on their input, so a missing value reaches those two trees as a
0 and not as a missing value.
"""
import os
import pickle
import shutil
import time
import uuid
from typing import Optional

import numpy as np

from ..models.ts_common import ClassCoding, describe_input, is_windowed_view
from .ts_deadline import (IMPORTANCE_TIMEOUT_SECONDS, Deadline,
                          ImportanceTimeout)
from .ts_methods import (FLATTENED_VECTOR_METHOD, HER_NAMES, check_method,
                         is_flattened_method)

__all__ = ['FLATTENED_BATCH_ROWS', 'child_main', 'flattened_feature_importance',
           'flattened_matrix', 'scratch_dir']

# How many samples of the view one batch of the matrix is built from. Changes
# memory and speed, never a score.
FLATTENED_BATCH_ROWS = 4096


def scratch_dir():
    """Where the matrix is written when the call runs in a child process.

    Under `KIRBY_CACHE_DIR`, so no path here names one machine's hardware and
    nothing is written to the boot disk's temporary folder.
    """
    from ..paths import cache_dir
    return cache_dir('ts_importance_scratch')


def flattened_matrix(X, labels, *, dtype=np.float32, out=None,
                     batch_rows: int = FLATTENED_BATCH_ROWS,
                     transform=None, deadline: Optional[Deadline] = None):
    """`(matrix, repeated labels)` with each time step as its own sample.

    `out` is an array to fill, which lets the caller hand in a memory-mapped
    file instead of asking for the whole matrix in memory.
    """
    n_samples, n_time_steps, n_features = describe_input(
        X, 'the matrix of each time step as a sample')
    labels = np.asarray(labels).ravel()
    if labels.shape[0] != n_samples:
        raise ValueError(f'{labels.shape[0]} labels for {n_samples} samples')
    shape = (n_samples * n_time_steps, n_features)
    if out is None:
        out = np.empty(shape, dtype=dtype)
    elif tuple(out.shape) != shape:
        raise ValueError(f'out has shape {tuple(out.shape)}, not {shape}')
    for start in range(0, n_samples, int(batch_rows)):
        if deadline is not None:
            deadline.check()
        stop = min(n_samples, start + int(batch_rows))
        rows = np.arange(start, stop)
        if is_windowed_view(X):
            block = X.take_samples(rows).materialise()
        else:
            block = np.asarray(X)[rows]
        block = np.asarray(block, dtype=dtype)
        if transform is not None:
            block = np.asarray(transform(block), dtype=dtype)
        out[start * n_time_steps:stop * n_time_steps] = block.reshape(
            -1, n_features)
    return out, np.repeat(labels, n_time_steps)


def _vector_scores(matrix, labels, *, vector_method: str, is_clf: bool,
                   groups=None, settings: Optional[dict] = None):
    """KIRBy's own vector importance method on the matrix."""
    from ..hybrid import compute_feature_importance

    settings = dict(settings or {})
    scores = compute_feature_importance(
        {'flattened': matrix}, labels, method=vector_method, groups=groups,
        is_clf=bool(is_clf), **settings)
    return np.asarray(scores['flattened'], dtype=np.float64)


def child_main(folder: str) -> None:
    """What the child process runs: read the folder, score, write, exit.

    The matrix is read as a memory map, so the child adds no copy of it.
    """
    matrix = np.load(os.path.join(folder, 'matrix.npy'), mmap_mode='r')
    labels = np.load(os.path.join(folder, 'labels.npy'))
    with open(os.path.join(folder, 'settings.pkl'), 'rb') as handle:
        settings = pickle.load(handle)
    groups_path = settings.pop('groups_path', None)
    settings['groups'] = (None if groups_path is None
                          else np.load(groups_path, allow_pickle=False))
    scores = _vector_scores(matrix, labels, **settings)
    np.save(os.path.join(folder, 'scores.npy'),
            np.asarray(scores, dtype=np.float64))


# What the child is told to run. A fresh interpreter and not
# `multiprocessing`: the 'spawn' start method re-imports the parent's main
# module in the child, which is a script here and need not be importable at
# all, and the 'fork' method would copy a process that already holds torch and
# its threads. A fresh interpreter also keeps the local machine's own fault
# away, where a multi-threaded LightGBM fit after torch has started in the same
# process ends in signal 11.
_CHILD_COMMAND = ('import sys; '
                  'from kirby.importance.ts_flattened import child_main; '
                  'child_main(sys.argv[1])')


def _run_in_child(matrix_path, labels, settings, *, seconds, who: str,
                  folder) -> np.ndarray:
    """Score in a child interpreter and kill it when the limit passes."""
    import subprocess
    import sys

    np.save(os.path.join(folder, 'labels.npy'), labels)
    # The repeated groups go to a file of their own: on FI-2010 they are
    # 39 million entries, and the settings are read by the child as a pickle.
    settings = dict(settings)
    groups = settings.pop('groups', None)
    if groups is not None:
        groups_path = os.path.join(folder, 'groups.npy')
        np.save(groups_path, np.asarray(groups))
        settings['groups_path'] = groups_path
    with open(os.path.join(folder, 'settings.pkl'), 'wb') as handle:
        pickle.dump(settings, handle)
    out_path = os.path.join(folder, 'scores.npy')

    environment = dict(os.environ)
    on_path = [p for p in sys.path if p]
    environment['PYTHONPATH'] = os.pathsep.join(on_path)
    started = time.perf_counter()
    try:
        finished = subprocess.run(
            [sys.executable, '-c', _CHILD_COMMAND, str(folder)],
            env=environment, capture_output=True, text=True,
            timeout=None if seconds is None else float(seconds))
    except subprocess.TimeoutExpired:
        raise ImportanceTimeout(
            f'{who} passed its limit of {float(seconds):.0f} s; the '
            f'interpreter scoring it was killed and no score is kept.')
    if finished.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(
            f'{who}: the interpreter scoring it ended with exit code '
            f'{finished.returncode} after {time.perf_counter() - started:.1f} '
            f's: {finished.stderr.strip()[-400:]}')
    return np.load(out_path)


def flattened_feature_importance(X, labels, *, method: str,
                                 task_type: str = 'regression',
                                 groups=None, transform=None,
                                 run_in_process: bool = True,
                                 batch_rows: int = FLATTENED_BATCH_ROWS,
                                 vector_settings: Optional[dict] = None,
                                 timeout_seconds: Optional[float]
                                 = IMPORTANCE_TIMEOUT_SECONDS,
                                 **ignored) -> np.ndarray:
    """One score per feature, with each time step of the view as a sample.

    `run_in_process` false scores in this process instead, which no limit can
    interrupt; it is for a test small enough to finish.
    """
    check_method(method)
    if not is_flattened_method(method):
        raise ValueError(f'{method} does not make each time step a sample')
    vector_method = FLATTENED_VECTOR_METHOD[method]
    who = f'{HER_NAMES[method]}'
    deadline = Deadline(timeout_seconds, who)
    n_samples, n_time_steps, n_features = describe_input(X, who)

    is_clf = task_type == 'classification'
    if task_type not in ('classification', 'regression'):
        raise ValueError(
            f"task_type must be 'classification' or 'regression', not "
            f"{task_type!r}")
    if is_clf:
        # DeepLIFT's cross entropy and LightGBM's `multiclass` both need
        # 0..K-1; FI-2010's classes are 1, 2, 3 and LOBench's -1, 0, 1.
        coding = ClassCoding(np.asarray(labels).ravel())
        labels = coding.encode(np.asarray(labels).ravel())

    repeated_groups = (None if groups is None
                       else np.repeat(np.asarray(groups).ravel(),
                                      n_time_steps))
    settings = dict(vector_method=vector_method, is_clf=is_clf,
                    groups=repeated_groups, settings=vector_settings)

    if not run_in_process:
        matrix, repeated = flattened_matrix(
            X, labels, batch_rows=batch_rows, transform=transform,
            deadline=deadline)
        scores = _vector_scores(matrix, repeated, **settings)
    else:
        folder = os.path.join(str(scratch_dir()),
                              f'{method}-{uuid.uuid4().hex[:12]}')
        os.makedirs(folder, exist_ok=True)
        try:
            matrix_path = os.path.join(folder, 'matrix.npy')
            memmap = np.lib.format.open_memmap(
                matrix_path, mode='w+', dtype=np.float32,
                shape=(n_samples * n_time_steps, n_features))
            _, repeated = flattened_matrix(
                X, labels, out=memmap, batch_rows=batch_rows,
                transform=transform, deadline=deadline)
            memmap.flush()
            del memmap
            scores = _run_in_child(
                matrix_path, repeated, settings,
                seconds=None if timeout_seconds is None
                else max(1.0, deadline.remaining()),
                who=who, folder=folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.shape != (n_features,) or not np.isfinite(scores).all():
        raise ValueError(
            f'{who}: the scores are not {n_features} finite numbers')
    return scores
