#!/usr/bin/env python3
"""Framework experiment f41. Uses each dataset's published train/test split once, as the dataset's authors did. Her words, 2026-12-03: "these are standalone scripts meant to mimic the authors", "USE THEIR SPLITS". This is NOT a decision about folds in the KIRBy framework (src/kirby/, find_best_hybrid, run_dataset.py). Never carry "one split, no folds" into src/ or any other experiment.

Scores and seconds for every per-time-step model in
scratchpad/new_dataset_intake/grid_model_options_2026-12-02/final_lists_2026-12-02.md,
at every option in its per-time-step tables, on the per-time-step datasets of
that file, read from /Volumes/seagate/grid_t_data/<key>/ through each folder's
load.py.

Split (her decision 2026-12-03: "1 fold", "USE THEIR SPLITS"): each dataset's
published split, used once; no folds. From each folder's meta.json:
    fi2010            DeepLOB Setup 2 (TransLOB, LOBCAST, TLOB): days 1-7
                      training, days 8-10 test. Validation (models that use
                      one): LOBCAST / TLOB's last 20% of days 1-7 in file
                      order (stock 5, day 4 sample 3,740 to day 7); those
                      models train on the first 80%, the others on days 1-7.
    lobench           relative days 1-7 training, day 8 validation, days 9-10 test
    qlib_csi300_alpha158
                      training 2008-01-01..2014-12-31, validation 2015-01-01..
                      2016-12-31, test 2017-01-01..2020-08-01 (published_segments)
    master_last_day, master_window_8d
                      split.npy (0 training, 1 validation, 2 test, -1 none)
    corporate_bonds   training 2002-07..2010-06, validation 2010-07..2011-06,
                      test 2011-07..2020-08 (published_split)
    option_panel      the authors' protocol (GS25 IPCA_oos.m): refit every
                      month on all earlier months (expanding window) and
                      score the next month; 162 test months (0-based month
                      indices 161-322). Her decision, 2026-12-03 ("sure" to
                      monthly refits). One line's scores pool the 162 months'
                      predictions; per_month keeps each month's sizes and seconds.
Where a validation segment is published, models that use a validation set
use it and models that do not train on the training segment only.

Her goal (2026-12-02): "test everything in the final lists with the
appropriate datasets, and from those results I'll define default fast and full
tier models. So I need to keep track of timing as well as performance".

Inputs she has not decided have no default (the run stops without them):
    --combine cross          every combination of a model's options
    --combine one_at_a_time  the first-listed option of every row as the base,
                             then one row changed at a time
    --max-seconds-per-fit S  a fit past S seconds is written as such
    --tree-values {table, kirby_defaults}
                             LightGBM, XGBoost and random forest at the
                             per-time-step table's values, or at KIRBy's
                             vector defaults (src/kirby/find_best_hybrid.py)
    --validation-share F     option_panel only (its source has no validation
                             set): share of each month's training months,
                             taken from the end, held out for the models
                             whose source stops early or keeps the best epoch
                             on a validation set. Every other dataset uses its
                             published validation segment and ignores this.
    --feature-scaling {train_zscore, train_robust_zscore_clip3}
                             how networks and interval models see features.
                             train_zscore: mean and sd of the training set
                             (DeepLOB / LOBCAST / bond paper). train_robust_
                             zscore_clip3: Qlib RobustZScoreNorm (median,
                             1.4826 x median absolute deviation) fitted on the
                             training set, clipped to +-3. Both then set NaN
                             to 0 (Qlib Fillna). Trees get raw features with
                             NaN; IPCA gets the GS25 rank transform.
Needed only where they are used:
    --fi2010-features {40,144}   FI-2010 features 1-40 or all 144 (sources use both)
    --window-bonds-options N...  window lengths (months) for corporate bonds and
                                 the option panel; the sources give none
Attention pooling copies FCN's training settings (her decision 2026-12-04).

One JSON line per (dataset, task, model, configuration), in
/Volumes/seagate/grid_per_time_step_scores/scores_published_split.jsonl. A rerun skips
every line whose status is ok, exceeded_time_box, killed_at_time_box or
skipped; lines with status error or waiting_on_input are tried again.

Models come from the authors' code where it exists (see SOURCES below and the
"source" field of every line). Every fit runs in a worker process. Torch
models and tree models run in different workers (on macOS a multi-threaded
LightGBM fit after torch has started segfaults; src/kirby/hybrid.py
lgbm_n_jobs). A fit still running at --max-seconds-per-fit + 300 s is killed
and written as killed_at_time_box. A network checks the clock after each
epoch (or each validation check) and stops past the box.

Usage:
    python f41_per_time_step_model_scores.py --dry-run [--window-bonds-options N ...]
    python f41_per_time_step_model_scores.py --smoke --combine one_at_a_time [--datasets fi2010]
    python f41_per_time_step_model_scores.py --combine cross --max-seconds-per-fit S \
        --tree-values table [--validation-share F (option_panel)] --feature-scaling train_zscore \
        --fi2010-features 40 --window-bonds-options 12 [--datasets ...] [--models ...]
"""
import os
# The server's GPU nodes (NVIDIA driver 580, CUDA 13) crash when stumpy, imported by tsfresh, compiles a
# numba CUDA kernel at import. No f41 model uses numba on the GPU; torch keeps its own CUDA.
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import ast
import sys
import json
import math
import time
import types
import socket
import argparse
import importlib
import importlib.util
import traceback
import warnings
import multiprocessing as mp
from collections import OrderedDict
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# GRID_DATA_ROOT / GRID_OUT_ROOT: the folder holding the inputs / outputs, same
# layout below it as on the Seagate drive; unset = /Volumes/seagate (the Mac).
DATA_ROOT = Path(os.environ.get('GRID_DATA_ROOT') or '/Volumes/seagate')
OUT_ROOT = Path(os.environ.get('GRID_OUT_ROOT') or '/Volumes/seagate')

def gpu_name():
    """GPU model of this node from nvidia-smi (no CUDA start in this process); 'none' without a GPU."""
    import subprocess
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True,
                             text=True, timeout=30).stdout.strip().splitlines()
        return out[0].strip() if out else 'none'
    except (OSError, subprocess.SubprocessError):
        return 'none'

OUT = OUT_ROOT / 'grid_per_time_step_scores'
DATA = DATA_ROOT / 'grid_t_data'
SEED = 42
# cores this job may use. os.cpu_count() and aeon's n_jobs=-1 count every core of the node, not the
# job's share: on an htc node tsfresh then starts one process per node core and passes --mem.
NCPU = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
KILL_GRACE_S = 300
JOB_MARGIN_S = 1800   # --job-hours: the last 30 minutes are kept free for the final fit's overrun
PER_SERIES = HERE / 'f41_per_series_model_scores.py'

FI_SRC = DATA_ROOT / 'finance_intake_sources/fi2010'
SOURCES = dict(
    deeplob=FI_SRC / 'code_deeplob_ff14d7c/jupyter_pytorch/run_train_pytorch.ipynb',
    tlob=FI_SRC / 'code_tlob_f1c0af4',
    translob=FI_SRC / 'code_lobcast_v0_c2a81d1/src/models/translob/translob.py',
    qlib=DATA / '_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model',
    master=ROOT / 'scratchpad/new_dataset_intake/grid_model_options_2026-12-02/T_web/master',
    ipca=DATA / 'option_panel/checks/check_option_panel.py',
)

# smoke: FI-2010, published split, first task, <= SMOKE_TRAIN training and
# SMOKE_TEST test samples; option panel: the first SMOKE_REFIT_MONTHS test months
SMOKE_TRAIN, SMOKE_TEST, SMOKE_REFIT_MONTHS = 1500, 500, 2
SMOKE_EPOCHS, SMOKE_TREES, SMOKE_STEPS, SMOKE_BOX = 1, 5, 20, 300


def retry(fn, *a, tries=5, wait=3.0, **k):
    """The Seagate drive drops for seconds: retry a failed read or write."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)


def per_series():
    """The per-series script's builders. Waits up to 60 minutes for the file."""
    t0 = time.time()
    while not retry(PER_SERIES.exists):
        if time.time() - t0 > 3600:
            raise FileNotFoundError(f'{PER_SERIES} did not appear within 60 minutes')
        print(f'waiting for {PER_SERIES}', flush=True)
        time.sleep(180)
    sys.path.insert(0, str(HERE))
    import f41_per_series_model_scores as ps
    return ps


# ═══════════════════════════ datasets ═══════════════════════════
# unit: 'lob' (events / snapshots), 'days', 'months'. Window rows of the
# interval table (final lists, "Per-time-step interval models").

DATASETS = OrderedDict([
    ('fi2010', dict(folder='fi2010', unit='lob', kind='classification', window_rule='present',
                    windows=[('100 events (FI)', 100)] + [(f'{n} events (FI)', n) for n in
                                                          (5, 10, 15, 40, 50, 128, 300, 384)])),
    ('lobench', dict(folder='lobench', unit='lob', kind='classification', window_rule='session_present',
                     windows=[('100 snapshots (LB)', 100)])),
    ('qlib_csi300_alpha158', dict(folder='qlib_csi300_alpha158', unit='days', kind='regression',
                                  window_rule='calendar_ffill_bfill', daily_ic=True,
                                  windows=[('20 days (Q)', 20), ('60 days (Q)', 60)])),
    ('master_last_day', dict(folder='master', view='last_day', unit='days', kind='regression',
                             window_rule='calendar_ffill_bfill', daily_ic=True,
                             windows=[('8 days (M24)', 8), ('4 days (M24 supplementary)', 4),
                                      ('16 days (M24 supplementary)', 16)])),
    ('master_window_8d', dict(folder='master', view='window_8d', unit='days', kind='regression',
                              window_rule=None, daily_ic=True, windows=[],
                              no_window_reason='this view is itself the 8-day window, day by day; windowed '
                                               'models read master_last_day')),
    ('corporate_bonds', dict(folder='corporate_bonds', unit='months', kind='regression',
                             window_rule='calendar_ffill_bfill', source_r2=True, windows='bonds_options')),
    ('option_panel', dict(folder='option_panel', unit='months', kind='regression',
                          window_rule='calendar_ffill_bfill', source_r2=True, windows='bonds_options')),
])
LOB = ('fi2010', 'lobench')
REGRESSION = ('qlib_csi300_alpha158', 'master_last_day', 'master_window_8d', 'corporate_bonds', 'option_panel')
ALL = tuple(DATASETS)

# LOBench stores BidPrice10..1, AskPrice1..10, BidVolume10..1, AskVolume1..10.
# Reordered to FI-2010's layout (ask price, ask volume, bid price, bid volume per
# level), which DeepLOB's stride-2 convolutions assume.
LOBENCH_TO_FI = [j for lv in range(10) for j in (10 + lv, 30 + lv, 9 - lv, 29 - lv)]


def dataset_windows(ds, args):
    w = DATASETS[ds]['windows']
    if w == 'bonds_options':
        if not getattr(args, 'window_bonds_options', None):
            return None
        return [(f'{n} months (--window-bonds-options)', int(n)) for n in args.window_bonds_options]
    return list(w)


def task_names(ds):
    """Task names from meta.json only (no arrays read)."""
    info = DATASETS[ds]
    folder = DATA / info['folder']
    p = folder / (info['view'] + '/meta.json' if 'view' in info else 'meta.json')
    meta = json.loads(retry(p.read_text))
    t = meta['tasks']
    return [x if isinstance(x, str) else x['name'] for x in t]


def _import_load(folder):
    spec = importlib.util.spec_from_file_location(f'load_{folder.name}', folder / 'load.py')
    mod = importlib.util.module_from_spec(spec)
    retry(spec.loader.exec_module, mod)
    return mod


class NpyRows:
    """A 3-D float32 .npy (entities, time steps, features) read row by row with
    file reads: only the (entity, time step) rows asked for are materialised and
    nothing is memory-mapped, so the process holds those rows and no more.
    Used for master_window_8d (808 x 3,649 x 1,768, 20.9 GB)."""
    MAX_READ_ROWS = 4096

    def __init__(self, path, T=None):
        self.path = str(path)
        with open(self.path, 'rb') as f:
            ver = np.lib.format.read_magic(f)
            shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
            self.offset = f.tell()
        if fortran or dtype != np.float32 or len(shape) != 3:
            raise ValueError(f'{path}: expected C-order float32 3-D, got {shape} {dtype} fortran={fortran}')
        self.E, self.T_file, self.F = shape
        self.T = self.T_file if T is None else int(T)
        self.shape = (self.E, self.T, self.F)
        self.dtype = np.dtype(np.float32)
        self.ndim = 3

    def _read_into(self, buf, flat0):
        """Rows flat0, flat0+1, ... (flat = entity * T_file + time step) into buf."""
        mv = memoryview(buf).cast('B')
        off = self.offset + int(flat0) * self.F * 4

        def _r():
            with open(self.path, 'rb', buffering=0) as f:
                f.seek(off)
                got = 0
                while got < len(mv):
                    n = f.readinto(mv[got:])
                    if not n:
                        raise OSError(f'short read at byte {off + got} of {self.path}')
                    got += n
        retry(_r)

    def take(self, ent, ts):
        ent, ts = np.asarray(ent, np.int64), np.asarray(ts, np.int64)
        shp = np.broadcast_shapes(ent.shape, ts.shape)
        e, t = np.broadcast_to(ent, shp).ravel(), np.broadcast_to(ts, shp).ravel()
        if len(t) and (t.min() < 0 or t.max() >= self.T or e.min() < 0 or e.max() >= self.E):
            raise IndexError('row index out of range')
        flat = e * self.T_file + t
        u, inv = np.unique(flat, return_inverse=True)
        buf = np.empty((len(u), self.F), np.float32)
        brk = np.flatnonzero(np.diff(u) != 1) + 1
        for s, stop in zip(np.r_[0, brk], np.r_[brk, len(u)]):     # runs of adjacent rows: one read each
            for a in range(s, stop, self.MAX_READ_ROWS):
                b = min(stop, a + self.MAX_READ_ROWS)
                self._read_into(buf[a:b], u[a])
        if len(u) == len(flat) and (np.diff(flat) > 0).all():
            return buf.reshape(shp + (self.F,))
        return buf[inv.ravel()].reshape(shp + (self.F,))

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        full = lambda k: isinstance(k, slice) and k == slice(None)
        if len(key) == 2 and full(key[0]) and isinstance(key[1], slice) and key[1].start is None \
                and key[1].step is None:                      # X[:, :T] (smoke)
            return NpyRows(self.path, T=min(self.T, key[1].stop if key[1].stop is not None else self.T))
        if len(key) >= 2 and full(key[0]) and np.ndim(key[1]) == 0 and \
                all(full(k) for k in key[2:]):                # X[:, t, :]
            return self.take(np.arange(self.E), np.full(self.E, int(key[1])))
        if len(key) == 2 and not isinstance(key[0], slice) and not isinstance(key[1], slice):
            return self.take(key[0], key[1])                   # X[ent, ts]
        raise TypeError(f'NpyRows does not support index {key!r}')

    def present(self, cache_dir):
        """(E, T) bool: any feature finite. Read once per entity in full, then
        kept on disk keyed by the file's size and modification time."""
        st = os.stat(self.path)
        cache = Path(cache_dir) / f'present_{Path(self.path).parent.name}_T{self.T}_{st.st_size}_{st.st_mtime_ns}.npy'
        if retry(cache.exists):
            return retry(np.load, cache)
        pres = np.zeros((self.E, self.T), bool)
        buf = np.empty((self.T, self.F), np.float32)
        for e in range(self.E):
            self._read_into(buf, e * self.T_file)
            pres[e] = np.isfinite(buf).any(1)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f'.{os.getpid()}.tmp.npy')
        retry(np.save, tmp, pres)
        retry(os.replace, tmp, cache)
        return pres


class Panel:
    """X (entities, time steps, features), Y (entities, time steps, tasks),
    present (entities, time steps) and window bookkeeping for one dataset."""

    def __init__(self, ds, args, smoke=False):
        info = DATASETS[ds]
        self.ds, self.info = ds, info
        folder = DATA / info['folder']
        L = _import_load(folder)
        self.session = None
        self.notes = {}
        if ds == 'fi2010':
            X, y, t, meta = retry(L.load, mmap=True)
            nf = int(args.fi2010_features)
            X = X[:, :, :nf]
            Y = y
            self.tasks = [m['name'] for m in meta['tasks']]
            self.class_codes = [1, 2, 3]
            self.time = np.array([f"day{d['day']}:{d['sample_in_day']}" for d in t]) if t.dtype.names else t
            self.fi_day = np.asarray(t['day']).astype(np.int64)
            self.notes['features'] = f'features 1-{nf}'
        elif ds == 'lobench':
            X, y, t, session, meta = retry(L.load, mmap=True)
            X = np.asarray(X)[:, :, LOBENCH_TO_FI]
            Y = y[:, :, None]
            self.tasks = [m['name'] for m in meta['tasks']]
            self.class_codes = [-1, 0, 1]
            self.time = t
            self.session = np.asarray(session)
            self.notes['features'] = 'reordered to FI-2010 layout (ask price, ask volume, bid price, bid volume per level)'
        elif ds.startswith('master'):
            d = retry(L.load, info['view'])
            X, Y, self.time = d['X'], d['y'][:, :, None], d['time']
            if info['view'] == 'window_8d':           # 20.9 GB: read row by row, never mapped
                X = NpyRows(folder / info['view'] / 'X.npy')
            self.split = d['split']
            self.tasks = [m['name'] for m in d['meta']['tasks']]
            self.class_codes = None
            # MASTER's label horizon option: 5 is y.npy (MASTER's own); 2, 7, 10 are y_h<h>.npy rebuilt
            # from the community data (master/build_horizon_labels.py, master/<view>/meta.json label_horizons)
            self.y_horizon = {h: retry(L.load_y, info['view'], h) for h in L.HORIZONS}
        elif ds == 'qlib_csi300_alpha158':
            X, y, t, meta = retry(L.load, mmap=True)
            Y, self.time = y[:, :, None], t
            self.tasks = [m['name'] for m in meta['tasks']]
            self.class_codes = None
        elif ds == 'corporate_bonds':
            X, y, t, meta = retry(L.load)
            Y, self.time = y[:, :, None], t
            self.tasks = [m['name'] for m in meta['tasks']]
            self.class_codes = None
        elif ds == 'option_panel':
            X, Y, t, meta = retry(L.load, mmap=True)
            self.time = t
            self.tasks = list(meta['tasks'])
            self.class_codes = None
            self.gs25_rank_transform = L.gs25_rank_transform
        else:
            raise ValueError(ds)
        # smoke keeps the whole time axis (the published test period is at the end);
        # run_one caps the samples instead
        nbytes = int(np.prod(X.shape)) * 4
        self.X = X if isinstance(X, NpyRows) or nbytes >= 4e9 else np.ascontiguousarray(X, dtype=np.float32)
        self.Y = np.asarray(Y, dtype=np.float32)
        self.E, self.T, self.F = self.X.shape
        self.kind = info['kind']
        self.daily_ic = bool(info.get('daily_ic'))
        self.source_r2 = bool(info.get('source_r2'))
        self.window_rule = info['window_rule']
        self.present = self._present()
        self._pres = None

    def published_split(self, ent, ts):
        """Code per labelled sample: 0 training, 1 validation, 2 test, -1 in none
        (from each folder's meta.json / split.npy), and whether the published
        validation set lies inside the published training set (FI-2010 only)."""
        meta = self._meta()
        code = np.full(len(ts), -1, np.int8)

        def by_dates(seg, keys=('train', 'valid', 'test')):
            d = np.asarray(self.time).astype('datetime64[D]')[ts]
            for c, k in enumerate(keys):
                lo, hi = np.datetime64(seg[k][0], 'D'), np.datetime64(seg[k][1], 'D')
                code[(d >= lo) & (d <= hi)] = c
        if self.ds == 'fi2010':
            # DeepLOB Setup 2 (TransLOB, LOBCAST, TLOB): days 1-7 training, days 8-10 test.
            # LOBCAST / TLOB validation: the last 20% of days 1-7 in file order (stock by
            # stock, day by day), meta.json published_splits.deeplob_setup2_used_by_TransLOB_LOBCAST_TLOB.
            day = self.fi_day[ts]
            code[day <= 7] = 0
            code[day >= 8] = 2
            tr = np.flatnonzero(day <= 7)
            tr = tr[np.lexsort((ts[tr], ent[tr]))]          # stock, then day and sample (slots rise with day)
            code[tr[int(len(tr) * 0.8):]] = 1
            return code, True
        if self.ds == 'lobench':
            # meta.json published_splits: relative days 1-7 train, day 8 validation, days 9-10 test
            day = np.asarray(self.time)[ts] // 86400 + 1
            code[day <= 7] = 0
            code[day == 8] = 1
            code[(day >= 9) & (day <= 10)] = 2
            return code, False
        if self.ds.startswith('master'):
            return np.asarray(self.split)[ent, ts].astype(np.int8), False   # split.npy: 0 / 1 / 2 / -1
        if self.ds.startswith('qlib_csi300_alpha158'):          # also a rebuilt copy (same segments)
            by_dates(meta['published_segments'])
            return code, False
        if self.ds == 'corporate_bonds':
            by_dates(meta['published_split'], ('train', 'validation', 'test'))
            return code, False
        raise ValueError(f'{self.ds}: no single published train/test split (option_panel refits monthly)')

    def _meta(self):
        folder = DATA / self.info['folder']
        p = folder / (self.info['view'] + '/meta.json' if 'view' in self.info else 'meta.json')
        return json.loads(retry(p.read_text))

    def _present(self):
        """A (entity, time step) row is present if any feature is finite."""
        if isinstance(self.X, NpyRows):
            return self.X.present(OUT / '_cache')
        pres = np.zeros((self.E, self.T), bool)
        for e0 in range(0, self.E, 64):
            pres[e0:e0 + 64] = np.isfinite(np.asarray(self.X[e0:e0 + 64])).any(2)
        return pres

    def labels(self, j):
        y = self.Y[:, :, j]
        ok = np.isfinite(y) & self.present
        ent, ts = np.nonzero(ok)
        order = np.lexsort((ent, ts))
        ent, ts = ent[order].astype(np.int64), ts[order].astype(np.int64)
        v = y[ent, ts]
        if self.class_codes is not None:
            codes = np.asarray(self.class_codes, dtype=np.float32)
            v = np.searchsorted(codes, v).astype(np.int64)
        return ent, ts, v

    # ---- windows ----
    def _present_index(self):
        if self._pres is None:
            flat, off = [], [0]
            rank = np.full((self.E, self.T), -1, np.int64)
            for e in range(self.E):
                p = np.flatnonzero(self.present[e])
                rank[e, p] = np.arange(len(p))
                flat.append(p)
                off.append(off[-1] + len(p))
            self._pres = (np.concatenate(flat).astype(np.int64), np.asarray(off, np.int64), rank)
        return self._pres

    def window_index(self, ent, ts, N):
        """(B, N) time indices of each sample's window and a (B,) valid mask.
        present / session_present: the last N present states of the entity
        (same session for LOBench; load.source_window's rule).
        calendar_ffill_bfill: the last N time steps; absent rows filled from
        the entity's previous present row, then the next (Qlib TSDataSampler
        fillna_type='ffill+bfill', as Qlib's *_ts models and MASTER use)."""
        ar = np.arange(N)
        if self.window_rule in ('present', 'session_present'):
            flat, off, rank = self._present_index()
            p = rank[ent, ts]
            start = p - N + 1
            valid = (p >= 0) & (start >= 0)
            base = off[ent] + np.maximum(start, 0)
            idx = flat[np.minimum(base[:, None] + ar, len(flat) - 1)]
            if self.window_rule == 'session_present':
                valid &= self.session[idx[:, 0]] == self.session[ts]
            return idx, valid
        if self.window_rule == 'calendar_ffill_bfill':
            idx = ts[:, None] - N + 1 + ar
            inr = idx >= 0
            idc = np.maximum(idx, 0)
            pm = self.present[ent[:, None], idc] & inr
            last = np.maximum.accumulate(np.where(pm, ar, -1), axis=1)
            first = np.argmax(pm, axis=1)
            j = np.where(last >= 0, last, first[:, None])
            return np.take_along_axis(idc, j, 1), pm.any(1)
        raise ValueError(f'{self.ds} has no window rule')


class Scaler:
    def __init__(self, kind, rows):
        self.kind = kind
        rows = np.asarray(rows, dtype=np.float64)
        if kind == 'train_zscore':
            self.mu = np.nanmean(rows, 0)
            self.sd = np.nanstd(rows, 0)
        elif kind == 'train_robust_zscore_clip3':        # Qlib RobustZScoreNorm
            self.mu = np.nanmedian(rows, 0)
            self.sd = np.nanmedian(np.abs(rows - self.mu), 0) + 1e-12
            self.sd = self.sd * 1.4826
        else:
            raise ValueError(kind)
        self.mu = np.nan_to_num(self.mu).astype(np.float32)
        sd = np.nan_to_num(self.sd)
        sd[sd < 1e-12] = 1.0
        self.sd = sd.astype(np.float32)

    def __call__(self, a):
        z = (a - self.mu) / self.sd
        if self.kind == 'train_robust_zscore_clip3':
            z = np.clip(z, -3, 3)
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def scaler_rows(P, ent, ts, cap=400_000):
    """Rows the scaler is fitted on: every training row, or a seeded draw of
    `cap` of them when there are more (median needs them in memory)."""
    if len(ent) > cap:
        sel = np.sort(np.random.default_rng(SEED).choice(len(ent), cap, replace=False))
        ent, ts = ent[sel], ts[sel]
    return np.asarray(P.X[ent, ts], dtype=np.float32), len(ent)


# ═══════════════════════════ model options (final lists) ═══════════════════════════
# Each row: list of (label, value); the first is the base for one_at_a_time.
# A window row holds (label, length, unit); its options are the ones in the
# dataset's unit (bonds and options: --window-bonds-options).

def W(label, n, unit):
    return (label, n, unit)


TLOB_CODE_STOP = dict(kind='epochs', max=10, patience=1, min_delta=0.002, select='val_loss', tlob_halving=True)

T_MODELS = OrderedDict()
T_MODELS['DNN at each time step'] = dict(
    family='dnn', datasets=ALL, source='KIRBy src/kirby/models/dnn.py; Qlib contrib/model/pytorch_nn.py Net',
    rows=[('hidden layers', [('256, 128, 64 (KIRBy)', [256, 128, 64]), ('256 (Q)', [256])]),
          ('dropout', [('0.2 after each layer (KIRBy)', 'kirby'),
                       ('0.05 on the input and before the output (Q)', 'q')]),
          ('activation', [('ReLU (KIRBy)', 'relu'), ('LeakyReLU 0.1 with batch norm (Q)', 'leaky_bn')]),
          ('optimizer', [('Adam 0.001 (KIRBy)', dict(name='adam', lr=1e-3, wd=0.0)),
                         ('Adam 0.002, weight decay 2e-4 (Q)', dict(name='adam', lr=2e-3, wd=2e-4))]),
          ('training length', [
              ('<=200 epochs, patience 20 (KIRBy)',
               dict(kind='epochs', max=200, patience=20, select='val_loss',
                    plateau=dict(factor=0.5, patience=5, threshold=1e-4, mode='rel', min_lr=0.0))),
              ('<=8,000 steps, stop after 50 checks without gain, one check every 20 steps (Q)',
               dict(kind='steps', max_steps=8000, eval_every=20, patience=50, select='val_loss',
                    plateau=dict(factor=0.5, patience=10, threshold=1e-4, mode='rel', min_lr=1e-5)))]),
          ('batch', [('256 (KIRBy)', 256), ('8,192 (Q)', 8192)])])
T_MODELS['DeepLOB'] = dict(
    family='net', arch='deeplob', applies='LOB network: runs on FI-2010 and LOBench (window in events)', datasets=LOB, source='DeepLOB authors, jupyter_pytorch/run_train_pytorch.ipynb '
                                                      'class deeplob (filters edited to the paper, see notes)',
    rows=[('window', [W('100 events (DL19, LC24)', 100, 'lob')]),
          ('Adam learning rate', [('0.01 (DL19, LC24)', 0.01)]),
          ('batch', [('32 (DL19, LC24)', 32)]),
          ('epochs', [('about 100, stopping after 20 epochs without gain (DL19)',
                       dict(kind='epochs', max=100, patience=20, select='val_loss')),
                      ('100 (LC24)', dict(kind='epochs', max=100, patience=None, select='val_loss'))])])
T_MODELS['TransLOB'] = dict(
    family='net', arch='translob', applies='LOB network: runs on FI-2010 and LOBench (window in events)', datasets=LOB, source='LOBCAST v0 (c2a81d1) src/models/translob/translob.py',
    rows=[('window', [W('100 events', 100, 'lob')]),
          ('Adam learning rate', [('1e-4 (TL20, LC24 FI-2010)', 1e-4), ('1e-3 (LC24 2021-22)', 1e-3)]),
          ('batch', [('32 (TL20, LC24 FI-2010)', 32), ('128 (LC24 2021-22)', 128)]),
          ('epochs', [('150 (TL20, LC24 FI-2010)', dict(kind='epochs', max=150, patience=None, select='val_loss')),
                      ('100 (LC24 2021-22)', dict(kind='epochs', max=100, patience=None, select='val_loss'))])])
T_MODELS['TLOB'] = dict(
    family='net', arch='tlob', applies='LOB network: runs on FI-2010 and LOBench (window in events)', datasets=LOB, source='TLOB repo (f1c0af4) models/tlob.py',
    rows=[('window', [W("128 events (TLOB25's pick)", 128, 'lob')]),
          ('layers', [("4 (TLOB25's pick)", 4)]),
          ('heads', [('1 (TLOB25)', 1)]),
          ('width', [('96 (LB)', 96)]),
          ('learning rate', [('1e-4 (TLOB25)', 1e-4), ('3e-4 (LB)', 3e-4)]),
          ('batch', [('128 (LB)', 128)]),
          ('epochs', [('until convergence (TLOB25): TLOB code, <=10 epochs, stop when validation loss gains '
                       '< 0.002, learning rate halved on a gain < 0.002', TLOB_CODE_STOP),
                      ('18, patience 6 (LB)', dict(kind='epochs', max=18, patience=6, select='val_loss'))])])
T_MODELS['MLPLOB'] = dict(
    family='net', arch='mlplob', applies='LOB network: runs on FI-2010 and LOBench (window in events)', datasets=LOB, source='TLOB repo (f1c0af4) models/mlplob.py',
    rows=[('window', [W('384 events (TLOB25)', 384, 'lob')]),
          ('layers', [('3 (TLOB25)', 3)]),
          ('learning rate', [('Adam 3e-3 (TLOB25)', 3e-3)])])
T_MODELS['BINCTABL'] = dict(
    family='net', arch='binctabl', applies='LOB network: runs on FI-2010 and LOBench (window in events)', datasets=LOB, source='TLOB repo (f1c0af4) models/binctabl.py + bin.py '
                                                       '(same layers as LOBCAST fa37c97, with device placement)',
    rows=[('window', [W('10 events', 10, 'lob')]),
          ('Adam learning rate', [('1e-3', 1e-3)]),
          ('batch', [('128 (LC24 FI-2010)', 128), ('32 (LC24 2021-22)', 32)]),
          ('epochs', [('200', dict(kind='epochs', max=200, patience=None, select='val_loss'))])])
_Q_STOP = lambda n, p: dict(kind='epochs', max=n, patience=p, select='val_loss', clip=3.0, drop_last=True)
T_MODELS['LSTM'] = dict(
    family='net', arch='qlib_lstm', applies='window row in days (Q) or events (LC24); not the window_8d view',
    datasets=('fi2010', 'lobench', 'qlib_csi300_alpha158', 'master_last_day',
                                              'corporate_bonds', 'option_panel'),
    source='Qlib 0.9.7 contrib/model/pytorch_lstm_ts.py LSTMModel',
    rows=[('hidden size', [('64 (Q)', 64), ('256 (MS)', 256)]),
          ('layers', [('2 (Q, MS)', 2)]),
          ('learning rate', [('1e-3 (Q, MS, LC24 FI-2010)', 1e-3), ('1e-4 (LC24 2021-22)', 1e-4)]),
          ('batch', [('800 (Q)', 800), ('32 (LC24)', 32), ('64 (LC24)', 64)]),
          ('epochs', [('200, stop after 10 epochs without gain (Q)', _Q_STOP(200, 10)),
                      ('100 (LC24)', dict(kind='epochs', max=100, patience=None, select='val_loss', clip=3.0))]),
          ('window', [W('20 days (Q)', 20, 'days'), W('100 events (LC24)', 100, 'lob')])])
T_MODELS['GRU'] = dict(
    family='net', arch='qlib_gru', applies='window row is in days (Q): Qlib, MASTER last day, and bonds/options at --window-bonds-options', datasets=('qlib_csi300_alpha158', 'master_last_day', 'corporate_bonds',
                                             'option_panel'),
    source='Qlib 0.9.7 contrib/model/pytorch_gru_ts.py GRUModel',
    rows=[('hidden size', [('64 (Q)', 64), ('256 (MS)', 256)]),
          ('layers', [('2 (Q, MS)', 2)]),
          ('learning rate', [('2e-4 (Q)', 2e-4), ('1e-4 (MS)', 1e-4)]),
          ('batch', [('800 (Q)', 800)]),
          ('epochs', [('200, stop after 10 (Q)', _Q_STOP(200, 10))]),
          ('window', [W('20 days (Q)', 20, 'days')])])
T_MODELS['TCN'] = dict(
    family='net', arch='qlib_tcn', applies='window row is in days (Q): Qlib, MASTER last day, and bonds/options at --window-bonds-options', datasets=('qlib_csi300_alpha158', 'master_last_day', 'corporate_bonds',
                                             'option_panel'),
    source='Qlib 0.9.7 contrib/model/pytorch_tcn_ts.py TCNModel + tcn.py TemporalConvNet',
    rows=[('layers', [('5 (Q)', 5), ('3 (MS)', 3)]),
          ('channels', [('32 (Q, MS)', 32)]),
          ('kernel', [('7 (Q)', 7), ('3 (MS)', 3)]),
          ('dropout', [('0.5 (Q)', 0.5)]),
          ('learning rate', [('1e-4 (Q, MS)', 1e-4)]),
          ('batch', [('2,000 (Q)', 2000)]),
          ('window', [W('20 days (Q)', 20, 'days')])],
    fixed=dict(epochs=_Q_STOP(200, 20)))          # not in the table: the Q yaml's n_epochs 200, early_stop 20
T_MODELS['Transformer'] = dict(
    family='net', arch='qlib_transformer', applies='window row is in days (Q): Qlib, MASTER last day, and bonds/options at --window-bonds-options', datasets=('qlib_csi300_alpha158', 'master_last_day',
                                                     'corporate_bonds', 'option_panel'),
    source='Qlib 0.9.7 contrib/model/pytorch_transformer_ts.py Transformer',
    rows=[('width', [('64 (Q)', 64), ('256 (MS)', 256)]),
          ('heads', [('2 (Q)', 2)]),
          ('layers', [('2 (Q)', 2), ('1 (MS)', 1)]),
          ('learning rate', [('1e-4 (Q, MS)', 1e-4)]),
          ('batch', [('8,192 (Q)', 8192)]),
          ('epochs', [('100, stop after 5 (Q)', _Q_STOP(100, 5))]),
          ('window', [W('20 days (Q)', 20, 'days')])],
    fixed=dict(dropout=0.0, weight_decay=1e-3))   # TransformerModel defaults: dropout 0, reg 1e-3
T_MODELS['MASTER'] = dict(
    family='master', applies="needs MASTER's 63 market features: master_last_day only", datasets=('master_last_day',), source='MASTER repo master.py + base_model.py (SJTU-DMTai)',
    rows=[('width', [("256 (M24's pick)", 256)]),
          ('market-guidance gate setting (beta)', [('5 for CSI300 (M24)', 5)]),
          ('Adam learning rate', [("1e-5 (M24's pick)", 1e-5)]),
          ('epochs', [('at most 40 (M24 paper and yaml)', 40), ('1 (shipped main.py)', 1)]),
          ('window', [W('8 days (M24)', 8, 'days'), W('4 days (M24 supplementary)', 4, 'days'),
                      W('16 days (M24 supplementary)', 16, 'days')]),
          ('label horizon', [('5 days (M24)', 5), ('2 days (M24 supplementary)', 2),
                             ('7 days (M24 supplementary)', 7), ('10 days (M24 supplementary)', 10)])],
    fixed=dict(t_nhead=4, s_nhead=2, dropout=0.5, train_stop_loss_thred=0.95))

PS_NETS = OrderedDict([
    ('Wang 2017 MLP on each window', 'MLP (Wang 2017), flattened'),
    ('Attention pooling on each window', 'Attention pooling'),
    ('FCN on each window', 'FCN'),
    ('ResNet on each window', 'ResNet'),
    ('Gohr ResNet on each window', 'Gohr ResNet'),
    ('Inception / InceptionTime on each window', 'Inception / InceptionTime'),
    ('LITE / LITETime on each window', 'LITE / LITETime'),
])
for _name, _ps in PS_NETS.items():
    T_MODELS[_name] = dict(family='psnet', ps_model=_ps, datasets=ALL,
                           source=f'f41_per_series_model_scores.py build_network ("{_ps}")')

T_MODELS['LightGBM'] = dict(family='tree', algo='lightgbm', datasets=ALL, source='lightgbm 4.6 (Q LGBModel settings)',
                            rows_table=[('learning rate', [('0.2 (Q)', 0.2)]),
                                        ('max depth, leaves', [('8, 210 (Q)', (8, 210))]),
                                        ('feature and sample fractions', [('0.8879, 0.8789 (Q)', (0.8879, 0.8789))]),
                                        ('L1, L2', [('205.7, 581.0 (Q)', (205.6999, 580.9768))]),
                                        ('rounds', [('1,000, stop after 50 without gain (Q)', (1000, 50))])])
T_MODELS['XGBoost'] = dict(family='tree', algo='xgboost', datasets=ALL, source='xgboost 2.1',
                           rows_table=[('trees', [('647 (Q)', 647), ('10 (B25)', 10), ('50 (B25)', 50),
                                                  ('100 (B25)', 100)]),
                                       ('max depth', [('8 (Q, B25)', 8), ('5 (B25)', 5), ('6 (B25)', 6),
                                                      ('7 (B25)', 7), ('9 (B25)', 9)]),
                                       ('learning rate', [('0.0421 (Q)', 0.0421), ('0.01 (B25)', 0.01),
                                                          ('0.1 (B25)', 0.1), ('0.3 (B25)', 0.3), ('0.5 (B25)', 0.5)]),
                                       ('sample fraction', [('0.8789 (Q)', 0.8789), ('0.5 (B25)', 0.5),
                                                            ('0.75 (B25)', 0.75), ('1 (B25)', 1.0)]),
                                       ('L2 (lambda)', [('1 (B25)', 1.0), ('2 (B25)', 2.0), ('4 (B25)', 4.0),
                                                        ('8 (B25)', 8.0)])])
T_MODELS['Random forest'] = dict(family='tree', algo='rf', datasets=ALL, source='scikit-learn 1.6',
                                 rows_table=[('trees', [('100 (B25)', 100)]),
                                             ('max features', [(f'{v} (B25)', v) for v in (0.1, 0.25, 0.5, 0.75, 1.0)]),
                                             ('max depth', [(f'{v} (B25)', v) for v in (2, 4, 8)]),
                                             ('min samples per leaf', [(f'{v} (B25)', v) for v in (1, 2, 4)]),
                                             ('min samples per split', [(f'{v} (B25)', v) for v in (2, 4, 8)])])
T_MODELS['DoubleEnsemble'] = dict(
    family='dens', applies='Qlib DEnsembleModel supports loss mse only: regression datasets', datasets=REGRESSION, source='Qlib 0.9.7 contrib/model/double_ensemble.py DEnsembleModel',
    rows=[('sub-models', [('3 LightGBM models of 28 rounds each, with sample reweighting and feature selection (Q)',
                           'q')])])
T_MODELS['IPCA'] = dict(
    family='ipca', applies='IPCA predicts a number: regression datasets', datasets=REGRESSION, source='GS25 IPCA.m / IPCA_base.m, Python port in '
                                               'grid_t_data/option_panel/checks/check_option_panel.py',
    rows=[('latent factors', [('1 (GS25 paper, code)', 1), ('2 (GS25 paper, code)', 2), ('3 (GS25 paper, code)', 3),
                              ('4 (GS25 paper, code)', 4), ('5 (GS25 paper, code)', 5), ('6 (GS25 code)', 6)])],
    fixed=dict(tol=1e-6, max_iter=1000))

INTERVAL_CLASSIFIERS = ('TSF', 'RISE', 'STSF', 'R-STSF', 'CIF', 'DrCIF', 'QUANT')
INTERVAL_REGRESSORS = ('TSF', 'RISE', 'CIF', 'DrCIF', 'QUANT')
for _m in INTERVAL_CLASSIFIERS:
    T_MODELS[f'{_m} on each window'] = dict(
        family='interval', interval=_m, applies='aeon has this model as a classifier only: FI-2010 and LOBench',
        datasets=ALL if _m in INTERVAL_REGRESSORS else LOB,
        source='aeon 1.3.0 (patched as the per-series script: TSF / STSF minimum interval, R-STSF base trees)')

TORCH_FAMILIES = ('dnn', 'net', 'psnet', 'master')


def model_rows(model, ds, args, ps=None):
    """Rows for this model on this dataset, or (None, reason) if it does not apply."""
    spec = T_MODELS[model]
    if ds not in spec['datasets']:
        return None, spec.get('applies', 'not run on this dataset')
    fam = spec['family']
    if fam == 'tree':
        if args.tree_values == 'kirby_defaults':
            rows = [('KIRBy vector defaults', [('KIRBy vector defaults', 'kirby')])]
        else:
            rows = list(spec['rows_table'])
        return OrderedDict(rows), None
    if fam == 'interval':
        if ds == 'master_window_8d':
            return None, DATASETS[ds]['no_window_reason']
        wins = dataset_windows(ds, args)
        ps = ps or per_series()
        rows = [('window (last N steps)', wins or [('waiting on --window-bonds-options', None)])]
        rows += list(ps.MODELS[spec['interval']]['rows'].items())
        return OrderedDict(rows), None
    if fam == 'psnet':
        if ds == 'master_window_8d':
            return None, DATASETS[ds]['no_window_reason']
        wins = dataset_windows(ds, args)
        ps = ps or per_series()
        rows = [('window (last N steps)', wins or [('waiting on --window-bonds-options', None)])]
        rows += list(ps.MODELS[spec['ps_model']]['rows'].items())
        return OrderedDict(rows), None
    rows = OrderedDict()
    for name, opts in spec['rows']:
        if name == 'window':
            unit = DATASETS[ds]['unit']
            if unit == 'months':
                wins = dataset_windows(ds, args)
                opts = [(lab, n) for lab, n in (wins or [('waiting on --window-bonds-options', None)])]
            else:
                opts = [(lab, n) for lab, n, u in opts if u == unit]
                if not opts:
                    return None, f'no window option in this dataset\'s unit ({unit})'
        rows[name] = opts
    return rows, None


def expand(rows, mode):
    names = list(rows)
    if not names:
        return [{}]
    labels = {n: [o[0] for o in rows[n]] for n in names}
    if mode == 'cross':
        import itertools
        return [dict(zip(names, combo)) for combo in itertools.product(*[labels[n] for n in names])]
    base = {n: labels[n][0] for n in names}
    out = [dict(base)]
    for n in names:
        for lab in labels[n][1:]:
            c = dict(base)
            c[n] = lab
            out.append(c)
    return out


def resolve(model, rows, cfg):
    spec = T_MODELS[model]
    v = dict(per_series().MODELS[spec['ps_model']]['fixed']) if spec['family'] == 'psnet' else {}
    v.update(spec.get('fixed', {}))
    for row, lab in cfg.items():
        v[row] = dict((o[0], o[1]) for o in rows[row])[lab]
    return v


def config_id(cfg):
    return json.dumps(cfg, sort_keys=True)


def _jsonable(o):
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if isinstance(o, dict):
        return {str(k): _jsonable(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return _jsonable(float(o))
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def skip_reason(model, v, ds, F):
    """A configuration that cannot run by construction (written as skipped)."""
    fam = T_MODELS[model]['family']
    N = v.get('window (last N steps)', v.get('window'))
    if fam == 'interval':
        name = T_MODELS[model]['interval']
        mi = v.get('min interval')
        if name in ('CIF', 'DrCIF', 'R-STSF') and mi is None:
            mi = 3                                   # aeon default minimum interval
        if mi is not None and N is not None and N < mi:
            return f'window {N} is shorter than the minimum interval {mi}'
        if name in ('STSF', 'R-STSF') and N is not None:
            # aeon cuts supervised intervals from every representation, and each must be
            # at least 2 x minimum interval + 1 long: first differences (N - 1), periodogram
            # (2^ceil(log2 N) / 2), and for R-STSF autoregression coefficients (int(12 (N/100)^0.25))
            reps = {'first differences': N - 1, 'periodogram': 2 ** math.ceil(math.log2(N)) // 2}
            if name == 'R-STSF':
                reps['autoregression coefficients'] = int(12 * (N / 100.0) ** 0.25)
            short = {k: n for k, n in reps.items() if n < 2 * mi + 1}
            if short:
                return (f'window {N}: aeon {name} needs every representation at least 2 x minimum interval {mi} '
                        f'+ 1 = {2 * mi + 1} steps long; ' + ', '.join(f'{k} {n}' for k, n in short.items()))
    if fam == 'interval' and N is not None:
        name = T_MODELS[model]['interval']
        if (name == 'DrCIF' or (name == 'CIF' and v.get('max interval') == 0.5)) and int(0.5 * N) < 3:
            return (f'window {N}: the maximum interval (half the window, {int(0.5 * N)} steps) is shorter than '
                    f"aeon's minimum interval of 3")
    if T_MODELS[model].get('arch') == 'deeplob' and F != 40:
        return f"DeepLOB's layers need 40 features (two stride-2 convolutions then a 1x10 kernel); this run has {F}"
    return None


# ═══════════════════════════ scores ═══════════════════════════

def classification_scores(y, proba, n_classes):
    ps = per_series()
    return ps.classification_scores(y, proba, n_classes)


def regression_scores(y, pred, ts, P):
    from scipy.stats import pearsonr, spearmanr
    y = np.asarray(y, np.float64)
    pred = np.asarray(pred, np.float64)
    if _CAPTURE['on']:                   # option panel monthly refit: kept for the pooled score
        _CAPTURE['parts'].append((y, pred, np.asarray(ts)))
    err = pred - y
    s = dict(rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))),
             r2=float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)) if np.var(y) > 0 else None)
    try:
        s['pearson_r'] = float(pearsonr(pred, y)[0]) if np.std(pred) > 0 else None
        s['spearman_rho'] = float(spearmanr(pred, y)[0]) if np.std(pred) > 0 else None
    except ValueError:
        s['pearson_r'] = s['spearman_rho'] = None
    if P.daily_ic:                       # Qlib / MASTER: mean over test days of the cross-stock rank correlation
        ics = []
        for t in np.unique(ts):
            m = ts == t
            if m.sum() >= 2 and np.std(pred[m]) > 0 and np.std(y[m]) > 0:
                ics.append(spearmanr(pred[m], y[m])[0])
        s['daily_rank_ic_mean'] = float(np.mean(ics)) if ics else None
        s['daily_rank_ic_sd'] = float(np.std(ics)) if ics else None
        s['daily_rank_ic_days'] = len(ics)
    if P.source_r2:                      # bond paper / GS25: 1 - SSE / sum(y^2)
        s['r2_uncentred_source_metric'] = float(1 - np.sum(err ** 2) / np.sum(y ** 2))
    return s


# ═══════════════════════════ networks from the authors' code ═══════════════════════════

def _classes_from(path, names, extra_globals=None, edits=()):
    """Exec the named top-level classes of a source file (unchanged unless
    `edits` lists exact string replacements, each of which must match)."""
    import torch
    import torch.nn as nn
    src = retry(Path(path).read_text)
    for a, b in edits:
        if src.count(a) < 1:
            raise RuntimeError(f'source edit {a!r} did not match in {path}')
        src = src.replace(a, b)
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    missing = set(names) - {n.name for n in keep}
    if missing:
        raise RuntimeError(f'{path} lacks {missing}')
    g = dict(torch=torch, nn=nn, math=math, np=np, __name__=f'src_{Path(path).stem}')
    g.update(extra_globals or {})
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), g)
    return {n: g[n] for n in names}


def _deeplob_class(device):
    """The authors' PyTorch class, filters edited from 32/64 to the paper's 16/32."""
    import torch
    nb = json.loads(retry(SOURCES['deeplob'].read_text))
    src = next(''.join(c['source']) for c in nb['cells'] if 'class deeplob' in ''.join(c['source']))
    edits = [('out_channels=32', 'out_channels=16'), ('in_channels=32', 'in_channels=16'),
             ('BatchNorm2d(32)', 'BatchNorm2d(16)'), ('out_channels=64', 'out_channels=32'),
             ('in_channels=64', 'in_channels=32'), ('BatchNorm2d(64)', 'BatchNorm2d(32)'),
             ('input_size=192', 'input_size=96')]
    for a, b in edits:
        if a not in src:
            raise RuntimeError(f'DeepLOB notebook changed: {a!r} not found')
        src = src.replace(a, b)
    import torch.nn as nn
    g = dict(torch=torch, nn=nn, device=device, __name__='deeplob_notebook')
    exec(compile(src, str(SOURCES['deeplob']), 'exec'), g)
    return g['deeplob']


def _tlob_modules(device):
    import torch
    stub = types.ModuleType('constants')
    stub.DEVICE = str(device)
    sys.modules['constants'] = stub
    if str(SOURCES['tlob']) not in sys.path:
        sys.path.insert(0, str(SOURCES['tlob']))
    if not torch.cuda.is_available():
        # the authors' BiN resets a negative mixing weight with torch.cuda.FloatTensor,
        # which does not exist on a CPU machine; on CPU it becomes a CPU tensor
        torch.cuda.FloatTensor = lambda *s: torch.empty(*s)
    tlob = importlib.import_module('models.tlob')
    mlplob = importlib.import_module('models.mlplob')
    binctabl = importlib.import_module('models.binctabl')
    return tlob, mlplob, binctabl


def _translob_class(device):
    """LOBCAST v0's TransLob with its base class pl.LightningModule replaced by
    nn.Module and cst.DEVICE_TYPE by the run's device."""
    cst = types.SimpleNamespace(DEVICE_TYPE=str(device))
    import torch.nn as nn
    return _classes_from(SOURCES['translob'], ['TransLob'], dict(cst=cst, pl=types.SimpleNamespace(
        LightningModule=nn.Module)))['TransLob']


def _qlib_classes():
    q = SOURCES['qlib']
    from torch.nn.utils import weight_norm
    tcn = _classes_from(q / 'tcn.py', ['Chomp1d', 'TemporalBlock', 'TemporalConvNet'], dict(weight_norm=weight_norm))
    out = {}
    out['LSTMModel'] = _classes_from(q / 'pytorch_lstm_ts.py', ['LSTMModel'])['LSTMModel']
    out['GRUModel'] = _classes_from(q / 'pytorch_gru_ts.py', ['GRUModel'])['GRUModel']
    out['TCNModel'] = _classes_from(q / 'pytorch_tcn_ts.py', ['TCNModel'], tcn)['TCNModel']
    tr = _classes_from(q / 'pytorch_transformer_ts.py', ['PositionalEncoding', 'Transformer'])
    out['Transformer'] = tr['Transformer']
    return out


def build_t_net(arch, v, F, N, n_out, device):
    """Return (module, layout, output kind). layout: NTF (batch, steps,
    features), NFT, N1TF; output: logits, probs (forward ends in softmax) or
    reg (one number)."""
    import torch.nn as nn
    if arch == 'deeplob':
        return _deeplob_class(device)(n_out), 'N1TF', 'probs'
    if arch == 'translob':
        return _translob_class(device)(seq_len=N, in_c=F), 'NTF', 'probs'
    if arch in ('tlob', 'mlplob', 'binctabl'):
        tlob, mlplob, binctabl = _tlob_modules(device)
        if arch == 'tlob':
            return tlob.TLOB(hidden_dim=v['width'], num_layers=v['layers'], seq_size=N, num_features=F,
                             num_heads=v['heads'], is_sin_emb=True, dataset_type='FI_2010'), 'NTF', 'logits'
        if arch == 'mlplob':
            return mlplob.MLPLOB(hidden_dim=40, num_layers=v['layers'], seq_size=N, num_features=F,
                                 dataset_type='FI_2010'), 'NTF', 'logits'
        return binctabl.BiN_CTABL(60, F, N, 10, 120, 5, n_out, 1), 'NTF', 'probs'
    Q = _qlib_classes()
    reg = n_out == 1
    if arch == 'qlib_lstm':
        net = Q['LSTMModel'](d_feat=F, hidden_size=v['hidden size'], num_layers=v['layers'], dropout=0.0)
        if not reg:
            net.fc_out = nn.Linear(v['hidden size'], n_out)
        return net, 'NTF', 'reg' if reg else 'logits'
    if arch == 'qlib_gru':
        net = Q['GRUModel'](d_feat=F, hidden_size=v['hidden size'], num_layers=v['layers'], dropout=0.0)
        if not reg:
            net.fc_out = nn.Linear(v['hidden size'], n_out)
        return net, 'NTF', 'reg' if reg else 'logits'
    if arch == 'qlib_tcn':
        net = Q['TCNModel'](num_input=F, output_size=n_out, num_channels=[v['channels']] * v['layers'],
                            kernel_size=v['kernel'], dropout=v['dropout'])
        return net, 'NFT', 'reg' if reg else 'logits'
    if arch == 'qlib_transformer':
        net = Q['Transformer'](d_feat=F, d_model=v['width'], nhead=v['heads'], num_layers=v['layers'],
                               dropout=v['dropout'], device=device)
        if not reg:
            net.decoder_layer = nn.Linear(v['width'], n_out)
        return net, 'NTF', 'reg' if reg else 'logits'
    raise ValueError(arch)


class DNN:
    """Per-time-step DNN: rows from KIRBy (src/kirby/models/dnn.py) and Qlib
    (pytorch_nn.py Net) combined as the final lists' rows."""

    @staticmethod
    def build(v, F, n_out):
        import torch.nn as nn
        layers = []
        if v['dropout'] == 'q':
            layers.append(nn.Dropout(0.05))
        d = F
        for h in v['hidden layers']:
            layers.append(nn.Linear(d, h))
            if v['activation'] == 'leaky_bn':
                layers += [nn.BatchNorm1d(h), nn.LeakyReLU(0.1)]
            else:
                layers.append(nn.ReLU())
            if v['dropout'] == 'kirby':
                layers.append(nn.Dropout(0.2))
            d = h
        if v['dropout'] == 'q':
            layers.append(nn.Dropout(0.05))
        layers.append(nn.Linear(d, n_out))
        net = nn.Sequential(*layers)
        if v['activation'] == 'leaky_bn':          # Qlib Net._weight_init
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, a=0.1, mode='fan_in', nonlinearity='leaky_relu')
        return net


# ═══════════════════════════ training loop ═══════════════════════════

class TimeBox(Exception):
    def __init__(self, info):
        super().__init__('time box')
        self.info = info


class Feed:
    """Batches of one split: x from a gather function, y as a tensor."""

    def __init__(self, gather, sel, y, layout):
        self.gather, self.sel, self.y, self.layout = gather, sel, y, layout

    def __len__(self):
        return len(self.sel)

    def x(self, pos):
        import torch
        a = self.gather(self.sel[pos])
        if self.layout == 'NFT':
            a = np.ascontiguousarray(a.transpose(0, 2, 1))
        elif self.layout == 'N1TF':
            a = a[:, None]
        return torch.from_numpy(a)


def _loss(out, y, kind, out_kind):
    import torch.nn.functional as Fn
    if kind == 'ce':
        return Fn.cross_entropy(out, y)          # on softmax outputs too, as the authors' engines do
    o = out.reshape(-1)
    return Fn.mse_loss(o, y)


def _forward_all(net, feed, device, bs=2048):
    import torch
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(feed), bs):
            pos = np.arange(i, min(i + bs, len(feed)))
            outs.append(net(feed.x(pos).to(device)).float().cpu())
    return torch.cat(outs) if outs else torch.zeros(0)


def train_net(net, tr, va, te, task_kind, opt_spec, train_spec, batch, deadline, device, smoke):
    """Train; return (test outputs as numpy, info). Selection on validation
    loss where the source keeps the best epoch or stops early; the epoch
    count, seconds per epoch and the epoch kept are in info."""
    import torch
    net = net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    o = opt_spec
    if o['name'] == 'adam':
        opt = torch.optim.Adam(params, lr=o['lr'], eps=o.get('eps', 1e-8), weight_decay=o.get('wd', 0.0))
    else:
        ps = per_series()
        opt = ps._make_optimizer(params, o)
    kind = 'ce' if task_kind == 'classification' else 'mse'
    sp = dict(train_spec)
    plateau = None
    if sp.get('plateau'):
        pl = sp['plateau']
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=pl['factor'],
                                                             patience=pl['patience'], threshold=pl['threshold'],
                                                             threshold_mode=pl['mode'], min_lr=pl['min_lr'])
    if o.get('schedule') and o['schedule'].get('kind') == 'plateau':      # per-series Keras-style schedules
        s = o['schedule']
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=s['factor'],
                                                             patience=s['patience'], min_lr=s['min_lr'],
                                                             threshold=1e-4, threshold_mode='abs')
        sp['plateau_on'] = 'train'
    cyclic = o.get('schedule') if o.get('schedule') and o['schedule'].get('kind') == 'cyclic' else None
    l2 = sp.get('l2', 0.0)
    reg_w = [m.weight for m in net.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear))] if l2 else []
    clip = sp.get('clip')
    select = sp.get('select', 'val_loss')
    use_val = select == 'val_loss' and va is not None and len(va) > 0
    n = len(tr)
    bs = max(1, min(batch, n))
    rng = np.random.default_rng(SEED)
    info = dict(batch_used=bs, selection=select if use_val or select != 'val_loss' else 'train_loss (no validation)',
                n_fit=n, n_validation=len(va) if (va is not None and use_val) else 0)

    def step_batch(pos):
        xb = tr.x(pos).to(device)
        yb = tr.y[torch.from_numpy(pos)].to(device)
        opt.zero_grad()
        loss = _loss(net(xb), yb, kind, None)
        if l2:
            loss = loss + l2 * sum((w ** 2).sum() for w in reg_w)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_value_(net.parameters(), clip)
        opt.step()
        return float(loss.item())

    def val_loss():
        out = _forward_all(net, va, device)
        with torch.no_grad():
            return float(_loss(out, va.y, kind, None).item())

    best, best_state, best_at, bad = float('inf'), None, None, 0
    ep_times = []
    if sp['kind'] == 'steps':                    # Qlib DNNModelPytorch.fit
        max_steps = SMOKE_STEPS if smoke else sp['max_steps']
        t0 = time.perf_counter()
        tot = 0.0
        for step in range(1, max_steps + 1):
            net.train()
            pos = rng.choice(n, bs)              # np.random.choice(train_num, batch_size), with replacement
            if bs == 1:
                pos = np.concatenate([pos, pos])
            tot += step_batch(pos)
            if step % sp['eval_every'] == 0 or step == max_steps:
                monitor = val_loss() if use_val else tot / sp['eval_every']
                tot = 0.0
                if monitor < best:
                    best, best_at, bad = monitor, step, 0
                    best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
                else:
                    bad += 1
                if plateau is not None:
                    plateau.step(monitor)
                if bad >= sp['patience']:
                    break
                if time.perf_counter() > deadline:
                    info.update(steps_run=step, epochs_run=step * bs / n,
                                sec_per_epoch=(time.perf_counter() - t0) / max(step * bs / n, 1e-9))
                    raise TimeBox(info)
        el = time.perf_counter() - t0
        info.update(steps_run=step, epochs_run=step * bs / n, sec_per_epoch=el / max(step * bs / n, 1e-9),
                    kept_step=best_at)
    else:
        epochs = SMOKE_EPOCHS if smoke else sp['max']
        for ep in range(epochs):
            if cyclic:
                k = cyclic['n']
                lr = cyclic['low'] + ((k - 1) - ep % k) / (k - 1) * (cyclic['high'] - cyclic['low'])
                for g in opt.param_groups:
                    g['lr'] = lr
            t0 = time.perf_counter()
            net.train()
            order = rng.permutation(n)
            batches = [order[i:i + bs] for i in range(0, n, bs)]
            if sp.get('drop_last') and len(batches) > 1 and len(batches[-1]) < bs:
                batches.pop()                    # Qlib DataLoader(drop_last=True)
            if len(batches) > 1 and len(batches[-1]) == 1:   # batch norm and squeeze cannot take one sample
                batches[-2] = np.concatenate(batches[-2:])
                batches.pop()
            if len(batches) == 1 and len(batches[0]) == 1:
                batches = [np.concatenate([batches[0], batches[0]])]
            tot = 0.0
            for b in batches:
                tot += step_batch(b) * len(b)
            train_loss = tot / max(sum(len(b) for b in batches), 1)
            monitor = val_loss() if use_val else train_loss
            improved = monitor < best - sp.get('min_delta', 0.0)
            if sp.get('tlob_halving'):            # TLOB engine.on_validation_epoch_end
                if monitor < best:
                    if monitor - best > -0.002:
                        for g in opt.param_groups:
                            g['lr'] /= 2
                else:
                    for g in opt.param_groups:
                        g['lr'] /= 2
            if select == 'last' or monitor < best:
                best, best_at = monitor, ep + 1
                best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
            bad = 0 if improved else bad + 1
            if plateau is not None:
                plateau.step(train_loss if sp.get('plateau_on') == 'train' else monitor)
            ep_times.append(time.perf_counter() - t0)
            if sp.get('patience') and bad >= sp['patience']:
                break
            if time.perf_counter() > deadline:
                info.update(epochs_run=len(ep_times), sec_per_epoch=float(np.mean(ep_times)))
                raise TimeBox(info)
        info.update(epochs_run=len(ep_times), sec_per_epoch=float(np.mean(ep_times)) if ep_times else None,
                    kept_epoch=best_at)
    if best_state is not None:
        net.load_state_dict(best_state)
    tp = time.perf_counter()
    out = _forward_all(net, te, device).numpy()
    info['predict_seconds'] = time.perf_counter() - tp
    return out, info


# ═══════════════════════════ one fit (inside a worker) ═══════════════════════════

_PANELS, _SPLITS = {}, {}


def get_panel(ds, args):
    key = (ds, bool(args.smoke), getattr(args, 'fi2010_features', None))
    if key not in _PANELS:
        _PANELS.clear()
        _SPLITS.clear()
        _PANELS[key] = Panel(ds, args, smoke=args.smoke)
    return _PANELS[key]


def _period(P, ts, idx):
    return [str(P.time[ts[idx].min()]), str(P.time[ts[idx].max()])] if len(idx) else None


def get_split(P, j):
    """The published split as indices into the task's samples: tr (what a model
    without a validation set trains on), va (published validation), fit (what a
    model with a validation set trains on), te (published test).
    FI-2010: the validation set is the last 20% of days 1-7, so tr = days 1-7
    and fit = tr without it. Elsewhere the validation segment is its own period,
    so tr = fit = the training segment."""
    key = (P.ds, j)
    if key not in _SPLITS:
        ent, ts, y = P.labels(j)
        code, val_inside = P.published_split(ent, ts)
        fit, va, te = (np.flatnonzero(code == c) for c in (0, 1, 2))
        tr = np.sort(np.r_[fit, va]) if val_inside else fit
        _SPLITS[key] = dict(ent=ent, ts=ts, y=y, tr=tr, va=va, fit=fit, te=te,
                            labelled_in_no_segment=int((code == -1).sum()),
                            split=dict(rule='published', train_period=_period(P, ts, tr),
                                       validation_period=_period(P, ts, va), test_period=_period(P, ts, te)))
    return _SPLITS[key]


def option_panel_months(P, j, args):
    """GS25 IPCA_oos.m: refit every month on all months before it (expanding
    window) and score that month. Test months from meta.json published_split
    (0-based month indices 161..322, 162 months). Her decision 2026-12-03."""
    ent, ts, y = P.labels(j)
    lo, hi = P._meta()['published_split']['test_month_index_0based']
    months = list(range(int(lo), int(hi) + 1))
    if args.smoke or getattr(args, 'timing_run', False):
        months = months[:SMOKE_REFIT_MONTHS]
    out = []
    for m in months:
        tr = np.flatnonzero(ts < m)
        te = np.flatnonzero(ts == m)
        utr = np.unique(ts[tr])
        share = args.validation_share
        if share is not None and len(utr) > 1:     # the source has no validation set; --validation-share
            cut = utr[min(len(utr) - 1, int(np.floor(len(utr) * (1 - share))))]
            va, fit = tr[ts[tr] >= cut], tr[ts[tr] < cut]
        else:
            va, fit = tr[:0], tr
        out.append(dict(ent=ent, ts=ts, y=y, tr=tr, va=va, fit=fit, te=te, labelled_in_no_segment=0,
                        split=dict(rule='authors_monthly_refit', test_month=str(P.time[m]),
                                   train_period=_period(P, ts, tr))))
    return out


def _cap(idx, n, salt):
    if len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(SEED + salt).choice(idx, n, replace=False))


def _device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


_CAPTURE = {'on': False, 'parts': []}


def run_one(task, args):
    ds, j = task['dataset'], task['task_index']
    if task.get('box'):                      # --job-hours: this fit's share of the job's remaining time
        args.max_seconds_per_fit = task['box']
    P = get_panel(ds, args)
    if ds != 'option_panel':
        return _run_split(task, args, P, get_split(P, j))
    # option panel: one fit per test month, predictions pooled over the test months, then scored
    parts, fit_s, pred_s, per_month = [], 0.0, 0.0, []
    months = option_panel_months(P, j, args)
    for fd in months:
        _CAPTURE.update(on=True, parts=[])
        try:
            r = _run_split(task, args, P, fd)
        finally:
            _CAPTURE['on'] = False
        per_month.append(dict(test_month=fd['split']['test_month'], status=r.get('status'),
                              n_train=r.get('n_train'), n_test=r.get('n_test'),
                              fit_seconds=r.get('fit_seconds'), predict_seconds=r.get('predict_seconds')))
        if r.get('status') not in ('ok',):
            r.update(split=dict(rule='authors_monthly_refit', months_total=len(months),
                                months_run=len(per_month), stopped_at=fd['split']['test_month']),
                     per_month=per_month)
            return r
        fit_s += r.get('fit_seconds') or 0.0
        pred_s += r.get('predict_seconds') or 0.0
        parts += _CAPTURE['parts'][-1:]
    yy, pp, tt = (np.concatenate([p_[k] for p_ in parts]) for k in range(3))
    r.update(split=dict(rule='authors_monthly_refit', months_total=len(months),
                        first_test_month=months[0]['split']['test_month'],
                        last_test_month=months[-1]['split']['test_month']),
             per_month=per_month, n_test=int(len(yy)), fit_seconds=fit_s, predict_seconds=pred_s,
             scores=regression_scores(yy, pp, tt, P))
    r.pop('training_time_steps', None)
    r['status'] = 'ok'
    return r


def _run_split(task, args, P, fd):
    """One fit on one split (fd from get_split or option_panel_months)."""
    ds, j, model, cfg = task['dataset'], task['task_index'], task['model'], task['config']
    rows, _ = model_rows(model, ds, args)
    v = resolve(model, rows, cfg)
    spec = T_MODELS[model]
    fam = spec['family']
    ent, ts, y = fd['ent'], fd['ts'], fd['y']
    tr, va, fit, te = fd['tr'], fd['va'], fd['fit'], fd['te']
    horizon_note = None
    if fam == 'master' and v['label horizon'] != 5:
        # same samples and split as the 5-day label; labels from y_h<h>.npy; a sample whose
        # h-day label is missing (close h days later not in the data) is dropped
        y = P.y_horizon[int(v['label horizon'])][ent, ts].astype(np.float32)
        keep = np.isfinite(y)
        horizon_note = {k: int((~keep[ix]).sum()) for k, ix in (('train', tr), ('test', te))}
        tr, va, fit, te = tr[keep[tr]], va[keep[va]], fit[keep[fit]], te[keep[te]]
    if args.smoke and fam in ('master', 'ipca'):  # whole days: MASTER batches by day, IPCA fits per period
        tr = tr[ts[tr] >= np.unique(ts[tr])[-(5 if fam == 'master' else min(60, len(np.unique(ts[tr]))))]]
        te = te[ts[te] <= np.unique(ts[te])[min(2, len(np.unique(ts[te])) - 1)]]
        va, fit = tr[:0], tr
    elif args.smoke and fam == 'interval':      # aeon's supervised interval search is slow even at 5 trees
        tr, te = _cap(tr, SMOKE_TRAIN // 5, 1), _cap(te, SMOKE_TEST // 5, 2)
        va, fit = tr[:0], tr
    elif args.smoke:
        tr, te = _cap(tr, SMOKE_TRAIN, 1), _cap(te, SMOKE_TEST, 2)
        va, fit = _cap(va, SMOKE_TRAIN // 5, 3), _cap(fit, SMOKE_TRAIN, 4)
    box = args.max_seconds_per_fit
    r = dict(split=fd['split'], time_box_s=box, n_features=P.F,
             labelled_in_no_segment=fd['labelled_in_no_segment'])
    if horizon_note is not None:
        r['label_file'] = f"y_h{int(v['label horizon'])}.npy"
        r['samples_without_h_day_label'] = horizon_note
    if P.kind == 'classification':
        r['n_classes'] = n_classes = len(P.class_codes)
    else:
        n_classes = None
    if len(tr) == 0 or len(te) == 0:
        r.update(status='skipped', skip_reason='no training or no test samples in this split')
        return r
    N = v.get('window (last N steps)', v.get('window'))
    if N is not None:                            # samples whose window exists
        _, ok = P.window_index(ent, ts, int(N))
        r['window'] = int(N)
        r['window_rule'] = P.window_rule
        dropped = {k: int((~ok[ix]).sum()) for k, ix in (('train', tr), ('test', te))}
        tr, va, fit, te = tr[ok[tr]], va[ok[va]], fit[ok[fit]], te[ok[te]]
        r['samples_without_full_window'] = dropped
        if len(tr) == 0 or len(te) == 0:
            r.update(status='skipped', skip_reason=f'no sample has a full window of {N} steps')
            return r
    uses_val = fam in ('dnn', 'net') or (fam == 'psnet' and _ps_select(spec, v) == 'val_loss') or \
        (fam == 'tree' and spec['algo'] == 'lightgbm' and args.tree_values == 'table')
    train_idx = fit if (uses_val and len(va) > 0) else tr
    val_idx = va if uses_val else tr[:0]
    r.update(n_train=int(len(train_idx)), n_validation=int(len(val_idx)), n_test=int(len(te)))
    t_start = time.perf_counter()
    deadline = t_start + box
    if fam in TORCH_FAMILIES:
        import torch
        r['torch_threads'] = torch.get_num_threads()
        r['device'] = str(_device())
        torch.manual_seed(SEED)
        np.random.seed(SEED)
    if fam == 'master':
        return run_master(P, v, ent, ts, y, train_idx, te, r, deadline, args)
    if fam == 'ipca':
        return run_ipca(P, v, ent, ts, y, train_idx, te, r, j, args)
    scaler = None
    if fam in ('dnn', 'net', 'psnet', 'interval'):
        rows_, nrows = scaler_rows(P, ent[train_idx], ts[train_idx])
        scaler = Scaler(args.feature_scaling, rows_)
        r['scaler_rows'] = nrows

    def gather_step(sel):
        return np.asarray(P.X[ent[sel], ts[sel]], dtype=np.float32)

    def gather_win(sel):
        idx, _ = P.window_index(ent[sel], ts[sel], int(N))
        return scaler(np.asarray(P.X[ent[sel][:, None], idx], dtype=np.float32))

    status = 'ok'
    if fam in ('dnn', 'net', 'psnet'):
        import torch
        dev = _device()
        task_kind = P.kind
        yt = y.astype(np.int64) if task_kind == 'classification' else y.astype(np.float32)
        if task_kind == 'regression':           # labels z-scored with the training set (KIRBy DNN does this)
            mu, sd = float(yt[train_idx].mean()), float(yt[train_idx].std() or 1.0)
            ytn = ((yt - mu) / sd).astype(np.float32)
        else:
            ytn = yt
        n_out = n_classes if task_kind == 'classification' else 1
        if fam == 'dnn':
            net = DNN.build(v, P.F, n_out)
            layout, out_kind = 'flat', 'logits' if task_kind == 'classification' else 'reg'
            gather = lambda sel: scaler(gather_step(sel))
            opt = v['optimizer']
            tspec = v['training length']
            batch = v['batch']
        elif fam == 'net':
            arch = spec['arch']
            net, layout, out_kind = build_t_net(arch, v, P.F, int(N), n_out, dev)
            gather = gather_win
            lr = v.get('Adam learning rate', v.get('learning rate'))
            opt = dict(name='adam', lr=lr, eps=1.0 if arch == 'deeplob' else 1e-8,
                       wd=v.get('weight_decay', 0.0))
            tspec = v.get('epochs') or TLOB_CODE_STOP
            batch = v.get('batch', 32)            # MLPLOB: TLOB repo's FI-2010 batch 32
        else:
            ps = per_series()
            pv = dict(v)
            net_v = {k: x for k, x in pv.items()}
            members = pv.get('networks in ensemble', 1)
            layout, out_kind = 'NFT', 'logits' if task_kind == 'classification' else 'reg'
            gather = gather_win
            opt = ps._optimizer_of(pv)
            tspec = dict(kind='epochs', max=pv['epochs'], patience=None, select=_ps_select(spec, pv),
                         l2=pv.get('L2', 0.0))
            batch = pv['batch']
        ytr_t = torch.from_numpy(ytn[train_idx])
        feeds = (Feed(gather, train_idx, ytr_t, layout),
                 Feed(gather, val_idx, torch.from_numpy(ytn[val_idx]), layout) if len(val_idx) else None,
                 Feed(gather, te, torch.from_numpy(ytn[te]), layout))
        try:
            if fam == 'psnet':
                outs, infos = [], []
                for m in range(members):
                    torch.manual_seed(SEED + m)
                    netm, notes = ps.build_network(net_v, P.F, int(N), n_out)
                    r.update({f'net_{k}': x for k, x in notes.items()})
                    o_, i_ = train_net(netm, *feeds, task_kind, opt, tspec, batch, deadline, dev, args.smoke)
                    outs.append(o_)
                    infos.append(i_)
                out = np.mean([_to_output(o_, out_kind) for o_ in outs], 0)
                info = dict(infos[0])
                info['epochs_run'] = [i_['epochs_run'] for i_ in infos]
                info['sec_per_epoch'] = float(np.sum([i_['sec_per_epoch'] or 0 for i_ in infos]))
                info['predict_seconds'] = float(np.sum([i_['predict_seconds'] for i_ in infos]))
                info['networks_in_ensemble'] = members
                r['n_parameters'] = int(sum(p.numel() for p in netm.parameters()))
            else:
                r['n_parameters'] = int(sum(p.numel() for p in net.parameters()))
                out, info = train_net(net, *feeds, task_kind, opt, tspec, batch, deadline, dev, args.smoke)
                out = _to_output(out, out_kind)
        except TimeBox as tb:
            r.update(tb.info)
            r.update(status='exceeded_time_box', fit_seconds=time.perf_counter() - t_start)
            return r
        pred_s = info.pop('predict_seconds')
        fit_s = time.perf_counter() - t_start - pred_s
        r.update(info)
        if task_kind == 'classification':
            scores = classification_scores(y[te], out, n_classes)
        else:
            scores = regression_scores(y[te], out * sd + mu, ts[te], P)
    elif fam == 'tree':
        out, fit_s, pred_s, info = fit_tree(spec['algo'], v, P, gather_step, train_idx, val_idx, te, y, args)
        r.update(info)
        scores = classification_scores(y[te], out, n_classes) if P.kind == 'classification' else \
            regression_scores(y[te], out, ts[te], P)
    elif fam == 'dens':
        out, fit_s, pred_s, info = fit_double_ensemble(gather_step, train_idx, te, y, args)
        r.update(info)
        scores = regression_scores(y[te], out, ts[te], P)
    elif fam == 'interval':
        clf = make_t_interval(spec['interval'], v, P.kind, args)
        r['estimator'] = type(clf).__name__
        Xtr = gather_win(train_idx).transpose(0, 2, 1).astype(np.float64)
        Xte = gather_win(te).transpose(0, 2, 1).astype(np.float64)
        t = time.perf_counter()
        clf.fit(Xtr, y[train_idx])
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        if P.kind == 'classification':
            ps = per_series()
            out = ps._align_proba(clf.predict_proba(Xte), clf.classes_, n_classes)
            pred_s = time.perf_counter() - t
            scores = classification_scores(y[te], out, n_classes)
        else:
            out = clf.predict(Xte)
            pred_s = time.perf_counter() - t
            scores = regression_scores(y[te], out, ts[te], P)
    else:
        raise ValueError(fam)
    r.update(fit_seconds=fit_s, predict_seconds=pred_s, scores=scores)
    r['status'] = 'exceeded_time_box' if fit_s > box else status
    return r


def _ps_select(spec, v):
    return per_series().MODELS[spec['ps_model']]['fixed'].get('select', 'train_loss') if spec.get('ps_model') else None


def _to_output(o, out_kind):
    import torch
    t = torch.as_tensor(o)
    if out_kind == 'logits':
        return torch.softmax(t, 1).numpy()
    if out_kind == 'probs':
        p = t.clamp_min(0).numpy()
        return p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    return t.reshape(-1).numpy()


# ---- trees ----

def fit_tree(algo, v, P, gather_step, tr, va, te, y, args):
    clf = P.kind == 'classification'
    ncls = len(P.class_codes) if clf else None
    Xtr, Xte = gather_step(tr), gather_step(te)
    smoke_n = SMOKE_TREES if args.smoke else None
    info = dict(tree_values=args.tree_values)
    if algo == 'lightgbm':
        import lightgbm as lgb
        if args.tree_values == 'kirby_defaults':
            from lightgbm import LGBMClassifier, LGBMRegressor
            m = (LGBMClassifier if clf else LGBMRegressor)(n_estimators=smoke_n or 100, random_state=SEED,
                                                           n_jobs=-1, verbose=-1)
            t = time.perf_counter()
            m.fit(Xtr, y[tr])
            fit_s = time.perf_counter() - t
            t = time.perf_counter()
            out = per_series()._align_proba(m.predict_proba(Xte), m.classes_, ncls) if clf else m.predict(Xte)
            info['rounds_run'] = int(m.n_estimators)
        else:
            depth, leaves = v['max depth, leaves']
            cs, ss = v['feature and sample fractions']
            l1, l2 = v['L1, L2']
            rounds, stop = v['rounds']
            params = dict(objective='multiclass' if clf else 'mse', learning_rate=v['learning rate'],
                          max_depth=depth, num_leaves=leaves, colsample_bytree=cs, subsample=ss,
                          lambda_l1=l1, lambda_l2=l2, verbosity=-1, seed=SEED, num_threads=0)
            if clf:
                params['num_class'] = ncls
            dtr = lgb.Dataset(Xtr, label=y[tr])
            cbs, valid = [], [dtr]
            if len(va):
                dva = lgb.Dataset(gather_step(va), label=y[va], reference=dtr)
                valid = [dtr, dva]
                cbs.append(lgb.early_stopping(stop, verbose=False))
            t = time.perf_counter()
            m = lgb.train(params, dtr, num_boost_round=smoke_n or rounds, valid_sets=valid, callbacks=cbs)
            fit_s = time.perf_counter() - t
            info['rounds_run'] = int(m.current_iteration())
            info['best_iteration'] = int(m.best_iteration or m.current_iteration())
            t = time.perf_counter()
            out = m.predict(Xte, num_iteration=m.best_iteration or None)
        pred_s = time.perf_counter() - t
        return out, fit_s, pred_s, info
    if algo == 'xgboost':
        from xgboost import XGBClassifier, XGBRegressor
        if args.tree_values == 'kirby_defaults':
            kw = dict(n_estimators=smoke_n or 100, colsample_bytree=0.5)
        else:
            kw = dict(n_estimators=smoke_n or v['trees'], max_depth=v['max depth'], learning_rate=v['learning rate'],
                      subsample=v['sample fraction'], reg_lambda=v['L2 (lambda)'])
        m = (XGBClassifier if clf else XGBRegressor)(random_state=SEED, n_jobs=NCPU, verbosity=0, **kw)
        t = time.perf_counter()
        m.fit(Xtr, y[tr])
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        out = m.predict_proba(Xte) if clf else m.predict(Xte)
        return out, fit_s, time.perf_counter() - t, info
    if algo == 'rf':
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        if args.tree_values == 'kirby_defaults':
            kw = dict(n_estimators=smoke_n or 100, max_features='sqrt')
        else:
            kw = dict(n_estimators=smoke_n or v['trees'], max_features=v['max features'], max_depth=v['max depth'],
                      min_samples_leaf=v['min samples per leaf'], min_samples_split=v['min samples per split'])
        m = (RandomForestClassifier if clf else RandomForestRegressor)(random_state=SEED, n_jobs=NCPU, **kw)
        t = time.perf_counter()
        m.fit(Xtr, y[tr])
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        if clf:
            out = per_series()._align_proba(m.predict_proba(Xte), m.classes_, ncls)
        else:
            out = m.predict(Xte)
        return out, fit_s, time.perf_counter() - t, info
    raise ValueError(algo)


def fit_double_ensemble(gather_step, tr, te, y, args):
    """Qlib's DEnsembleModel class, executed from its installed source with the
    yaml's settings, on a small stand-in for Qlib's DatasetH."""
    import typing
    import pandas as pd
    import lightgbm as lgb
    src = SOURCES['qlib'] / 'double_ensemble.py'
    stub_log = types.SimpleNamespace(info=lambda *a, **k: None)
    DK = types.SimpleNamespace(DK_L='learn', DK_I='infer')
    cls = _classes_from(src, ['DEnsembleModel'], dict(
        lgb=lgb, pd=pd, Model=type('Model', (), {}), FeatureInt=type('FeatureInt', (), {}), DatasetH=object, DataHandlerLP=DK, Text=typing.Text,
        Union=typing.Union, get_module_logger=lambda name: stub_log))['DEnsembleModel']
    Xtr, Xte = gather_step(tr), gather_step(te)
    cols = pd.MultiIndex.from_tuples([('feature', f'f{i}') for i in range(Xtr.shape[1])] + [('label', 'LABEL0')])
    dtr = pd.DataFrame(np.column_stack([Xtr, y[tr]]), columns=cols)
    nval = max(1, len(tr) // 10)                 # valid set is only logged by DEnsembleModel (no early stopping)
    dva = dtr.iloc[-nval:]
    dte = pd.DataFrame(Xte, columns=pd.Index([f'f{i}' for i in range(Xte.shape[1])]))

    class DS:
        def prepare(self, seg, col_set=None, data_key=None):
            if isinstance(seg, list):
                return dtr, dva
            return dte
    np.random.seed(SEED)
    m = cls(base_model='gbm', loss='mse', num_models=3, enable_sr=True, enable_fs=True, alpha1=1, alpha2=1,
            bins_sr=10, bins_fs=5, decay=0.5, sample_ratios=[0.8, 0.7, 0.6, 0.5, 0.4], sub_weights=[1, 1, 1],
            epochs=SMOKE_TREES if args.smoke else 28, colsample_bytree=0.8879, learning_rate=0.2,
            subsample=0.8789, lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210,
            num_threads=0, verbosity=-1, seed=SEED)
    lgb_log = lgb.log_evaluation
    lgb.log_evaluation = lambda *a, **k: (lambda env: None)
    try:
        t = time.perf_counter()
        m.fit(DS())
        fit_s = time.perf_counter() - t
    finally:
        lgb.log_evaluation = lgb_log
    t = time.perf_counter()
    out = np.asarray(m.predict(DS()))
    return out, fit_s, time.perf_counter() - t, dict(features_per_submodel=[len(f) for f in m.sub_features])


# ---- IPCA ----

def _ipca_funcs():
    """ipca_base and ipca from the option panel's Python port of GS25's MATLAB code."""
    src = retry(SOURCES['ipca'].read_text)
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('ipca_base', 'ipca')]
    # np.linalg.solve raises on a singular system, where MATLAB's backslash warns and
    # carries on. Characteristics whose within-period ranks coincide (Alpha158 features
    # that are monotone in each other) make the Gamma system singular; there the
    # minimum-norm least-squares solution is used and counted.
    count = {'lstsq': 0}

    def solve(a, b):
        try:
            return np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            count['lstsq'] += 1
            return np.linalg.lstsq(a, b, rcond=None)[0]
    lin = types.SimpleNamespace(**{k: getattr(np.linalg, k) for k in ('cholesky', 'svd', 'LinAlgError')})
    lin.solve = solve
    npx = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith('__')})
    npx.linalg = lin
    g = dict(np=npx)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SOURCES['ipca']), 'exec'), g)
    return g['ipca'], count


def run_ipca(P, v, ent, ts, y, tr, te, r, j, args):
    """Fit Gamma and the factor series on the training time steps, once per split
    (for the option panel, once per test month);
    predict each test sample as z_(i,t) Gamma lambda, lambda = mean training
    factor (GS25's forecast form; the published Total R2 uses the test month's
    realised factor instead)."""
    from scipy.stats import norm
    t0 = time.perf_counter()
    K = v['latent factors']
    times_tr = np.unique(ts[tr])
    blk = {}

    def cross_section(t):
        """X[:, t, :]. From a row-read file (window_8d), the present entities' rows of
        64 time steps are read at once (one read per entity, not one per entity and
        time step); absent entities have no finite feature and stay NaN."""
        if not isinstance(P.X, NpyRows):
            return np.asarray(P.X[:, t, :], dtype=np.float64)
        if t not in blk.get('days', ()):
            days = np.arange(t, min(t + 64, P.T))
            ents = np.flatnonzero(P.present[:, days].any(1))
            blk.clear()
            blk.update(days=set(days.tolist()), t0=t, ents=ents, X=P.X.take(ents[:, None], days[None, :]))
        Xt = np.full((P.E, P.F), np.nan)
        Xt[blk['ents']] = blk['X'][:, t - blk['t0']]
        return Xt

    def rank_z(t, ents):
        """GS25 package_data rank transform of the cross-section at t (load.gs25_rank_transform)."""
        Xt = cross_section(t)
        Z = np.zeros((P.E, P.F + 1))
        for l in range(P.F):
            c = Xt[:, l]
            ok = np.isfinite(c)
            if ok.any():
                _, ia = np.unique(c[ok], return_inverse=True)
                ia = ia + 1
                Z[ok, l] = norm.ppf(ia / (ia.max() + 1))
        Z[:, P.F] = 1.0
        return Z[ents]

    Lc = P.F + 1
    Ts = len(times_tr) + 1
    Wt = np.full((Lc, Lc, Ts), np.nan)
    Xm = np.full((Lc, Ts), np.nan)
    Nt = np.zeros(Ts)
    for s, t in enumerate(times_tr):          # port's layout: W[:,:,s] pairs with X[:, s+1]
        sel = tr[ts[tr] == t]
        zz = rank_z(t, ent[sel])
        Nt[s + 1] = len(sel)
        Wt[:, :, s] = zz.T @ zz / len(sel)
        Xm[:, s + 1] = zz.T @ y[sel].astype(np.float64) / len(sel)
    # A characteristic equal for every entity in a period ranks to 0 there (market-level
    # features, an all-NaN feature). One that is 0 in every training period adds nothing to
    # z Gamma but makes the Gamma system singular; it is left out (same predictions).
    live = np.flatnonzero(np.nansum(np.abs(np.diagonal(Wt[:, :, :-1], axis1=0, axis2=1)), 0) > 0)
    r['ipca_characteristics_used'] = int(len(live))
    r['ipca_characteristics_all_zero_left_out'] = int(Lc - len(live))
    ipca, count = _ipca_funcs()
    G, Fct = ipca(Xm[live], Wt[np.ix_(live, live)], Nt, K)
    r['ipca_singular_solves_by_least_squares'] = count['lstsq']
    G_full = np.zeros((Lc, K))
    G_full[live] = G
    G = G_full
    lam = np.nanmean(Fct[:, 1:], 1)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    out = np.zeros(len(te))
    for t in np.unique(ts[te]):
        m = ts[te] == t
        out[m] = rank_z(t, ent[te][m]) @ G @ lam
    pred_s = time.perf_counter() - t1
    r.update(fit_seconds=fit_s, predict_seconds=pred_s, scores=regression_scores(y[te], out, ts[te], P),
             training_time_steps=int(len(times_tr)))
    r['status'] = 'exceeded_time_box' if fit_s > args.max_seconds_per_fit else 'ok'
    return r


# ---- MASTER ----

def run_master(P, v, ent, ts, y, tr, te, r, deadline, args):
    """The authors' MASTERModel and SequenceModel.train_epoch; batches are all
    stocks of one day (DailyBatchSamplerRandom), shuffled by day; training stops
    when the training loss reaches 0.95 (main.py train_stop_loss_thred) or at
    the epoch count. Features are used as stored (the folder's RobustZScoreNorm)."""
    import torch
    sys.path.insert(0, str(SOURCES['master']))
    master = importlib.import_module('master')
    N = int(v['window'])
    dev = _device()
    m = master.MASTERModel(d_feat=158, d_model=v['width'], t_nhead=v['t_nhead'], s_nhead=v['s_nhead'],
                           T_dropout_rate=v['dropout'], S_dropout_rate=v['dropout'],
                           beta=v['market-guidance gate setting (beta)'], gate_input_start_index=158,
                           gate_input_end_index=221, n_epochs=v['epochs'], lr=v['Adam learning rate'],
                           GPU=0, seed=SEED, train_stop_loss_thred=v['train_stop_loss_thred'])

    def day_tensor(sel):
        idx, _ = P.window_index(ent[sel], ts[sel], N)
        a = np.nan_to_num(np.asarray(P.X[ent[sel][:, None], idx], dtype=np.float32))
        lab = np.broadcast_to(y[sel].astype(np.float32)[:, None, None], (len(sel), N, 1))
        return torch.from_numpy(np.concatenate([a, lab], 2))[None]

    days_tr = [tr[ts[tr] == t] for t in np.unique(ts[tr])]
    days_te = [te[ts[te] == t] for t in np.unique(ts[te])]
    epochs = SMOKE_EPOCHS if args.smoke else v['epochs']
    rng = np.random.default_rng(SEED)
    ep_times, losses = [], []
    t_start = time.perf_counter()
    for ep in range(epochs):
        t0 = time.perf_counter()
        order = rng.permutation(len(days_tr))
        loss = m.train_epoch(day_tensor(days_tr[i]) for i in order)
        ep_times.append(time.perf_counter() - t0)
        losses.append(loss)
        if time.perf_counter() > deadline:
            r.update(status='exceeded_time_box', epochs_run=len(ep_times), sec_per_epoch=float(np.mean(ep_times)),
                     fit_seconds=time.perf_counter() - t_start)
            return r
        if loss <= m.train_stop_loss_thred:
            break
    fit_s = time.perf_counter() - t_start
    t1 = time.perf_counter()
    m.model.eval()
    out = np.zeros(len(te))
    pos = {int(k): i for i, k in enumerate(te)}
    with torch.no_grad():
        for sel in days_te:
            d = day_tensor(sel)[0]
            p = m.model(d[:, :, :-1].to(dev).float()).cpu().numpy().ravel()
            out[[pos[int(k)] for k in sel]] = p
    pred_s = time.perf_counter() - t1
    r.update(fit_seconds=fit_s, predict_seconds=pred_s, epochs_run=len(ep_times),
             sec_per_epoch=float(np.mean(ep_times)), train_loss_per_epoch=losses,
             training_days=len(days_tr), scores=regression_scores(y[te], out, ts[te], P))
    r['status'] = 'exceeded_time_box' if fit_s > args.max_seconds_per_fit else 'ok'
    return r


# ---- interval models ----

def make_t_interval(name, v, kind, args):
    ps = per_series()
    trees_override = SMOKE_TREES if args.smoke else None
    if kind == 'classification':
        return ps.make_interval(name, v, trees_override)
    from aeon.regression.interval_based import (TimeSeriesForestRegressor, RandomIntervalSpectralEnsembleRegressor,
                                                CanonicalIntervalForestRegressor, DrCIFRegressor, QUANTRegressor)
    from sklearn.ensemble import ExtraTreesRegressor
    P_ = ps._interval_classes()
    trees = trees_override or v.get('trees') or v.get('trees (extra trees)')
    kw = dict(random_state=SEED, n_jobs=NCPU)
    if name == 'TSF':
        if v['min interval'] < 3:
            class TSFRegAnyMin(TimeSeriesForestRegressor):       # the per-series TSF patch, on the regressor
                _fit_forest = P_['TSF']._fit_forest
                _fit_estimator = P_['TSF']._fit_estimator
            return TSFRegAnyMin(n_estimators=trees, min_interval_length=v['min interval'], **kw)
        return TimeSeriesForestRegressor(n_estimators=trees, min_interval_length=v['min interval'], **kw)
    if name == 'RISE':
        return RandomIntervalSpectralEnsembleRegressor(n_estimators=trees, min_interval_length=v['min interval'], **kw)
    if name == 'CIF':
        return CanonicalIntervalForestRegressor(n_estimators=trees, max_interval_length=v['max interval'], **kw)
    if name == 'DrCIF':
        return DrCIFRegressor(n_estimators=trees, **kw)
    if name == 'QUANT':
        et = ExtraTreesRegressor(n_estimators=trees, max_features=v['features per split'], random_state=SEED,
                                 n_jobs=NCPU)
        return QUANTRegressor(interval_depth=v['interval depth'], quantile_divisor=v['quantile divisor'],
                              estimator=et, random_state=SEED)
    raise ValueError(name)


# ═══════════════════════════ workers ═══════════════════════════

def worker_loop(conn, args):
    while True:
        task = conn.recv()
        if task is None:
            return
        try:
            r = run_one(task, args)
        except Exception as e:  # noqa: BLE001  written to the line, never hidden
            r = dict(status='error', error=f'{type(e).__name__}: {str(e)[:500]}',
                     traceback=traceback.format_exc()[-3000:])
        conn.send(_jsonable(r))


class Worker:
    def __init__(self, args):
        self.args = args
        self.p = None

    def start(self):
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.p = ctx.Process(target=worker_loop, args=(child, self.args), daemon=True)
        self.p.start()

    def run(self, task, timeout):
        # a fresh process for every model: the first QUANT fit after DrCIF in the same
        # process hung past the time box twice in the MASTER smoke test (cause not found)
        if self.p is not None and getattr(self, 'model', None) != task['model']:
            self.stop()
            self.p = None
        self.model = task['model']
        if self.p is None or not self.p.is_alive():
            self.start()
        self.conn.send(task)
        if self.conn.poll(timeout):
            try:
                return self.conn.recv()
            except EOFError:
                pass
        alive = self.p.is_alive()
        code = self.p.exitcode
        self.p.terminate()
        self.p.join()
        self.p = None
        if alive:
            return dict(status='killed_at_time_box', killed_after_s=timeout)
        return dict(status='error', error=f'worker exited (code {code}), probably out of memory')

    def stop(self):
        if self.p is not None and self.p.is_alive():
            try:
                self.conn.send(None)
                self.p.join(30)
            finally:
                if self.p.is_alive():            # mid-fit when the run was stopped
                    self.p.terminate()
                    self.p.join()


# ═══════════════════════════ dry run ═══════════════════════════

def dry_run(args):
    ps = per_series()
    print('Split: each dataset\'s published train/test split, once (option_panel: 162 monthly refits per configuration).')
    print('One row = one dataset and one model. Columns: tasks in the dataset; configurations per task')
    print('under --combine cross and one_at_a_time; of those, how many are written as skipped by construction')
    print('(window shorter than the minimum interval, DeepLOB with 144 features).')
    print('Seconds: not measured for any per-time-step dataset.\n')
    fi_feats = [args.fi2010_features] if args.fi2010_features else ['40', '144']
    hdr = f"{'dataset':22} {'model':42} {'tasks':>5} {'cross':>7} {'skip':>5} {'one_at':>7} {'skip':>5}  note"
    print(hdr)
    print('-' * len(hdr))
    totals = {}
    for ds in args.datasets:
        try:
            ntask = len(task_names(ds))
        except OSError as e:
            print(f'{ds:22} folder not readable: {e}')
            continue
        for model in args.models:
            for tv in (['table', 'kirby_defaults'] if T_MODELS[model]['family'] == 'tree' else [None]):
                a = argparse.Namespace(**vars(args))
                a.tree_values = tv or args.tree_values or 'table'
                rows, why = model_rows(model, ds, a, ps)
                name = model + (f' [{tv}]' if tv else '')
                if rows is None:
                    print(f'{ds:22} {name:42} {"":>5} {"n/a":>7} {"":>5} {"n/a":>7} {"":>5}  {why}')
                    continue
                for fi, feats in enumerate(fi_feats if ds == 'fi2010' else [None]):
                    F = int(feats) if feats else (40 if ds in LOB else 0)
                    cells, notes = [], set()
                    for mode in ('cross', 'one_at_a_time'):
                        cfgs = expand(rows, mode)
                        sk = 0
                        for c in cfgs:
                            vv = resolve(model, rows, c)
                            if vv.get('window (last N steps)', 1) is None or vv.get('window', 1) is None:
                                notes.add('window waits on --window-bonds-options; counted as 1 window')
                            if skip_reason(model, vv, ds, F):
                                sk += 1
                        cells += [len(cfgs), sk]
                        if fi == 0:
                            totals.setdefault((ds, mode), [0, 0])
                            totals[(ds, mode)][0] += len(cfgs) * ntask
                            totals[(ds, mode)][1] += sk * ntask
                    dsl = f'{ds}[{feats} features]' if feats else ds
                    print(f'{dsl:22} {name:42} {ntask:>5} {cells[0]:>7} {cells[1]:>5} {cells[2]:>7} {cells[3]:>5}  '
                          f'{"; ".join(sorted(notes))}')
    print()
    for ds in args.datasets:
        if (ds, 'cross') in totals:
            print(f"{ds}: {totals[(ds, 'cross')][0]} fits under cross ({totals[(ds, 'cross')][1]} skipped), "
                  f"{totals[(ds, 'one_at_a_time')][0]} under one_at_a_time ({totals[(ds, 'one_at_a_time')][1]} skipped); "
                  f"tasks counted, both --tree-values counted" + (f", fi2010 at {fi_feats[0]} features" if ds == 'fi2010' else ''))
    print('option_panel: each fit above is 162 monthly refits (the authors\' protocol).')


# ═══════════════════════════ main ═══════════════════════════

DONE_STATUSES = ('ok', 'exceeded_time_box', 'killed_at_time_box', 'skipped')


def line_key(d):
    return (d['dataset'], d['task'], d['model'], d['config_id'], d.get('split_rule'), d.get('feature_scaling'),
            d.get('validation_share'), d.get('fi2010_features'))


def read_done(path):
    done = set()
    if not retry(path.exists):
        return done
    for line in retry(path.read_text).splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get('status') in DONE_STATUSES and 'label is not on disk' not in d.get('skip_reason', ''):
            done.add(line_key(d))   # MASTER 2/7/10-day lines skipped before y_h<h>.npy existed are run again
    return done


def append_line(path, d):
    def _w():
        with open(path, 'a') as f:
            f.write(json.dumps(_jsonable(d)) + '\n')
    retry(_w)


def _waiting(model, v, args):
    spec = T_MODELS[model]
    if v.get('window (last N steps)', 0) is None or v.get('window', 0) is None:
        return 'needs --window-bonds-options (the sources give no window for bonds and options)'
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--combine', choices=['cross', 'one_at_a_time'])
    ap.add_argument('--folds', type=int, help='removed: every dataset is scored once on its published '
                    'train/test split (her decision 2026-12-03); giving --folds is an error')
    ap.add_argument('--max-seconds-per-fit', type=float,
                    help='smoke and --timing-run only; scoring runs use --job-hours')
    ap.add_argument('--parts', type=int, default=1,
                    help='split this run into N jobs: each job runs every N-th configuration (default 1 = all)')
    ap.add_argument('--part', type=int, default=0, help='which of the --parts this job runs, 0 to N-1')
    ap.add_argument('--job-hours', type=float,
                    help='the whole job finishes within this many hours: every fit is stopped at the time left '
                         'divided by the fits left (option panel: split over its monthly refits). Her decision '
                         '2026-12-04: no per-fit limit, a budget per job')
    ap.add_argument('--tree-values', choices=['table', 'kirby_defaults'])
    ap.add_argument('--validation-share', type=float,
                    help='option_panel only (no published validation set); no default. Every other dataset '
                         'uses its published validation segment and ignores this')
    ap.add_argument('--feature-scaling', choices=['train_zscore', 'train_robust_zscore_clip3'])
    ap.add_argument('--fi2010-features', choices=['40', '144'])
    ap.add_argument('--window-bonds-options', type=int, nargs='+')
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument('--models', nargs='+', default=list(T_MODELS), choices=list(T_MODELS), metavar='MODEL')
    ap.add_argument('--tasks', nargs='+', type=int, help='task indices to run (all if not given)')
    ap.add_argument('--master-label-horizons', nargs='+', type=int, choices=[2, 5, 7, 10],
                    help="MASTER's label horizons in days to run (all four if not given); her cut of "
                         "2026-12-09 keeps 5 only")
    ap.add_argument('--smoke', action='store_true',
                    help=f'published split, first task, <= {SMOKE_TRAIN} training and {SMOKE_TEST} test '
                         f'samples (option_panel: first {SMOKE_REFIT_MONTHS} test months), {SMOKE_EPOCHS} epoch, {SMOKE_TREES} trees (default dataset fi2010)')
    ap.add_argument('--dry-run', action='store_true',
                    help='print configurations per dataset and model under both --combine values')
    ap.add_argument('--timing-run', action='store_true',
                    help='measure seconds only: full data and full settings, first task only (unless --tasks), '
                         f'option_panel first {SMOKE_REFIT_MONTHS} test months; every fit stopped at '
                         '--max-seconds-per-fit (networks write seconds per epoch); writes '
                         'timing_<date>.jsonl, never the scores file. Lines are timings, not results')
    ap.add_argument('--out-name', help='output file name in the output folder (default '
                    'scores_published_split.jsonl); give each concurrent job its own name')
    args = ap.parse_args()
    if args.folds is not None:
        ap.error('--folds is removed: every dataset is scored once on its published train/test split '
                 '(meta.json of each folder; option_panel refits monthly as its authors did)')
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so workers are stopped, not orphaned

    if args.dry_run:
        dry_run(args)
        return
    if args.combine is None:
        ap.error('--combine is required (cross or one_at_a_time); it has no default')
    if args.smoke:
        if '--datasets' not in sys.argv:
            args.datasets = ['fi2010']
        args.tasks = args.tasks or [0]
        # crash-test stand-ins only, written into every smoke line; never results
        for k, val in (('max_seconds_per_fit', SMOKE_BOX), ('tree_values', 'table'), ('validation_share', 0.2),
                       ('feature_scaling', 'train_zscore'), ('fi2010_features', '40'),
                       ('window_bonds_options', [6])):
            if getattr(args, k) is None:
                setattr(args, k, val)
    if not 0 <= args.part < args.parts:
        ap.error('--part must be 0 to --parts - 1')
    if args.job_hours is not None:
        args.max_seconds_per_fit = args.job_hours * 3600   # replaced fit by fit in the loop below
    elif not (args.smoke or args.timing_run):
        ap.error('--job-hours is required (the whole job finishes within this many hours)')
    for name in ('max_seconds_per_fit', 'tree_values', 'feature_scaling'):
        if getattr(args, name) is None:
            ap.error(f'--{name.replace("_", "-")} is required; it has no default')
    if 'option_panel' in args.datasets and args.validation_share is None:
        ap.error('--validation-share is required when option_panel runs (its source has no validation set); '
                 'no default')
    if 'fi2010' in args.datasets and args.fi2010_features is None:
        ap.error('--fi2010-features is required when fi2010 runs (40 or 144; the sources use both)')

    if args.timing_run:
        if args.smoke:
            ap.error('--timing-run and --smoke cannot be combined')
        args.tasks = args.tasks or [0]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / (args.out_name or (f'smoke_{time.strftime("%Y%m%d_%H%M%S")}.jsonl' if args.smoke else
                                   f'timing_{time.strftime("%Y%m%d_%H%M%S")}.jsonl' if args.timing_run else
                                   'scores_published_split.jsonl'))
    if args.timing_run and not out.name.startswith('timing_'):
        ap.error('--timing-run output names must start with timing_ so timings never mix with scores')
    if not (args.smoke or args.timing_run) and out.name.startswith(('timing_', 'smoke_')):
        ap.error('a scoring run cannot write to a timing_ or smoke_ file')
    done = read_done(out)
    print(f'writing {out}; {len(done)} lines already finished', flush=True)
    ps = per_series()
    workers = dict(torch=Worker(args), other=Worker(args))
    timeout = args.max_seconds_per_fit + KILL_GRACE_S
    import aeon
    versions = dict(aeon=aeon.__version__, python=sys.version.split()[0], numpy=np.__version__, gpu=gpu_name())
    try:
        n_left = 0
        t_job = time.time()
        deadline = t_job + args.job_hours * 3600 - JOB_MARGIN_S if args.job_hours is not None else None
        # --job-hours: a first pass counts the fits still to run, the second runs them
        for counting in ((True, False) if deadline is not None else (False,)):
            n_cfg = -1                      # --parts: index of every configuration, the same in both passes
            if not counting and deadline is not None:
                print(f'{n_left} fits to run within {args.job_hours} hours; each fit gets the time left divided '
                      f'by the fits left', flush=True)
            for ds in args.datasets:
                try:
                    tnames = task_names(ds)
                except OSError as e:
                    print(f'== {ds}: folder not readable ({e}); nothing written', flush=True)
                    continue
                tasks = args.tasks if args.tasks is not None else range(len(tnames))
                F = int(args.fi2010_features) if ds == 'fi2010' else (40 if ds == 'lobench' else 0)
                for j in tasks:
                    for model in args.models:
                        rows, why = model_rows(model, ds, args, ps)
                        if rows is None:
                            continue
                        fam = T_MODELS[model]['family']
                        if fam == 'master' and args.master_label_horizons:
                            rows = dict(rows)
                            rows['label horizon'] = [o for o in rows['label horizon']
                                                     if o[1] in args.master_label_horizons]
                        w = workers['torch' if fam in TORCH_FAMILIES else 'other']
                        for cfg in expand(rows, args.combine):
                            n_cfg += 1
                            if n_cfg % args.parts != args.part:
                                continue
                            cid = config_id(cfg)
                            v = resolve(model, rows, cfg)
                            refit = ds == 'option_panel'
                            base = dict(dataset=ds, task=tnames[j], task_index=j, model=model, family=fam,
                                        source=T_MODELS[model]['source'], config=cfg, config_id=cid,
                                        values=v, split_rule='authors_monthly_refit' if refit else 'published',
                                        combine_when_run=args.combine,
                                        feature_scaling=args.feature_scaling,
                                        validation_share=args.validation_share if refit else None,
                                        fi2010_features=args.fi2010_features if ds == 'fi2010' else None,
                                        tree_values=args.tree_values if fam == 'tree' else None,
                                        seed=SEED, smoke=bool(args.smoke), timing_run=bool(args.timing_run), host=socket.gethostname(),
                                        versions=versions, time=time.strftime('%Y-%m-%d %H:%M:%S'))
                            if line_key(base) in done:
                                continue
                            wait = _waiting(model, v, args)
                            sk = skip_reason(model, v, ds, F)
                            if wait:
                                r = dict(status='waiting_on_input', waiting_on=wait)
                            elif sk:
                                r = dict(status='skipped', skip_reason=sk)
                            elif args.smoke and fam == 'interval' and v['window (last N steps)'] not in (
                                    rows['window (last N steps)'][0][1],
                                    min(o[1] for o in rows['window (last N steps)'] if not skip_reason(
                                        model, dict(v, **{'window (last N steps)': o[1]}), ds, F))):
                                r = dict(status='skipped', skip_reason='smoke: interval models run on the first '
                                                                       'and the shortest runnable window only')
                            else:
                                task = dict(dataset=ds, task_index=j, model=model, config=cfg)
                                n_fits = (SMOKE_REFIT_MONTHS if args.smoke or args.timing_run else 162) if refit else 1
                                if counting:
                                    n_left += 1
                                    continue
                                if deadline is not None:
                                    # this fit's share of the job's remaining time (option panel: split over
                                    # its monthly refits); fast fits leave theirs to later fits
                                    share = max((deadline - time.time()) / max(n_left, 1), 1.0)
                                    task['box'] = share / n_fits
                                    timeout = task['box'] + KILL_GRACE_S
                                    base['time_box_s'] = share
                                n_left -= 1
                                r = w.run(task, timeout * n_fits)
                            if counting:
                                continue
                            base.update(r)
                            append_line(out, base)
                            sc = base.get('scores') or {}
                            main_score = sc.get('balanced_accuracy', sc.get('spearman_rho'))
                            print(f"{ds} | t{j} | {model} | {cid[:90]} | {base['status']} | train "
                                  f"{base.get('n_train')} val {base.get('n_validation')} test {base.get('n_test')} | fit "
                                  f"{base.get('fit_seconds') or 0:.1f} s | {main_score} "
                                  f"{('| ' + base.get('error', '')[:200]) if base['status'] == 'error' else ''}"
                                  f"{('| ' + base.get('skip_reason', '')[:120]) if base['status'] == 'skipped' else ''}",
                                  flush=True)
    finally:
        for w in workers.values():
            w.stop()
    print('done', out, flush=True)


if __name__ == '__main__':
    main()
