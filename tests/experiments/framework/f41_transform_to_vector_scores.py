#!/usr/bin/env python3
"""Framework experiment f41. Uses each dataset's published train/test split once, as the dataset's authors did. Her words, 2026-12-03: "these are standalone scripts meant to mimic the authors", "USE THEIR SPLITS". This is NOT a decision about folds in the KIRBy framework (src/kirby/, find_best_hybrid, run_dataset.py). Never carry "one split, no folds" into src/ or any other experiment.

Grid input turned into vector input by each transformation in
scratchpad/new_dataset_intake/grid_model_options_2026-12-02/final_lists_2026-12-02.md,
then fitted with KIRBy's fast-tier default models.

Her words: "transform T and S input into vector-based input and test with fast
tier default models". Her goal (2026-12-02): "test everything in the final
lists with the appropriate datasets, and from those results I'll define default
fast and full tier models. So I need to keep track of timing as well as
performance".

Transformations (final lists, "Transformations into vector-based modelling"):
    quant             aeon QUANTTransformer (defaults)
    tsfresh_all       aeon TSFresh, default_fc_parameters='comprehensive'
    tsf_set           mean, standard deviation, least-squares slope of every
                      channel over the whole series, its halves and quarters
    tsfresh_selected  aeon TSFreshRelevant's pipeline (tsfresh extraction, then
                      tsfresh FeatureSelector, FRESH), on the feature set given
                      by --tsfresh-selected-features
    catch22           aeon Catch22
    signatures        aeon SignatureTransformer defaults (basepoint, add time,
                      dyadic windows depth 3, signature depth 4). esig does not
                      import in this environment, so the numpy port in
                      f41_per_series_model_scores.py runs; --check-signatures-esig
                      compares the two.

Models: every entry of src/kirby/find_best_hybrid.py DEFAULT_MODELS whose tier
is 'fast' (rf, lightgbm, dnn on 2026-12-03), classifier or regressor by task,
built by its own factory. The split goes through KIRBy's own per-fold steps from
_evaluate_single: kirby.scaling.FeatureScaler fitted on the training set,
find_best_hybrid._impute_nan (training medians, all-NaN features dropped), then
find_best_hybrid._fit_model with groups=None. Infinite transformation outputs are
set to NaN first, because StandardScaler refuses infinity.

Per-series datasets (one vector per sample): LSST, Speck 5/6/7 rounds, RoBo6,
UCR Crop, from f41_per_series_model_scores.py's loaders and cache, with that
script's published train/test split (LSST is_train, Crop_TRAIN / Crop_TEST,
RoBo6 meta.csv split, Speck --speck-n-train / --speck-n-test pairs).

Per-time-step datasets (one vector per labelled (entity, time step)): fi2010,
lobench, qlib_csi300_alpha158 (and any folder qlib_csi300_alpha158_* with a
load.py, e.g. a VWAP rebuild, when it exists), master (last_day view; the
window_8d view is the same eight days already laid out, so the windows are built
from last_day), corporate_bonds, option_panel, through
f41_per_time_step_model_scores.py's Panel. For each sample the window is the
last N time steps (that script's window rule per dataset); the transformation
runs on the window, channels = features. Then appended:
    lagged targets   the L most recent labels of the same entity and task that
                     were fully observed at the sample's time step (rule below)
    calendar         Qlib, MASTER, bonds, options: weekday, day of month, month,
                     quarter, day of year, ISO week of the time stamp.
                     LOBench: seconds since midnight. FI-2010: none (its time
                     stamps are slot numbers, not clock times; meta.json
                     time_layout).
Split (her decision 2026-12-03: "1 fold", "USE THEIR SPLITS"): each dataset's
published split from f41_per_time_step_model_scores.py get_split (meta.json /
split.npy), used once. These models use no validation set, so they train on the
published training segment (FI-2010: days 1-7) and are scored on the published
test segment. option_panel: the authors' monthly refit (GS25 IPCA_oos.m), her
decision 2026-12-03: one transformation and one fit per test month (162),
each on all earlier months; the line's scores pool the 162 months.
Samples without a full window are dropped (counts recorded), as in the
per-time-step script.

When a label is fully observed (LABEL_RULES below):
    fi2010    horizon_samples of the task (1, 2, 3, 5, 10 samples = 10..100
              events) later in the same stock's stream
    lobench   5 states later in the asset's stream (mean of the next 5 states)
    qlib      2 trading days later (label = close t+2 / close t+1 - 1)
    master    5 trading days later (label = close t+5 / close t+1 - 1)
    bonds     1 month later (label = next month's return)
    options   at the first time step whose start date is on or after the
              label's end date (time_end.npy)

Inputs she has not decided have no default (the run stops without them):
    --speck-n-train N / --speck-n-test N   Speck only (candidates in
                                  f41_per_series_model_scores.py --help)
    --max-seconds-per-fit S       one transformation or one fit past S seconds is
                                  written as such; killed at S + 300 s
    --window-bonds-options N ...  months, for corporate_bonds and option_panel
    --target-lags L ...           number of lagged targets (per-time-step)
    --feature-scaling {train_zscore, train_robust_zscore_clip3}
                                  how window features are scaled and NaN set to
                                  0 before the transformation (the per-time-step
                                  script's input for interval models)
    --tsfresh-selected-features {efficient, comprehensive}
    --fi2010-features {40, 144}

Operational limits (no research meaning; leave unset on the cluster):
    --max-feature-matrix-gb G  a (transformation, split) whose vector matrix would
                               pass G GB is written as failed before computing it
    --max-rss-gb G             a worker past G GB resident memory is killed
    --max-swap-gb G            the run stops when system swap use passes G GB

Output: /Volumes/seagate/grid_transform_scores/scores_published_split.jsonl, one
line per (dataset, task, transformation, window, target lags, model). A rerun
skips lines whose status is ok, exceeded_time_box, killed_at_time_box, skipped
or failed_memory_limit; error lines are tried again.

Usage:
    python f41_transform_to_vector_scores.py --dry-run [settings]
    python f41_transform_to_vector_scores.py --smoke [settings]
    python f41_transform_to_vector_scores.py --max-seconds-per-fit S \
        --window-bonds-options N --target-lags L --feature-scaling train_zscore \
        --tsfresh-selected-features efficient --fi2010-features 40 [--datasets ...]
    python f41_transform_to_vector_scores.py --check-signatures-esig /path/to/venv/python
"""
import os
# The server's GPU nodes (NVIDIA driver 580, CUDA 13) crash when stumpy, imported by tsfresh, compiles a
# numba CUDA kernel at import. No f41 model uses numba on the GPU; torch keeps its own CUDA.
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import sys
import json
import math
import time
import socket
import argparse
import traceback
import warnings
import subprocess
import multiprocessing as mp
from collections import OrderedDict
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
# GRID_DATA_ROOT / GRID_OUT_ROOT: the folder holding the inputs / outputs, same
# layout below it as on the Seagate drive; unset = /Volumes/seagate (the Mac).
OUT = Path(os.environ.get('GRID_OUT_ROOT') or '/Volumes/seagate') / 'grid_transform_scores'


def gpu_name():
    """GPU model of this node from nvidia-smi (no CUDA start in this process); 'none' without a GPU."""
    import subprocess
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True,
                             text=True, timeout=30).stdout.strip().splitlines()
        return out[0].strip() if out else 'none'
    except (OSError, subprocess.SubprocessError):
        return 'none'

DATA = Path(os.environ.get('GRID_DATA_ROOT') or '/Volumes/seagate') / 'grid_t_data'
SEED = 42
# cores this job may use. os.cpu_count() and aeon's n_jobs=-1 count every core of the node, not the
# job's share: on an htc node tsfresh then starts one process per node core and passes --mem.
NCPU = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
KILL_GRACE_S = 300
JOB_MARGIN_S = 1800   # --job-hours: the last 30 minutes are kept free for the final step's overrun
CHUNK_BYTES = 256 * 2 ** 20          # one chunk of windows, float64, before the transformation

SMOKE_N_S = 150                       # per-series: seeded samples per dataset
SMOKE_TRAIN_T, SMOKE_TEST_T = 150, 75  # per-time-step: training / test samples kept
SMOKE_BOX = 1800

TRANSFORMS = ['quant', 'tsfresh_all', 'tsf_set', 'tsfresh_selected', 'catch22', 'signatures']
S_DATASETS = ['lsst', 'speck5', 'speck6', 'speck7', 'robo6', 'crop']
T_BASE = ['fi2010', 'lobench', 'qlib_csi300_alpha158', 'master_last_day', 'corporate_bonds', 'option_panel']

# (coordinate, horizon): 'rank' = position in the entity's own stream of present
# rows; 'grid' = time step index; 'dates' = option_panel time_end rule.
LABEL_RULES = {
    'fi2010': ('rank', 'meta horizon_samples'),
    'lobench': ('rank', 5),
    'qlib_csi300_alpha158': ('grid', 2),
    'master_last_day': ('grid', 5),
    'corporate_bonds': ('grid', 1),
    'option_panel': ('dates', None),
}
LABEL_RULE_TEXT = {
    'fi2010': 'label at sample t known horizon_samples samples later in the same stock stream',
    'lobench': 'label known 5 present states later in the same asset stream (mean of next 5 states)',
    'qlib_csi300_alpha158': 'label = close(t+2)/close(t+1)-1, known 2 trading days later',
    'master_last_day': 'label = close(t+5)/close(t+1)-1, known 5 trading days later',
    'corporate_bonds': 'label = next-month return, known 1 month later',
    'option_panel': 'label known at the first time step whose start date >= the label end date (time_end.npy)',
}
CALENDAR = {
    'qlib_csi300_alpha158': 'date', 'master_last_day': 'date', 'corporate_bonds': 'date', 'option_panel': 'date',
    'lobench': 'time_of_day', 'fi2010': None,
}
NO_CALENDAR_REASON = {
    'fi2010': 'time stamps are slot numbers within a day, not clock times (meta.json time_layout: "the source has '
              'no timestamps"); the day-to-date map is assumed, not given per day (meta.json dates_note)',
}
DATE_VARS = ['weekday', 'day_of_month', 'month', 'quarter', 'day_of_year', 'iso_week']


def retry(fn, *a, tries=5, wait=3.0, **k):
    """The Seagate drive drops for seconds: retry a failed read or write."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)


def ps_mod():
    sys.path.insert(0, str(HERE))
    import f41_per_series_model_scores as ps
    return ps


def ts_mod():
    sys.path.insert(0, str(HERE))
    import f41_per_time_step_model_scores as ts
    return ts


def t_datasets():
    out = list(T_BASE)
    for p in sorted(DATA.glob('qlib_csi300_alpha158_*')):
        if (p / 'load.py').exists() and (p / 'meta.json').exists():
            out.insert(out.index('qlib_csi300_alpha158') + 1, p.name)
    return out


def base_of(ds):
    return 'qlib_csi300_alpha158' if ds.startswith('qlib_csi300_alpha158') else ds


def fast_models():
    from kirby.find_best_hybrid import DEFAULT_MODELS
    return [k for k, v in DEFAULT_MODELS.items() if v.get('tier') == 'fast']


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
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


# ═══════════════════════════ transformations ═══════════════════════════

def n_signature_features(c, depth=4, window_depth=3):
    d = c + 1                                       # add-time channel
    return (2 ** (window_depth + 1) - 1) * sum(d ** k for k in range(1, depth + 1))


class Transformer:
    """fit_transform(chunks of X, y) and transform(chunks of X), X (n, c, T).
    Chunks keep one window tensor under CHUNK_BYTES; a single chunk is exactly
    the library call."""

    def __init__(self, kind, args):
        self.kind, self.args = kind, args
        self.backend = None
        self.notes = {}

    def _rows_per_chunk(self, c, T):
        per = c * T * 8
        if self.kind == 'signatures':
            per = max(per, n_signature_features(c) * 8 * 3, (c + 1) ** 4 * 8 * 6)
        return max(1, int(CHUNK_BYTES // per))

    def _make(self):
        ncpu = NCPU
        k = self.kind
        if k == 'tsf_set':
            self.backend = 'numpy (f41_per_series_model_scores.tsf_set)'
            return None
        if k == 'signatures':
            try:
                import esig  # noqa: F401
                from aeon.transformations.collection.signature_based import SignatureTransformer
                self.backend = 'aeon SignatureTransformer'
                return SignatureTransformer()
            except ImportError:
                self.backend = 'numpy port of aeon SignatureTransformer (esig does not import here)'
                return None
        if k == 'quant':
            from aeon.transformations.collection.interval_based import QUANTTransformer
            self.backend = 'aeon QUANTTransformer'
            return QUANTTransformer()
        if k == 'catch22':
            from aeon.transformations.collection.feature_based import Catch22
            self.backend = 'aeon Catch22'
            return Catch22(n_jobs=NCPU)
        if k == 'tsfresh_all':
            from aeon.transformations.collection.feature_based import TSFresh
            self.backend = 'aeon TSFresh comprehensive'
            return TSFresh(default_fc_parameters='comprehensive', n_jobs=ncpu, disable_progressbar=True)
        if k == 'tsfresh_selected':
            from aeon.transformations.collection.feature_based import TSFresh, TSFreshRelevant
            fc = self.args.tsfresh_selected_features
            rel = TSFreshRelevant(default_fc_parameters=fc, n_jobs=ncpu, disable_progressbar=True)
            self.rel = rel
            self.backend = f'aeon TSFreshRelevant pipeline ({fc}): TSFresh then tsfresh FeatureSelector'
            return TSFresh(default_fc_parameters=fc, n_jobs=ncpu, disable_progressbar=True)
        raise ValueError(k)

    def _apply(self, t, X, fit, y=None):
        ps = ps_mod()
        if self.kind == 'tsf_set':
            return ps.tsf_set(X)
        if self.kind == 'signatures' and t is None:
            return ps.signatures_numpy(X)
        X = X.astype(np.float64)
        if fit:
            return np.asarray(t.fit_transform(X, y), dtype=np.float64)
        return np.asarray(t.transform(X), dtype=np.float64)

    def run(self, get_chunk, n, c, T, fit, y=None):
        """get_chunk(a, b) -> X[a:b] as (b - a, c, T)."""
        if fit:
            self.t = self._make()
        rows = self._rows_per_chunk(c, T)
        bounds = [(a, min(n, a + rows)) for a in range(0, n, rows)]
        self.notes['chunks_' + ('train' if fit else 'test')] = len(bounds)
        parts = []
        for i, (a, b) in enumerate(bounds):
            X = get_chunk(a, b)
            if self.kind == 'tsfresh_selected':
                parts.append(np.asarray(self.t.fit_transform(X.astype(np.float64)) if (fit and i == 0) else
                                        self.t.transform(X.astype(np.float64)), dtype=np.float64))
            else:
                parts.append(self._apply(self.t, X, fit and i == 0, y[a:b] if (y is not None and fit) else None))
        F = np.concatenate(parts, 0) if len(parts) > 1 else parts[0]
        if self.kind == 'tsfresh_selected':
            from tsfresh.transformers.feature_selector import FeatureSelector
            rel = self.rel
            if fit:
                self.sel = FeatureSelector(n_jobs=rel.default_fc_parameters_['n_jobs'],
                                           chunksize=rel.default_fc_parameters_['chunksize'],
                                           ml_task=rel.ml_task, **rel.default_fs_parameters_)
                self.notes['tsfresh_features_before_selection'] = int(F.shape[1])
                F = self.sel.fit_transform(F, y)
            else:
                F = self.sel.transform(F)
            F = np.asarray(F, dtype=np.float64)
        return F

    def n_features_probe(self, X2, c, y2=None):
        """Feature count on two samples (signatures: from the formula)."""
        if self.kind == 'signatures':
            return n_signature_features(c)
        if self.kind == 'tsf_set':
            return c * 21
        if self.kind == 'catch22':
            return c * 22
        if self.kind in ('tsfresh_all', 'tsfresh_selected'):
            # tsfresh computes the same calculators on every channel: one channel's count times c
            # (tsfresh_selected: the count before selection, an upper bound)
            from aeon.transformations.collection.feature_based import TSFresh
            fc = 'comprehensive' if self.kind == 'tsfresh_all' else self.args.tsfresh_selected_features
            tt = TSFresh(default_fc_parameters=fc, n_jobs=1, disable_progressbar=True)
            return c * int(np.asarray(tt.fit_transform(np.asarray(X2[:, :1], np.float64))).shape[1])
        t = Transformer(self.kind, self.args)
        t.t = t._make()
        return int(t._apply(t.t, X2, True, y2).shape[1])


# ═══════════════════════════ per-series samples ═══════════════════════════

_S = {}


def s_data(ds, smoke, args):
    """X, y and is_train (the published split) from the per-series script's cache."""
    ps = ps_mod()
    key = (ds, smoke, ps.split_id(ds, args))
    if key not in _S:
        retry(ps.prepare_dataset, ds, args)
        px, py, pi = ps.cache_paths(ps.cache_name(ds, args))
        X, y, it = retry(np.load, px, mmap_mode='r'), retry(np.load, py), retry(np.load, pi)
        if smoke:
            idx = np.sort(np.random.default_rng(SEED).permutation(len(y))[:SMOKE_N_S])
            X, y, it = np.ascontiguousarray(X[idx]), y[idx], it[idx]
            _, y = np.unique(y, return_inverse=True)
        _S.clear()
        _S[key] = (X, np.asarray(y, dtype=np.int64), np.asarray(it, dtype=bool))
    return _S[key]


def s_split(is_train):
    """The published split: (training indices, test indices)."""
    return np.flatnonzero(is_train), np.flatnonzero(~is_train)


# ═══════════════════════════ per-time-step samples ═══════════════════════════

_P = {}


def t_panel(ds, args, smoke):
    key = (ds, smoke, args.fi2010_features)
    if key not in _P:
        ts = ts_mod()
        _P.clear()
        b = base_of(ds)
        ns = argparse.Namespace(fi2010_features=args.fi2010_features)
        if ds != b:                                  # a rebuilt Qlib folder: same layout, other folder
            saved = ts.DATASETS[b]
            ts.DATASETS[b] = dict(saved, folder=ds)
            try:
                P = ts.Panel(b, ns, smoke=smoke)
            finally:
                ts.DATASETS[b] = saved
            P.ds = ds
        else:
            P = ts.Panel('master_last_day' if ds == 'master_last_day' else ds, ns, smoke=smoke)
        meta_path = DATA / ts.DATASETS[b]['folder'] / ('last_day/meta.json' if b == 'master_last_day' else
                                                        'meta.json')
        if ds != b:
            meta_path = DATA / ds / 'meta.json'
        P.meta = json.loads(retry(meta_path.read_text))
        names = P.meta.get('feature_names')
        P.feature_names = list(names)[:P.F] if names else [f'f{i}' for i in range(P.F)]
        _P[key] = P
    return _P[key]


def t_windows(ds, args):
    ts = ts_mod()
    b = base_of(ds)
    w = ts.DATASETS[b]['windows']
    if w == 'bonds_options':
        return [(f'{n} months (--window-bonds-options)', int(n)) for n in (args.window_bonds_options or [])]
    return list(w)


def t_task_names(ds):
    ts = ts_mod()
    b = base_of(ds)
    if ds != b:
        meta = json.loads(retry((DATA / ds / 'meta.json').read_text))
        return [x if isinstance(x, str) else x['name'] for x in meta['tasks']]
    return ts.task_names(b)


def t_splits(P, ds, j, args):
    """The published split as a list of (ent, ts, y, tr, te, split description):
    one entry, or for option_panel one per test month (the authors' monthly
    refit). These models use no validation set, so tr is the published training
    segment (FI-2010: days 1-7)."""
    ts = ts_mod()
    if base_of(ds) == 'option_panel':
        ns = argparse.Namespace(validation_share=None, smoke=args.smoke)
        fds = ts.option_panel_months(P, j, ns)
    else:
        fds = [ts.get_split(P, j)]
    return [(fd['ent'], fd['ts'], fd['y'], fd['tr'], fd['te'],
             dict(fd['split'], labelled_in_no_segment=fd['labelled_in_no_segment'])) for fd in fds]


def split_tag(ds, args):
    if ds in S_DATASETS:
        return ps_mod().split_id(ds, args)
    return 'authors_monthly_refit' if base_of(ds) == 'option_panel' else 'published'


def _cap(idx, n, salt):
    if len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(SEED + salt).choice(idx, n, replace=False))


def lagged_targets(P, ds, j, ent_q, ts_q, L):
    """(B, L): the L most recent labels of the same entity and task that were
    fully observed at each query time step; NaN where fewer exist."""
    b = base_of(ds)
    coord, h = LABEL_RULES[b]
    ent, tsl, v = P.labels(j)
    order = np.lexsort((tsl, ent))
    ent, tsl, v = ent[order], tsl[order], v[order].astype(np.float64)
    if coord == 'rank':
        rank = P._present_index()[2]
        if h == 'meta horizon_samples':
            h = int(P.meta['tasks'][j]['horizon_samples'])
        known = rank[ent, tsl] + h
        q = rank[ent_q, ts_q]
    elif coord == 'grid':
        known = tsl + h
        q = ts_q
    else:
        tend = retry(np.load, DATA / 'option_panel' / 'time_end.npy')[:P.T]
        tbeg = np.asarray(P.time).astype('datetime64[D]')
        known = np.searchsorted(tbeg, tend.astype('datetime64[D]')[tsl], side='left')
        q = ts_q
    BIG = np.int64(1) << 40
    keys = ent.astype(np.int64) * BIG + np.asarray(known, np.int64)
    # known is non-decreasing in time within an entity, so keys are sorted
    assert np.all(np.diff(keys) >= 0), 'lag keys not sorted'
    start = np.searchsorted(ent, np.arange(P.E), side='left')
    c = np.searchsorted(keys, ent_q.astype(np.int64) * BIG + np.asarray(q, np.int64), side='right')
    out = np.full((len(ent_q), L), np.nan)
    for i in range(1, L + 1):
        pos = c - i
        ok = pos >= start[ent_q]
        out[ok, i - 1] = v[pos[ok]]
    rule = dict(coordinate=coord, horizon=h, text=LABEL_RULE_TEXT[b])
    return out, rule


def calendar_features(P, ds, ts_q):
    b = base_of(ds)
    kind = CALENDAR[b]
    if kind is None:
        return np.zeros((len(ts_q), 0)), [], NO_CALENDAR_REASON[b]
    if kind == 'time_of_day':
        sec = (np.asarray(P.time)[ts_q].astype(np.int64) % 86400).astype(np.float64)
        return sec[:, None], ['seconds_since_midnight'], None
    import pandas as pd
    d = pd.to_datetime(np.asarray(P.time)[ts_q].astype(str))
    iso = d.isocalendar()
    F = np.stack([d.weekday, d.day, d.month, d.quarter, d.dayofyear, np.asarray(iso['week'], dtype=np.int64)], 1)
    return F.astype(np.float64), list(DATE_VARS), None


# ═══════════════════════════ stage 1: transformation (transform worker) ═══════════════════════════

def feature_dir(task, args):
    parts = [('smoke_' if args.smoke else '') + 'features', task['dataset'], f"task{task['task_index']}",
             task['transformation'] + (f"_{args.tsfresh_selected_features}" if task['transformation'] ==
                                       'tsfresh_selected' else ''),
             f"N{task['window']}", f"lags{task['target_lags']}", f"{task.get('feature_scaling')}",
             task['split']]
    return OUT.joinpath(*[str(p) for p in parts])


def _clean(F):
    F = np.asarray(F, dtype=np.float64)
    n_inf = int(np.isinf(F).sum())
    F[~np.isfinite(F)] = np.nan
    return F, n_inf


def _cached(d):
    mp_ = d / 'meta.json'
    if retry(mp_.exists):
        m = json.loads(retry(mp_.read_text))
        if m.get('status') == 'ok' and (m.get('month_dirs') or (retry((d / 'Ftr.npy').exists) and
                                                                retry((d / 'Fte.npy').exists))):
            m['reused_cached_features'] = True
            return m
    return None


def run_transform(task, args):
    d = feature_dir(task, args)
    m = _cached(d)
    if m is not None:
        return m
    if task['kind'] == 'S':
        return _transform_one(task, args, d, None)
    P = t_panel(task['dataset'], args, args.smoke)
    splits = t_splits(P, task['dataset'], task['task_index'], args)
    if len(splits) == 1:
        return _transform_one(task, args, d, splits[0])
    # option panel: one transformation per test month, each on all earlier months
    per_month, dirs = [], []
    for k, sp in enumerate(splits):
        dm = d / f'month{k:03d}'
        rm = _cached(dm) or _transform_one(task, args, dm, sp)
        per_month.append({x: rm.get(x) for x in ('status', 'n_train', 'n_test', 'transform_seconds_train',
                                                 'transform_seconds_test', 'n_vector_features')})
        per_month[-1]['test_month'] = sp[5].get('test_month')
        if rm.get('status') != 'ok':
            rm.update(per_month=per_month, months_total=len(splits), months_done=k)
            return rm
        dirs.append(str(dm))
    r = {x: rm.get(x) for x in ('task_kind', 'n_classes', 'channels', 'window_length', 'transform_backend',
                                'n_vector_features', 'extra_features', 'lag_rule', 'calendar_variables')}
    r.update(feature_dir=str(d), month_dirs=dirs, per_month=per_month, months_total=len(splits),
             split=dict(rule='authors_monthly_refit', first_test_month=per_month[0]['test_month'],
                        last_test_month=per_month[-1]['test_month']),
             n_train=None, n_test=int(sum(x['n_test'] for x in per_month)),
             transform_seconds_train=float(sum(x['transform_seconds_train'] or 0 for x in per_month)),
             transform_seconds_test=float(sum(x['transform_seconds_test'] or 0 for x in per_month)),
             status='ok')
    d.mkdir(parents=True, exist_ok=True)
    retry((d / 'meta.json').write_text, json.dumps(_jsonable(r)))
    return r


def _transform_one(task, args, d, sp):
    """One transformation on one split (sp from t_splits; None for per-series), written to d."""
    mp_ = d / 'meta.json'
    r = dict(feature_dir=str(d))
    tf = Transformer(task['transformation'], args)
    if task['kind'] == 'S':
        X, y, it = s_data(task['dataset'], args.smoke, args)
        tr, te = s_split(it)
        r['split'] = dict(rule='published', split_id=ps_mod().split_id(task['dataset'], args))
        n, c, T = len(y), X.shape[1], X.shape[2]
        r.update(n_classes=int(y.max()) + 1, task_kind='classification', series_shape=[int(c), int(T)])
        get_tr = lambda a, b: np.asarray(X[tr[a:b]], dtype=np.float32)
        get_te = lambda a, b: np.asarray(X[te[a:b]], dtype=np.float32)
        ytr, yte, ts_te = y[tr], y[te], None
        extra_tr = extra_te = None
        extra_names = []
    else:
        ts = ts_mod()
        P = t_panel(task['dataset'], args, args.smoke)
        j, N = task['task_index'], int(task['window'])
        ent, tsl, y, tr, te, split = sp
        r['split'] = split
        if args.smoke:
            tr, te = _cap(tr, SMOKE_TRAIN_T, 1), _cap(te, SMOKE_TEST_T, 2)
        if len(tr) == 0 or len(te) == 0:
            r.update(status='skipped', skip_reason='no training or no test samples in this split')
            return r
        _, ok = P.window_index(ent, tsl, N)
        r['samples_without_full_window'] = dict(train=int((~ok[tr]).sum()), test=int((~ok[te]).sum()))
        tr, te = tr[ok[tr]], te[ok[te]]
        r['window_rule'] = P.window_rule
        if len(tr) == 0 or len(te) == 0:
            r.update(status='skipped', skip_reason=f'no sample has a full window of {N} steps')
            return r
        rows_, nrows = ts.scaler_rows(P, ent[tr], tsl[tr])
        scaler = ts.Scaler(args.feature_scaling, rows_)
        live = np.isfinite(rows_).any(0)
        r['scaler_rows'] = nrows
        r['channels_dropped_no_finite_training_value'] = [P.feature_names[i] for i in np.flatnonzero(~live)]
        keep = np.flatnonzero(live)
        c, T = len(keep), N

        def getter(sel):
            def g(a, b):
                s = sel[a:b]
                idx, _ = P.window_index(ent[s], tsl[s], N)
                W = scaler(np.asarray(P.X[ent[s][:, None], idx], dtype=np.float32))   # (B, N, F)
                return np.ascontiguousarray(W[:, :, keep].transpose(0, 2, 1))
            return g
        get_tr, get_te = getter(tr), getter(te)
        ytr, yte, ts_te = y[tr], y[te], tsl[te]
        r['task_kind'] = P.kind
        if P.kind == 'classification':
            r['n_classes'] = len(P.class_codes)
        t0 = time.perf_counter()
        L = int(task['target_lags'])
        lag_tr, rule = lagged_targets(P, task['dataset'], j, ent[tr], tsl[tr], L)
        lag_te, _ = lagged_targets(P, task['dataset'], j, ent[te], tsl[te], L)
        cal_tr, cal_names, why = calendar_features(P, task['dataset'], tsl[tr])
        cal_te, _, _ = calendar_features(P, task['dataset'], tsl[te])
        extra_tr, extra_te = np.hstack([lag_tr, cal_tr]), np.hstack([lag_te, cal_te])
        extra_names = [f'lagged_target_{i}' for i in range(1, L + 1)] + cal_names
        r.update(lag_rule=rule, calendar_variables=cal_names, lag_calendar_seconds=time.perf_counter() - t0,
                 lagged_target_nan_share_train=float(np.isnan(lag_tr).mean()) if L else None)
        if why:
            r['no_calendar_reason'] = why
        r['label_horizon_note'] = ('training uses the published training segment as given (no gap added '
                                   'before the test segment)')
    n_tr, n_te = len(ytr), len(yte)
    r.update(n_train=int(n_tr), n_test=int(n_te), channels=int(c), window_length=int(T))
    # size check before computing
    try:
        nf = tf.n_features_probe(get_tr(0, min(2, n_tr)), c, ytr[:2])
    except Exception as e:  # noqa: BLE001
        nf = None
        r['feature_probe_error'] = f'{type(e).__name__}: {str(e)[:300]}'
    r['n_features_expected'] = nf
    if nf is not None and args.max_feature_matrix_gb:
        gb = nf * (n_tr + n_te) * 8 / 2 ** 30
        r['feature_matrix_gb_float64'] = gb
        if gb > args.max_feature_matrix_gb:
            r.update(status='failed_memory_limit',
                     error=f'{nf} features x {n_tr + n_te} samples = {gb:.1f} GB as float64, above '
                           f'--max-feature-matrix-gb {args.max_feature_matrix_gb}; not computed')
            return r
    t = time.perf_counter()
    Ftr = tf.run(get_tr, n_tr, c, T, True, ytr)
    r['transform_seconds_train'] = time.perf_counter() - t
    t = time.perf_counter()
    Fte = tf.run(get_te, n_te, c, T, False)
    r['transform_seconds_test'] = time.perf_counter() - t
    r['transform_backend'] = tf.backend
    r.update(tf.notes)
    r['n_transform_features'] = int(Ftr.shape[1])
    if extra_tr is not None:
        Ftr, Fte = np.hstack([Ftr, extra_tr]), np.hstack([Fte, extra_te])
    r['n_vector_features'] = int(Ftr.shape[1])
    r['extra_features'] = extra_names
    Ftr, i1 = _clean(Ftr)
    Fte, i2 = _clean(Fte)
    r['infinite_values_set_to_nan'] = dict(train=i1, test=i2)
    d.mkdir(parents=True, exist_ok=True)
    for name, a in (('Ftr', Ftr.astype(np.float32)), ('Fte', Fte.astype(np.float32)), ('ytr', ytr), ('yte', yte)):
        retry(np.save, d / f'{name}.npy', a)
    if ts_te is not None:
        retry(np.save, d / 'ts_te.npy', ts_te)
    r['status'] = 'ok'
    retry(mp_.write_text, json.dumps(_jsonable(r)))
    return r


# ═══════════════════════════ stage 2: one model (tree or dnn worker) ═══════════════════════════

def run_fit(task, args, tmeta):
    if not tmeta.get('month_dirs'):
        return _fit_one(task, args, tmeta, Path(tmeta['feature_dir']))[0]
    # option panel: one fit per test month, predictions pooled, then scored
    ts = ts_mod()
    parts, per_month, fit_s, pred_s = [], [], 0.0, 0.0
    for k, dm in enumerate(tmeta['month_dirs']):
        r, pred = _fit_one(task, args, tmeta, Path(dm))
        per_month.append({x: r.get(x) for x in ('status', 'fit_seconds', 'predict_seconds')})
        if r.get('status') not in ('ok', 'exceeded_time_box') or pred is None:
            r.update(per_month=per_month, months_done=k)
            return r
        fit_s += r['fit_seconds']
        pred_s += r['predict_seconds']
        parts.append((retry(np.load, Path(dm) / 'yte.npy'), pred, retry(np.load, Path(dm) / 'ts_te.npy')))
    info = ts.DATASETS[base_of(task['dataset'])]
    Pflags = argparse.Namespace(daily_ic=bool(info.get('daily_ic')), source_r2=bool(info.get('source_r2')))
    yy, pp, tt = (np.concatenate([p_[i] for p_ in parts]) for i in range(3))
    r.pop('scores', None)
    r.update(per_month=per_month, fit_seconds=fit_s, predict_seconds=pred_s,
             scores=ts.regression_scores(yy, pp, tt, Pflags))
    r['status'] = 'exceeded_time_box' if any(x['status'] == 'exceeded_time_box' for x in per_month) else 'ok'
    return r


def _fit_one(task, args, tmeta, d):
    """One fast-tier model on the features in d. Returns (line, regression predictions or None)."""
    from kirby.find_best_hybrid import DEFAULT_MODELS, _impute_nan, _fit_model
    from kirby.scaling import FeatureScaler
    Ftr = retry(np.load, d / 'Ftr.npy')
    Fte = retry(np.load, d / 'Fte.npy')
    ytr, yte = retry(np.load, d / 'ytr.npy'), retry(np.load, d / 'yte.npy')
    clf = tmeta['task_kind'] == 'classification'
    name = task['model']
    r = dict(estimator_kind='classifier' if clf else 'regressor')
    if name == 'dnn':
        import torch
        os.environ.setdefault('KIRBY_DNN_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
        r.update(device=os.environ['KIRBY_DNN_DEVICE'], torch_threads=torch.get_num_threads())
    m = DEFAULT_MODELS[name]['classifier' if clf else 'regressor']()
    r['estimator'] = type(m).__name__
    r['estimator_params'] = {k: (v if isinstance(v, (int, float, str, bool, type(None), tuple)) else str(v))
                             for k, v in m.get_params().items()}
    t = time.perf_counter()
    sc = FeatureScaler()
    Xtr = sc.fit_transform(Ftr)
    Xte = sc.transform(Fte)
    Xtr, Xte, imputed = _impute_nan(Xtr, Xte)
    r['kirby_preprocess_seconds'] = time.perf_counter() - t
    r['n_features_after_kirby_impute'] = int(Xtr.shape[1])
    r['kirby_imputed'] = bool(imputed)
    if Xtr.shape[1] == 0:
        r.update(status='error', error='no features left after the transformation and KIRBy imputation')
        return r, None
    t = time.perf_counter()
    _fit_model(m, Xtr, ytr, groups=None)
    r['fit_seconds'] = time.perf_counter() - t
    if getattr(m, 'model_', None) is not None and hasattr(m.model_, 'cpu'):
        # src/kirby/models/dnn.py predicts with CPU tensors but leaves the network on the GPU
        # after fit; move it to the CPU here (src/ is not edited by f41).
        m.model_ = m.model_.cpu()
    t = time.perf_counter()
    pred = None
    if clf:
        ps = ps_mod()
        nc = int(tmeta['n_classes'])
        proba = ps._align_proba(m.predict_proba(Xte), m.classes_, nc)
        r['predict_seconds'] = time.perf_counter() - t
        r['scores'] = ps.classification_scores(yte, proba, nc)
    else:
        pred = m.predict(Xte)
        r['predict_seconds'] = time.perf_counter() - t
        ts = ts_mod()
        b = base_of(task['dataset'])
        info = ts.DATASETS[b]
        Pflags = argparse.Namespace(daily_ic=bool(info.get('daily_ic')), source_r2=bool(info.get('source_r2')))
        ts_te = retry(np.load, d / 'ts_te.npy')
        r['scores'] = ts.regression_scores(yte, pred, ts_te, Pflags)
    r['status'] = 'exceeded_time_box' if r['fit_seconds'] > args.max_seconds_per_fit else 'ok'
    return r, pred


# ═══════════════════════════ workers ═══════════════════════════

def worker_loop(conn, args):
    import faulthandler
    faulthandler.enable()
    while True:
        msg = conn.recv()
        if msg is None:
            return
        stage, task, tmeta = msg
        if task.get('box'):                  # --job-hours: this step's share of the job's remaining time
            args.max_seconds_per_fit = task['box']
        try:
            r = run_transform(task, args) if stage == 'transform' else run_fit(task, args, tmeta)
        except Exception as e:  # noqa: BLE001  written to the line, never hidden
            r = dict(status='error', error=f'{type(e).__name__}: {str(e)[:600]}',
                     traceback=traceback.format_exc()[-2500:])
        conn.send(_jsonable(r))


def swap_used_gb():
    try:
        out = subprocess.run(['sysctl', 'vm.swapusage'], capture_output=True, text=True).stdout
        used = out.split('used =')[1].split()[0]
        return float(used.rstrip('M')) / 1024
    except Exception:  # noqa: BLE001
        return 0.0


class SwapStop(Exception):
    pass


class Worker:
    def __init__(self, args, name):
        self.args, self.name, self.p = args, name, None
        self.peak_rss_gb = 0.0

    def start(self):
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.p = ctx.Process(target=worker_loop, args=(child, self.args), daemon=False)   # tsfresh starts its own pool
        self.p.start()

    def run(self, msg, timeout):
        import psutil
        if self.p is None or not self.p.is_alive():
            self.start()
        self.conn.send(msg)
        t0 = time.time()
        peak = 0.0
        while True:
            if self.conn.poll(2.0):
                try:
                    r = self.conn.recv()
                    r['worker_peak_rss_gb'] = round(peak, 3)
                    return r
                except EOFError:
                    break
            if not self.p.is_alive():
                break
            try:
                proc = psutil.Process(self.p.pid)
                rss = proc.memory_info().rss + sum(ch.memory_info().rss for ch in proc.children(recursive=True))
                peak = max(peak, rss / 2 ** 30)
            except psutil.Error:
                pass
            if self.args.max_rss_gb and peak > self.args.max_rss_gb:
                self.kill()
                return dict(status='failed_memory_limit', error=f'worker resident memory {peak:.2f} GB passed '
                                                                 f'--max-rss-gb {self.args.max_rss_gb}; killed')
            if self.args.max_swap_gb and swap_used_gb() > self.args.max_swap_gb:
                self.kill()
                raise SwapStop(f'swap {swap_used_gb():.2f} GB passed --max-swap-gb {self.args.max_swap_gb}')
            if time.time() - t0 > timeout:
                self.kill()
                return dict(status='killed_at_time_box', killed_after_s=timeout, worker_peak_rss_gb=round(peak, 3))
        code = self.p.exitcode if self.p else None
        self.kill()
        return dict(status='error', error=f'worker exited (code {code}), probably out of memory or a crash',
                    worker_peak_rss_gb=round(peak, 3))

    def kill(self):
        if self.p is not None:
            import psutil
            try:
                for ch in psutil.Process(self.p.pid).children(recursive=True):
                    ch.kill()
            except psutil.Error:
                pass
            self.p.terminate()
            self.p.join(10)
            if self.p.is_alive():
                self.p.kill()
                self.p.join(5)
        self.p = None

    def stop(self):
        if self.p is not None and self.p.is_alive():
            self.conn.send(None)
            self.p.join(30)
        self.p = None


# ═══════════════════════════ task list ═══════════════════════════

def needs(args, ds):
    """Inputs this dataset needs that were not given."""
    miss = []
    b = base_of(ds)
    if ds in S_DATASETS:
        if ds.startswith('speck') and (args.speck_n_train is None or args.speck_n_test is None):
            miss.append('--speck-n-train / --speck-n-test')
        return miss
    if args.feature_scaling is None:
        miss.append('--feature-scaling')
    if not args.target_lags:
        miss.append('--target-lags')
    if b == 'fi2010' and args.fi2010_features is None:
        miss.append('--fi2010-features')
    if b in ('corporate_bonds', 'option_panel') and not args.window_bonds_options:
        miss.append('--window-bonds-options')
    return miss


def build_groups(args):
    """One group = one (dataset, task, transformation, window, lags) on the
    published split: the transformation runs once (option_panel: once per test
    month), then every fast-tier model."""
    groups = []
    for ds in args.datasets:
        sid = split_tag(ds, args)
        if ds in S_DATASETS:
            for tf in args.transformations:
                groups.append(dict(kind='S', dataset=ds, task_index=0, task='class', transformation=tf,
                                   window=None, target_lags=0, feature_scaling=None, split=sid))
            continue
        names = t_task_names(ds)
        tasks = range(1) if args.smoke else range(len(names))
        for j in tasks:
            for wl, N in t_windows(ds, args):
                for L in args.target_lags:
                    for tf in args.transformations:
                        groups.append(dict(kind='T', dataset=ds, task_index=j, task=names[j],
                                           transformation=tf, window=int(N), window_label=wl,
                                           target_lags=int(L), feature_scaling=args.feature_scaling, split=sid))
    return groups


def line_key(d):
    return json.dumps([d.get(k) for k in ('dataset', 'task_index', 'transformation', 'tsfresh_selected_features',
                                          'window', 'target_lags', 'feature_scaling', 'fi2010_features', 'model',
                                          'split', 'smoke')])


DONE = ('ok', 'exceeded_time_box', 'killed_at_time_box', 'skipped', 'failed_memory_limit')


def read_done(path):
    done = set()
    if retry(path.exists):
        for line in retry(path.read_text).splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get('status') in DONE:
                done.add(line_key(d))
    return done


def append_line(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)

    def w():
        with open(path, 'a') as f:
            f.write(json.dumps(_jsonable(d)) + '\n')
    retry(w)


# ═══════════════════════════ dry run ═══════════════════════════

def dry_run(args):
    rows = []
    for ds in args.datasets:
        miss = needs(args, ds)
        if ds in S_DATASETS:
            if miss:
                rows.append(dict(dataset=ds, missing_inputs=miss))
                print(json.dumps(rows[-1]), flush=True)
                continue
            X, y, it = s_data(ds, False, args)
            n, c, T = X.shape
            tr, te = s_split(it)
            row = dict(dataset=ds, kind='per-series', tasks=1, windows='whole series', samples=int(n),
                       channels=int(c), steps=int(T), published_train_test=(len(tr), len(te)),
                       missing_inputs=miss)
            nf = {}
            for tf in args.transformations:
                try:
                    if tf == 'tsfresh_selected' and not args.tsfresh_selected_features:
                        nf[tf] = 'needs --tsfresh-selected-features'
                        continue
                    nf[tf] = Transformer(tf, args).n_features_probe(np.asarray(X[:2], np.float32), c, y[:2])
                except Exception as e:  # noqa: BLE001
                    nf[tf] = f'{type(e).__name__}: {str(e)[:120]}'
            row['features_per_transformation'] = nf
            row['lines'] = len(args.transformations) * len(args.models)
            rows.append(row)
            print(json.dumps(_jsonable(row)), flush=True)
            continue
        if args.fi2010_features is None and base_of(ds) == 'fi2010':
            rows.append(dict(dataset=ds, missing_inputs=miss))
            print(json.dumps(rows[-1]), flush=True)
            continue
        P = t_panel(ds, args, False)
        names = t_task_names(ds)
        wins = t_windows(ds, args)
        row = dict(dataset=ds, kind='per-time-step', tasks=len(names), task_names=names[:3] + (['...'] if len(names) > 3
                                                                                              else []),
                   panel=[P.E, P.T, P.F], windows=[n for _, n in wins], missing_inputs=miss)
        ent, tsl, y = P.labels(0)
        row['labelled_samples_task0'] = int(len(y))
        full = {}
        for _, N in wins:
            _, ok = P.window_index(ent, tsl, N)
            full[int(N)] = int(ok.sum())
        row['samples_with_full_window_task0'] = full
        sps = t_splits(P, ds, 0, args)
        row['published_split_task0'] = dict(train=int(len(sps[0][3])), test=int(sum(len(x[4]) for x in sps)),
                                            fits_per_line=len(sps), **sps[0][5]) if len(sps) == 1 else \
            dict(rule='authors_monthly_refit', test_months=len(sps), first=sps[0][5], last=sps[-1][5],
                 test=int(sum(len(x[4]) for x in sps)))
        live = None
        try:
            rows_, _ = ts_mod().scaler_rows(P, ent[:50000], tsl[:50000])
            live = np.isfinite(rows_).any(0)
            row['channels_no_finite_value_in_first_50000_samples'] = [P.feature_names[i] for i in
                                                                      np.flatnonzero(~live)]
        except Exception:  # noqa: BLE001
            pass
        c = int(live.sum()) if live is not None else P.F
        nf = {}
        for _, N in wins[:1]:
            X2 = np.random.default_rng(0).normal(size=(2, c, int(N)))
            for tf in args.transformations:
                if tf == 'tsfresh_selected' and not args.tsfresh_selected_features:
                    nf[tf] = 'needs --tsfresh-selected-features'
                    continue
                try:
                    nf[tf] = Transformer(tf, args).n_features_probe(X2, c, None)
                except Exception as e:  # noqa: BLE001
                    nf[tf] = f'{type(e).__name__}: {str(e)[:120]}'
        row['features_per_transformation_first_window'] = nf
        nl = len(args.target_lags or [None])
        row['lines'] = len(names) * len(wins) * nl * len(args.transformations) * len(args.models)
        rows.append(row)
        print(json.dumps(_jsonable(row)), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f'dry_run_{time.strftime("%Y%m%d_%H%M%S")}.json'
    retry(p.write_text, json.dumps(_jsonable(rows), indent=1))
    print(f'written {p}')


# ═══════════════════════════ signature check against esig ═══════════════════════════

ESIG_CODE = r'''
import sys, numpy as np
from aeon.transformations.collection.signature_based import SignatureTransformer
X = np.load(sys.argv[1])
np.save(sys.argv[2], np.asarray(SignatureTransformer().fit_transform(X), dtype=np.float64))
import esig, aeon; print('aeon', aeon.__version__)
'''


_SIG_ARGS = None


def check_signatures(python, args):
    global _SIG_ARGS
    _SIG_ARGS = args
    ps = ps_mod()
    d = OUT / 'signature_check'
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cases = OrderedDict()
    for ds in S_DATASETS:
        if ds.startswith('speck') and args.speck_n_train is None:
            continue                                    # waits on --speck-n-train / --speck-n-test
        if ds == 'robo6':
            continue                                    # length 10,000: numpy port loops 40,000 steps; one case kept
        X = s_data(ds, True, _SIG_ARGS)[0]
        cases[ds] = np.asarray(X[:4], np.float64)
    cases['robo6_first_500_steps'] = np.asarray(s_data('robo6', True, _SIG_ARGS)[0][:2, :, :500], np.float64)
    cases['random_3ch_len20'] = rng.normal(size=(4, 3, 20))
    out = OrderedDict()
    for name, X in cases.items():
        pin, pout = d / f'{name}_in.npy', d / f'{name}_esig.npy'
        np.save(pin, X)
        env = dict(os.environ, SYSTEM_VERSION_COMPAT='0', TMPDIR=os.environ.get('TMPDIR', str(d)))
        pr = subprocess.run([python, '-I', '-c', ESIG_CODE, str(pin), str(pout)], capture_output=True, text=True,
                            env=env, timeout=3600)
        if pr.returncode != 0:
            out[name] = dict(status='error', stderr=pr.stderr[-800:])
            continue
        A = np.load(pout)
        B = ps.signatures_numpy(X)
        if A.shape != B.shape:
            out[name] = dict(status='shape_differs', esig=list(A.shape), numpy=list(B.shape))
            continue
        diff = np.abs(A - B)
        rel = diff / np.maximum(np.abs(A), 1e-12)
        out[name] = dict(status='ok', shape=list(A.shape), max_abs_difference=float(diff.max()),
                         max_abs_value=float(np.abs(A).max()), max_relative_difference=float(rel.max()),
                         esig_side=pr.stdout.strip())
        print(name, json.dumps(out[name]), flush=True)
    p = d / f'signature_check_{time.strftime("%Y%m%d_%H%M%S")}.json'
    retry(p.write_text, json.dumps(out, indent=1))
    print(f'written {p}')
    return out


# ═══════════════════════════ main ═══════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--folds', type=int, help='removed: every dataset is scored once on its published '
                    'train/test split (her decision 2026-12-03); giving --folds is an error')
    ap.add_argument('--speck-n-train', type=int, help='Speck training pairs per round count; no default '
                    '(candidates: f41_per_series_model_scores.py --help)')
    ap.add_argument('--speck-n-test', type=int, help='Speck test pairs per round count; no default')
    ap.add_argument('--max-seconds-per-fit', type=float, help='smoke only; scoring runs use --job-hours')
    ap.add_argument('--parts', type=int, default=1,
                    help='split this run into N jobs: each job runs every N-th transformation (with its model fits) (default 1 = all)')
    ap.add_argument('--part', type=int, default=0, help='which of the --parts this job runs, 0 to N-1')
    ap.add_argument('--job-hours', type=float,
                    help='the whole job finishes within this many hours: every transformation and fit is stopped '
                         'at the time left divided by the steps left. Her decision 2026-12-04: no per-fit limit, '
                         'a budget per job')
    ap.add_argument('--window-bonds-options', type=int, nargs='+')
    ap.add_argument('--target-lags', type=int, nargs='+')
    ap.add_argument('--feature-scaling', choices=['train_zscore', 'train_robust_zscore_clip3'])
    ap.add_argument('--tsfresh-selected-features', choices=['efficient', 'comprehensive'])
    ap.add_argument('--fi2010-features', choices=['40', '144'])
    ap.add_argument('--datasets', nargs='+')
    ap.add_argument('--transformations', nargs='+', default=TRANSFORMS, choices=TRANSFORMS)
    ap.add_argument('--max-feature-matrix-gb', type=float)
    ap.add_argument('--max-rss-gb', type=float)
    ap.add_argument('--max-swap-gb', type=float)
    ap.add_argument('--smoke', action='store_true',
                    help=f'per-series: {SMOKE_N_S} seeded samples with their published train/test labels; '
                         f'per-time-step: published split, first task, <= {SMOKE_TRAIN_T} training and '
                         f'{SMOKE_TEST_T} test samples (option_panel: first test months only); every window, transformation and model; time box '
                         f'{SMOKE_BOX} s unless given')
    ap.add_argument('--dry-run', action='store_true', help='counts per dataset; fits nothing')
    ap.add_argument('--check-signatures-esig', metavar='PYTHON',
                    help='python of a venv with esig + aeon 1.3.0: compare the numpy port with aeon')
    ap.add_argument('--out-name')
    args = ap.parse_args()
    if args.folds is not None:
        ap.error('--folds is removed: every dataset is scored once on its published train/test split')
    all_ds = S_DATASETS + t_datasets()
    args.datasets = args.datasets or all_ds
    bad = [d for d in args.datasets if d not in all_ds]
    if bad:
        ap.error(f'unknown datasets {bad}; choose from {all_ds}')
    args.models = fast_models()

    if args.check_signatures_esig:
        check_signatures(args.check_signatures_esig, args)
        return
    if args.dry_run:
        dry_run(args)
        return
    if args.smoke:
        args.max_seconds_per_fit = args.max_seconds_per_fit or SMOKE_BOX
    missing = []
    if args.job_hours is not None:
        args.max_seconds_per_fit = args.job_hours * 3600   # replaced step by step in the loop below
    if not args.max_seconds_per_fit:
        missing.append('--job-hours')
    if 'tsfresh_selected' in args.transformations and not args.tsfresh_selected_features:
        missing.append('--tsfresh-selected-features')
    for ds in args.datasets:
        missing += needs(args, ds)
    missing = sorted(set(missing))
    if missing:
        ap.error('inputs she has not decided, needed for this run: ' + ' '.join(missing))
    if not args.target_lags:
        args.target_lags = [0]

    stamp = time.strftime('%Y%m%d_%H%M%S')
    path = OUT / (args.out_name or (f'smoke_{stamp}.jsonl' if args.smoke else 'scores_published_split.jsonl'))
    done = read_done(path)
    if not 0 <= args.part < args.parts:
        ap.error('--part must be 0 to --parts - 1')
    groups = [g for i, g in enumerate(build_groups(args)) if i % args.parts == args.part]
    print(f'{len(groups)} transformation groups x {len(args.models)} models -> {path}', flush=True)
    import aeon
    import torch
    # plain str: torch.__version__ is a TorchVersion, and unpickling one in a tree worker imports torch,
    # after which a multi-threaded LightGBM fit segfaults (src/kirby/hybrid.py lgbm_n_jobs)
    versions = dict(aeon=str(aeon.__version__), python=sys.version.split()[0], torch=str(torch.__version__), gpu=gpu_name())
    try:
        import tsfresh
        import lightgbm
        import sklearn
        versions.update(tsfresh=str(tsfresh.__version__), lightgbm=str(lightgbm.__version__),
                        sklearn=str(sklearn.__version__))
    except ImportError:
        pass
    workers = dict(transform=Worker(args, 'transform'), tree=Worker(args, 'tree'), dnn=Worker(args, 'dnn'))
    box = args.max_seconds_per_fit
    deadline = time.time() + args.job_hours * 3600 - JOB_MARGIN_S if args.job_hours is not None else None
    def _key(g_, m_):
        return line_key(dict(g_, tsfresh_selected_features=args.tsfresh_selected_features
                             if g_['transformation'] == 'tsfresh_selected' else None,
                             fi2010_features=args.fi2010_features if base_of(g_['dataset']) == 'fi2010' else None,
                             smoke=bool(args.smoke), model=m_))

    n_left = sum(1 for g_ in groups for m in args.models if _key(g_, m) not in done)
    if deadline is not None:
        print(f'{n_left} fits (plus their transformations) to run within {args.job_hours} hours; each step gets '
              f'the time left divided by the steps left', flush=True)
    try:
        for gi, g in enumerate(groups):
            base = dict(g, tsfresh_selected_features=args.tsfresh_selected_features if g['transformation'] ==
                        'tsfresh_selected' else None,
                        fi2010_features=args.fi2010_features if base_of(g['dataset']) == 'fi2010' else None,
                        smoke=bool(args.smoke), seed=SEED, host=socket.gethostname(), versions=versions)
            keys = {m: line_key(dict(base, model=m)) for m in args.models}
            if all(k in done for k in keys.values()):
                continue
            t0 = time.time()
            n_fits = (2 if args.smoke else 162) if g['split'] == 'authors_monthly_refit' else 1
            if deadline is not None:
                # one transformation plus this group's fits; each step gets an equal share of the time left
                n_steps = n_left + sum(1 for g2 in groups[gi:] if any(
                    _key(g2, m2) not in done for m2 in args.models))
                box = max((deadline - time.time()) / max(n_steps, 1), 1.0) / n_fits
                g = dict(g, box=box)
            tmeta = workers['transform'].run(('transform', g, None), (box + KILL_GRACE_S) * n_fits)
            tmeta.setdefault('transform_seconds_train', None)
            print(f"[{gi + 1}/{len(groups)}] {g['dataset']} task{g['task_index']} {g['transformation']} "
                  f"N={g['window']} L={g['target_lags']} {g['split']}: train {tmeta.get('n_train')} "
                  f"test {tmeta.get('n_test')}: transform {tmeta['status']} "
                  f"{time.time() - t0:.1f}s nfeat={tmeta.get('n_vector_features')}", flush=True)
            tstat = tmeta['status']
            if tstat == 'ok' and (tmeta.get('transform_seconds_train') or 0) + \
                    (tmeta.get('transform_seconds_test') or 0) > box:
                tmeta['transform_exceeded_time_box'] = True
            for m in args.models:
                if keys[m] in done:
                    continue
                line = dict(base, model=m, time=time.strftime('%Y-%m-%d %H:%M:%S'), time_box_s=box)
                line['transform'] = {k: v for k, v in tmeta.items() if k not in ('status', 'error', 'traceback')}
                if tstat != 'ok':
                    line.update(status=tstat if tstat in ('skipped', 'failed_memory_limit', 'killed_at_time_box')
                                else 'error', stage='transformation', error=tmeta.get('error'),
                                skip_reason=tmeta.get('skip_reason'), traceback=tmeta.get('traceback'))
                    append_line(path, line)
                    continue
                w = workers['dnn' if m == 'dnn' else 'tree']
                if deadline is not None:
                    n_steps = n_left + sum(1 for g2 in groups[gi + 1:] if any(
                        _key(g2, m2) not in done for m2 in args.models))
                    box = max((deadline - time.time()) / max(n_steps, 1), 1.0) / n_fits
                    line['time_box_s'] = box * n_fits
                n_left -= 1
                r = w.run(('fit', dict(base, model=m, box=box), tmeta), (box + KILL_GRACE_S) * n_fits)
                line.update(r)
                line['stage'] = 'model'
                append_line(path, line)
                sc = r.get('scores') or {}
                main_s = sc.get('balanced_accuracy', sc.get('rmse'))
                print(f"    {m}: {r['status']} fit {r.get('fit_seconds', float('nan')):.2f}s "
                      f"score {main_s} {(r.get('error') or '')[:200]}", flush=True)
    except SwapStop as e:
        print(f'STOPPED: {e}', flush=True)
        append_line(path, dict(status='run_stopped', reason=str(e), time=time.strftime('%Y-%m-%d %H:%M:%S')))
    finally:
        for w in workers.values():
            w.stop()
    print(f'done -> {path}', flush=True)


if __name__ == '__main__':
    main()
