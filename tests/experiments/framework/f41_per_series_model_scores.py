#!/usr/bin/env python3
"""Framework experiment f41. Uses each dataset's published train/test split once, as the dataset's authors did. Her words, 2026-12-03: "these are standalone scripts meant to mimic the authors", "USE THEIR SPLITS". This is NOT a decision about folds in the KIRBy framework (src/kirby/, find_best_hybrid, run_dataset.py). Never carry "one split, no folds" into src/ or any other experiment.

Scores and seconds for every per-series model in
scratchpad/new_dataset_intake/grid_model_options_2026-12-02/final_lists_2026-12-02.md,
at every option in its per-series tables, on the per-series datasets of that
file: LSST; Speck at 5, 6 and 7 rounds; RoBo6; UCR Crop.

Split (her decision 2026-12-03: "1 fold", "USE THEIR SPLITS"): every dataset
is scored once, trained on its published training set and scored on its
published test set. No folds.
    LSST    lsst.npz is_train (UEA archive split): 2,459 train / 2,466 test
    Crop    Crop_TRAIN.txt / Crop_TEST.txt (UCR archive): 7,200 / 16,800
    RoBo6   arrays/meta.csv column split: 5,676 / 1,404. The RoBo6 authors'
            main.py has no validation set (its Lightning validation loader
            is the test set), so none is added here.
    Speck   b11_speck_published.make_pairs: training pairs with seed = rounds,
            test pairs with seed = 1000 + rounds (b11's own generation).
            The sizes are --speck-n-train / --speck-n-test, no default:
            b11_speck_published.py uses 10**6 / 10**6; Gohr's train_nets.py
            (deep_speck) trains on 10**7 pairs with a separate 10**6
            validation set, and b11's docstring gives his test set as 10**6.
None of these four publishes a validation set. The networks that select on
a validation loss (Gohr, Transformer) hold it out of the published training
set as before; the rest select on the training loss as before.

Her goal (2026-12-02): "test everything in the final lists with the
appropriate datasets, and from those results I'll define default fast and full
tier models. So I need to keep track of timing as well as performance".

Inputs she has not decided have no default:
    --combine cross          every combination of a model's options
    --combine one_at_a_time  the first-listed option of every row as the base,
                             then one row changed at a time
    --speck-n-train N / --speck-n-test N   (Speck only; candidates above)
    --max-seconds-per-fit S  a fit past S seconds is written as such
One more input is needed only by the model that has no source for it:
    --tsfresh-selected-features {efficient,comprehensive}  (the bake off redux
        README runs tsfresh + FRESH selection on "efficient"; "tsfresh all" here
        is "comprehensive"; without this input it writes "waiting_on_input")

One JSON line per (dataset, model, configuration), in
/Volumes/seagate/grid_per_series_scores/scores_published_split.jsonl. A rerun skips
every line whose status is ok, exceeded_time_box or killed_at_time_box; lines
with status error or waiting_on_input are tried again. A configuration is the
same fit under both --combine values, so the two share lines.

Every fit runs in one worker process. A fit still running at
--max-seconds-per-fit + 300 s is killed and written as killed_at_time_box.
A network checks the clock after each epoch and stops past the box
(exceeded_time_box, epochs run and seconds per epoch kept, no scores).

Networks are plain torch ports (aeon's are TensorFlow). Keras-sourced
networks (W17, R19, IT20, LITE, aeon, Gohr) use Keras's defaults where torch's
differ: Glorot-uniform weights and zero biases, batch norm eps 1e-3 and
momentum 0.99, Adam eps 1e-7, ReduceLROnPlateau with an absolute 1e-4 change
on the training loss. Weights kept at the end are the epoch with the lowest
training loss (aeon's ModelCheckpoint on "loss"), except: Gohr and the
Transformer keep the lowest validation loss on a held-out part of the
published training set (Gohr: 1/11, from his 10^7 training / 10^6 validation pairs;
Zerveas 2021 Sec. 4: 20%); the DNN is KIRBy's own class (80/20 holdout,
patience 20); attention pooling copies FCN's training (her decision 2026-12-04).
Kernel rule (her note): a kernel longer than the series is dropped from a
layer that has several; a layer with only one kernel keeps it.

Interval models: aeon 1.3.0, n_jobs = the job's cores (NCPU), seed 42. Patched to reproduce the
sources: TSF min interval 1 and STSF min interval 2 (aeon raises both to 3);
R-STSF base trees (aeon hard-codes extra trees, sqrt features).

Transformations then KIRBy's random forest default (100 trees, max_features
sqrt, seed 42; src/kirby/find_best_hybrid.py DEFAULT_MODELS['rf']). Infinite
feature values are set to NaN; sklearn's random forest handles NaN.
Signatures: aeon's SignatureTransformer needs esig -> roughpy, which has no
wheel for this Mac (x86_64, Python 3.11). Where esig imports, aeon's class
runs; otherwise a numpy port of the same computation runs (basepoint, then
time channel, dyadic windows depth 3, signature depth 4, level 0 dropped).
Each line says which ran.

Usage:
    python f41_per_series_model_scores.py --dry-run [--speck-n-train N --speck-n-test N]
    python f41_per_series_model_scores.py --smoke --combine one_at_a_time [--datasets ...]
        (--datasets given: a 300-series slice of each, seed 42; otherwise LSST only)
    python f41_per_series_model_scores.py --crash-check --rss-limit-gb G [--datasets ...]
        every configuration under one_at_a_time, published train/test split; networks stopped
        after 90 s of training, interval models and transformations after 300 s; one row per
        dataset x configuration in crash_check_<date>.md (failed / ran / slow / needs more
        memory, peak resident GB, seconds per epoch or fit, trees built, estimated hours).
        Resumes: configurations already written are skipped. On macOS the run stops if free
        space on the internal disk falls below 15 GB or system-wide memory free (memory_pressure)
        falls below 15%.
    python f41_per_series_model_scores.py --combine cross \
        --max-seconds-per-fit S [--datasets ...] [--models ...]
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
import inspect
import argparse
import itertools
import re
import textwrap
import traceback
import warnings
import multiprocessing as mp
from collections import OrderedDict
from functools import partial
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# b11_speck_published.py and grid_s_seconds_per_fit.py stay in tests/experiments/benchmarks/
BENCH = ROOT / 'tests/experiments/benchmarks'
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

OUT = OUT_ROOT / 'grid_per_series_scores'
CACHE = OUT / 'dataset_cache'
TIMING = DATA_ROOT / 'grid_s_timing/seconds_both_20261202_191602.jsonl'
SEED = 42
# cores this job may use. os.cpu_count() and aeon's n_jobs=-1 count every core of the node, not the
# job's share: on an htc node tsfresh then starts one process per node core and passes --mem.
NCPU = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
KILL_GRACE_S = 300
JOB_MARGIN_S = 1800   # --job-hours: the last 30 minutes are kept free for the final fit's overrun
SMOKE_N, SMOKE_EPOCHS, SMOKE_TREES, SMOKE_BOX = 300, 1, 5, 300
# --speck-n-train / --speck-n-test candidates (no default; printed in --help)
SPECK_SIZE_CANDIDATES = ('10**6 (b11_speck_published.py --n-train / --n-test defaults)',
                         '10**7 training, 10**6 test (Gohr, deep_speck train_nets.py: make_train_data(10**7) '
                         'for training and a separate make_train_data(10**6) as validation; test 10**6 per '
                         'b11_speck_published.py docstring, eval.py not checked)')
# --crash-check: normal settings, full data, published split, every configuration stopped
# after these seconds (networks: training time; others: fit time).
CRASH_BOX_NETWORK_S, CRASH_BOX_OTHER_S = 90, 300
CRASH_TRANSFORM_PROBE_SERIES = 256      # series timed first, for a transform's seconds per series
MAC_DISK_STOP_GB = 15.0                 # on macOS the run stops if internal-disk free space falls below this
MAC_MEMFREE_STOP_PCT = 15.0             # ... or if memory_pressure's system-wide free percentage falls below this


# ═══════════════════════════ progress (read by the parent if it kills a fit) ═══════════════════════════

_PROGRESS = {'path': None, 'state': {}, 'last_write': 0.0}


def progress(force=False, **kw):
    """Merge kw into this fit's progress record; written to disk at most every
    2 s (or when force), so a killed fit still says how far it got."""
    st = _PROGRESS['state']
    st.update(kw)
    st['t'] = time.perf_counter() - st.get('_t0', time.perf_counter())
    path = _PROGRESS['path']
    if path is None:
        return
    now = time.perf_counter()
    if force or now - _PROGRESS['last_write'] > 2.0:
        _PROGRESS['last_write'] = now
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(_jsonable({k: x for k, x in st.items() if k != '_t0'}), f)
        os.replace(tmp, path)


def _progress_start(path):
    _PROGRESS.update(path=path, state={'_t0': time.perf_counter()}, last_write=0.0)
    _TREE_COUNT['n'] = 0


_TREE_COUNT = {'n': 0}


def _now():
    """Seconds since this fit's task started (the progress clock)."""
    return time.perf_counter() - _PROGRESS['state'].get('_t0', time.perf_counter())


def _count_sklearn_trees():
    """Count trees built by any sklearn forest in this process (threads)."""
    from sklearn.ensemble import _forest
    if getattr(_forest, '_counting', False):
        return
    orig = _forest._parallel_build_trees

    def counted(*a, **k):
        out = orig(*a, **k)
        _TREE_COUNT['n'] += 1
        t = _now()
        if _TREE_COUNT['n'] == 1:
            progress(sklearn_first_tree_t=t, force=True)
        progress(sklearn_trees_done=_TREE_COUNT['n'], sklearn_last_tree_t=t)
        return out
    _forest._parallel_build_trees = counted
    _forest._counting = True


def retry(fn, *a, tries=5, wait=3.0, **k):
    """The Seagate drive drops for seconds: retry a failed read or write."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)


# ═══════════════════════════ datasets (whole) ═══════════════════════════

def _gs():
    sys.path.insert(0, str(BENCH))
    import grid_s_seconds_per_fit as gs
    return gs


def _whole(X, y):
    return np.ascontiguousarray(X, dtype=np.float32), np.asarray(y)


def _with_whole_fold(loader_name):
    gs = _gs()
    orig = gs._one_fold
    gs._one_fold = _whole            # the timing script keeps 80%; here all of it
    try:
        return getattr(gs, loader_name)()
    finally:
        gs._one_fold = orig


# Each loader returns (X, y, is_train): is_train True = the published training set.

def load_lsst(args=None):
    """grid_s_seconds_per_fit.load_lsst without its 80% draw, read under DATA_ROOT;
    is_train from the npz (the UEA archive's LSST_TRAIN / LSST_TEST)."""
    d = np.load(str(DATA_ROOT / 'benchmarks_protocol/lsst/lsst.npz'), allow_pickle=True)
    return (*_whole(d['X'], d['y']), np.asarray(d['is_train']).astype(bool))


def load_crop(args=None):
    """grid_s_seconds_per_fit.load_crop without its 80% draw, read under DATA_ROOT;
    Crop_TRAIN.txt is the training set, Crop_TEST.txt the test set."""
    base = str(DATA_ROOT / 'benchmarks_protocol/ucr_crop/raw/Crop') + '/'
    a_tr, a_te = np.loadtxt(base + 'Crop_TRAIN.txt'), np.loadtxt(base + 'Crop_TEST.txt')
    a = np.vstack([a_tr, a_te])
    is_train = np.r_[np.ones(len(a_tr), bool), np.zeros(len(a_te), bool)]
    return (*_whole(a[:, None, 1:], a[:, 0].astype(int)), is_train)


def load_robo6(args=None):
    """grid_s_seconds_per_fit.load_robo6 without its 80% draw; is_train from
    meta.csv's split column (train / test)."""
    import pandas as pd
    base = str(DATA_ROOT / 'benchmarks_protocol/robo6/arrays') + '/'
    mag = np.load(base + 'mag.npy', mmap_mode='r')
    ph = np.load(base + 'phase.npy', mmap_mode='r')
    meta = pd.read_csv(base + 'meta.csv')
    sp = meta['split'].astype(str).values
    bad = sorted(set(sp) - {'train', 'test'})
    if bad:
        raise ValueError(f'robo6 meta.csv split has values other than train/test: {bad}')
    y = meta['label'].astype('category').cat.codes.values
    X = np.stack([np.asarray(mag, dtype=np.float32), np.asarray(ph, dtype=np.float32)], axis=1)
    return np.nan_to_num(X), y, sp == 'train'


def load_speck(rounds, args):
    """b11_speck_published.py stage_trees: make_pairs(--speck-n-train, rounds,
    seed=rounds) for training and make_pairs(--speck-n-test, rounds,
    seed=1000 + rounds) for test; Gohr's input of 4 words x 16 bit positions
    (16 steps, 4 channels)."""
    sys.path.insert(0, str(BENCH))
    import b11_speck_published as sp
    ct_tr, y_tr = sp.make_pairs(args.speck_n_train, rounds, seed=rounds)
    ct_te, y_te = sp.make_pairs(args.speck_n_test, rounds, seed=1000 + rounds)
    X = np.concatenate([sp.to_bits(ct_tr), sp.to_bits(ct_te)]).reshape(-1, 4, 16).astype(np.float32)
    is_train = np.r_[np.ones(len(y_tr), bool), np.zeros(len(y_te), bool)]
    return X, np.r_[y_tr, y_te], is_train


DATASETS = OrderedDict([
    ('lsst', load_lsst),
    ('speck5', lambda args: load_speck(5, args)),
    ('speck6', lambda args: load_speck(6, args)),
    ('speck7', lambda args: load_speck(7, args)),
    ('robo6', load_robo6),
    ('crop', load_crop),
])


def is_speck(ds):
    return ds.split('_')[0].startswith('speck')


def split_id(ds, args):
    """Names the split a result line was scored on (also the resume key)."""
    if is_speck(ds):
        return f'published_train{args.speck_n_train}_test{args.speck_n_test}'
    return 'published'


def cache_name(ds, args):
    """Cache file stem: the dataset, plus the Speck sizes for Speck."""
    if is_speck(ds):
        base, _, rest = ds.partition('_')
        return f'{base}_train{args.speck_n_train}_test{args.speck_n_test}' + (f'_{rest}' if rest else '')
    return ds


def cache_paths(name):
    return CACHE / f'{name}_X.npy', CACHE / f'{name}_y.npy', CACHE / f'{name}_is_train.npy'


def prepare_dataset(ds, args):
    """Write X (float32, n x channels x steps), y (0..k-1) and is_train (the
    published split) to the cache once. A cache written before the split
    existed (no is_train file) is rewritten."""
    px, py, ps = cache_paths(cache_name(ds, args))
    if retry(px.exists) and retry(py.exists) and retry(ps.exists):
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    if ds.endswith('_smoke'):            # SMOKE_N random series of the whole dataset, seed 42, split kept
        prepare_dataset(ds[:-len('_smoke')], args)
        fx, fy, fs = cache_paths(cache_name(ds[:-len('_smoke')], args))
        Xf, y, it = retry(np.load, fx, mmap_mode='r'), retry(np.load, fy), retry(np.load, fs)
        idx = np.sort(np.random.default_rng(SEED).permutation(len(y))[:SMOKE_N])
        X, y, it = np.asarray(Xf[idx]), np.asarray(y)[idx], np.asarray(it)[idx]
        del Xf
    else:
        X, y, it = retry(DATASETS[ds], args)
    _, yi = np.unique(np.asarray(y), return_inverse=True)
    retry(np.save, str(px) + '.part.npy', np.ascontiguousarray(X, dtype=np.float32))
    retry(np.save, str(py) + '.part.npy', yi.astype(np.int64))
    retry(np.save, str(ps) + '.part.npy', np.asarray(it, dtype=bool))
    os.replace(str(px) + '.part.npy', px)
    os.replace(str(py) + '.part.npy', py)
    os.replace(str(ps) + '.part.npy', ps)


# ═══════════════════════════ model options (final lists) ═══════════════════════════
# Each row: list of (label, value); the first is the base for one_at_a_time.

KERAS_PLATEAU_50 = dict(kind='plateau', factor=0.5, patience=50, min_lr=1e-4)    # R19, aeon, IT20, LITE
ADAM_KERAS = dict(name='adam', lr=1e-3, eps=1e-7)


def _net(rows, fixed):
    return dict(family='network', rows=OrderedDict(rows), fixed=fixed)


def _interval(rows):
    return dict(family='interval', rows=OrderedDict(rows), fixed={})


def _transform(kind):
    return dict(family='transform', rows=OrderedDict(), fixed=dict(transform=kind))


MODELS = OrderedDict([
    ('DNN, flattened', dict(family='kirby_dnn', rows=OrderedDict(), fixed=dict(
        note='KIRBy DNNClassifier: 256/128/64, dropout 0.2, Adam 0.001, <=200 epochs, patience 20, batch 256'))),
    ('MLP (Wang 2017), flattened', _net([
        ('dropout', [('0.1/0.2/0.2/0.3 (R19, aeon)', [0.1, 0.2, 0.2, 0.3]),
                     ('0.1/0.2/0.2 (tsai)', [0.1, 0.2, 0.2, 0.0])]),
        ('optimizer', [('Adadelta lr 0.1 (W17)', dict(name='adadelta', lr=0.1, rho=0.95, eps=1e-8,
                                                      schedule=dict(kind='plateau', factor=0.5, patience=200, min_lr=0.1))),
                       ('Adadelta lr 1.0 (R19)', dict(name='adadelta', lr=1.0, rho=0.95, eps=1e-7,
                                                      schedule=dict(kind='plateau', factor=0.5, patience=200, min_lr=0.1))),
                       ('Adam 0.001 (tsai)', dict(name='adamw', lr=1e-3, wd=0.01, schedule=None))]),
        ('epochs', [('5,000 (R19)', 5000), ('2,000 (aeon)', 2000)]),
        ('batch', [('16 (R19, aeon)', 16), ('64 (tsai)', 64)]),
    ], dict(arch='mlp', layers=[500, 500, 500], select='train_loss', keras=True))),
    # Attention pooling has no published code or training settings. It copies FCN's training: Adam
    # 0.001 (Keras eps), learning rate halved after 50 epochs without a fall in training loss (min 1e-4),
    # 2,000 epochs, the epoch with the lowest training loss kept, Keras weight initialisation, batch 16 or
    # 64. Her decision 2026-12-04: "Attention pooling - sure copy FCN".
    ('Attention pooling', _net([
        ('heads', [('1', 1), ('4', 4)]),
        ('batch', [('16 (as FCN: R19, aeon)', 16), ('64 (as FCN: tsai)', 64)]),
    ], dict(arch='attention', optimizer=dict(ADAM_KERAS, schedule=KERAS_PLATEAU_50), epochs=2000,
            select='train_loss', keras=True))),
    ('FCN', _net([
        ('kernels', [('8, 5, 3 (W17, R19, aeon)', [8, 5, 3]), ('7, 5, 3 (tsai)', [7, 5, 3])]),
        ('batch', [('16 (R19, aeon)', 16), ('64 (tsai)', 64)]),
    ], dict(arch='fcn', filters=[128, 256, 128], optimizer=dict(ADAM_KERAS, schedule=KERAS_PLATEAU_50),
            epochs=2000, select='train_loss', keras=True))),
    ('ResNet', _net([
        ('filters', [('64, 128, 128 (W17, aeon, tsai)', [64, 128, 128]), ('64 throughout (R19)', [64, 64, 64])]),
        ('kernels', [('8, 5, 3 (R19, aeon)', [8, 5, 3]), ('7, 5, 3 (tsai)', [7, 5, 3])]),
        ('Adam learning rate', [('0.001 (W17, R19)', 1e-3), ('0.01 (aeon)', 1e-2)]),
        ('batch', [('16 (R19)', 16), ('64 (aeon, IT20)', 64)]),
    ], dict(arch='resnet', epochs=1500, select='train_loss', keras=True))),
    ('Gohr ResNet', _net([
        ('depth', [('1 (G19 default, published networks)', 1), ('5 (G19 make_resnet default)', 5),
                   ('10 (G19 5-round script)', 10)]),
        ('L2', [('1e-4 (G19)', 1e-4), ('1e-5 (G19)', 1e-5)]),
    ], dict(arch='gohr', filters=32, kernel=3, dense=[64, 64], epochs=200, batch=5000,
            optimizer=dict(name='adam', lr=2e-3, eps=1e-7,
                           schedule=dict(kind='cyclic', n=10, high=2e-3, low=1e-4)),
            select='val_loss', val_fraction=1 / 11, keras=True))),
    ('Inception / InceptionTime', _net([
        ('depth', [('6 (IT20, aeon, tsai)', 6), ("9 (IT20's second best)", 9)]),
        ('filters', [('32', 32), ("16 (IT20's second best)", 16)]),
        ('kernels', [('40/20/10 (IT20, aeon)', [40, 20, 10]), ("32/16/8 (IT20's second best)", [32, 16, 8])]),
        ('bottleneck', [('32', 32), ("64 (IT20's second best)", 64)]),
        ('networks in ensemble', [('1', 1), ('5 (IT20, aeon)', 5)]),
        ('batch', [('64', 64), ("32 (IT20's second best)", 32)]),
    ], dict(arch='inception', optimizer=dict(ADAM_KERAS, schedule=KERAS_PLATEAU_50), epochs=1500,
            select='train_loss', keras=True))),
    ('LITE / LITETime', _net([
        ('networks in ensemble', [('1', 1), ('5 (LITE, aeon)', 5), ('7 (LITE says it may be better)', 7)]),
    ], dict(arch='lite', filters=32, kernel=40, optimizer=dict(ADAM_KERAS, schedule=KERAS_PLATEAU_50),
            epochs=1500, batch=64, select='train_loss', keras=True))),
])

_RNN_ROWS = [
    ('cells', [('8 (K18, K19)', 8), ('64 (K18, K19, aeon)', 64), ('128 (K18, K19)', 128)]),
    ('dropout', [('0.8 (K18, K19)', 0.8), ('0 (tsai)', 0.0), ('0.2 (aeon)', 0.2)]),
    ('Adam learning rate', [('0.001 -> 0.0001 (K18)', dict(name='adam', lr=1e-3, eps=1e-7, schedule=dict(
        kind='plateau', factor=1 / 2 ** (1 / 3), patience=100, min_lr=1e-4))),
        ('0.001 (tsai, aeon)', dict(name='adam', lr=1e-3, schedule=None))]),
    ('epochs', [('2,000 (K18)', 2000), ('250 (K19)', 250), ('100 (aeon)', 100)]),
    ('batch', [('128 (K18, K19)', 128), ('32 (aeon)', 32)]),
]
MODELS['LSTM'] = _net(_RNN_ROWS, dict(arch='rnn', cell='lstm', select='train_loss', keras=False))
MODELS['GRU'] = _net(_RNN_ROWS, dict(arch='rnn', cell='gru', select='train_loss', keras=False))
MODELS['Transformer'] = _net([
    ('width (d_model)', [('128 (Z21 default, tsai)', 128), ('64', 64), ('256 (Z21 per-dataset table)', 256)]),
    ('heads', [('16 (Z21 default, tsai)', 16), ('8 (Z21 per-dataset table)', 8)]),
    ('layers', [('3', 3), ('1 (Z21 per-dataset table)', 1)]),
    ('feed-forward', [('256', 256), ('512 (Z21 per-dataset table)', 512)]),
    ('optimizer', [('RAdam 0.001 (Z21 README)', dict(name='radam', lr=1e-3, schedule=None)),
                   ('Adam 0.001 (Z21 code default)', dict(name='adam', lr=1e-3, schedule=None))]),
    ('batch', [('128', 128), ('64', 64), ('32 (Z21)', 32)]),
], dict(arch='tst', dropout=0.1, epochs=400, select='val_loss', val_fraction=0.2, keras=False))

_TREES = [('500 (paper, HC2, redux)', 500), ('200 (aeon)', 200)]
MODELS['TSF'] = _interval([('trees', _TREES), ('min interval', [('1 (paper)', 1), ('3 (aeon)', 3)])])
MODELS['RISE'] = _interval([('trees', _TREES), ('min interval', [('16 (redux)', 16), ('3 (aeon)', 3)])])
MODELS['STSF'] = _interval([('trees', [('500 (authors, HC2, redux)', 500), ('200 (aeon)', 200)]),
                            ('min interval', [('2 (authors)', 2), ('3 (aeon)', 3)])])
MODELS['R-STSF'] = _interval([
    ('trees', [('500 (paper, authors, redux)', 500), ('200 (aeon)', 200)]),
    ('base trees', [('extra trees, sqrt features (paper, authors, aeon)', ('extra', 'sqrt')),
                    ('random-forest trees, sqrt features (tested in the paper)', ('rf', 'sqrt')),
                    ('random-forest trees, all features (tested in the paper)', ('rf', None)),
                    ('extra trees, 1 feature (tested in the paper)', ('extra', 1))]),
])
MODELS['CIF'] = _interval([('trees', [('500 (paper, HC2, redux README)', 500), ('200 (aeon, redux run)', 200)]),
                           ('max interval', [('full series (paper, aeon)', np.inf),
                                             ('half the series (HC2, redux README)', 0.5)])])
MODELS['DrCIF'] = _interval([('trees', [('500 (HC2, redux)', 500), ('200 (aeon)', 200)])])
MODELS['QUANT'] = _interval([
    ('trees (extra trees)', [('200 (paper, redux, aeon)', 200), ('50 (tested in the paper)', 50),
                             ('800 (tested in the paper)', 800)]),
    ('features per split', [('10% (paper, aeon)', 0.1), ('sqrt features (tested in the paper)', 'sqrt'),
                            ('20% (tested in the paper)', 0.2)]),
    ('interval depth', [('6', 6), ('4 (tested in the paper)', 4), ('8 (tested in the paper)', 8)]),
    ('quantile divisor', [('4', 4), ('2 (tested in the paper)', 2), ('8 (tested in the paper)', 8),
                          ('16 (tested in the paper)', 16)]),
])
for _k, _name in [('quant', 'quantiles (QUANT) + random forest'), ('tsfresh_all', 'tsfresh all + random forest'),
                  ('tsf_set', 'TSF set + random forest'), ('tsfresh_selected', 'tsfresh selected + random forest'),
                  ('catch22', 'catch22 + random forest'), ('signatures', 'Signatures + random forest')]:
    MODELS[_name] = _transform(_k)


def expand(rows, mode):
    """Configurations as {row: label}."""
    names = list(rows)
    if not names:
        return [{}]
    labels = {n: [lab for lab, _ in rows[n]] for n in names}
    if mode == 'cross':
        return [dict(zip(names, combo)) for combo in itertools.product(*[labels[n] for n in names])]
    base = {n: labels[n][0] for n in names}
    out = [dict(base)]
    for n in names:
        for lab in labels[n][1:]:
            c = dict(base)
            c[n] = lab
            out.append(c)
    return out


def resolve(model, cfg):
    spec = MODELS[model]
    v = dict(spec['fixed'])
    for row, lab in cfg.items():
        v[row] = dict(spec['rows'][row])[lab]
    return v


def config_id(cfg):
    return json.dumps(cfg, sort_keys=True)


def _jsonable(o):
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if isinstance(o, dict):
        return {k: _jsonable(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return _jsonable(float(o))
    return o


# ═══════════════════════════ scores ═══════════════════════════

def classification_scores(y, proba, n_classes):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    pred = proba.argmax(1)
    s = dict(accuracy=float(accuracy_score(y, pred)),
             balanced_accuracy=float(balanced_accuracy_score(y, pred)),
             macro_f1=float(f1_score(y, pred, average='macro', labels=np.arange(n_classes), zero_division=0)))
    try:
        if n_classes == 2:
            s['auroc_ovr'] = float(roc_auc_score(y, proba[:, 1]))
        else:
            present = np.unique(y)
            if len(present) == n_classes:
                s['auroc_ovr'] = float(roc_auc_score(y, proba, multi_class='ovr', labels=np.arange(n_classes)))
            else:      # a class absent from the test set: one-vs-rest over the classes present
                s['auroc_ovr'] = float(np.mean([roc_auc_score(y == c, proba[:, c]) for c in present]))
                s['auroc_ovr_classes_present'] = int(len(present))
    except ValueError as e:
        s['auroc_ovr'] = None
        s['auroc_ovr_error'] = str(e)[:200]
    return s


def _align_proba(proba, classes_, n_classes):
    out = np.zeros((proba.shape[0], n_classes))
    out[:, np.asarray(classes_, dtype=int)] = proba
    return out


# ═══════════════════════════ networks (plain torch) ═══════════════════════════

class TimeBox(Exception):
    def __init__(self, info):
        super().__init__('time box')
        self.info = info


def keep_kernels(ks, T):
    """Her rule: kernels longer than the series are dropped (from a layer with
    several; if none fits, the smallest stays)."""
    k = [k for k in ks if k <= T]
    return k or [min(ks)]


def build_network(v, c, T, n_out):
    import torch
    import torch.nn as nn
    arch = v['arch']
    notes = {}

    def bn(ch):
        return nn.BatchNorm1d(ch, eps=1e-3, momentum=0.01) if v.get('keras') else nn.BatchNorm1d(ch)

    def cbr(ci, co, k, dil=1, bias=True):
        return nn.Sequential(nn.Conv1d(ci, co, k, padding='same', dilation=dil, bias=bias), bn(co), nn.ReLU())

    class Flat(nn.Module):
        def __init__(self, sizes, drops):
            super().__init__()
            layers, d = [nn.Flatten()], c * T
            for h, p in zip(sizes, drops[:len(sizes)]):
                layers += [nn.Dropout(p), nn.Linear(d, h), nn.ReLU()]
                d = h
            layers += [nn.Dropout(drops[len(sizes)]), nn.Linear(d, n_out)]
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    class AttnPool(nn.Module):
        def __init__(self, heads):
            super().__init__()
            self.score = nn.Linear(c, heads)
            self.out = nn.Linear(c * heads, n_out)

        def forward(self, x):
            x = x.transpose(1, 2)
            w = torch.softmax(self.score(x), dim=1)
            return self.out(torch.einsum('nth,ntc->nhc', w, x).flatten(1))

    class FCN(nn.Module):
        def __init__(self, filters, ks):
            super().__init__()
            self.net = nn.Sequential(cbr(c, filters[0], ks[0]), cbr(filters[0], filters[1], ks[1]),
                                     cbr(filters[1], filters[2], ks[2]))
            self.out = nn.Linear(filters[2], n_out)

        def forward(self, x):
            return self.out(self.net(x).mean(-1))

    class ResBlock(nn.Module):
        def __init__(self, ci, co, ks):
            super().__init__()
            self.body = nn.Sequential(cbr(ci, co, ks[0]), cbr(co, co, ks[1]),
                                      nn.Conv1d(co, co, ks[2], padding='same'), bn(co))
            # Wang 2017 / dl-4-tsc: 1x1 convolution + BN when channels change, else BN only
            self.short = nn.Sequential(nn.Conv1d(ci, co, 1), bn(co)) if ci != co else bn(co)

        def forward(self, x):
            return torch.relu(self.body(x) + self.short(x))

    class ResNet(nn.Module):
        def __init__(self, filters, ks):
            super().__init__()
            f = filters
            self.net = nn.Sequential(ResBlock(c, f[0], ks), ResBlock(f[0], f[1], ks), ResBlock(f[1], f[2], ks))
            self.out = nn.Linear(f[2], n_out)

        def forward(self, x):
            return self.out(self.net(x).mean(-1))

    class Gohr(nn.Module):
        def __init__(self, depth, nf, k, d1, d2):
            super().__init__()
            self.inp = cbr(c, nf, 1)
            self.blocks = nn.ModuleList([nn.Sequential(cbr(nf, nf, k), cbr(nf, nf, k)) for _ in range(depth)])
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(nf * T, d1), bn(d1), nn.ReLU(),
                                      nn.Linear(d1, d2), bn(d2), nn.ReLU(), nn.Linear(d2, n_out))

        def forward(self, x):
            x = self.inp(x)
            for b in self.blocks:
                x = x + b(x)
            return self.head(x)

    class InceptionModule(nn.Module):
        def __init__(self, ci, nf, ks, bott):
            super().__init__()
            use_b = ci > 1                         # IT20 / aeon: bottleneck only if more than one channel
            self.bott = nn.Conv1d(ci, bott, 1, bias=False) if use_b else nn.Identity()
            cb = bott if use_b else ci
            self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding='same', bias=False) for k in ks])
            self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(ci, nf, 1, bias=False))
            self.bn = bn(nf * (len(ks) + 1))

        def forward(self, x):
            b = self.bott(x)
            return torch.relu(self.bn(torch.cat([m(b) for m in self.convs] + [self.pool(x)], 1)))

    class Inception(nn.Module):
        def __init__(self, depth, nf, ks, bott):
            super().__init__()
            width = nf * (len(ks) + 1)
            self.mods, self.shorts = nn.ModuleList(), nn.ModuleList()
            ci, res_in = c, c
            for d in range(depth):
                self.mods.append(InceptionModule(ci, nf, ks, bott))
                ci = width
                if d % 3 == 2:
                    self.shorts.append(nn.Sequential(nn.Conv1d(res_in, width, 1, bias=False), bn(width)))
                    res_in = width
            self.out = nn.Linear(width, n_out)

        def forward(self, x):
            res = x
            for d, m in enumerate(self.mods):
                x = m(x)
                if d % 3 == 2:
                    x = torch.relu(x + self.shorts[d // 3](res))
                    res = x
            return self.out(x.mean(-1))

    class SepConv(nn.Module):
        def __init__(self, ci, co, k, dil):
            super().__init__()
            self.dw = nn.Conv1d(ci, ci, k, padding='same', dilation=dil, groups=ci, bias=False)
            self.pw = nn.Conv1d(ci, co, 1, bias=False)
            self.bn = bn(co)

        def forward(self, x):
            return torch.relu(self.bn(self.pw(self.dw(x))))

    class LITE(nn.Module):
        """aeon networks/_lite.py: kernels 40, 20, 10 (linear, no bias) plus
        fixed increase/decrease/peak filters, BN, ReLU; then separable
        convolutions kernel 20 dilation 2 and kernel 10 dilation 4; GAP."""
        def __init__(self, nf, k0):
            super().__init__()
            ks = keep_kernels([k0 // 2 ** i for i in range(3)], T)
            self.convs = nn.ModuleList([nn.Conv1d(c, nf, k, padding='same', bias=False) for k in ks])
            fixed = []
            sizes = [2, 4, 8, 16, 32, 64]
            for k in sizes:                                   # increasing detection
                if k <= T:
                    w = np.ones(k, dtype=np.float32); w[np.arange(k) % 2 == 0] *= -1; fixed.append(w)
            for k in sizes:                                   # decreasing detection
                if k <= T:
                    w = np.ones(k, dtype=np.float32); w[np.arange(k) % 2 > 0] *= -1; fixed.append(w)
            for k in sizes[1:]:                               # peak detection, length k + k//2
                L = k + k // 2
                if L > T:
                    continue
                w = np.zeros(L, dtype=np.float32)
                left = (np.linspace(0, 1, k // 4 + 1)[1:] ** 2).astype(np.float32)
                right = left[::-1]
                w[0:k // 4] = -left; w[k // 4:k // 2] = -right
                w[k // 2:3 * k // 4] = 2 * left; w[3 * k // 4:k] = 2 * right
                w[k:5 * k // 4] = -left; w[5 * k // 4:] = -right
                fixed.append(w)
            self.fixed = nn.ModuleList()
            for w in fixed:
                conv = nn.Conv1d(c, 1, len(w), padding='same', bias=False)
                conv.weight.data = torch.tensor(np.broadcast_to(w, (1, c, len(w))).copy())
                conv.weight.requires_grad_(False)
                self.fixed.append(conv)
            width = nf * len(ks) + len(self.fixed)
            self.bn = bn(width)
            k2 = k0 // 2
            self.sep = nn.Sequential(SepConv(width, nf, k2, 2), SepConv(nf, nf, k2 // 2, 4))
            self.out = nn.Linear(nf, n_out)
            notes.update(first_layer_kernels=ks, fixed_filters=len(self.fixed), separable_kernels=[k2, k2 // 2])

        def forward(self, x):
            parts = [m(x) for m in self.convs]
            if len(self.fixed):
                parts.append(torch.relu(torch.cat([m(x) for m in self.fixed], 1)))
            h = torch.relu(self.bn(torch.cat(parts, 1)))
            return self.out(self.sep(h).mean(-1))

    class RNN(nn.Module):
        def __init__(self, cell, hidden, dropout):
            super().__init__()
            self.rnn = (nn.LSTM if cell == 'lstm' else nn.GRU)(c, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hidden, n_out)

        def forward(self, x):
            h, _ = self.rnn(x.transpose(1, 2))
            return self.out(self.drop(h[:, -1]))

    class BNEncoderLayer(nn.Module):
        """Zerveas 2021 TransformerBatchNormEncoderLayer: post-norm with batch
        norm over d_model, GELU feed-forward."""
        def __init__(self, d, heads, ff, p):
            super().__init__()
            self.attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
            self.l1, self.l2 = nn.Linear(d, ff), nn.Linear(ff, d)
            self.drop, self.d1, self.d2 = nn.Dropout(p), nn.Dropout(p), nn.Dropout(p)
            self.n1, self.n2 = nn.BatchNorm1d(d, eps=1e-5), nn.BatchNorm1d(d, eps=1e-5)

        def forward(self, x):
            x = x + self.d1(self.attn(x, x, x, need_weights=False)[0])
            x = self.n1(x.transpose(1, 2)).transpose(1, 2)
            x = x + self.d2(self.l2(self.drop(torch.nn.functional.gelu(self.l1(x)))))
            return self.n2(x.transpose(1, 2)).transpose(1, 2)

    class TST(nn.Module):
        """Zerveas 2021 TSTransformerEncoderClassiregressor: input projection
        x sqrt(d_model), learnable positions (dropout), encoder, GELU, dropout,
        every time step's output concatenated, linear."""
        def __init__(self, d, heads, layers, ff, p):
            super().__init__()
            self.d = d
            self.proj = nn.Linear(c, d)
            self.pos = nn.Parameter(torch.empty(1, T, d).uniform_(-0.02, 0.02))
            self.pos_drop = nn.Dropout(p)
            self.layers = nn.ModuleList([BNEncoderLayer(d, heads, ff, p) for _ in range(layers)])
            self.drop = nn.Dropout(p)
            self.out = nn.Linear(d * T, n_out)

        def forward(self, x):
            h = self.pos_drop(self.proj(x.transpose(1, 2)) * math.sqrt(self.d) + self.pos)
            for layer in self.layers:
                h = layer(h)
            return self.out(self.drop(torch.nn.functional.gelu(h)).flatten(1))

    if arch == 'mlp':
        net = Flat(v['layers'], v['dropout'])
    elif arch == 'attention':
        net = AttnPool(v['heads'])
    elif arch == 'fcn':
        ks = v['kernels']
        net = FCN(v['filters'], ks)
        notes['kernels'] = ks
    elif arch == 'resnet':
        net = ResNet(v['filters'], v['kernels'])
        notes['kernels'] = v['kernels']
    elif arch == 'gohr':
        net = Gohr(v['depth'], v['filters'], v['kernel'], *v['dense'])
    elif arch == 'inception':
        ks = keep_kernels(v['kernels'], T)
        net = Inception(v['depth'], v['filters'], ks, v['bottleneck'])
        notes['kernels'] = ks
    elif arch == 'lite':
        net = LITE(v['filters'], v['kernel'])
    elif arch == 'rnn':
        net = RNN(v['cell'], v['cells'], v['dropout'])
    elif arch == 'tst':
        net = TST(v['width (d_model)'], v['heads'], v['layers'], v['feed-forward'], v['dropout'])
    else:
        raise ValueError(arch)
    if v.get('keras'):                     # Keras defaults: Glorot-uniform weights, zero biases
        for m in net.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)) and m.weight.requires_grad:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    return net, notes


def _make_optimizer(params, o):
    import torch
    if o['name'] == 'adam':
        return torch.optim.Adam(params, lr=o['lr'], eps=o.get('eps', 1e-8))
    if o['name'] == 'adamw':
        return torch.optim.AdamW(params, lr=o['lr'], weight_decay=o.get('wd', 0.0))
    if o['name'] == 'radam':
        return torch.optim.RAdam(params, lr=o['lr'])
    if o['name'] == 'adadelta':
        return torch.optim.Adadelta(params, lr=o['lr'], rho=o.get('rho', 0.9), eps=o.get('eps', 1e-6))
    if o['name'] == 'sgd':
        return torch.optim.SGD(params, lr=o['lr'])
    raise ValueError(o['name'])


def _optimizer_of(v):
    if v['arch'] in ('mlp', 'tst'):
        return v['optimizer']
    if v['arch'] == 'resnet':
        return dict(ADAM_KERAS, lr=v['Adam learning rate'], schedule=KERAS_PLATEAU_50)
    if v['arch'] == 'rnn':
        return v['Adam learning rate']
    return v['optimizer']


def _split_val(y, frac, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    try:
        return train_test_split(idx, test_size=frac, random_state=seed, stratify=y)
    except ValueError:                     # a class with one sample: plain random split
        return train_test_split(idx, test_size=frac, random_state=seed)


def _predict_net(net, X, binary_mse, device, bs=4096):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            o = net(torch.from_numpy(X[i:i + bs]).to(device))
            if binary_mse:
                p = torch.sigmoid(o[:, 0]).cpu().numpy()
                out.append(np.stack([1 - p, p], 1))
            else:
                out.append(torch.softmax(o, 1).cpu().numpy())
    return np.concatenate(out)


def fit_network(v, Xtr, ytr, Xte, n_classes, epochs, deadline, device, per_batch_deadline=False):
    """Train v's network (or ensemble); return (test probabilities, info)."""
    import torch
    import torch.nn as nn
    n, c, T = Xtr.shape
    binary_mse = v['arch'] == 'gohr' and n_classes == 2      # G19: one sigmoid output, MSE loss
    n_out = 1 if binary_mse else n_classes
    o = _optimizer_of(v)
    sched = o.get('schedule')
    members = v.get('networks in ensemble', 1)
    batch = v['batch']
    l2 = v.get('L2', 0.0)
    info = dict(epochs_run=[], sec_per_epoch_members=[], batch_used=min(batch, n), loss='mse_sigmoid' if binary_mse
                else 'cross_entropy', selection=v['select'], validation_fraction=v.get('val_fraction'))
    if v['arch'] == 'tst':
        # Zerveas 2021 code (datasets/data.py Normalizer, --normalization standardization, the default):
        # each feature scaled by the training set's mean and SD over all samples and time steps.
        # Without it LSST (values -239,080 to 611,360) gave NaN predictions in all 144 configurations.
        mu = Xtr.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
        sd = Xtr.std(axis=(0, 2), keepdims=True, dtype=np.float64) + np.finfo(float).eps
        Xtr = ((Xtr - mu) / sd).astype(np.float32)
        Xte = ((Xte - mu) / sd).astype(np.float32)
        info['input_scaling'] = 'training-set mean and SD per feature (Zerveas 2021)'
    probs = []
    for m in range(members):
        seed = SEED + m
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net, notes = build_network(v, c, T, n_out)
        info.update(notes)
        net = net.to(device)
        info['n_parameters'] = int(sum(p.numel() for p in net.parameters()))
        opt = _make_optimizer([p for p in net.parameters() if p.requires_grad], o)
        plateau = None
        if sched and sched['kind'] == 'plateau':
            plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode='min', factor=sched['factor'], patience=sched['patience'], min_lr=sched['min_lr'],
                threshold=1e-4, threshold_mode='abs')
        if v['select'] == 'val_loss':
            tr_idx, va_idx = _split_val(ytr, v['val_fraction'], seed)
        else:
            tr_idx, va_idx = np.arange(n), None
        Xt = torch.from_numpy(np.ascontiguousarray(Xtr[tr_idx]))
        yt_np = ytr[tr_idx]
        yt = torch.from_numpy(yt_np.astype(np.float32 if binary_mse else np.int64))
        if va_idx is not None:
            Xv = torch.from_numpy(np.ascontiguousarray(Xtr[va_idx])).to(device)
            yv = torch.from_numpy(ytr[va_idx].astype(np.float32 if binary_mse else np.int64)).to(device)
        reg_w = [mod.weight for mod in net.modules() if isinstance(mod, (nn.Conv1d, nn.Linear))] if l2 else []

        def loss_of(out, y):
            loss = nn.functional.mse_loss(torch.sigmoid(out[:, 0]), y) if binary_mse else \
                nn.functional.cross_entropy(out, y)
            if l2:                           # Keras l2(reg): reg * sum(w^2) on every Conv1D / Dense kernel
                loss = loss + l2 * sum((w ** 2).sum() for w in reg_w)
            return loss

        nt = len(tr_idx)
        bs = min(batch, nt)
        best, best_state, ep_times = float('inf'), None, []
        for ep in range(epochs):
            if sched and sched['kind'] == 'cyclic':       # G19 cyclic_lr(10, 0.002, 0.0001)
                k = sched['n']
                lr = sched['low'] + ((k - 1) - ep % k) / (k - 1) * (sched['high'] - sched['low'])
                for g in opt.param_groups:
                    g['lr'] = lr
            t0 = time.perf_counter()
            net.train()
            order = rng.permutation(nt)
            batches = [order[i:i + bs] for i in range(0, nt, bs)]
            if len(batches) > 1 and len(batches[-1]) == 1:   # batch norm cannot train on one sample
                batches[-2] = np.concatenate(batches[-2:])
                batches.pop()
            tot = 0.0
            for bi, b in enumerate(batches):
                bt = torch.from_numpy(b)
                xb, yb = Xt[bt].to(device), yt[bt].to(device)
                opt.zero_grad()
                loss = loss_of(net(xb), yb)
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(b)
                el = time.perf_counter() - t0
                progress(member=m, epoch=ep, batches_done=bi + 1, batches_per_epoch=len(batches),
                         epoch_seconds_so_far=el)
                if per_batch_deadline and time.perf_counter() > deadline:
                    # crash check: the box ended inside an epoch; seconds per epoch from the batches done
                    info['epochs_run'].append(ep)
                    info['batches_done_in_last_epoch'] = bi + 1
                    info['batches_per_epoch'] = len(batches)
                    est = el * len(batches) / (bi + 1)
                    info['sec_per_epoch_members'].append(float(np.mean(ep_times + [est])) if ep_times else est)
                    info['sec_per_epoch_from_partial_epoch'] = not ep_times
                    info['members_finished'] = m
                    raise TimeBox(info)
            train_loss = tot / nt
            if va_idx is not None:
                net.eval()
                with torch.no_grad():
                    vl = 0.0             # in training-size batches: a 4096 chunk of a 10,000-step series needs tens of GB
                    for i in range(0, len(va_idx), bs):
                        vl += float(loss_of(net(Xv[i:i + bs]), yv[i:i + bs]).item()) * len(yv[i:i + bs])
                    monitor = vl / len(va_idx)
            else:
                monitor = train_loss
            if plateau is not None:
                plateau.step(train_loss)                    # aeon / K18 monitor the training loss
            if v['select'] == 'last' or monitor < best:
                best = monitor
                best_state = {kk: t.detach().cpu().clone() for kk, t in net.state_dict().items()}
            ep_times.append(time.perf_counter() - t0)
            progress(member=m, epochs_done=ep + 1, sec_per_epoch_mean=float(np.mean(ep_times)), force=True)
            if time.perf_counter() > deadline:
                info['epochs_run'].append(ep + 1)
                info['sec_per_epoch_members'].append(float(np.mean(ep_times)))
                info['members_finished'] = m
                raise TimeBox(info)
        if best_state is not None:
            net.load_state_dict(best_state)
        info['epochs_run'].append(len(ep_times))
        info['sec_per_epoch_members'].append(float(np.mean(ep_times)) if ep_times else None)
        tp = time.perf_counter()
        probs.append(_predict_net(net, Xte, binary_mse, device, bs=bs))   # Keras predicts in batches too
        info['predict_seconds'] = info.get('predict_seconds', 0.0) + time.perf_counter() - tp
        del net, opt
    info['sec_per_epoch'] = float(np.sum([s for s in info['sec_per_epoch_members'] if s]))
    p = np.mean(probs, 0)
    if not np.isfinite(p).all():           # NaN outputs would score as "every sample is class 0"
        raise FloatingPointError(f'network predictions contain NaN or inf after {info["epochs_run"]} epochs')
    return p, info


def fit_kirby_dnn(Xtr, ytr, Xte, n_classes, epochs, deadline=None):
    """KIRBy's DNNClassifier on the flattened grid; epochs counted from its
    ReduceLROnPlateau.step calls (one per epoch). With a deadline (crash
    check), training stops at the first epoch end past it."""
    import torch
    sys.path.insert(0, str(ROOT / 'src'))
    from kirby.models.dnn import DNNClassifier
    counter = {'n': 0}
    orig = torch.optim.lr_scheduler.ReduceLROnPlateau.step
    t_fit = time.perf_counter()

    def counting_step(self, *a, **k):
        counter['n'] += 1
        el = time.perf_counter() - t_fit
        progress(epochs_done=counter['n'], sec_per_epoch_mean=el / counter['n'], force=True)
        if deadline is not None and time.perf_counter() > deadline:
            raise TimeBox(dict(epochs_run=[counter['n']], sec_per_epoch=el / counter['n'],
                               selection='kirby_80_20_holdout_patience_20', validation_fraction=0.2))
        return orig(self, *a, **k)
    torch.optim.lr_scheduler.ReduceLROnPlateau.step = counting_step
    try:
        kw = {} if epochs is None else dict(epochs=epochs)
        clf = DNNClassifier(**kw)
        t = time.perf_counter()
        clf.fit(Xtr.reshape(len(Xtr), -1), ytr)
        fit_s = time.perf_counter() - t
        # src/kirby/models/dnn.py predicts with CPU tensors but leaves the network on the GPU
        # after fit; move it to the CPU here (src/ is not edited by f41).
        clf.model_ = clf.model_.cpu()
    finally:
        torch.optim.lr_scheduler.ReduceLROnPlateau.step = orig
    t = time.perf_counter()
    proba = _align_proba(clf.predict_proba(Xte.reshape(len(Xte), -1)), clf.classes_, n_classes)
    pred_s = time.perf_counter() - t
    return proba, fit_s, pred_s, dict(epochs_run=[counter['n']],
                                      sec_per_epoch=fit_s / max(counter['n'], 1),
                                      selection='kirby_80_20_holdout_patience_20', validation_fraction=0.2)


# ═══════════════════════════ interval models (aeon 1.3.0, patched) ═══════════════════════════

_CLAMP = re.compile(r'(<\s*)3(:\s*\n\s*self\._min_interval_length(?:\[i\])?\s*=\s*)3')


def _rebuild(func, g, edit=None):
    """Recompile a method from its source in globals g, after an optional edit."""
    src = textwrap.dedent(inspect.getsource(func))
    if edit is not None:
        src2, k = edit(src)
        if k != 1:
            raise RuntimeError(f'aeon source changed: patch for {func.__qualname__} matched {k} times')
        src = src2
    ns = {}
    exec(compile(src, f'<patched {func.__qualname__}>', 'exec'), g, ns)
    return ns[func.__name__]


_PATCHED = {}


def _interval_classes():
    """TSF and STSF whose minimum interval may go below aeon's floor of 3, and
    R-STSF whose base trees are an input."""
    if _PATCHED:
        return _PATCHED
    from aeon.base._estimators.interval_based import base_interval_forest as bif
    from aeon.transformations.collection.interval_based import _random_intervals as ri
    from aeon.transformations.collection.interval_based import _supervised_intervals as si
    from aeon.classification.interval_based import (TimeSeriesForestClassifier, SupervisedTimeSeriesForest, RSTSF)
    from aeon.classification.interval_based import _rstsf as rs
    unclamp = lambda s: _CLAMP.subn(r'\g<1>1\g<2>1', s)     # floor 3 -> floor 1

    class RandomIntervalsAnyMin(ri.RandomIntervals):
        pass
    RandomIntervalsAnyMin._fit_setup = _rebuild(ri.RandomIntervals._fit_setup, ri.__dict__, unclamp)

    class SupervisedIntervalsAnyMin(si.SupervisedIntervals):
        pass
    SupervisedIntervalsAnyMin._fit_setup = _rebuild(si.SupervisedIntervals._fit_setup, si.__dict__, unclamp)

    g = dict(bif.__dict__)
    g['RandomIntervals'] = RandomIntervalsAnyMin
    g['SupervisedIntervals'] = SupervisedIntervalsAnyMin
    fit_forest = _rebuild(bif.BaseIntervalForest._fit_forest, g, unclamp)
    fit_estimator = _rebuild(bif.BaseIntervalForest._fit_estimator, g)

    class TSFAnyMin(TimeSeriesForestClassifier):
        _fit_forest = fit_forest
        _fit_estimator = fit_estimator

    class STSFAnyMin(SupervisedTimeSeriesForest):
        _fit_forest = fit_forest
        _fit_estimator = fit_estimator

    def base_edit(s):
        return re.subn(r'ExtraTreesClassifier\(\s*n_estimators=self\.n_estimators,(\s*criterion="entropy",'
                       r'\s*class_weight="balanced",\s*)max_features="sqrt",',
                       r'self._base_trees_class()(n_estimators=self.n_estimators,\1max_features=self.base_max_features,',
                       s)

    class RSTSFBase(RSTSF):
        def __init__(self, n_estimators=200, n_intervals=50, min_interval_length=3,
                     random_state=None, n_jobs=1, base_trees='extra', base_max_features='sqrt'):
            self.base_trees = base_trees
            self.base_max_features = base_max_features
            super().__init__(n_estimators=n_estimators, n_intervals=n_intervals,
                             min_interval_length=min_interval_length,
                             random_state=random_state, n_jobs=n_jobs)

        def _base_trees_class(self):
            from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
            return ExtraTreesClassifier if self.base_trees == 'extra' else RandomForestClassifier
    RSTSFBase._fit = _rebuild(RSTSF._fit, rs.__dict__, base_edit)
    _PATCHED.update(TSF=TSFAnyMin, STSF=STSFAnyMin, RSTSF=RSTSFBase)
    return _PATCHED


def make_interval(model, v, trees_override):
    from aeon.classification.interval_based import (
        RandomIntervalSpectralEnsembleClassifier, CanonicalIntervalForestClassifier, DrCIFClassifier,
        QUANTClassifier, TimeSeriesForestClassifier, SupervisedTimeSeriesForest)
    from sklearn.ensemble import ExtraTreesClassifier
    P = _interval_classes()
    trees = trees_override or v.get('trees') or v.get('trees (extra trees)')
    kw = dict(random_state=SEED, n_jobs=NCPU)
    if model == 'TSF':
        cls = P['TSF'] if v['min interval'] < 3 else TimeSeriesForestClassifier
        return cls(n_estimators=trees, min_interval_length=v['min interval'], **kw)
    if model == 'RISE':
        return RandomIntervalSpectralEnsembleClassifier(n_estimators=trees, min_interval_length=v['min interval'], **kw)
    if model == 'STSF':
        cls = P['STSF'] if v['min interval'] < 3 else SupervisedTimeSeriesForest
        return cls(n_estimators=trees, min_interval_length=v['min interval'], **kw)
    if model == 'R-STSF':
        kind, mf = v['base trees']
        return P['RSTSF'](n_estimators=trees, n_intervals=50, base_trees=kind, base_max_features=mf, **kw)
    if model == 'CIF':
        mi = v['max interval']
        return CanonicalIntervalForestClassifier(n_estimators=trees, max_interval_length=mi, **kw)
    if model == 'DrCIF':
        return DrCIFClassifier(n_estimators=trees, **kw)
    if model == 'QUANT':
        et = ExtraTreesClassifier(n_estimators=trees, max_features=v['features per split'], criterion='entropy',
                                  random_state=SEED, n_jobs=NCPU)
        return QUANTClassifier(interval_depth=v['interval depth'], quantile_divisor=v['quantile divisor'],
                               estimator=et, random_state=SEED)
    raise ValueError(model)


# ═══════════════════════════ transformations + random forest ═══════════════════════════

def tsf_set(X):
    """Mean, standard deviation (ddof 0) and least-squares slope of every
    channel over the whole series, its halves and its quarters."""
    n, c, T = X.shape
    bounds = [(0, T)] + [(i * T // 2, (i + 1) * T // 2) for i in range(2)] + \
        [(i * T // 4, (i + 1) * T // 4) for i in range(4)]
    feats = []
    for a, b in bounds:
        seg = X[:, :, a:max(b, a + 1)].astype(np.float64)
        t = np.arange(seg.shape[2], dtype=np.float64)
        tc = t - t.mean()
        denom = (tc ** 2).sum()
        slope = (seg * tc).sum(-1) / denom if denom > 0 else np.zeros(seg.shape[:2])
        feats += [seg.mean(-1), seg.std(-1), slope]
    return np.concatenate(feats, 1)


def _sig_levels(paths, depth):
    """Truncated signature (levels 1..depth, words in C order, as esig) of
    piecewise-linear paths (n, L, d), by Chen's identity over the increments."""
    n, L, d = paths.shape
    S = [np.zeros((n,) + (d,) * k) for k in range(1, depth + 1)]
    inc = np.diff(paths, axis=1)

    def outer(a, b):                  # (n, d^i) x (n, d^j) -> (n, d^(i+j))
        ia, ib = a.ndim - 1, b.ndim - 1
        return a.reshape(a.shape + (1,) * ib) * b.reshape((n,) + (1,) * ia + b.shape[1:])
    for t in range(L - 1):
        dx = inc[:, t]
        E = [dx]                                  # exp(dx): E_k = dx^(x)k / k!
        for k in range(2, depth + 1):
            E.append(outer(E[-1], dx) / k)
        new = []
        for k in range(1, depth + 1):            # (S (x) exp(dx))_k = S_k + E_k + sum_i S_i (x) E_(k-i)
            acc = S[k - 1] + E[k - 1]
            for i in range(1, k):
                acc = acc + outer(S[i - 1], E[k - i - 1])
            new.append(acc)
        S = new
    return np.concatenate([x.reshape(n, -1) for x in S], 1)


def signatures_numpy(X, depth=4, window_depth=3):
    """aeon SignatureTransformer defaults: augmentations basepoint then
    addtime; dyadic windows of depth 3 (1 + 2 + 4 + 8 windows, grouped by
    depth as aeon orders them); signature depth 4 without the level-0 term."""
    n, c, T = X.shape
    data = np.concatenate([np.zeros((n, c, 1)), X.astype(np.float64)], 2)               # basepoint
    L = data.shape[2]
    data = np.concatenate([np.broadcast_to(np.linspace(0, 1, L), (n, 1, L)), data], 1)  # addtime
    data = np.swapaxes(data, 1, 2)
    if window_depth > int(np.floor(np.log2(L))):
        raise ValueError(f'dyadic depth {window_depth} too high for length {L} (aeon raises the same)')
    by_depth = [[] for _ in range(window_depth + 1)]

    def dyadic(length, off, dep):
        by_depth[dep].append((int(off), int(off + length)))
        if dep < window_depth:
            dyadic(length / 2, off, dep + 1)
            dyadic(length / 2, off + length / 2, dep + 1)
    dyadic(float(L), 0.0, 0)
    width = data.shape[2]
    out = []
    for group in by_depth:
        for a, b in group:
            seg = data[:, a:b]
            if seg.shape[1] < 2:
                out.append(np.zeros((n, sum(width ** k for k in range(1, depth + 1)))))
            else:
                out.append(_sig_levels(seg, depth))
    return np.concatenate(out, 1)


def make_transform(kind, v, args):
    """Return (fit_transform(Xtr, ytr) -> Ftr, transform(Xte) -> Fte, backend note)."""
    ncpu = NCPU
    if kind == 'tsf_set':
        return (lambda X, y: tsf_set(X)), tsf_set, 'numpy'
    if kind == 'quant':
        from aeon.transformations.collection.interval_based import QUANTTransformer
        t = QUANTTransformer()
    elif kind == 'catch22':
        from aeon.transformations.collection.feature_based import Catch22
        t = Catch22(n_jobs=NCPU)
    elif kind == 'tsfresh_all':
        from aeon.transformations.collection.feature_based import TSFresh
        t = TSFresh(default_fc_parameters='comprehensive', n_jobs=ncpu, disable_progressbar=True)
    elif kind == 'tsfresh_selected':
        from aeon.transformations.collection.feature_based import TSFreshRelevant
        t = TSFreshRelevant(default_fc_parameters=args.tsfresh_selected_features, n_jobs=ncpu,
                            disable_progressbar=True)
    elif kind == 'signatures':
        try:
            import esig  # noqa: F401
            from aeon.transformations.collection.signature_based import SignatureTransformer
            t = SignatureTransformer()
        except ImportError:
            return (lambda X, y: signatures_numpy(X)), signatures_numpy, 'numpy port of aeon SignatureTransformer (esig missing)'
    else:
        raise ValueError(kind)
    return (lambda X, y: t.fit_transform(X.astype(np.float64), y)), (lambda X: t.transform(X.astype(np.float64))), \
        f'aeon {type(t).__name__}'


def _clean(F):
    F = np.asarray(F, dtype=np.float64)
    F[~np.isfinite(F)] = np.nan
    return F


# ═══════════════════════════ one fit (inside the worker) ═══════════════════════════

_DATA = {}


def _get_data(name):
    if name not in _DATA:
        px, py, ps = cache_paths(name)
        _DATA[name] = (retry(np.load, px, mmap_mode='r'), retry(np.load, py), retry(np.load, ps))
    return _DATA[name]


def _get_split(name):
    """The published split: (training indices, test indices)."""
    it = _get_data(name)[2]
    return np.flatnonzero(it), np.flatnonzero(~it)


def _device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def run_one(task, args):
    """One (dataset, model, configuration) on the published split. Returns the result line."""
    import torch
    ds, model, cfg = task['dataset'], task['model'], task['config']
    if task.get('box'):                      # --job-hours: this fit's share of the job's remaining time
        args.max_seconds_per_fit = task['box']
    spec = MODELS[model]
    v = resolve(model, cfg)
    name = cache_name(ds, args)
    X, y, _ = _get_data(name)
    tr, te = _get_split(name)
    n_classes = int(y.max()) + 1
    Xtr, ytr = np.ascontiguousarray(X[tr]), y[tr]
    Xte, yte = np.ascontiguousarray(X[te]), y[te]
    crash = bool(getattr(args, 'crash_check', False))
    fam = spec['family']
    if crash:
        box = CRASH_BOX_NETWORK_S if fam in ('network', 'kirby_dnn') else CRASH_BOX_OTHER_S
    else:
        box = args.max_seconds_per_fit
    r = dict(n_train=int(len(tr)), n_test=int(len(te)), n_classes=n_classes, shape=list(X.shape),
             time_box_s=box, device=str(_device()), torch_threads=torch.get_num_threads())
    progress(stage='fit_start', n_train=int(len(tr)), fit_start_t=_now(), force=True)
    t_start = time.perf_counter()
    if fam == 'network':
        epochs = SMOKE_EPOCHS if args.smoke else v['epochs']
        r['epochs_set'] = epochs
        try:
            proba, info = fit_network(v, Xtr, ytr, Xte, n_classes, epochs, t_start + box, _device(),
                                      per_batch_deadline=crash)
        except TimeBox as tb:
            r.update(tb.info)
            r['sec_per_epoch'] = float(np.sum([s for s in tb.info['sec_per_epoch_members'] if s]) /
                                       max(len(tb.info['sec_per_epoch_members']), 1))
            r.update(status='exceeded_time_box', fit_seconds=time.perf_counter() - t_start)
            return r
        pred_s = info.pop('predict_seconds')
        fit_s = time.perf_counter() - t_start - pred_s
        r.update(info)
    elif fam == 'kirby_dnn':
        os.environ.setdefault('KIRBY_DNN_DEVICE', str(_device()))
        try:
            proba, fit_s, pred_s, info = fit_kirby_dnn(Xtr, ytr, Xte, n_classes, SMOKE_EPOCHS if args.smoke else None,
                                                       deadline=(t_start + box) if crash else None)
        except TimeBox as tb:
            r.update(tb.info)
            r.update(status='exceeded_time_box', fit_seconds=time.perf_counter() - t_start)
            return r
        r.update(info)
    elif fam == 'interval':
        clf = make_interval(model, v, SMOKE_TREES if args.smoke else None)
        r['estimator'] = type(clf).__name__
        r['trees_total'] = int(SMOKE_TREES if args.smoke else (v.get('trees') or v.get('trees (extra trees)')))
        progress(trees_total=r['trees_total'], force=True)
        _count_sklearn_trees()
        if hasattr(clf, '_fit_estimator'):          # aeon interval forests: one call per tree (threads)
            orig_fe, cnt = clf._fit_estimator, {'n': 0}

            def counted_fe(*a, **k):
                out = orig_fe(*a, **k)
                cnt['n'] += 1
                if cnt['n'] == 1:
                    progress(first_tree_t=_now(), force=True)
                progress(trees_done=cnt['n'], last_tree_t=_now())
                return out
            clf._fit_estimator = counted_fe
        t = time.perf_counter()
        clf.fit(Xtr.astype(np.float64), ytr)
        fit_s = time.perf_counter() - t
        if hasattr(clf, '_fit_estimator') and '_fit_estimator' in clf.__dict__:
            del clf._fit_estimator
        t = time.perf_counter()
        proba = _align_proba(clf.predict_proba(Xte.astype(np.float64)), clf.classes_, n_classes)
        pred_s = time.perf_counter() - t
    elif fam == 'transform':
        from sklearn.ensemble import RandomForestClassifier
        _count_sklearn_trees()
        if crash:                                   # seconds per series on the first training series
            k = min(CRASH_TRANSFORM_PROBE_SERIES, len(ytr))
            fit_p, _, _ = make_transform(v['transform'], v, args)
            tp = time.perf_counter()
            Fp = fit_p(Xtr[:k], ytr[:k])
            r['probe_series'] = k
            r['probe_seconds'] = time.perf_counter() - tp
            r['probe_features'] = int(np.shape(Fp)[1])
            progress(probe_series=k, probe_seconds=r['probe_seconds'], probe_features=r['probe_features'], force=True)
            need = len(ytr) * r['probe_features'] * 8 / 1024 ** 3      # the float64 feature matrix alone
            if args.rss_limit_gb is not None and need > args.rss_limit_gb:
                r.update(status='needs_more_memory', feature_matrix_gb=round(need, 2),
                         note=f"the training feature matrix alone is {len(ytr)} series x {r['probe_features']} "
                              f"features x 8 bytes = {need:.1f} GB")
                return r
        fit_tf, tf, backend = make_transform(v['transform'], v, args)
        r['transform_backend'] = backend
        t = time.perf_counter()
        progress(stage='transform_train', force=True)
        Ftr = _clean(fit_tf(Xtr, ytr))
        r['transform_fit_seconds'] = time.perf_counter() - t
        r['n_features'] = int(Ftr.shape[1])
        if Ftr.shape[1] == 0:            # tsfresh FRESH selection can keep none; no substitute is fitted
            raise ValueError(f"{v['transform']}: the transformation returned 0 features for "
                             f"{len(ytr)} training series, so the random forest has nothing to fit")
        progress(stage='forest', transform_fit_seconds=r['transform_fit_seconds'], n_features=r['n_features'],
                 trees_total=SMOKE_TREES if args.smoke else 100, forest_start_t=_now(),
                 force=True)
        rf = RandomForestClassifier(n_estimators=SMOKE_TREES if args.smoke else 100, max_features='sqrt',
                                    random_state=SEED, n_jobs=NCPU)
        t2 = time.perf_counter()
        rf.fit(Ftr, ytr)
        r['forest_fit_seconds'] = time.perf_counter() - t2
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        Fte = _clean(tf(Xte))
        proba = _align_proba(rf.predict_proba(Fte), rf.classes_, n_classes)
        pred_s = time.perf_counter() - t
    else:
        raise ValueError(fam)
    r.update(fit_seconds=fit_s, predict_seconds=pred_s, scores=classification_scores(yte, proba, n_classes))
    r['status'] = 'exceeded_time_box' if fit_s > box else 'ok'
    return r


def worker_loop(conn, args):
    while True:
        task = conn.recv()
        if task is None:
            return
        _progress_start(task.get('progress'))
        try:
            r = run_one(task, args)
            progress(stage='finished', force=True)
        except Exception as e:  # noqa: BLE001  written to the line, never hidden
            r = dict(status='error', error=f'{type(e).__name__}: {str(e)[:500]}',
                     traceback=traceback.format_exc()[-2000:])
        conn.send(_jsonable(r))


def _mac_stop_reason():
    """On macOS: a reason to stop the run, or None. Stops if free space on the internal
    disk (/System/Volumes/Data) is below MAC_DISK_STOP_GB, or if memory_pressure's
    system-wide memory free percentage is below MAC_MEMFREE_STOP_PCT."""
    if sys.platform != 'darwin':
        return None
    import shutil
    import subprocess
    free_gb = shutil.disk_usage('/System/Volumes/Data').free / 1024 ** 3
    if free_gb < MAC_DISK_STOP_GB:
        return f'internal disk free {free_gb:.1f} GB below {MAC_DISK_STOP_GB} GB; run stopped'
    out = subprocess.run(['memory_pressure'], capture_output=True, text=True).stdout
    m = re.search(r'System-wide memory free percentage: ([0-9.]+)%', out)
    if m and float(m.group(1)) < MAC_MEMFREE_STOP_PCT:
        return f'system-wide memory free {m.group(1)}% below {MAC_MEMFREE_STOP_PCT}%; run stopped'
    return None


class SwapStop(Exception):
    pass


class Worker:
    """One spawned process that runs fits. While a fit runs, the parent polls
    the resident memory of the worker and all its children (joblib, tsfresh
    pools) every 0.2 s, keeps the peak, and kills the whole tree if it passes
    rss_limit_gb or if _mac_stop_reason() gives a reason (disk or memory free too low)."""

    def __init__(self, args, rss_limit_gb=None):
        self.args = args
        self.p = None
        self.rss_limit_gb = rss_limit_gb

    def start(self):
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.p = ctx.Process(target=worker_loop, args=(child, self.args), daemon=False)
        self.p.start()

    def _tree_rss_gb(self):
        import psutil
        try:
            pr = psutil.Process(self.p.pid)
            procs = [pr] + pr.children(recursive=True)
        except psutil.Error:
            return 0.0
        tot = 0
        for q in procs:
            try:
                tot += q.memory_info().rss
            except psutil.Error:
                pass
        return tot / 1024 ** 3

    def _kill_tree(self):
        import psutil
        try:
            pr = psutil.Process(self.p.pid)
            kids = pr.children(recursive=True)
        except psutil.Error:
            kids = []
        for q in kids:
            try:
                q.kill()
            except psutil.Error:
                pass
        self.p.kill()
        self.p.join()
        psutil.wait_procs(kids, timeout=10)
        self.p = None

    def run(self, task, timeout):
        if self.p is None or not self.p.is_alive():
            self.start()
        self.conn.send(task)
        t0, peak, last_swap = time.perf_counter(), 0.0, 0.0
        reason = None
        while True:
            if self.conn.poll(0.1):
                try:
                    r = self.conn.recv()
                    r['peak_rss_gb'] = round(max(peak, self._tree_rss_gb()), 3)
                    return r
                except EOFError:
                    reason = 'died'
                    break
            if not self.p.is_alive():
                reason = 'died'
                break
            peak = max(peak, self._tree_rss_gb())
            if self.rss_limit_gb is not None and peak > self.rss_limit_gb:
                reason = 'memory'
                break
            if time.perf_counter() - last_swap > 5:
                last_swap = time.perf_counter()
                why = _mac_stop_reason()
                if why:
                    self._kill_tree()
                    raise SwapStop(why)
            if time.perf_counter() - t0 > timeout:
                reason = 'timeout'
                break
        code = self.p.exitcode
        el = time.perf_counter() - t0
        if self.p.is_alive():
            self._kill_tree()
        else:
            self.p.join()
            self.p = None
        if reason == 'memory':
            return dict(status='needs_more_memory', peak_rss_gb=round(peak, 3), killed_after_s=el,
                        rss_limit_gb=self.rss_limit_gb)
        if reason == 'timeout':
            return dict(status='killed_at_time_box', killed_after_s=el, peak_rss_gb=round(peak, 3))
        return dict(status='error', error=f'worker exited (code {code}), probably out of memory',
                    peak_rss_gb=round(peak, 3), killed_after_s=el)

    def stop(self):
        if self.p is not None and self.p.is_alive():
            self.conn.send(None)
            self.p.join(30)
            if self.p.is_alive():
                self._kill_tree()


# ═══════════════════════════ dry run ═══════════════════════════

def _timing():
    rows = {}
    for line in retry(TIMING.read_text).splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get('dataset') == 'lsst':
                rows[d['model']] = d
    return rows


def _measured_seconds(model, v, M):
    """Seconds per fit at LSST's measured 3,940 training samples, or None.
    Networks: measured seconds per epoch (at the batch size the timing script
    used) x epochs x networks in ensemble. Interval models: measured seconds
    per fit at aeon's 200 trees x trees / 200."""
    def ep(name):
        d = M.get(name) or {}
        s = d.get('sec_per_epoch')
        return s / d.get('networks_in_ensemble', 1) if s else None
    fam = MODELS[model]['family']
    if fam == 'kirby_dnn':
        s = ep('DNN, flattened')
        return s * 200 if s else None, 'upper bound: 200 epochs, no early stop'
    if fam == 'network':
        arch = v['arch']
        name = {'mlp': 'MLP (Wang 2017), flattened', 'fcn': 'FCN', 'resnet': 'ResNet',
                'inception': 'Inception, one network', 'lite': 'LITE, one network'}.get(arch)
        if arch == 'gohr':
            name = {1: 'Gohr ResNet, depth 1', 10: 'Gohr ResNet, depth 10'}.get(v['depth'])
        if arch == 'rnn':
            name = f"{'LSTM' if v['cell'] == 'lstm' else 'GRU'}, {v['cells']} cells"
        if arch == 'tst':
            name = {128: 'Transformer, width 128', 64: 'Transformer, width 64'}.get(v['width (d_model)'])
        s = ep(name) if name else None
        if s is None:
            return None, 'not measured'
        return s * v['epochs'] * v.get('networks in ensemble', 1), ''
    if fam == 'interval':
        d = M.get(model) or {}
        s = d.get('sec_per_fit')
        if not s:
            return None, 'not measured'
        return s * v['trees'] / 200, ''
    return None, 'not measured'


def split_counts(ds, args):
    """(training series, test series) of the published split, read without the
    series themselves; None where it waits on an input."""
    if is_speck(ds):
        if args.speck_n_train is None or args.speck_n_test is None:
            return None
        return args.speck_n_train, args.speck_n_test
    if ds == 'lsst':
        it = np.load(str(DATA_ROOT / 'benchmarks_protocol/lsst/lsst.npz'), allow_pickle=True)['is_train']
        return int(np.sum(it)), int(np.sum(~np.asarray(it).astype(bool)))
    if ds == 'crop':
        base = DATA_ROOT / 'benchmarks_protocol/ucr_crop/raw/Crop'
        n = [sum(1 for ln in open(base / f) if ln.strip()) for f in ('Crop_TRAIN.txt', 'Crop_TEST.txt')]
        return n[0], n[1]
    if ds == 'robo6':
        import pandas as pd
        sp = pd.read_csv(DATA_ROOT / 'benchmarks_protocol/robo6/arrays/meta.csv')['split'].astype(str)
        return int((sp == 'train').sum()), int((sp == 'test').sum())
    raise ValueError(ds)


PUBLISHED_COUNTS = dict(lsst=(2459, 2466), crop=(7200, 16800), robo6=(5676, 1404))


def dry_run(args):
    M = _timing()
    print('One row = one dataset. Series in its published split (no validation set is published for any).')
    print(f"{'dataset':8} {'train':>9} {'test':>9}  published train / test")
    for ds in args.datasets:
        c = split_counts(ds, args)
        pub = PUBLISHED_COUNTS.get(ds)
        pubs = f'{pub[0]:,} / {pub[1]:,}' if pub else 'set by --speck-n-train / --speck-n-test'
        if c is None:
            print(f'{ds:8} {"waits on --speck-n-train / --speck-n-test":>20}  {pubs}')
        else:
            print(f'{ds:8} {c[0]:>9,} {c[1]:>9,}  {pubs}')
    print()
    n_train = PUBLISHED_COUNTS['lsst'][0]
    scale = n_train / 3940
    size_note = f'LSST published training set = {n_train:,} series; seconds scaled linearly from 3,940'
    print('One row = one dataset and one model. Configurations = fits (one per configuration, published split).')
    print("Hours = sum over that model's configurations of the measured LSST seconds (" + size_note + ').')
    print('Hours are LSST only; other datasets: not measured.\n')
    hdr = f"{'dataset':8} {'model':38} {'cross':>6} {'one_at':>6} {'hours cross':>13} {'hours one_at':>14}  note"
    print(hdr)
    print('-' * len(hdr))
    totals = {}
    for ds in args.datasets:
        for model in args.models:
            spec = MODELS[model]
            row = [ds, model]
            hours, notes = {}, set()
            for mode in ('cross', 'one_at_a_time'):
                cfgs = expand(spec['rows'], mode)
                row.append(len(cfgs))
                totals.setdefault((ds, mode), 0)
                totals[(ds, mode)] += len(cfgs)
                if ds != 'lsst':
                    hours[mode] = None
                    continue
                tot, missing = 0.0, 0
                for cfg in cfgs:
                    s, note = _measured_seconds(model, resolve(model, cfg), M)
                    if s is None:
                        missing += 1
                        notes.add(note)
                    else:
                        tot += s * scale
                        if note:
                            notes.add(note)
                hours[mode] = (tot / 3600, missing, len(cfgs))

            def fmt(h):
                if h is None:
                    return 'not measured'
                t, miss, n = h
                if miss == n:
                    return 'not measured'
                return f'{t:.3f}' + (f' ({miss} n.m.)' if miss else '')
            print(f'{ds:8} {model:38} {row[2]:>6} {row[3]:>6} {fmt(hours["cross"]):>13} '
                  f'{fmt(hours["one_at_a_time"]):>14}  {"; ".join(sorted(notes))}')
    print()
    for ds in args.datasets:
        print(f'{ds}: {totals[(ds, "cross")]} configurations under cross, '
              f'{totals[(ds, "one_at_a_time")]} under one_at_a_time')
    print('"(k n.m.)" = k configurations of that model had no measurement and are not in the hours.')


# ═══════════════════════════ crash check ═══════════════════════════

def _read_progress(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def crash_estimate(model, v, r):
    """(seconds per epoch or per fit text, share of trees text, estimated full-fit hours, note).
    Full fit = training only, at the configuration's own epochs / trees."""
    fam = MODELS[model]['family']
    st, pg = r.get('status'), r.get('progress') or {}
    if fam in ('network', 'kirby_dnn'):
        epochs = v.get('epochs') if fam == 'network' else 200
        members = v.get('networks in ensemble', 1)
        spm = r.get('sec_per_epoch_members') or []
        if spm and spm[0]:
            spe = float(np.mean([x for x in spm if x]))
        elif fam == 'kirby_dnn' and r.get('sec_per_epoch'):
            spe = r['sec_per_epoch']
        elif pg.get('batches_done'):
            spe = pg['epoch_seconds_so_far'] * pg['batches_per_epoch'] / pg['batches_done']
        elif pg.get('sec_per_epoch_mean'):
            spe = pg['sec_per_epoch_mean']
        else:
            return 'not measured', '', None, 'no batch finished before the stop'
        if st == 'ok' and fam == 'network':
            return f'{spe:.3g} s/epoch', '', r['fit_seconds'] / 3600, 'fit finished inside the box'
        note = 'upper bound: 200 epochs, no early stop' if fam == 'kirby_dnn' else ''
        if r.get('sec_per_epoch_from_partial_epoch'):
            note = (note + '; ' if note else '') + \
                f"s/epoch from {r['batches_done_in_last_epoch']} of {r['batches_per_epoch']} batches of epoch 1"
        if st == 'ok':
            return f'{spe:.3g} s/epoch', '', r['fit_seconds'] / 3600, 'fit finished inside the box (early stop)'
        return f'{spe:.3g} s/epoch', '', spe * epochs * members / 3600, note
    if st == 'ok':
        return f"{r['fit_seconds']:.3g} s/fit", '', r['fit_seconds'] / 3600, 'fit finished inside the box'
    if fam == 'interval':
        N = int(v.get('trees') or v.get('trees (extra trees)'))
        done = pg.get('trees_done') or pg.get('sklearn_trees_done') or 0
        first = pg.get('first_tree_t', pg.get('sklearn_first_tree_t'))
        last = pg.get('last_tree_t', pg.get('sklearn_last_tree_t'))
        start = pg.get('fit_start_t', 0.0)
        share = f'{done} of {N} trees'
        if done >= 2 and last > first:
            est = last + (N - done) * (last - first) / (done - 1) - start
            return f'{est:.3g} s/fit (est.)', share, est / 3600, 'from tree completion times'
        return 'not measured', share, None, f'fewer than 2 trees finished in {r.get("time_box_s")} s'
    if fam == 'transform':
        n_tr = r.get('n_train') or pg.get('n_train')
        if pg.get('stage') == 'forest' or 'transform_fit_seconds' in pg:
            tfs = pg['transform_fit_seconds']
            done = pg.get('sklearn_trees_done') or 0
            share = f'{done} of 100 trees'
            if done >= 2 and pg['sklearn_last_tree_t'] > pg['sklearn_first_tree_t']:
                f0, l0 = pg['sklearn_first_tree_t'], pg['sklearn_last_tree_t']
                forest = l0 + (100 - done) * (l0 - f0) / (done - 1) - pg['forest_start_t']
                return f'{tfs + forest:.3g} s/fit (est.)', share, (tfs + forest) / 3600, \
                    f'transform of the training set {tfs:.0f} s, measured'
            return 'not measured', share, None, f'transform of the training set {tfs:.0f} s; forest not measured'
        if pg.get('probe_seconds'):
            k = pg['probe_series']
            est = pg['probe_seconds'] / k * n_tr
            return f'{pg["probe_seconds"] / k:.3g} s/series', 'transform not finished', est / 3600, \
                f'transform of the training set only, from {k} series; forest not measured'
        return 'not measured', 'transform not finished', None, \
            f'{CRASH_TRANSFORM_PROBE_SERIES} series not transformed in {r.get("time_box_s")} s'
    return 'not measured', '', None, ''


def crash_result_word(r):
    return {'ok': 'ran', 'exceeded_time_box': 'slow', 'killed_at_time_box': 'slow', 'error': 'failed',
            'needs_more_memory': 'needs more memory than --rss-limit-gb', 'waiting_on_input': 'waiting on input'
            }.get(r.get('status'), r.get('status'))


def _cfg_label(model, cfg):
    base = expand(MODELS[model]['rows'], 'one_at_a_time')[0]
    diff = [f'{k} = {x}' for k, x in cfg.items() if base.get(k) != x]
    if not cfg:
        return 'only configuration'
    return '; '.join(diff) if diff else 'base (first-listed option of every row)'


def write_crash_table(jsonl, md, rss_limit):
    lines = []
    for line in retry(jsonl.read_text).splitlines():
        try:
            lines.append(json.loads(line))
        except ValueError:
            pass
    last = OrderedDict()
    for d in lines:
        last[(d['dataset'], d['model'], d['config_id'])] = d
    out = [f'# Crash check, per-series models, {time.strftime("%Y-%m-%d")}', '',
           'Normal settings, whole dataset, published train/test split. Networks stopped '
           f'after {CRASH_BOX_NETWORK_S} s of training; interval models and transformations after '
           f'{CRASH_BOX_OTHER_S} s of fitting. Memory limit {rss_limit} GB resident (worker and its child '
           'processes summed). ran = fit finished inside the box; slow = still fitting at the end of the box; '
           'failed = error. Estimated hours = training only, at the configuration\'s own epochs or trees.', '',
           'One row = one dataset and one configuration under --combine one_at_a_time.', '',
           '| dataset | model | configuration | result | peak RSS (GB) | seconds per epoch or fit | trees built in the box | estimated full-fit hours | note |',
           '|---|---|---|---|---|---|---|---|---|']
    for (ds, model, cid), d in last.items():
        cfg = json.loads(cid)
        v = d.get('values') or {}
        if d.get('status') in ('error', 'waiting_on_input'):
            rate, share, hrs = '', '', None
            note = (d.get('error') or d.get('waiting_on') or '').replace('|', '/').replace('\n', ' ')[:300]
        elif d.get('status') == 'needs_more_memory':
            rate, share, hrs = '', '', None
            note = d.get('note') or f'stopped at {d.get("killed_after_s", 0):.0f} s'
        else:
            rate, share, hrs, note = crash_estimate(model, v, d)
        hs = 'not measured' if hrs is None else (f'{hrs:.3g}')
        rss = d.get('peak_rss_gb')
        out.append(f'| {ds} | {model} | {_cfg_label(model, cfg)} | {crash_result_word(d)} | '
                   f'{"" if rss is None else f"{rss:.2f}"} | {rate} | {share} | {hs} | {note} |')
    retry(md.write_text, '\n'.join(out) + '\n')


def crash_check(args, versions):
    date = time.strftime('%Y-%m-%d')
    # one file per dataset list, so concurrent server jobs on different datasets never share a file
    stem = f'crash_check_{date}_' + '_'.join(args.datasets)
    jsonl = OUT / f'{stem}.jsonl'
    md = OUT / f'{stem}.md'
    done = set()
    if retry(jsonl.exists):
        for line in retry(jsonl.read_text).splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get('status') not in ('error', 'waiting_on_input') and d.get('split'):
                done.add((d['dataset'], d['model'], d['config_id'], d['split']))
    print(f'crash check: writing {jsonl} and {md}; {len(done)} configurations already checked', flush=True)
    worker = Worker(args, rss_limit_gb=args.rss_limit_gb)
    tmpdir = os.environ.get('TMPDIR') or str(OUT)
    try:
        for ds in args.datasets:
            print(f'== {ds}: preparing cache', flush=True)
            prepare_dataset(ds, args)
            for model in args.models:
                for cfg in expand(MODELS[model]['rows'], 'one_at_a_time'):
                    cid = config_id(cfg)
                    if (ds, model, cid, split_id(ds, args)) in done:
                        continue
                    v = resolve(model, cfg)
                    fam = MODELS[model]['family']
                    box = CRASH_BOX_NETWORK_S if fam in ('network', 'kirby_dnn') else CRASH_BOX_OTHER_S
                    base = dict(dataset=ds, model=model, family=fam, config=cfg, config_id=cid,
                                values={k: x for k, x in v.items()}, split=split_id(ds, args), seed=SEED,
                                crash_check=True, host=socket.gethostname(), versions=versions,
                                time=time.strftime('%Y-%m-%d %H:%M:%S'))
                    wait = _waiting(model, args)
                    if wait:
                        r = dict(status='waiting_on_input', waiting_on=wait)
                    else:
                        ppath = os.path.join(tmpdir, f'grid_progress_{os.getpid()}.json')
                        if os.path.exists(ppath):
                            os.remove(ppath)
                        task = dict(dataset=ds, model=model, config=cfg, progress=ppath)
                        # networks stop themselves at the box; others are killed 30 s after it
                        r = worker.run(task, box + (240 if fam in ('network', 'kirby_dnn') else 30))
                        r['progress'] = _read_progress(ppath)
                        if r.get('status') == 'killed_at_time_box':
                            r.setdefault('time_box_s', box)
                            r.setdefault('n_train', r['progress'].get('n_train'))
                    base.update(r)
                    append_line(jsonl, base)
                    rate, share, hrs, note = crash_estimate(model, v, base) \
                        if base['status'] not in ('error', 'waiting_on_input', 'needs_more_memory') else ('', '', None, '')
                    print(f"{ds} | {model} | {_cfg_label(model, cfg)} | {crash_result_word(base)} | "
                          f"rss {base.get('peak_rss_gb')} GB | {rate} {share} | est h "
                          f"{'n.m.' if hrs is None else f'{hrs:.3g}'} "
                          f"{('| ' + base.get('error', '')[:200]) if base['status'] == 'error' else ''}", flush=True)
                    write_crash_table(jsonl, md, args.rss_limit_gb)
    finally:
        worker.stop()
    write_crash_table(jsonl, md, args.rss_limit_gb)
    print('done', md, flush=True)


# ═══════════════════════════ main ═══════════════════════════

def read_done(path):
    done = set()
    if not retry(path.exists):
        return done
    for line in retry(path.read_text).splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get('status') in ('ok', 'exceeded_time_box', 'killed_at_time_box') and d.get('split'):
            done.add((d['dataset'], d['model'], d['config_id'], d['split']))
    return done


def append_line(path, d):
    def _w():
        with open(path, 'a') as f:
            f.write(json.dumps(_jsonable(d)) + '\n')
    retry(_w)


def _waiting(model, args):
    if MODELS[model]['fixed'].get('transform') == 'tsfresh_selected' and args.tsfresh_selected_features is None:
        return 'needs --tsfresh-selected-features (efficient: bake off redux README; comprehensive: as "tsfresh all")'
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--combine', choices=['cross', 'one_at_a_time'])
    ap.add_argument('--folds', type=int, help='removed: every dataset is scored once on its published '
                    'train/test split (her decision 2026-12-03); giving --folds is an error')
    ap.add_argument('--speck-n-train', type=int,
                    help='Speck training pairs per round count; no default. Candidates: '
                         + '; '.join(SPECK_SIZE_CANDIDATES))
    ap.add_argument('--speck-n-test', type=int,
                    help='Speck test pairs per round count; no default (both candidates above give 10**6)')
    ap.add_argument('--max-seconds-per-fit', type=float, help=argparse.SUPPRESS)   # smoke only; see --job-hours
    ap.add_argument('--parts', type=int, default=1,
                    help='split this run into N jobs: each job runs every N-th configuration (default 1 = all)')
    ap.add_argument('--part', type=int, default=0, help='which of the --parts this job runs, 0 to N-1')
    ap.add_argument('--job-hours', type=float,
                    help='the whole job finishes within this many hours: every fit is stopped at the time left '
                         'divided by the fits left (her decision 2026-12-04: no per-fit limit, a budget per job)')
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS), metavar='MODEL')
    ap.add_argument('--tsfresh-selected-features', choices=['efficient', 'comprehensive'])
    ap.add_argument('--smoke', action='store_true',
                    help=f'LSST, {SMOKE_N} random series with their published train/test labels, '
                         f'{SMOKE_EPOCHS} epoch, {SMOKE_TREES} trees')
    ap.add_argument('--crash-check', action='store_true',
                    help=f'every configuration under one_at_a_time on every --datasets at full size, published '
                         f'train/test split, networks stopped after {CRASH_BOX_NETWORK_S} s of training and the others after '
                         f'{CRASH_BOX_OTHER_S} s; writes {OUT}/crash_check_<date>.md (needs --rss-limit-gb)')
    ap.add_argument('--rss-limit-gb', type=float,
                    help='crash check: a fit whose worker (and children) passes this resident memory is stopped '
                         'and written as needing more memory')
    ap.add_argument('--out-name', help='output file name in the output folder (default '
                    'scores_published_split.jsonl); give each concurrent job its own name')
    ap.add_argument('--dry-run', action='store_true',
                    help='print configurations per dataset and model under both --combine values, and LSST hours')
    args = ap.parse_args()
    if args.folds is not None:
        ap.error('--folds is removed: every dataset is scored once on its published train/test split '
                 '(LSST is_train, Crop_TRAIN/Crop_TEST, RoBo6 meta.csv split, Speck --speck-n-train/--speck-n-test)')
    if args.dry_run:
        dry_run(args)
        return

    def check_speck():
        if any(is_speck(d) for d in args.datasets) and (args.speck_n_train is None or args.speck_n_test is None):
            ap.error('Speck needs --speck-n-train and --speck-n-test; no default. Candidates: '
                     + '; '.join(SPECK_SIZE_CANDIDATES))
    if args.crash_check:
        check_speck()
        if args.rss_limit_gb is None:
            ap.error('--crash-check needs --rss-limit-gb (the machine\'s memory for one fit)')
        OUT.mkdir(parents=True, exist_ok=True)
        import aeon
        import torch
        try:
            crash_check(args, dict(aeon=aeon.__version__, torch=torch.__version__, python=sys.version.split()[0],
                                   gpu=gpu_name()))
        except SwapStop as e:
            print('STOPPED:', e, flush=True)
            sys.exit(3)
        return
    if args.combine is None:
        ap.error('--combine is required (cross or one_at_a_time); it has no default')
    if args.smoke:
        # --datasets given: a SMOKE_N-series slice of each; otherwise LSST only
        given = any(a.startswith('--datasets') for a in sys.argv)
        args.datasets = [d + '_smoke' for d in (args.datasets if given else ['lsst'])]
        if args.max_seconds_per_fit is None:
            args.max_seconds_per_fit = SMOKE_BOX
    check_speck()
    if not 0 <= args.part < args.parts:
        ap.error('--part must be 0 to --parts - 1')
    if args.job_hours is None and not args.smoke:
        ap.error('--job-hours is required (the whole job finishes within this many hours)')
    if args.job_hours is not None:
        args.max_seconds_per_fit = args.job_hours * 3600   # replaced fit by fit below

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / (args.out_name or (f'smoke_{time.strftime("%Y%m%d_%H%M%S")}.jsonl' if args.smoke else
                                   'scores_published_split.jsonl'))
    if not args.smoke and out.name.startswith(('smoke_', 'crash_check_')):
        ap.error('a scoring run cannot write to a smoke_ or crash_check_ file')
    done = read_done(out)
    print(f'writing {out}; {len(done)} lines already finished', flush=True)
    worker = Worker(args, rss_limit_gb=args.rss_limit_gb)  # --rss-limit-gb also applies to --smoke and scoring runs
    timeout = args.max_seconds_per_fit + KILL_GRACE_S
    import aeon
    import torch
    versions = dict(aeon=aeon.__version__, torch=torch.__version__, python=sys.version.split()[0], gpu=gpu_name())
    t_job = time.time()
    deadline = t_job + args.job_hours * 3600 - JOB_MARGIN_S if args.job_hours is not None else None
    try:
        sids = {}
        for ds in args.datasets:
            print(f'== {ds}: preparing cache', flush=True)
            prepare_dataset(ds, args)
            sids[ds] = split_id(ds, args)
            it = retry(np.load, cache_paths(cache_name(ds, args))[2])
            print(f'   published split: {int(it.sum()):,} training series, {int((~it).sum()):,} test series',
                  flush=True)
        allcfg = [(ds, model, cfg) for ds in args.datasets for model in args.models
                  for cfg in expand(MODELS[model]['rows'], args.combine)]
        # --parts: this job runs every --parts-th configuration, starting at --part
        mine = {(d, m, config_id(c)) for i, (d, m, c) in enumerate(allcfg) if i % args.parts == args.part}
        pending = [(ds, model, cfg) for ds, model, cfg in allcfg if (ds, model, config_id(cfg)) in mine
                   and (ds, model, config_id(cfg), sids[ds]) not in done and not _waiting(model, args)]
        n_left = len(pending)
        if deadline is not None:
            print(f'{n_left} fits to run within {args.job_hours} hours; each fit gets the time left divided by '
                  f'the fits left', flush=True)
        for ds in args.datasets:
            sid = sids[ds]
            for model in args.models:
                cfgs = expand(MODELS[model]['rows'], args.combine)
                for cfg in cfgs:
                    cid = config_id(cfg)
                    v = resolve(model, cfg)
                    key = (ds, model, cid, sid)
                    if key in done or (ds, model, cid) not in mine:
                        continue
                    base = dict(dataset=ds, model=model, family=MODELS[model]['family'], config=cfg,
                                config_id=cid, values={k: x for k, x in v.items()}, split=sid,
                                combine_when_run=args.combine, seed=SEED,
                                smoke=bool(args.smoke), host=socket.gethostname(), versions=versions,
                                time=time.strftime('%Y-%m-%d %H:%M:%S'))
                    wait = _waiting(model, args)
                    if wait:
                        r = dict(status='waiting_on_input', waiting_on=wait)
                    else:
                        task = dict(dataset=ds, model=model, config=cfg)
                        if deadline is not None:
                            # this fit's share of the job's remaining time; fast fits leave theirs to later fits
                            task['box'] = max((deadline - time.time()) / max(n_left, 1), 1.0)
                            timeout = task['box'] + KILL_GRACE_S
                            base['time_box_s'] = task['box']
                        n_left -= 1
                        try:
                            r = worker.run(task, timeout)
                        except SwapStop as e:
                            print('STOPPED:', e, flush=True)
                            sys.exit(3)
                    base.update(r)
                    append_line(out, base)
                    sc = base.get('scores') or {}
                    print(f"{ds} | {model} | {cid} | {base['status']} | train {base.get('n_train')} "
                          f"test {base.get('n_test')} | fit "
                          f"{base.get('fit_seconds') or 0:.1f} s | acc {sc.get('accuracy')} "
                          f"{('| ' + base.get('error', '')[:160]) if base['status'] == 'error' else ''}",
                          flush=True)
    finally:
        worker.stop()
    print('done', out, flush=True)


if __name__ == '__main__':
    main()
