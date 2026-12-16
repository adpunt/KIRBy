"""Per-series dataset loaders: one label for each whole time series.

Per-series input is (samples, time steps, features) with one label per sample,
so one sample is one series. Features sit on the LAST axis: a view's width is
`shape[-1]` and selecting features is `view[..., idx]`.

Every per-series array on disk is stored (samples, features, time steps), the
torch channel order, so each loader ends in one reorder. A univariate series
stored 2-D (UCR Crop) gets a feature axis of size 1.

Seven dataset entries, one per task:

    name        samples      view after the reorder     classes  metric
    lsst          4,925      (4 925, 36, 6)                  14  accuracy
    ucr_crop     24,000      (24 000, 46, 1)                 24  accuracy
    beans_bats   10,000      (10 000, 500, 20)               10  accuracy
    robo6         7,080      (7 080, 10 000, 2)               6  accuracy, macro F1
    speck5   11,000,000      (11 000 000, 16, 4)              2  accuracy
    speck6   11,000,000      (11 000 000, 16, 4)              2  accuracy
    speck7   11,000,000      (11 000 000, 16, 4)              2  accuracy

Each loader returns the dict the experiment layer's load_data expects — 'reps'
{view name: array}, 'labels', 'task_type', 'groups' — plus 'input_kind'
('per_series'), 'period' where the dataset has one, and the provenance fields.
One raw view per dataset, named by PER_SERIES_VIEW_NAME; further views are
added later.

Nothing is read at import. Every file is opened inside the loader that needs
it, so importing this module touches no disk.

THE PUBLISHED TRAIN/TEST SPLIT OF EVERY SOURCE IS DROPPED. KIRBy uses its own
group-aware folds, so `is_train` is never returned.

MISSING FEATURE VALUES: none of the five sources has any (0 NaN measured in
LSST, UCR Crop and RoBo6; Speck is generated bits; a BEANS MFCC of a real
waveform cannot be NaN). So no per-series view gets a missing-value rule, and
no per-series view is passed through nan_to_num or an imputer. RoBo6's 60.7%
zeros are empty grid bins and trailing padding, not missing values.

SCALING IS NOT DONE HERE. Each loader returns raw values and records what its
source did in 'source_preprocessing'; the per-fold scaling rule lives
elsewhere. RoBo6's source scaling in particular (a fixed whole-dataset
magnitude mean and SD, and phase hard-coded to 90/90) is replaced by the
per-fold training rule, so it is recorded here and not applied.

CLASS CODING. `class_codes` is the one rule every loader below uses: the
distinct labels are sorted as integers when every label parses as an integer,
otherwise as strings, and coded 0..K-1 in that order. This matters because
LSST's stored labels are strings ('6', '15', '16', ...), where a plain
lexicographic sort would make class '6' code 5, and because the three existing
benchmark scripts each coded their classes differently. Accuracy and macro F1
are the same under any one-to-one coding; per-class numbers are not, so
'class_names' gives the original label of each code.

─────────────────────────────────────────────────────────────────────────────
WHERE EACH DATASET CAME FROM, AND WHAT IS PUBLISHED ON IT

Files are read under <root>, which is KIRBY_BENCHMARKS_DIR, else the data_dir
argument, else $GRID_DATA_ROOT/benchmarks_protocol, else
/Volumes/seagate/benchmarks_protocol.

LSST — <root>/lsst/lsst.npz, 8.56 MB, keys X (4925, 6, 36) float64, y (4925,)
    dtype <U2, is_train. PLAsTiCC light curves as released in the UEA archive
    (LSST_TRAIN.ts, LSST_TEST.ts, also under <root>/lsst/raw/LSST/). Flux
    only: no observation times, no flux errors, no redshift, so index j of one
    passband and index j of another are not the same moment. 6 passbands are
    the features, 36 time steps the sequence. Raw flux, −239,080 to 611,360;
    0 NaN. 14 classes, very uneven (smallest 14 curves, largest 1,554).
    Metric: accuracy. Published accuracies, Middlehurst et al. 2026, "The
    Multiverse of Time Series Machine Learning", arXiv 2603.20352, Tables
    17-18 (also <root>/lsst/source/multiverse/results/multiverse/
    accuracy_mean.csv): FreshPRINCE 0.7028, HC2 0.6740, Catch22 0.6695,
    Arsenal 0.6577, RDST 0.6492, QUANT 0.6452, MRHydra 0.6427, CIF-500
    0.6367, ROCKET 0.6363, DrCIF-500 0.6354, RIST 0.6273, STC 0.6131, TDE
    0.5576, 1NN-DTW 0.5511; majority class 0.3151. So 0.55 to 0.70 accuracy
    is the published band. The same table's networks do badly here
    (H-InceptionTime 0.2068, LITETime-MV 0.3593, both below the majority
    class), so a low network score on LSST matches the published picture.
    Macro F1 is far lower than accuracy because the classes are uneven.

UCR Crop — <root>/ucr_crop/raw/Crop/Crop_TRAIN.txt (7,200 rows) and
    Crop_TEST.txt (16,800 rows), each row one label and 46 numbers. Satellite
    image series of crop pixels, univariate, already normalised by the archive
    (−1.014 to 1.051), 0 NaN, 24 classes with exactly 300 training and 700
    test rows each. UCR Time Series Classification Archive 2018; README.MD
    beside the files says "Missing value: No". Metric: accuracy. Published
    resample-0 accuracies, Middlehurst, Schäfer and Bagnall 2024, "Bake off
    redux", Data Mining and Knowledge Discovery 38:1958-2031, results
    repository time-series-machine-learning/tsc-bakeoff-2024 commit 779ee0c
    (copies under <root>/ucr_crop/bakeoff_779ee0c/): InceptionTime 0.7985,
    DrCIF 0.7799, MultiRocket 0.7796, MR-Hydra 0.7787, QUANT 0.7769, R-STSF
    0.7760, RDST 0.7713, FreshPRINCE 0.7704, MiniROCKET 0.7663, WEASEL-2
    0.7610, ROCKET 0.7569, TSF 0.7545, Hydra 0.7366, 1NN-DTW 0.7105, Catch22
    0.6916. So 0.69 to 0.80 accuracy, against 1/24 = 0.0417 for the majority
    class.

BEANS bats — <root>/beans_bats/calls.csv, and a grid that has to be built from
    5.25 GB of audio first: see kirby.datasets.per_series_beans_bats, which
    holds the fetch step, the grid step and the MFCC settings. 10,000 calls,
    1,000 per emitter, 10 classes. BEANS, Hagiwara et al. 2022, arXiv
    2210.12300; audio from Prat et al. 2017, Scientific Data 4:170143.
    Metric: accuracy. Published test accuracies, BEANS Table 2, bat column:
    logistic regression 0.661, SVM 0.720, decision tree 0.474, gradient
    boosting 0.674, XGBoost 0.692 — the classical models on the 80 MFCC
    summary statistics, the closest published analogue to a KIRBy run. Best
    published overall 0.816. Majority class 0.10. KIRBy's folds are grouped
    by recording while the BEANS split is not, and 977 of the 7,634 groups
    straddle that split, so a score below the published band is expected here.

RoBo6 — <root>/robo6/arrays/mag.npy and phase.npy, each (7 080, 10 000)
    float64, plus meta.csv (split, label, id, part, period). Rocket-body light
    curves, 6 classes, Kyselica et al. 2024, arXiv 2412.00544; the arrays were
    built by the lcdc package from the released per-track files under
    <root>/robo6/raw/. 0 NaN; 60.7% of values are exactly 0.0, which is an
    empty grid bin or trailing padding, never a missing value. Metric:
    accuracy, with macro F1 as the second number the source's table prints.
    Published, from <root>/robo6/clones/RoBo6_Model_Comparison/README.md
    (10 runs each, mean ± SD, on the 1,404 published test curves):
    ALLWORTH 0.559 ± 0.044 accuracy / 0.531 ± 0.024 macro F1, FURFARO 0.628 /
    0.552, YAO 0.672 / 0.601, RESNET20 0.694 / 0.584, ASTROCONFORMER 0.725 /
    0.677. Majority class 0.398. ⛔ No published RoBo6 model reads both
    channels at 10,000 time steps, which is what this view is: ASTROCONFORMER
    and RESNET20 read magnitude only, FURFARO the first 500 magnitude steps,
    YAO magnitude folded into 200 phase bins, and ALLWORTH both channels but
    pooled 8 non-zero steps into one (1,200 steps).

Speck 5, 6 and 7 rounds — no file: every pair is generated by
    kirby.datasets.per_series_speck, a copy of the port of Gohr's generator in
    tests/experiments/benchmarks/b11_speck_published.py, checked against the
    Speck32/64 test vector before any pair is drawn. Gohr, CRYPTO 2019, ePrint
    2019/037. One sample is one ciphertext pair under its own key; 16 bit
    positions are the sequence and the 4 ciphertext words (L0, R0, L1, R1) are
    the features. Two classes, balanced by construction. Metric: accuracy.
    Published, Gohr 2019 Table 2, at 5 / 6 / 7 rounds: his ResNet 0.929 /
    0.788 / 0.616, the full difference distribution table 0.911 / 0.758 /
    0.591; Bacuieti, Batina and Picek 2022 Table 2, one residual block,
    0.927 / 0.783 / 0.608. The number closest to a feature-and-model pipeline
    is Benamira et al. 2021 Table 9: LightGBM on the raw 64 bits at 5 rounds,
    0.7634 (0.923 on their mask-probability features). Nothing is published
    for a tree or a feature set at 6 or 7 rounds, and the signal falls off
    steeply with the round count, so a 7-round score near 0.5 is not
    automatically a fault.
"""

import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = ['PER_SERIES_DATASETS', 'PER_SERIES_INPUT_KIND',
           'PER_SERIES_VIEW_NAME', 'ROBO6_SOURCE_SCALING', 'SPECK_N_TEST',
           'SPECK_N_TRAIN', 'SPECK_ROUND_COUNTS', 'class_codes',
           'load_beans_bats', 'load_lsst', 'load_per_series', 'load_robo6',
           'load_speck', 'load_ucr_crop', 'robo6_id_groups']

# One entry per task: Speck is three entries, one per round count.
PER_SERIES_DATASETS = ['lsst', 'ucr_crop', 'beans_bats', 'robo6',
                       'speck5', 'speck6', 'speck7']

# The code value for this kind of input (find_best_hybrid.INPUT_KIND_PER_SERIES
# holds the same string; it is spelled out here so importing a loader does not
# pull in the search module).
PER_SERIES_INPUT_KIND = 'per_series'

# The name of the one raw view each dataset returns. Further views are added
# later, each under its own name in the same 'reps' dict.
PER_SERIES_VIEW_NAME = 'raw'

# Gohr's sizes, pooled into one dataset for KIRBy's folds: 11,000,000 samples
# per round count. The round count is the training seed and 1000 + the round
# count is the test seed, as b11_speck_published.py's stage_trees draws them.
SPECK_N_TRAIN = 10_000_000
SPECK_N_TEST = 1_000_000
SPECK_ROUND_COUNTS = (5, 6, 7)

# What RoBo6's own code does before training, recorded and NOT applied: the
# magnitude mean and SD are fixed numbers read from raw/mean_std.csv over the
# whole dataset, and the phase mean and SD are hard-coded
# (RoBo6_Model_Comparison/dataset.py lines 18-20 and 36-41). Only non-zero
# values are standardised, so a 0 stays 0. The per-fold training rule replaces
# the fixed numbers, which would otherwise leak across folds.
ROBO6_SOURCE_SCALING = {
    'mag': {'mean': 3.249605641147699, 'std': 0.733620018883441,
            'source': 'raw/mean_std.csv, computed over the whole dataset'},
    'phase': {'mean': 90.0, 'std': 90.0,
              'source': 'hard-coded in RoBo6_Model_Comparison/dataset.py:19'},
    'rule': 'only non-zero values are standardised, so a 0 stays 0',
}

_DEFAULT_ROOT = Path('/Volumes/seagate/benchmarks_protocol')

# Reading 7,080 x 10,000 float64 values as float32 one block of rows at a time,
# instead of casting the whole memory-mapped array at once. 512 rows is 41 MB
# of float64.
_ROBO6_ROW_BLOCK = 512
# Turning 11,000,000 ciphertext pairs into bits one block at a time: a block of
# 10^6 pairs is 64 MB of uint8 before it is written into the float32 view.
_SPECK_ROW_BLOCK = 1_000_000


def _root(data_dir: Optional[str] = None) -> Path:
    """Where the benchmark folders live. Env var > the data_dir argument >
    $GRID_DATA_ROOT/benchmarks_protocol (what the f41 scripts read, so the
    same layout works on the server) > the Seagate default."""
    env = os.environ.get('KIRBY_BENCHMARKS_DIR')
    if env:
        return Path(env)
    if data_dir is not None:
        return Path(data_dir)
    grid_root = os.environ.get('GRID_DATA_ROOT')
    if grid_root:
        return Path(grid_root) / 'benchmarks_protocol'
    return _DEFAULT_ROOT


def _missing(path: Path, how: str) -> FileNotFoundError:
    return FileNotFoundError('%s missing. %s' % (path, how))


def class_codes(labels) -> Tuple[np.ndarray, List[str]]:
    """Code class labels 0..K-1, one rule for every per-series dataset.

    The distinct labels are sorted as integers when every one of them parses
    as an integer, and as strings otherwise. Returns the codes and the
    original label of each code, so per-class numbers can be read back.

    LSST is why this exists: its stored labels are the strings '6', '15',
    '16' and so on, so a plain lexicographic sort would give class '6' the
    code 5. Accuracy and macro F1 are the same under any one-to-one coding.
    """
    raw = np.asarray(labels).ravel()
    if raw.size == 0:
        raise ValueError('no labels')
    distinct = np.unique(raw)
    try:
        order = sorted(distinct, key=lambda v: int(str(v).strip()))
    except (TypeError, ValueError):
        order = sorted(distinct, key=lambda v: str(v))
    code_of = {v: i for i, v in enumerate(order)}
    codes = np.array([code_of[v] for v in raw], dtype=np.int64)
    return codes, [str(v) for v in order]


def _check_groups(groups, n_samples: int, dataset: str) -> np.ndarray:
    """Groups she passes in, checked against the sample count."""
    if groups is None:
        raise ValueError(
            "%s needs groups: its groups are set in that dataset's own intake, "
            "so this loader takes groups as an input with no default. %s is "
            "wired and registered, and is not run until the groups are given. "
            "Pass groups=<one group per sample, %d values>."
            % (dataset, dataset, n_samples))
    g = np.asarray(groups).ravel()
    if g.shape[0] != n_samples:
        raise ValueError('%s: %d groups for %d samples; one group per sample.'
                         % (dataset, g.shape[0], n_samples))
    return g


def _result(name: str, view: np.ndarray, labels: np.ndarray, groups,
            class_names: Sequence[str], domain: str, source: str,
            source_preprocessing: str, period=None) -> dict:
    """The loader dict. 'period' is None for every dataset but RoBo6."""
    if view.shape[0] != labels.shape[0]:
        raise ValueError('%s: view has %d samples, labels %d'
                         % (name, view.shape[0], labels.shape[0]))
    if view.ndim != 3:
        raise ValueError('%s: the view has %d axes, expected 3 (samples, time '
                         'steps, features)' % (name, view.ndim))
    return {
        'reps': {PER_SERIES_VIEW_NAME: view},
        'labels': labels,
        'task_type': 'classification',
        'groups': groups,
        # RoBo6's 'period' is the rotation period of the rocket body, a
        # measured quantity its source uses to fold the curve. Per-series
        # input has no walk-forward split, so this is never a split unit.
        'period': period,
        'input_kind': PER_SERIES_INPUT_KIND,
        'n_classes': int(len(class_names)),
        'class_names': list(class_names),
        'domain': domain,
        'dataset_name': name,
        'source': source,
        'source_preprocessing': source_preprocessing,
    }


# ── LSST ──────────────────────────────────────────────────────────────────

def load_lsst(data_dir: Optional[str] = None) -> dict:
    """PLAsTiCC light curves from the UEA archive: (4 925, 36, 6).

    6 passbands are the features and 36 time steps the sequence. Groups: one
    group per curve, 4,925 of them. The archive's own train/test split is
    dropped.
    """
    path = _root(data_dir) / 'lsst' / 'lsst.npz'
    if not path.exists():
        raise _missing(path, 'It is the UEA LSST archive packed into one npz '
                             '(X, y, is_train); the .ts files it was built '
                             'from are beside it under lsst/raw/LSST/.')
    with np.load(str(path), allow_pickle=True) as d:
        stored = np.asarray(d['X'], dtype=np.float32)
        raw_y = np.asarray(d['y'])
    if stored.ndim != 3:
        raise ValueError('%s: X has %d axes, expected (samples, features, time '
                         'steps)' % (path, stored.ndim))
    # (samples, features, time steps) -> (samples, time steps, features).
    view = np.ascontiguousarray(stored.transpose(0, 2, 1))
    labels, names = class_codes(raw_y)
    groups = np.arange(view.shape[0], dtype=np.int64)
    return _result(
        'lsst', view, labels, groups, names, 'astronomy',
        'UEA archive LSST (PLAsTiCC light curves); published accuracies in '
        'Middlehurst et al. 2026, arXiv 2603.20352, Tables 17-18',
        'none: the source hands the raw flux array straight to each classifier. '
        '0 missing values.')


# ── UCR Crop ──────────────────────────────────────────────────────────────

def load_ucr_crop(groups=None, data_dir: Optional[str] = None) -> dict:
    """UCR Crop: (24 000, 46, 1), univariate, so the feature axis has size 1.

    `groups` defaults to one group per pixel series, which is what LSST and
    Speck in this file already build. The archive files carry no pixel
    coordinate, no field and no tile (one row is a label and 46 time steps, and
    nothing else), so there is nothing on disk that puts two rows in the same
    group, and a singleton group per row is the whole of the grouping the data
    supports. Passing `groups` replaces it.
    """
    import pandas as pd
    base = _root(data_dir) / 'ucr_crop' / 'raw' / 'Crop'
    parts = []
    for fname in ('Crop_TRAIN.txt', 'Crop_TEST.txt'):
        p = base / fname
        if not p.exists():
            raise _missing(p, 'They are the UCR archive files, one row per '
                              'pixel: column 0 the class, columns 1-46 the '
                              'series.')
        parts.append(pd.read_csv(p, sep=r'\s+', header=None).to_numpy())
    a = np.vstack(parts)
    if a.shape[1] != 47:
        raise ValueError('%s: %d numbers per row, expected 47 (1 label and 46 '
                         'time steps)' % (base, a.shape[1]))
    # Univariate, stored 2-D: the feature axis of size 1 goes last, so there is
    # nothing to transpose.
    view = np.ascontiguousarray(a[:, 1:, None].astype(np.float32))
    labels, names = class_codes(a[:, 0].astype(np.int64))
    g = (np.arange(view.shape[0], dtype=np.int64) if groups is None
         else _check_groups(groups, view.shape[0], 'ucr_crop'))
    return _result(
        'ucr_crop', view, labels, g, names, 'agriculture',
        'UCR Time Series Classification Archive 2018, Crop; published '
        'accuracies in Middlehurst, Schafer and Bagnall 2024, Bake off redux, '
        'results repository tsc-bakeoff-2024 commit 779ee0c',
        'none: the bake-off classifiers take the archive series as shipped, '
        'already normalised. 0 missing values.')


# ── BEANS bats ────────────────────────────────────────────────────────────

def load_beans_bats(data_dir: Optional[str] = None,
                    mmap: bool = False) -> dict:
    """BEANS bats: (10 000, 500, 20), 500 MFCC frames x 20 coefficients.

    The grid is the source's own preprocessing before its summary statistics.
    It is not on disk until the audio is fetched and the grid is built; both
    steps, and the MFCC settings, are in
    kirby.datasets.per_series_beans_bats, and this loader raises with the
    command that makes the file.

    Groups: the group_60s column of calls.csv, 7,634 values — calls whose
    recording times are at most 60 s apart. Nothing rebuilds that column, so
    calls.csv is read and never written.
    """
    from kirby.datasets import per_series_beans_bats as bb
    calls = bb.load_calls(data_dir)
    view = np.asarray(bb.load_grid(data_dir, mmap=mmap), dtype=np.float32)
    labels, names = class_codes(calls['label'].to_numpy())
    groups = calls['group_60s'].to_numpy()
    return _result(
        'beans_bats', view, labels, groups, names, 'bioacoustics',
        'BEANS, Hagiwara et al. 2022, arXiv 2210.12300 (bat task); audio from '
        'Prat et al. 2017, Scientific Data 4:170143',
        "the source's own torchaudio MFCC: 20 coefficients, 128 mel bands, "
        'n_fft 0.05 s, hop 0.01 s at 250 kHz, frames past 5 s cut and shorter '
        'calls padded with zero frames to 500. The zero frames are padding, '
        'not missing values. The published StandardScaler is fitted on the 80 '
        'summary statistics, a different object, and is not applied here.')


# ── RoBo6 ─────────────────────────────────────────────────────────────────

def robo6_id_groups(data_dir: Optional[str] = None) -> np.ndarray:
    """The `id` column of RoBo6's meta.csv, one value per sample.

    5,393 distinct values over 7,080 samples. Measured 2026-12-16: no id
    carries two labels, none carries two rotation periods, and none appears in
    both the published train and test split, so this column already reproduces
    the authors' own separation. `load_robo6` reads it when no `groups` is
    given.
    """
    import pandas as pd
    p = _root(data_dir) / 'robo6' / 'arrays' / 'meta.csv'
    if not p.exists():
        raise _missing(p, 'It holds split, label, id, part and period for the '
                          '7,080 curves.')
    return pd.read_csv(p)['id'].to_numpy()


def load_robo6(groups=None, data_dir: Optional[str] = None) -> dict:
    """RoBo6 rocket-body light curves: (7 080, 10 000, 2).

    Magnitude and phase are stacked on the last axis, so the view is built in
    its final order and no 566 MB transpose copy is made. The values are raw:
    the source's own scaling is recorded in ROBO6_SOURCE_SCALING and not
    applied, because the per-fold training rule replaces it.

    `groups` defaults to `robo6_id_groups`, the `id` column of meta.csv: 5,393
    distinct rocket bodies over 7,080 curves, measured 2026-12-16 to carry one
    label and one rotation period each and never to appear in both the
    published train and test split, so that column already reproduces the
    authors' own separation. Passing `groups` replaces it.
    """
    import pandas as pd
    base = _root(data_dir) / 'robo6' / 'arrays'
    meta_p = base / 'meta.csv'
    if not meta_p.exists():
        raise _missing(meta_p, 'It holds split, label, id, part and period for '
                               'the 7,080 curves.')
    meta = pd.read_csv(meta_p)
    channels = []
    for fname in ('mag.npy', 'phase.npy'):
        p = base / fname
        if not p.exists():
            raise _missing(p, 'They are the two (7 080, 10 000) float64 arrays '
                              'the lcdc builder wrote from the released '
                              'per-track files under robo6/raw/.')
        channels.append(np.load(str(p), mmap_mode='r'))
    n, n_steps = channels[0].shape
    if len(meta) != n:
        raise ValueError('%s has %d rows but mag.npy has %d samples'
                         % (meta_p, len(meta), n))
    if channels[1].shape != channels[0].shape:
        raise ValueError('mag.npy is %s and phase.npy is %s; they must match'
                         % (channels[0].shape, channels[1].shape))
    # Written into the final array one block of rows at a time: casting both
    # whole memory-mapped float64 arrays first would hold 1.13 GB at once.
    view = np.empty((n, n_steps, 2), dtype=np.float32)
    for c, arr in enumerate(channels):
        for start in range(0, n, _ROBO6_ROW_BLOCK):
            stop = min(start + _ROBO6_ROW_BLOCK, n)
            view[start:stop, :, c] = arr[start:stop]
    # ⛔ No nan_to_num. RoBo6 has 0 NaN, f41's loader calls it anyway, and on
    # this data it would only hide a load fault.
    labels, names = class_codes(meta['label'].to_numpy())
    g = (meta['id'].to_numpy() if groups is None
         else _check_groups(groups, n, 'robo6'))
    return _result(
        'robo6', view, labels, g, names, 'astronomy',
        'RoBo6, Kyselica et al. 2024, arXiv 2412.00544; arrays built by the '
        'lcdc package from the released per-track files',
        'none applied here. 0 NaN, and 60.7% of values are exactly 0.0 — an '
        'empty grid bin (lcdc track_to_grid) or trailing padding to 10,000 '
        'steps (lcdc ToGrid), never a missing value. The source standardises '
        'only non-zero values, with the numbers in ROBO6_SOURCE_SCALING; the '
        "per-fold training rule replaces them, so this loader's values are "
        'raw.',
        period=meta['period'].to_numpy())


# ── Speck ─────────────────────────────────────────────────────────────────

def load_speck(rounds: int, n_train: int = SPECK_N_TRAIN,
               n_test: int = SPECK_N_TEST) -> dict:
    """Speck32/64 real-or-random pairs at `rounds` rounds: (11 000 000, 16, 4).

    Gohr's sizes, pooled into one dataset for KIRBy's folds: 10^7 pairs drawn
    with seed = the round count, then 10^6 pairs drawn with seed = 1000 + the
    round count. 16 bit positions are the sequence, the 4 ciphertext words
    (L0, R0, L1, R1) are the features. Nothing is read from disk.

    Groups: one group per sample, because each pair carries its own key.

    ⛔ Cost, measured 2026-12-16 (sklearn 1.6.1, one group per sample):
    StratifiedGroupKFold runs at about 0.43 ms per sample, so one call on
    11,000,000 samples takes about 1.3 hours, against about 26 s for
    GroupKFold. The splitter is chosen elsewhere, by the kind of input and the
    task type; this note is here so the time is not read as a hang. The view
    itself is 2.82 GB.

    n_train and n_test are her decided sizes and are arguments only so a
    debugging run can draw fewer pairs; a smaller value is not the dataset.
    """
    from kirby.datasets import per_series_speck as sp
    if rounds not in SPECK_ROUND_COUNTS:
        raise ValueError('Speck is wired at %s rounds, not %r'
                         % (', '.join(str(r) for r in SPECK_ROUND_COUNTS),
                            rounds))
    if not sp.check_testvector():
        raise RuntimeError('the Speck32/64 test vector failed: this port does '
                           'not reproduce the cipher, so no pair it draws can '
                           'be trusted')
    words_train, y_train = sp.make_pairs(n_train, rounds, seed=rounds)
    words_test, y_test = sp.make_pairs(n_test, rounds, seed=1000 + rounds)
    words = [np.concatenate([a, b]) for a, b in zip(words_train, words_test)]
    y = np.concatenate([y_train, y_test])
    n = int(y.shape[0])
    # 4 words x 16 bit positions as the file stores them, reordered to
    # (samples, 16 time steps, 4 features). One block of pairs at a time: the
    # whole bit array would be 704 MB of uint8 on top of the 2.82 GB view.
    view = np.empty((n, 16, 4), dtype=np.float32)
    for start in range(0, n, _SPECK_ROW_BLOCK):
        stop = min(start + _SPECK_ROW_BLOCK, n)
        bits = sp.to_bits([w[start:stop] for w in words]).reshape(-1, 4, 16)
        view[start:stop] = bits.transpose(0, 2, 1)
    labels, names = class_codes(y)
    groups = np.arange(n, dtype=np.int64)
    return _result(
        'speck%d' % rounds, view, labels, groups, names, 'cryptography',
        'Gohr, CRYPTO 2019, ePrint 2019/037 (github.com/agohr/deep_speck); '
        'generated by kirby.datasets.per_series_speck, a copy of the port in '
        'tests/experiments/benchmarks/b11_speck_published.py',
        'none: generated bits, 0 and 1, with 0 missing values. Label 1 means '
        "the two plaintexts differ by 0x0040/0000; label 0 means the second "
        'plaintext is random. The two classes are equally common by '
        'construction.')


# ── one entry point ───────────────────────────────────────────────────────

def load_per_series(name: str, groups=None,
                    data_dir: Optional[str] = None, **kwargs) -> dict:
    """Load one per-series dataset entry by its registered name.

    `groups` is required for ucr_crop and robo6 and ignored for the rest,
    whose groups follow from the data (one group per curve for LSST, one per
    sample for Speck, the group_60s column for BEANS bats).
    """
    if name == 'lsst':
        return load_lsst(data_dir=data_dir, **kwargs)
    if name == 'ucr_crop':
        return load_ucr_crop(groups, data_dir=data_dir, **kwargs)
    if name == 'beans_bats':
        return load_beans_bats(data_dir=data_dir, **kwargs)
    if name == 'robo6':
        return load_robo6(groups, data_dir=data_dir, **kwargs)
    if name.startswith('speck'):
        suffix = name[len('speck'):]
        if suffix.isdigit() and int(suffix) in SPECK_ROUND_COUNTS:
            return load_speck(int(suffix), **kwargs)
    raise ValueError("Unknown per-series dataset '%s'. Available: %s"
                     % (name, PER_SERIES_DATASETS))
