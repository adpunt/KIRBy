"""Preserve the UCR Crop archive split alongside KIRBy's per-series folds."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from itertools import islice
import os
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZipFile

if TYPE_CHECKING:
    import numpy as np


ARC_GRID = Path('/data/stat-ecr/scat9264/grid_data')

# SHA-256 of Crop_TRAIN.txt followed by Crop_TEST.txt, including file order.
ARCHIVE_DIGEST = '0c15bf29580ddf38bbb1bf5bd2ce4b271f40df259228c30e37b44341ef0808bc'
TRAIN_DIGEST = 'e44b927ecca6a7a1e830da3e10cd7f2c92e9de83555ef1e91affcbf5ab551293'
RESAMPLE_DIGEST = '1a0bec9f78a4dedd23e5685aaaefc2ed78b01f0060fdfc3f07a2192d0beda09f'
MULTIROCKET_DIGEST = '46f69110dd2aea09bc3c45241d7fac4e86c1f0f8e28589442a14d013fb800fcc'
FILES = (('Crop_TRAIN.txt', 7200), ('Crop_TEST.txt', 16800))
N_CLASSES = 24
N_STEPS = 46
TRAIN_SPLIT = 'archive_train_unique_sequence'
GROUPED_SPLITS = ('unique_sequence', TRAIN_SPLIT)
VALIDATION_SPLITS = ('individual', *GROUPED_SPLITS)


@dataclass(frozen=True, eq=False)
class Crop:
    X: np.ndarray
    X_source: np.ndarray
    y: np.ndarray
    original: np.ndarray
    ids: np.ndarray
    train: np.ndarray
    groups: np.ndarray
    digest: str


def _read_part(base, name, count):
    import numpy as np

    content = (base / name).read_bytes()
    values = np.loadtxt(BytesIO(content))
    if values.shape != (count, N_STEPS + 1) or not np.isfinite(values).all():
        raise ValueError(f'{name} needs {count} labels and 46 finite observations per sample')
    labels, counts = np.unique(values[:, 0], return_counts=True)
    if not np.array_equal(labels, np.arange(1, N_CLASSES + 1)) or np.any(counts != count // N_CLASSES):
        raise ValueError(f'{name} has different class labels or sample counts')
    return content, values, [f'{name}:{i}' for i in range(1, count + 1)]


def arc_paths(env):
    """Resolve the same training archive for an ARC fit and its independent verification."""
    grid = Path(env.get('GRID_DATA_ROOT') or ARC_GRID)
    return grid, Path(env.get('KIRBY_BENCHMARKS_DIR') or grid / 'benchmarks_protocol')


def load_training() -> Crop:
    """Validate the released training samples without opening the archive test file."""
    import numpy as np
    from kirby.datasets import per_series

    root = arc_paths(os.environ)[1] if os.environ.get('SLURM_CLUSTER_NAME') == 'arc' else per_series._root()
    base = root / 'ucr_crop' / 'raw' / 'Crop'
    content, values, ids = _read_part(base, *FILES[0])
    if hashlib.sha256(content).hexdigest() != TRAIN_DIGEST:
        raise ValueError('The UCR Crop training file or its sample order changed')
    original = values[:, 0].astype(np.int64)
    source = np.ascontiguousarray(values[:, 1:, None])
    _, groups = np.unique(source[:, :, 0], axis=0, return_inverse=True)
    return Crop(source.astype(np.float32), source, original - 1, original, np.asarray(ids),
                np.ones(len(ids), dtype=bool), groups.reshape(-1), TRAIN_DIGEST)


def load_for_split(split):
    return load_training() if split == TRAIN_SPLIT else load()


def load() -> Crop:
    """Check every observation and label before attaching the archive membership."""
    import numpy as np
    from kirby.datasets import per_series

    base = per_series._root() / 'ucr_crop' / 'raw' / 'Crop'
    digest = hashlib.sha256()
    parts = []
    ids = []
    for name, count in FILES:
        content, a, sample_ids = _read_part(base, name, count)
        digest.update(content)
        parts.append(a)
        ids.extend(sample_ids)
    if digest.hexdigest() != ARCHIVE_DIGEST:
        raise ValueError('The UCR Crop archive changed. Check both files and sample order')

    archive = np.vstack(parts)
    original = archive[:, 0].astype(np.int64)
    source = np.ascontiguousarray(archive[:, 1:, None])
    train = np.arange(len(archive)) < FILES[0][1]
    data = per_series.load_ucr_crop()
    X, y = data['reps']['raw'], data['labels']
    if (X.dtype != np.float32 or not np.array_equal(X, source.astype(np.float32))
            or data['input_kind'] != 'per_series' or data['task_type'] != 'classification'):
        raise ValueError('KIRBy Crop input differs from the archive after the float32 cast')
    if (data['class_names'] != [str(i) for i in range(1, N_CLASSES + 1)]
            or y.dtype.kind not in 'iu' or not np.array_equal(y, original - 1)):
        raise ValueError('KIRBy Crop class order or sample labels differ from the archive')
    if not np.array_equal(data['groups'], np.arange(len(y))):
        raise ValueError('KIRBy Crop no longer supplies one group per sample')

    # Use the original 46 values alone. Source positions and labels never define a repeat.
    _, groups = np.unique(source[:, :, 0], axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    shared = np.intersect1d(groups[train], groups[~train])
    if len(shared) != 1205 or np.isin(groups[~train], shared).sum() != 2753:
        raise ValueError('Exact Crop duplicates differ from the verified archive')
    return Crop(X, source, y, original, np.asarray(ids), train, groups, digest.hexdigest())


def _check_indices(data, number, train, test):
    import numpy as np

    all_ids = np.arange(len(data.y))
    joined = np.concatenate((train, test))
    if (train.shape != (7200,) or test.shape != (16800,)
            or not np.array_equal(np.sort(joined), all_ids)
            or not np.all(np.bincount(data.y[train], minlength=N_CLASSES) == 300)
            or not np.all(np.bincount(data.y[test], minlength=N_CLASSES) == 700)
            or (number == 0 and not np.array_equal(joined, all_ids))):
        raise ValueError(f'Unexpected membership or class counts for Crop resample {number}')


def published_indices(data, path, resamples):
    """Check the authors' Java indices and retain the exact order in each file."""
    import numpy as np

    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != RESAMPLE_DIGEST:
        raise ValueError('Crop requires the original JavaResampleIndices.zip')
    with ZipFile(BytesIO(content)) as archive:
        for number in resamples:
            if type(number) is not int or number not in range(30):
                raise ValueError('Crop resample must be an integer from 0 to 29')
            prefix = f'JavaResampleIndices/Crop/resample{number}Indices_'
            train, test = (np.loadtxt(BytesIO(archive.read(prefix + part + '.txt')), dtype=np.int64)
                           for part in ('TRAIN', 'TEST'))
            _check_indices(data, number, train, test)
            yield train, test


def multirocket_indices(folder):
    """Return both original index files, including the unused -1 entries for iteration 0."""
    import numpy as np

    base = Path(folder) / 'data/indices109'
    content = [(base / f'Crop_INDICES_{part}.txt').read_bytes() for part in ('TRAIN', 'TEST')]
    if hashlib.sha256(b''.join(content)).hexdigest() != MULTIROCKET_DIGEST:
        raise ValueError('The original MultiRocket Crop indices changed')
    train, test = (np.loadtxt(BytesIO(raw), dtype=np.int64) for raw in content)
    if (train.shape != (30, 7200) or test.shape != (30, 16800)
            or not np.all(train[0] == -1) or not np.all(test[0] == -1)):
        raise ValueError('Unexpected MultiRocket Crop index format')
    return train, test


def validate_split(split, params):
    """Keep the archive, published resamples and KIRBy folds separate."""
    if not isinstance(params, dict):
        raise ValueError('Supply the Crop partition settings as a dictionary')
    if split == 'archive':
        if params:
            raise ValueError('The Crop archive has fixed training and test samples')
        return
    if split in ('bakeoff', 'multirocket'):
        if (params.keys() != {'resample'} or type(params['resample']) is not int
                or params['resample'] not in range(1, 30)):
            raise ValueError('Crop resamples must be 1 through 29. Use archive for resample 0')
        return
    if split not in VALIDATION_SPLITS:
        raise ValueError(f'Unknown Crop split {split!r}')
    if params.keys() != {'fold', 'n_folds', 'split_seed'} or any(type(v) is not int for v in params.values()):
        raise ValueError('Supply integer fold, n_folds and split_seed for KIRBy Crop folds')
    # StratifiedGroupKFold cannot split every class into more folds than samples.
    available = FILES[0][1] if split == TRAIN_SPLIT else sum(n for _, n in FILES)
    if not 2 <= params['n_folds'] <= available // N_CLASSES:
        raise ValueError(f'KIRBy Crop needs at least two folds and has {available // N_CLASSES:,} samples per class')
    if not 0 <= params['fold'] < params['n_folds'] or not 0 <= params['split_seed'] < 2**32:
        raise ValueError('Check the Crop fold index and unsigned 32-bit split_seed')


def indices(data, split, params):
    """Use source order on published splits and sorted indices on KIRBy folds."""
    import numpy as np

    validate_split(split, params)
    if split != TRAIN_SPLIT and getattr(data, 'digest', None) == TRAIN_DIGEST:
        raise ValueError('This Crop split needs the full archive')
    if split == 'archive':
        return np.flatnonzero(data.train), np.flatnonzero(~data.train)
    if split == 'multirocket':
        root = Path(os.environ.get('KIRBY_CROP_SOURCES', ''))
        if not root.is_absolute() or not (root / 'MultiRocket').is_dir():
            raise FileNotFoundError('Set KIRBY_CROP_SOURCES to the absolute parent of MultiRocket')
        number = params['resample']
        training, held_out = multirocket_indices(root / 'MultiRocket')
        train = training[number]
        _check_indices(data, number, train, held_out[number])
        # main_ucr.py keeps training order and obtains test IDs from the sorted complement.
        return train, np.setdiff1d(np.arange(len(data.y)), train, assume_unique=True)
    if split == 'bakeoff':
        path = Path(os.environ.get('KIRBY_CROP_RESAMPLES', ''))
        if not path.is_absolute() or not path.is_file():
            raise FileNotFoundError('Set KIRBY_CROP_RESAMPLES to the absolute path of JavaResampleIndices.zip')
        pair, = published_indices(data, path, [params['resample']])
        return pair
    from kirby.find_best_hybrid import _make_cv_splitter

    # The evidence reader may have loaded the full archive for other comparisons.
    # Restrict the labels and groups before stratifying, then recover source indices.
    if split == TRAIN_SPLIT:
        eligible = np.flatnonzero(data.train)
        x, labels, groups = data.X[eligible], data.y[eligible], data.groups[eligible]
    else:
        eligible = np.arange(len(data.y))
        x, labels = data.X, data.y
        groups = eligible if split == 'individual' else data.groups
    if len(np.unique(groups)) < params['n_folds']:
        raise ValueError('Fewer distinct Crop groups than requested folds')
    splitter, grouped = _make_cv_splitter(groups, params['n_folds'], params['split_seed'],
                                         task_type='classification', input_kind='per_series')
    if not grouped:
        raise ValueError('Expected group-aware KIRBy Crop folds')
    train, test = next(islice(splitter.split(x, labels, groups), params['fold'], None))
    if (not np.array_equal(np.sort(np.concatenate((train, test))), np.arange(len(labels)))
            or np.intersect1d(groups[train], groups[test]).size):
        raise ValueError('Incomplete Crop split or a group occurs in training and held-out samples')
    return eligible[np.sort(train)], eligible[np.sort(test)]


def accuracy(y_true, y_pred):
    """Score one integer code per held-out Crop sample in numeric class order."""
    import numpy as np
    from sklearn.metrics import accuracy_score

    labels, predictions = np.asarray(y_true), np.asarray(y_pred)
    if labels.ndim != 1 or not labels.size or labels.shape != predictions.shape:
        raise ValueError('Expected equal non-empty Crop label and prediction vectors')
    for x in (labels, predictions):
        if x.dtype.kind not in 'iu' or np.any((x < 0) | (x >= N_CLASSES)):
            raise ValueError('Crop labels and predictions must be integer codes 0 through 23')
    return float(accuracy_score(labels, predictions))
