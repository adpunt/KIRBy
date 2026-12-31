"""Released RoBo6 samples in file order for the two single-view comparisons."""
from collections import Counter
import csv
from dataclasses import dataclass, replace
import hashlib
import io
import json
from pathlib import Path

import numpy as np


CLASSES = ('ARIANE 5 R/B', 'ATLAS 5 CENTAUR R/B', 'CZ-3B R/B',
           'DELTA 4 R/B', 'FALCON 9 R/B', 'H-2A R/B')
STEPS = 10_000
# The pack comes from the named channels at c813144 and the manifests at acc63e9.
# The digest includes file order, duplicate occurrences and every value in both channels.
RELEASE_DIGEST = '15371d0c11ddd3c49f5ca55c2cc656b99bbbfcf7ee5553f81aed56b1ad7cba44'
META_DIGEST = '78d3d72cfe43e0fd90456da2554e68b9e26d4fcc847e7aef028e2aafb5f94812'
# Calculated independently from the train.csv and test.csv manifests at acc63e9.
ORDERED_DIGEST = '11569712ba9de6ef2c600747cc5a1d4e19fee2e2bf5659e23cc38e3bef0aed89'
FILES = ('meta.csv', 'mag.npy', 'phase.npy')


def file_hash(path):
    """Return the file's SHA-256 digest on Python 3.10 and later."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h


def data_digest(root):
    """SHA-256 of the three concatenated binary SHA-256 digests in FILES order."""
    combined = hashlib.sha256()
    for name in FILES:
        combined.update(file_hash(Path(root) / name).digest())
    return combined.hexdigest()


@dataclass(frozen=True)
class Data:
    x: np.ndarray | None
    y: np.ndarray
    period: np.ndarray
    groups: np.ndarray
    parts: np.ndarray
    ids: np.ndarray
    train: np.ndarray
    test: np.ndarray
    digest: str
    classes: tuple = CLASSES

    def take(self, indices):
        """Retain source IDs, labels, period and group membership in the supplied order."""
        idx = np.asarray(indices)
        if (idx.ndim != 1 or not idx.size or idx.dtype.kind not in 'iu'
                or np.any(idx < 0) or np.any(idx >= len(self.y))
                or len(np.unique(idx)) != len(idx)):
            raise ValueError('Expected distinct RoBo6 sample indices in range')
        return Data(None if self.x is None else self.x[idx], self.y[idx], self.period[idx], self.groups[idx],
                    self.parts[idx], self.ids[idx], np.flatnonzero(np.isin(idx, self.train)),
                    np.flatnonzero(np.isin(idx, self.test)), self.digest, self.classes)


def ordered_digest(data):
    values = {k: getattr(data, k).tolist()
              for k in ('ids', 'groups', 'parts', 'period', 'train', 'test', 'y')}
    values['classes'] = data.classes
    encoded = json.dumps(values, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _metadata(root, digest):
    payload = (Path(root) / FILES[0]).read_bytes()
    if digest == RELEASE_DIGEST and hashlib.sha256(payload).hexdigest() != META_DIGEST:
        raise ValueError('Unexpected RoBo6 metadata digest')
    with io.StringIO(payload.decode('utf8'), newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['split', 'label', 'id', 'part', 'period']:
            raise ValueError('Unexpected RoBo6 metadata header')
        records = list(reader)
    if not records or any(None in r or None in r.values() for r in records):
        raise ValueError('Incomplete RoBo6 metadata')
    split = np.array([r['split'] for r in records])
    if set(split) != {'train', 'test'}:
        raise ValueError('RoBo6 requires train and test membership for every sample')
    train, test = (np.flatnonzero(split == key) for key in ('train', 'test'))
    labels = np.array([r['label'] for r in records])
    if tuple(np.unique(labels[train])) != CLASSES or not set(labels[test]) <= set(CLASSES):
        raise ValueError('Expected the six released RoBo6 classes in training and known test labels')
    y = np.array([CLASSES.index(label) for label in labels], dtype=np.int64)
    groups = np.array([int(r['id']) for r in records], dtype=np.int64)
    parts = np.array([int(r['part']) for r in records], dtype=np.int64)
    period = np.array([float(r['period']) for r in records], dtype=np.float64)
    if np.any(groups < 0) or np.any(parts < 0) or np.any(~np.isfinite(period) | (period <= 0)):
        raise ValueError('Invalid RoBo6 track, part or period')
    if np.intersect1d(groups[train], groups[test]).size:
        raise ValueError('RoBo6 track shared by training and test')
    occurrences = Counter()
    track = {}
    ids = []
    for s, g, part, target, p in zip(split, groups, parts, y, period):
        if track.setdefault(g, (target, p)) != (target, p):
            raise ValueError(f'Inconsistent RoBo6 labels or periods for track {g}')
        key = (s, g, part)
        ids.append(f'{s}:{g}:{part}:{occurrences[key]}')
        occurrences[key] += 1
    meta = Data(None, y, period, groups, parts, np.array(ids), train, test, digest)
    if digest == RELEASE_DIGEST and ordered_digest(meta) != ORDERED_DIGEST:
        raise ValueError('Unexpected RoBo6 sample order or metadata')
    return meta


def load_metadata(root):
    """Verify the release manifest without loading either measurement array.

    x is None. digest identifies the expected release for checking fold names.
    Only load_data verifies the two measurement files.
    """
    return _metadata(root, RELEASE_DIGEST)


def load_data(root, *, expected_digest=RELEASE_DIGEST):
    """Read the three checked files without scaling or changing float precision.

    Only isolated tests supply a different digest. The default verifies the
    release against the three files whose contents were checked independently.
    """
    root = Path(root)
    digest = data_digest(root)
    if digest != expected_digest:
        raise ValueError(f'RoBo6 data digest differs from the requested input: {digest}')
    meta = _metadata(root, digest)
    x = np.empty((len(meta.y), STEPS, 2), dtype=np.float64)
    for c, name in enumerate(FILES[1:]):
        channel = np.load(root / name, mmap_mode='r', allow_pickle=False)
        if channel.dtype != np.float64 or channel.shape != x.shape[:2]:
            raise ValueError(f'Unexpected RoBo6 shape or dtype in {name}')
        for start in range(0, len(channel), 128):
            block = channel[start:start + 128]
            if not np.isfinite(block).all():
                raise ValueError(f'Nonfinite RoBo6 values in {name}')
            x[start:start + 128, :, c] = block
    return replace(meta, x=x)


def metrics(y_true, y_pred):
    """Score every part once. Keep all six classes even if one is absent."""
    truth, pred = map(np.asarray, (y_true, y_pred))
    n = len(CLASSES)
    if (truth.ndim != 1 or pred.shape != truth.shape or not truth.size
            or any(a.dtype.kind not in 'iu' or np.any(a < 0) or np.any(a >= n)
                   for a in (truth, pred))):
        raise ValueError('Expected aligned RoBo6 labels and predictions in class order')
    predicted = np.bincount(pred.astype(np.int64), minlength=n)
    actual = np.bincount(truth.astype(np.int64), minlength=n)
    correct = np.bincount(pred[truth == pred].astype(np.int64), minlength=n)
    f1 = np.divide(2 * correct, predicted + actual, out=np.zeros(n),
                   where=predicted + actual > 0)
    return dict(accuracy=float(np.mean(truth == pred)), macro_f1=float(f1.mean()),
                f1_per_class=dict(zip(CLASSES, f1.tolist())),
                predicted_class_counts=predicted.tolist())
