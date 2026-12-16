"""Build the pretraining targets in molecule order and reuse them across folds."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from kirby import pretraining_targets as targets


# This controls disk transfers only. It never changes the training batch size.
_ROWS = 4096


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _key(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _molecules(smiles):
    h = hashlib.sha256()
    for s in smiles:
        if s is None:
            h.update(b'-')
        else:
            b = s.encode('utf-8')
            h.update(len(b).to_bytes(8, 'big'))
            h.update(b)
    return h.hexdigest()


def _slices(n):
    for start in range(0, n, _ROWS):
        yield slice(start, min(n, start + _ROWS))


def _chunk(folder, rows):
    return folder / f'{rows.start}-{rows.stop}.npz'


def _compute(smiles, folder, identity, key):
    """Keep complete RDKit batches across a wall timeout."""
    n, width = identity['rows'], len(identity['names'])
    descriptors = identity['objective'] == 'rdkit_descriptors'
    output_bytes = 4 * n * width
    # Count both copies, including the temporary uncompressed NumPy archives.
    required = output_bytes + 65536
    for rows in _slices(n):
        if not _chunk(folder, rows).exists():
            required += (rows.stop - rows.start) * (4 * width + ((width + 7) // 8 if descriptors else 0))
            required += 8192
    if shutil.disk_usage(folder).free < required:
        raise OSError(f'Need {required} free bytes for pretraining targets in {folder}')
    for rows in _slices(n):
        path = _chunk(folder, rows)
        if path.exists():
            continue
        if descriptors:
            values, unparsed, missing = targets._compute_block(smiles[rows], identity['names'])
        else:
            block = targets.functional_group_targets(smiles[rows])
            if block['names'] != identity['names']:
                raise ValueError('RDKit functional groups changed during the build')
            values, unparsed, missing = (block[k] for k in ('values', 'unparsed', 'not_computed'))
        temp = path.with_suffix('.part')
        with temp.open('wb') as f:
            np.savez(f, key=key, start=rows.start, values=values,
                     mask=np.packbits(missing, axis=1) if descriptors else np.empty(0, np.uint8),
                     unparsed=int(unparsed.sum()), missing=int(missing.sum()))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)


def _read(folder, rows, identity, key):
    path = _chunk(folder, rows)
    n, width = rows.stop - rows.start, len(identity['names'])
    descriptors = identity['objective'] == 'rdkit_descriptors'
    with np.load(path, allow_pickle=False) as block:
        values, packed = block['values'], block['mask']
        missing, unparsed = int(block['missing']), int(block['unparsed'])
        if (block['key'].item() != key or int(block['start']) != rows.start
                or values.shape != (n, width) or values.dtype != np.float32
                or not np.isfinite(values).all() or not 0 <= unparsed <= n
                or not unparsed * width <= missing <= n * width
                or packed.dtype != np.uint8
                or packed.shape != ((n, (width + 7) // 8) if descriptors else (0,))):
            raise ValueError(f'Invalid pretraining targets in {path}')
        mask = None
        if descriptors:
            mask = np.unpackbits(packed, axis=1, count=width).view(bool)
            if mask.sum() != missing:
                raise ValueError(f'Invalid missing entries in {path}')
        return values, mask, unparsed, missing


def _statistics(folder, identity, key, training):
    """Follow kirby.pretraining_targets._standardize in two passes.

    Sum each descriptor in molecule order, starting each batch with the running total.
    For one descriptor NumPy uses a pairwise sum.
    One descriptor for 11,000,000 molecules fits in 0.5 GB.
    """
    n, width = identity['rows'], len(identity['names'])
    if width == 1:
        column = np.empty((n, 1), np.float32)
        missing = np.empty((n, 1), bool)
        for rows in _slices(n):
            column[rows], missing[rows], _, _ = _read(folder, rows, identity, key)
        _, mean, spread = targets._standardize(
            column, missing, standardize=identity['standardize'], training_part=training)
        return mean, spread
    counts = np.zeros(width, dtype=np.int64)
    mean = None
    for variance in (False, True):
        total = np.zeros(width, dtype=np.float64)
        for rows in _slices(n):
            values, missing, _, _ = _read(folder, rows, identity, key)
            computed = (~missing) & training[rows, None]
            work = np.empty((len(values) + 1, width), dtype=np.float64)
            work[0] = total
            work[1:] = values
            if variance:
                work[1:] -= mean
                work[1:] **= 2
            else:
                counts += computed.sum(axis=0)
            work[1:][~computed] = 0.
            total = work.sum(axis=0)
        if not variance:
            mean = total / np.maximum(counts, 1)
    spread = np.sqrt(total / np.maximum(counts, 1))
    return mean, np.where(spread > 0., spread, 1.)


def _publish(folder, destination, identity, key, training):
    names = identity['names']
    record = dict(names=names, width=len(names), molecules_rdkit_could_not_parse=0,
                  entries_not_computed=0)
    descriptors = identity['objective'] == 'rdkit_descriptors'
    if descriptors:
        record.update(descriptor_list=identity['descriptor_list'], standardize=identity['standardize'])
        mean, spread = _statistics(folder, identity, key, training)
    stage = folder / 'output'
    stage.mkdir(exist_ok=True)
    h = hashlib.sha256()
    with (stage / 'target.f32').open('wb') as f:
        for rows in _slices(identity['rows']):
            values, missing, unparsed, count = _read(folder, rows, identity, key)
            if descriptors:
                scaled = (values.astype(np.float64) - mean) / spread
                scaled[missing] = targets.NOT_COMPUTED_VALUE
                values = scaled.astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError('Non-finite pretraining target')
            record['molecules_rdkit_could_not_parse'] += unparsed
            record['entries_not_computed'] += count
            h.update(values)
            f.write(values)
        f.flush()
        os.fsync(f.fileno())
    manifest = dict(identity=identity, record=record, sha256=h.hexdigest())
    with (stage / 'manifest.json').open('w') as f:
        json.dump(dict(manifest, checksum=_key(manifest)), f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.rename(stage, destination)


def build(smiles, objective, training_part, directory, *, descriptor_list, standardize):
    """Return the read-only float32 target matrix and its record without 'kind'."""
    from rdkit import rdBase

    n = len(smiles)
    training = np.asarray(training_part)
    if not n or training.dtype != np.bool_ or training.shape != (n,) or not training.any():
        raise ValueError('Expected one training flag per molecule and at least one training molecule')
    if objective == 'rdkit_descriptors':
        if standardize != 'training_part_only':
            raise ValueError('Expected training_part_only for the descriptor targets')
        names = targets.descriptor_names(descriptor_list)
        if not isinstance(descriptor_list, str):
            descriptor_list = list(names)
    elif objective == 'rdkit_functional_groups':
        names = targets.functional_group_names()
        descriptor_list = standardize = None
    else:
        raise ValueError(f'Unknown RDKit objective {objective}')
    if not names:
        raise ValueError('No RDKit target names')
    identity = dict(rows=n, objective=objective, names=names, standardize=standardize,
                    descriptor_list=descriptor_list, smiles=_molecules(smiles),
                    training=hashlib.sha256(np.ascontiguousarray(training)).hexdigest(),
                    rdkit=rdBase.rdkitVersion, numpy=np.__version__, dtype=np.dtype('f4').str,
                    builder=_digest(__file__), targets=_digest(targets.__file__))
    key = _key(identity)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    folder = root / (key + '.pending')
    with (root / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not destination.exists():
            folder.mkdir(exist_ok=True)
            _compute(smiles, folder, identity, key)
            _publish(folder, destination, identity, key, training)
        path = destination / 'target.f32'
        manifest = json.loads((destination / 'manifest.json').read_text())
        checksum = manifest.pop('checksum', None)
        if (checksum != _key(manifest) or manifest.get('identity') != identity
                or path.stat().st_size != n * len(names) * 4
                or manifest.get('sha256') != _digest(path)):
            raise ValueError(f'Invalid pretraining target cache {destination}')
        if folder.exists():
            for rows in _slices(n):
                _chunk(folder, rows).unlink(missing_ok=True)
            folder.rmdir()
        return np.memmap(path, mode='r', dtype=np.float32, shape=(n, len(names))), manifest['record']
