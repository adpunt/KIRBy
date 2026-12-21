"""Build the pretraining targets in molecule order and reuse them across folds."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from experiments.papers import pretraining_storage as storage
from kirby import pretraining_targets as targets


# This controls disk transfers only. It never changes the training batch size.
_ROWS = 4096


def _digest_file(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def _digest(path):
    with Path(path).open('rb') as f:
        return _digest_file(f)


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
        path = _chunk(folder, rows)
        if not storage.file(path).exists():
            storage.file(path.with_suffix('.part'))
            required += (rows.stop - rows.start) * (4 * width + ((width + 7) // 8 if descriptors else 0))
            required += 8192
    if shutil.disk_usage(folder).free < required:
        raise OSError(f'Need {required} free bytes for pretraining targets in {folder}')
    for rows in _slices(n):
        path = storage.file(_chunk(folder, rows))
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
        with storage.open_file(temp, 'wb') as f:
            np.savez(f, key=key, start=rows.start, values=values,
                     mask=np.packbits(missing, axis=1) if descriptors else np.empty(0, np.uint8),
                     unparsed=int(unparsed.sum()), missing=int(missing.sum()))
            f.flush()
            os.fsync(f.fileno())
        os.replace(storage.file(temp), storage.file(path))


def _read(folder, rows, identity, key):
    path = _chunk(folder, rows)
    n, width = rows.stop - rows.start, len(identity['names'])
    descriptors = identity['objective'] == 'rdkit_descriptors'
    with storage.open_file(path, 'rb') as f, np.load(f, allow_pickle=False) as block:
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


def _stage(folder, *, complete=False):
    stage = folder / 'output'
    if not complete:
        storage.directory(stage)
    elif not storage.has_directory(stage):
        raise FileNotFoundError(stage)
    expected = {storage.file(stage / name) for name in ('target.f32', 'manifest.json')}
    found = set(stage.iterdir())
    if found - expected or (complete and found != expected):
        raise ValueError(f'Unexpected files in pretraining target output {stage}')
    return stage


def _publish(folder, destination, identity, key, training):
    names = identity['names']
    record = dict(names=names, width=len(names), molecules_rdkit_could_not_parse=0,
                  entries_not_computed=0)
    descriptors = identity['objective'] == 'rdkit_descriptors'
    if descriptors:
        record.update(descriptor_list=identity['descriptor_list'], standardize=identity['standardize'])
        mean, spread = _statistics(folder, identity, key, training)
    stage = folder / 'output'
    h = hashlib.sha256()
    with storage.open_file(stage / 'target.f32', 'wb') as f:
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
    with storage.open_file(stage / 'manifest.json', 'w') as f:
        json.dump(dict(manifest, checksum=_key(manifest)), f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    if storage.has_directory(destination):
        raise FileExistsError(destination)
    os.rename(_stage(folder, complete=True), destination)


def _cleanup(folder, n):
    """Check all remaining batches before removing any, including on restart."""
    if not storage.has_directory(folder):
        return
    expected = {_chunk(folder, rows) for rows in _slices(n)}
    remaining = list(folder.iterdir())
    for path in remaining:
        if path not in expected:
            raise ValueError(f'Unexpected pretraining target file at {path}')
        storage.file(path)
    for path in remaining:
        storage.file(path).unlink()
    folder.rmdir()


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
    root = storage.directory(directory)
    destination = root / key
    folder = root / (key + '.pending')
    with storage.locked(root / (key + '.lock')):
        if not storage.has_directory(destination):
            storage.directory(folder)
            _stage(folder)
            _compute(smiles, folder, identity, key)
            _publish(folder, destination, identity, key, training)
        path = storage.file(destination / 'target.f32')
        with storage.open_file(destination / 'manifest.json', 'r') as f:
            manifest = json.load(f)
        checksum = manifest.pop('checksum', None)
        with storage.open_file(path, 'rb') as f:
            if (checksum != _key(manifest) or manifest.get('identity') != identity
                    or os.fstat(f.fileno()).st_size != n * len(names) * 4
                    or manifest.get('sha256') != _digest_file(f)):
                raise ValueError(f'Invalid pretraining target cache {destination}')
            matrix = np.memmap(f, mode='r', dtype=np.float32, shape=(n, len(names)))
            _cleanup(folder, n)
            return matrix, manifest['record']
