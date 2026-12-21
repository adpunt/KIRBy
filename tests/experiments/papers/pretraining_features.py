"""Read or build pretraining features without loading a whole representation.

Existing molecule-list caches stay read-only. Each new file contains one
ordered part of one representation, shared by every task using the same list.
Temporary matrices disappear when the worker exits, including on wall timeout.
"""
import errno
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from experiments.papers import pretraining_storage as storage

# Preserve the molecular encoders' batches. A storage boundary must also
# coincide with an encoding batch boundary.
_BLOCK = 8192
_BINARY = frozenset(('ecfp4', 'maccs', 'avalon', 'atom_pair', 'top_torsion', 'rdkfp'))


def _sections(n):
    for start in range(0, n, _BLOCK):
        yield slice(start, min(n, start + _BLOCK))


def _molecule_hash(smiles):
    """Match _rep_cache_path without joining eleven million strings at once."""
    h = hashlib.sha256()
    for part in _sections(len(smiles)):
        if part.start:
            h.update(b'\n')
        h.update('\n'.join(smiles[part]).encode())
    return h.hexdigest()


def _builder_hash():
    from kirby.representations import molecular
    import find_best_hybrid_molecular as builder
    h = hashlib.sha256()
    for path in (molecular.__file__, builder.__file__, __file__):
        h.update(Path(path).read_bytes())
    for name in ('numpy', 'rdkit', 'torch', 'transformers', 'selfies'):
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = 'absent'
        h.update(f'{name}={version}'.encode())
    return h.hexdigest()


def _check(values, name, count, width):
    if (values.ndim != 2 or values.shape != (count, width)
            or values.dtype.kind not in 'buif'):
        raise ValueError(f'{name} needs {count} molecules and {width} features, '
                         f'found {values.shape} with dtype {values.dtype}')
    return values


def _space(folder, nbytes):
    free = shutil.disk_usage(folder).free
    if free < nbytes:
        raise OSError(f'Pretraining needs at least {nbytes:,} additional bytes in '
                      f'{folder}, {free:,} bytes free')


def _reserve(file, directory, size, missing):
    """Reserve the temporary matrix before any expensive work on a shared filesystem."""
    allocate = getattr(os, 'posix_fallocate', None)
    if allocate is not None:
        try:
            allocate(file.fileno(), 0, size)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise OSError(exc.errno, f'Cannot reserve {size:,} bytes in {directory}. '
                              f'{exc.strerror}') from exc
        else:
            _space(directory, missing)
            return
    print('Disk reservation unavailable. Checking free space before each batch.', flush=True)
    _space(directory, size + missing)


def _read_file(path, key, name, count, width):
    """Check identity and the archive checksum before returning any values."""
    with np.load(path, allow_pickle=False) as saved:
        if saved['identity'].item() != key:
            raise ValueError(f'Pretraining inputs changed at {path}')
        data = saved['data']
        if name in _BINARY:
            if data.dtype != np.uint8 or data.shape != (count, (width + 7) // 8):
                raise ValueError(f'Invalid fingerprint archive {path}')
            data = np.unpackbits(data, axis=1, count=width).astype(np.float32)
    return _check(data, name, count, width)


def _build(smiles, name):
    from find_best_hybrid_molecular import get_representations
    return get_representations(smiles, name, cache=False)[name]


def _part(folder, key, name, width, smiles, part, encoder=None, source=None):
    path = storage.file(folder / f'{part.start}-{part.stop}.npz')
    count = part.stop - part.start
    identity = json.dumps([key, name, width, part.start, part.stop]
                          + ([source.digest] if source else []))
    if path.is_file():
        return _read_file(path, identity, name, count, width)
    with storage.locked(folder / 'build.lock'):
        if storage.file(path).is_file():
            return _read_file(path, identity, name, count, width)
        temp = storage.file(path.with_suffix('.pending'))
        if source:
            source.check_objects()
        values = encoder(part) if encoder is not None else _build(smiles[part], name)
        if source:
            if (name == 'smited' and encoder is not None
                    and encoder.positions.searchsorted(part.start) == encoder.positions.searchsorted(part.stop)):
                # The global validity check found no molecules to encode in
                # this block. Builder returns NaNs without loading weights.
                if not np.isnan(values).all():
                    raise ValueError('Unexpected values for invalid SMI-TED molecules')
                source.check_objects()
            else:
                source.built()
        data = _check(values, name, count, width)
        if name in _BINARY:
            if not np.all((data == 0) | (data == 1)):
                raise ValueError(f'Nonbinary value in {name} fingerprint')
            stored = np.packbits(data.astype(np.uint8), axis=1)
        else:
            stored = data
        _space(folder, stored.nbytes)
        with storage.open_file(temp, 'wb') as f:
            np.savez(f, identity=identity, data=stored)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    return data


def _legacy(cache, digest, widths, count):
    """Reuse files from the original full-list representation builder."""
    if cache is None:
        return {}
    existing = {}
    for name, width in widths.items():
        path = Path(cache) / 'reps' / digest[:16] / (name + '.npy')
        if path.is_file():
            values = np.load(path, mmap_mode='r', allow_pickle=False)
            existing[name] = _check(values, name, count, width)
    return existing


def _missing_bytes(folders, count, widths):
    """Space for missing representation values. Archive headers cost extra."""
    size = 0
    for name, width in widths.items():
        if name in folders:
            per_molecule = (width + 7) // 8 if name in _BINARY else width * 4
            for part in _sections(count):
                path = storage.file(folders[name] / f'{part.start}-{part.stop}.npz')
                if not path.is_file():
                    size += (part.stop - part.start) * per_molecule
    return size


def build(smiles, feature_info, widths, directory, *, cache, train_indices, standardize, sources=None):
    """Return a temporary matrix, its scaler and the exact pre-scaling digest.

    Storage is independent of the training batch size. The original feature
    selection code receives every selected representation in the same order.
    """
    from kirby.hybrid import apply_feature_selection
    from kirby.stored_feature_choice import feature_pairs
    from experiments.papers import pretraining_scale

    count = len(smiles)
    pairs = feature_pairs(feature_info)
    if not count or not pairs or feature_info.get('augmentation_info'):
        raise ValueError('Expected training molecules and a stored base feature choice')
    names = list(dict.fromkeys(k for k, _ in pairs))
    # Keep the original ordering and values. apply_feature_selection expects
    # a matrix for every named view, including any empty selections.
    selected = {k: feature_info[k] for k in names}
    if set(names) != set(widths) or not all(re.fullmatch('[a-z0-9_]+', s) for s in names):
        raise ValueError('Representation names differ from the stored choice')
    if any(i < 0 or i >= widths[k] for k, i in pairs):
        raise ValueError('Stored feature index outside the training representation')
    if type(standardize) is not bool:
        raise ValueError('Supply the feature scaling selection')
    digest = _molecule_hash(smiles)
    if sources is not None:
        from experiments.papers.pretraining_encoders import LEARNED
        if cache is not None or set(sources) != LEARNED.intersection(names) or any(
                value.name != name for name, value in sources.items()):
            raise ValueError('Expected identities for all selected pretraining encoders')
        for source in sources.values():
            source.check_files()
    sources = sources or {}
    existing = _legacy(cache, digest, widths, count)
    key = hashlib.sha256(f'{digest}/{_builder_hash()}/{_BLOCK}'.encode()).hexdigest()
    root = storage.directory(Path(directory) / 'representations' / key)
    folders = {name: root / name for name in names if name not in existing}
    for name, source in sources.items():
        folders[name] /= source.digest
    if 'smited' in folders:
        from experiments.papers import pretraining_smited
        # SMI-TED chooses its batch boundaries from the full valid input.
        if 'smited' not in sources:
            folders['smited'] /= pretraining_smited.version()
    width = len(pairs)
    size = count * width * np.dtype(np.float32).itemsize
    missing = _missing_bytes(folders, count, widths)
    print(f'{size:,} bytes for the temporary matrix, {missing:,} bytes estimated for '
          'missing representation files before archive headers', flush=True)
    _space(root, size + missing)
    # This file stays open through the memory mapping. The operating system
    # releases the file on worker exit, even after a wall timeout.
    hasher = hashlib.sha256()
    with tempfile.TemporaryFile(dir=root) as output:
        _reserve(output, root, size, missing)
        reserved = os.fstat(output.fileno()).st_size == size
        encoders = {}
        if 'smited' in folders:
            encoders['smited'] = pretraining_smited.Builder(
                smiles, widths['smited'], folders['smited'] / 'validity')
        for part in _sections(count):
            if not reserved:
                _space(root, size - output.tell())
            reps = {name: existing[name][part] if name in existing else
                    _part(folders[name], key, name, widths[name], smiles, part, encoders.get(name),
                          sources.get(name)) for name in names}
            values = apply_feature_selection(reps, selected)
            del reps
            _check(values, 'hybrid', part.stop - part.start, width)
            if values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError('Expected finite float32 values from feature selection')
            values = np.ascontiguousarray(values)
            hasher.update(values)
            output.write(values)
            if part.stop == count or part.start % (32 * _BLOCK) == 0:
                print(f'Pretraining features for {part.stop:,} of {count:,} molecules', flush=True)
        output.flush()
        if output.tell() != size:
            raise ValueError('Incomplete pretraining feature matrix')
        matrix = np.memmap(output, mode='r+', dtype=np.float32, shape=(count, width))

    scaler = None
    if standardize:
        scaler = pretraining_scale.fit(matrix, train_indices)
        for part in _sections(count):
            values = scaler.transform(np.asarray(matrix[part], dtype=np.float64))
            matrix[part] = np.nan_to_num(values, nan=0., posinf=0., neginf=0.)
        matrix.flush()
    for source in sources.values():
        source.check_files()
    matrix.flags.writeable = False
    return matrix, scaler, hasher.hexdigest()
