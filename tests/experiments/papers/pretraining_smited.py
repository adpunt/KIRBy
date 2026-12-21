"""Build a slice of SMI-TED with the complete list's encoding batches."""
import hashlib
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.papers import pretraining_storage as storage


_CHECK = 65536


def _location():
    """Match create_smited's directory search and insertion order without importing the encoder."""
    from kirby.representations.molecular import get_models_dir

    base = Path(get_models_dir())
    relative = Path('materials/models/smi_ted')
    options = (base / relative, Path.home() / 'repos' / relative,
               Path.home() / 'kirby_models' / relative, base / 'smi-ted', Path('..') / relative)
    root = next((p.absolute() for p in options if (p / 'inference').is_dir()), None)
    if not root:
        raise FileNotFoundError('SMI-TED inference directory missing')
    paths = list(sys.path)
    for path in (root / 'inference', root):
        if str(path) not in paths:
            paths.insert(0, str(path))
    package = PathFinder.find_spec('smi_ted_light', paths)
    if package and package.submodule_search_locations:
        spec = PathFinder.find_spec('load', list(package.submodule_search_locations))
        if spec and spec.origin:
            return root, Path(spec.origin).resolve()
    raise FileNotFoundError(f'No smi_ted_light/load.py for {root}')


def version():
    """Hash the helper and installed encoder without loading the model."""
    _, source = _location()
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(source.read_bytes())
    return digest.hexdigest()


def _normalizer():
    # The compatibility patch and import order follow molecular.create_smited.
    import pandas.io.formats.format as fmt
    if not hasattr(fmt, 'get_adjustment'):
        fmt.get_adjustment = lambda: lambda x: x
    root, source = _location()
    for path in (root / 'inference', root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from smi_ted_light import load
    if Path(load.__file__).resolve() != source:
        raise RuntimeError('A different SMI-TED encoder is already imported')
    return load.normalize_smiles


def _valid_positions(smiles, folder):
    """Resume normalization checks after interruption. Only completed parts are visible."""
    valid = np.empty(len(smiles), dtype=bool)
    normalize = None
    with storage.locked(folder / 'validity.lock'):
        for start in range(0, len(smiles), _CHECK):
            stop = min(start + _CHECK, len(smiles))
            path = storage.file(folder / f'valid_{start}_{stop}.npz')
            part = smiles[start:stop]
            digest = hashlib.sha256(json.dumps(part).encode()).hexdigest()
            if path.exists():
                with storage.open_file(path, 'rb') as f, np.load(f, allow_pickle=False) as saved:
                    mask = saved['valid']
                    if (saved['digest'].item() != digest or mask.shape != (len(part),)
                            or mask.dtype != np.bool_):
                        raise ValueError(f'Invalid SMI-TED validity cache {path}')
                valid[start:stop] = mask
                continue
            tmp = storage.file(path.with_suffix('.pending'))
            if normalize is None:
                normalize = _normalizer()
            mask = np.fromiter((normalize(s) is not None for s in part), bool, count=len(part))
            with storage.open_file(tmp, 'wb') as out:
                np.savez(out, digest=digest, valid=mask)
            os.replace(storage.file(tmp), storage.file(path))
            valid[start:stop] = mask
            print(f'SMI-TED checked {stop:,} of {len(smiles):,} molecules', flush=True)
    return np.flatnonzero(valid)


def _boundaries(n):
    """The offsets from np.array_split(valid, n // 100 if n >= 100 else n)."""
    if not n:
        raise ValueError('SMI-TED needs at least one valid molecule')
    batches = n // 100 if n >= 100 else n
    size, extra = divmod(n, batches)
    i = np.arange(batches + 1)
    return i * size + np.minimum(i, extra)


class Builder:
    """The caller reserves a separate folder for this list and encoder version."""

    def __init__(self, smiles, width, folder):
        self.smiles = smiles
        self.width = width
        self.positions = _valid_positions(smiles, Path(folder))
        self.boundaries = _boundaries(len(self.positions))

    def __call__(self, part):
        from kirby.representations.molecular import create_smited

        start, stop, step = part.indices(len(self.smiles))
        if step != 1 or start > stop:
            raise ValueError('Expected an ordered contiguous slice')
        result = np.full((stop - start, self.width), np.nan, dtype=np.float32)
        first, last = np.searchsorted(self.positions, (start, stop))
        if first == last:
            return result
        # Expand to complete global batches. Across the entire list fewer
        # than 100 molecules are added to the 100-molecule batches, largest
        # first. Any consecutive set therefore splits the same way on its own.
        # Lists shorter than 100 instead keep one molecule in each batch.
        left = self.boundaries[self.boundaries.searchsorted(first, side='right') - 1]
        right = self.boundaries[self.boundaries.searchsorted(last)]
        values = create_smited([self.smiles[i] for i in self.positions[left:right]])
        if values.shape != (right - left, self.width) or values.dtype != np.float32:
            raise ValueError('Unexpected SMI-TED shape or dtype')
        result[self.positions[first:last] - start] = values[first - left:last - left]
        return result
