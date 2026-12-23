"""QM9 structures for Papers. The labels always come from the selected PyG records.

The reference is derived from Ramakrishnan et al. (2014), Figshare file 3195389,
https://doi.org/10.6084/m9.figshare.978904_D12. See check_qm9_source.py for
the archive check, GDB bond orders and stereochemistry from the XYZ coordinates.
"""
import gzip
import hashlib
from pathlib import Path


REFERENCE = Path(__file__).with_name('qm9_structures.tsv.gz')
# Hash the uncompressed bytes, independent of the gzip implementation.
SOURCE_SHA256 = '653ea3167047e2cc21214e3b9d750e3789e6192cefaa2e3b7d3d5fff36ca996c'
ORDER = (4992, '0e2b0f89a4097ffe55640992b46dc00e992b6f23')


def sample_digest(samples):
    """Bind each GDB identifier to its atoms, coordinates, bonds and three labels.

    PyG releases can serialize different SMILES for the same SDF. Neither the
    SDF bond orders nor its SMILES are evidence for the corrected structure.
    """
    import numpy as np

    h = hashlib.sha256()
    for d in samples:
        if d.name != f'gdb_{int(d.idx) + 1}':
            raise ValueError(f'QM9 identifier differs from its source index for {d.name}')
        h.update(d.name.encode('ascii') + b'\0')
        z = np.asarray(d.z, dtype='<i4')
        pos = np.asarray(d.pos, dtype='<f4')
        labels = np.asarray(d.y[0, [0, 1, 4]], dtype='<f4')
        edges = np.asarray(sorted(d.edge_index.T.tolist()), dtype='<i4')
        if z.ndim != 1 or pos.shape != (len(z), 3) or edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError(f'Incomplete QM9 atom or bond record for {d.name}')
        h.update(np.asarray([len(z), len(edges)], dtype='<i4').tobytes())
        for values in (z, pos, edges, labels):
            h.update(values.tobytes())
    return h.hexdigest()


def reference():
    raw = gzip.decompress(REFERENCE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'Changed QM9 source records at {REFERENCE}')
    digest, *lines = raw.decode('ascii').splitlines()
    return digest, [line.split('\t') for line in lines]


def exclusion_keys():
    """Full InChIKeys, including stereochemistry, for checking the pretraining lists."""
    return frozenset(key for _, _, key in reference()[1])


def corrected(samples):
    """Return the same sampled identifiers in PyG order, before deduplication."""
    expected, records = reference()
    if [d.name for d in samples] != [name for name, _, _ in records]:
        raise ValueError('QM9 source identifiers or their order differ from the verified sample')
    if sample_digest(samples) != expected:
        raise ValueError('QM9 atoms, coordinates, connectivity or labels differ from the verified sample')
    return [text for _, text, _ in records]


def check_retained(smiles):
    from experiments._shared import _rep_identity

    order = _rep_identity(smiles)
    if (order['n_rows'], order['sha1']) != ORDER:
        raise ValueError('QM9 deduplication differs from the verified ordered structures')
    return order
