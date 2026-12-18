"""Check the MoleculeACE inputs and build missing views in the separate smoke run."""
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

TESTS = Path(__file__).resolve().parents[2]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from experiments.cliffs import pair_checkpoints as saved
from experiments.papers.paper3_results import MOLECULEACE_TARGETS
from experiments.papers.representation_cache import _write_record


FINGERPRINTS = ('ecfp4', 'ecfp6', 'fcfp4', 'ecfp4_count', 'atompair',
                'atompair_count', 'torsion', 'rdkit', 'maccs')
CLIFF_LABEL = {'0': 0, '0.0': 0, 'false': 0, 'no': 0,
               '1': 1, '1.0': 1, 'true': 1, 'yes': 1}


def sources(directory):
    files = sorted(directory.glob('CHEMBL*.csv'))
    names = {p.stem for p in files}
    if names != MOLECULEACE_TARGETS:
        raise ValueError(f'Expected 30 MoleculeACE files under {directory}. '
                         f'Missing {sorted(MOLECULEACE_TARGETS - names)}, '
                         f'unexpected {sorted(names - MOLECULEACE_TARGETS)}')
    return files


def read_source(source):
    """Use the same float conversion as build_moleculeace.build. Never drop a molecule."""
    with source.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    try:
        smiles = [r['smiles'] for r in records]
        y = np.asarray([float(r['y [pEC50/pKi]']) for r in records])
        cliffs = [CLIFF_LABEL[str(r['cliff_mol']).strip().lower()] for r in records]
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f'Invalid MoleculeACE inputs in {source}') from error
    if not (smiles and all(smiles) and np.isfinite(y).all()):
        raise ValueError(f'Invalid molecules, activity or cliff labels in {source}')
    return smiles, y, cliffs


def check_arrays(source, path, builder):
    smiles, y, _ = read_source(source)
    molecules = [builder.Chem.MolFromSmiles(s) for s in smiles]
    if None in molecules:
        raise ValueError(f'Invalid SMILES in {source}')
    groups = builder.scaffolds(molecules)
    widths = dict.fromkeys(FINGERPRINTS, builder.NBITS)
    widths.update(maccs=167, desc=len(builder.Descriptors._descList), tanimoto=len(smiles))
    with np.load(path, allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted([*widths, 'smiles', 'y', 'groups']):
            raise ValueError(f'Unexpected or missing MoleculeACE views in {path}')
        for key, values in (('smiles', smiles), ('y', y), ('groups', groups)):
            if not np.array_equal(arrays[key], values):
                raise ValueError(f'Incorrect {key} in {path}')
        for key, width in widths.items():
            a = arrays[key]
            if a.shape != (len(smiles), width) or not np.isfinite(a).all():
                raise ValueError(f'Invalid {key} in {path}')


def builder_id():
    import rdkit
    script = TESTS / 'experiments/similarity_metrics/build_moleculeace.py'
    return saved.digest([saved._file(script), rdkit.__version__])


def verify_build(directory, report=None):
    """Use the same evidence at completion, before a dependent fit and during audit."""
    if report is None:
        report = json.loads((directory / 'build_moleculeace.json').read_text())
    data, reps = directory / 'moleculeace_benchmark', directory / 'moleculeace_reps'
    names = [src.stem for src in sources(data)]
    version = builder_id()
    if (report.get('targets') != names or report.get('n_targets') != len(names)
            or report.get('builder') != version):
        raise ValueError('Missing or outdated MoleculeACE build record')
    current = saved.inputs(names, data, reps)
    if not all(current.values()) or current != report.get('inputs'):
        raise ValueError('MoleculeACE source files or views changed after verification')
    for name, identity in current.items():
        if not _verified(reps / f'sim_{name}.npz', version, identity):
            raise ValueError(f'Missing or stale MoleculeACE verification for {name}')
    return current


def _verified(target, version, identity):
    record = target.with_suffix('.verified.sha256')
    return (not target.parent.is_symlink() and not target.is_symlink() and not record.is_symlink()
            and record.is_file() and record.stat().st_size == 64
            and record.read_bytes() == saved.digest([version, identity]).encode())


def build_target(source, reps, builder, version):
    target = reps / f'sim_{source.stem}.npz'
    record = target.with_suffix('.verified.sha256')
    original = saved._file(source)
    if target.is_file() and record.is_file() and not target.is_symlink():
        identity = saved.digest([original, saved._file(target)])
        if _verified(target, version, identity):
            return identity
    # All writes are to the isolated run. Never annotate an older, unverified file.
    with TemporaryDirectory(dir=reps) as directory:
        previous = builder.OUT
        try:
            builder.OUT = directory
            builder.build(str(source))
        finally:
            builder.OUT = previous
        new = Path(directory) / target.name
        if not new.is_file() or new.is_symlink():
            raise ValueError(f'Missing views for {source.stem}')
        check_arrays(source, new, builder)
        if saved._file(source) != original:
            raise ValueError(f'MoleculeACE inputs changed during the build for {source.stem}')
        identity = saved.digest([original, saved._file(new)])
        new.replace(target)
        _write_record(record, saved.digest([version, identity]).encode())
        return identity


def main():
    root = Path(os.environ['KIRBY_PAPERS_RUN'])
    if not json.loads((root / 'RUN_SETTINGS.json').read_text()).get('paper3_smoke'):
        raise ValueError('Expected a separate smoke run')
    data = Path(os.environ['MOLECULEACE_DATA'])
    reps = Path(os.environ['KIRBY_MOLECULEACE_REPS'])
    directory = root / 'comparisons'
    if (data != directory / 'moleculeace_benchmark' or reps != directory / 'moleculeace_reps'
            or any(p.is_symlink() for p in (root, directory, reps))):
        raise ValueError('Expected private MoleculeACE files in the separate smoke run')
    files = sources(data)
    reps.mkdir(exist_ok=True, parents=True)
    from experiments.similarity_metrics import build_moleculeace as builder
    version = builder_id()
    inputs = {s.stem: build_target(s, reps, builder, version) for s in files}
    report = dict(n_targets=len(files), targets=list(inputs), builder=version, inputs=inputs)
    _write_record(directory / 'build_moleculeace.json', json.dumps(report).encode())


if __name__ == '__main__':
    main()
