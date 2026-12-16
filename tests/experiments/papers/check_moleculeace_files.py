"""Build missing representation files in the separate server smoke run."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np


def complete(path):
    try:
        with np.load(path, allow_pickle=False) as arrays:
            n = len(arrays['y'])
            return n > 0 and all(len(arrays[k]) == n for k in
                                 ('smiles', 'groups', 'ecfp4', 'tanimoto'))
    except (OSError, KeyError, ValueError, BadZipFile, EOFError, TypeError):
        return False


def main():
    root = Path(os.environ['KIRBY_PAPERS_RUN'])
    if not json.loads((root / 'RUN_SETTINGS.json').read_text()).get('paper3_smoke'):
        raise ValueError('Expected a separate smoke run')
    data = Path(os.environ['MOLECULEACE_DATA'])
    reps = Path(os.environ['KIRBY_MOLECULEACE_REPS'])
    reps.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.similarity_metrics import build_moleculeace as builder
    sources = sorted(data.glob('CHEMBL*.csv'))
    if len(sources) != 30:
        raise ValueError(f'Expected 30 datasets, found {len(sources)}')
    for source in sources:
        target = reps / f'sim_{source.stem}.npz'
        if complete(target):
            continue
        with TemporaryDirectory(dir=reps) as directory:
            builder.OUT = directory
            builder.build(str(source))
            new = Path(directory) / target.name
            if not complete(new):
                raise ValueError(f'Incomplete representations in {target}')
            new.replace(target)
    (root / 'comparisons/build_moleculeace.json').write_text(
        json.dumps(dict(n_targets=len(sources), targets=[s.stem for s in sources])))


if __name__ == '__main__':
    main()
