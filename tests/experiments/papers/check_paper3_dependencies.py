"""Run the Paper 3 noise and matched pair checks without opening a ledger."""
import argparse
from importlib import metadata
import os
from pathlib import Path
import shutil
import sys

import numpy as np


def check_flip(inject, expected_id):
    groups = np.repeat(np.arange(40), 10)
    clean = np.tile([0, 1], 200)
    data = {'labels': clean.copy(), 'task_type': 'classification'}
    seen = np.full(len(clean), -1)
    for fold in range(5):
        train = np.flatnonzero(groups % 5 != fold)
        y, moved, info = inject(data, 'bace', 'grouped_flip', .05, 0,
                                train_idx=train, groups=groups)
        if info.get('noise_spec_id') != expected_id:
            raise ValueError(f'Unexpected grouped_flip settings on fold {fold}')
        if (np.shape(y) != train.shape or not np.isin(y, (0, 1)).all()
                or not np.array_equal(moved, y != clean[train])):
            raise ValueError(f'Incorrect grouped_flip labels or mask on fold {fold}')
        if ((seen[train] != -1) & (seen[train] != y)).any():
            raise ValueError(f'grouped_flip changed a label between folds on fold {fold}')
        seen[train] = y
    # Keep every training index, label, group size and seed. Change only which
    # training samples belong together. An ordinary flip would give the same mask.
    changed = groups.copy()
    changed[train] = groups[train].reshape(-1, 10).T.ravel()
    other, mask, info = inject(data, 'bace', 'grouped_flip', .05, 0,
                               train_idx=train, groups=changed)
    if (info.get('noise_spec_id') != expected_id or not np.array_equal(mask, other != clean[train])
            or np.array_equal(other, seen[train])):
        raise ValueError('grouped_flip did not respond correctly to changed groups')
    if (seen < 0).any() or not np.array_equal(data['labels'], clean) or np.array_equal(seen, clean):
        raise ValueError('Missing samples, changed clean labels or no flips')
    return int(np.count_nonzero(seen != clean))


def check_pairs(data_dir, matched_pairs):
    from experiments.papers.check_moleculeace_files import sources, read_source
    files = sources(data_dir)
    n_samples = 0
    for source in files:
        smiles, y, _ = read_source(source)
        n_samples += len(smiles)
        if source.stem == 'CHEMBL1862_Ki':
            example = smiles, y
    print(f'MoleculeACE | {len(files)} targets | {n_samples} activity measurements', flush=True)
    smiles, y = example
    pairs = matched_pairs(smiles, y)
    if any(not (0 <= i < j < len(y)) or gap != abs(y[i] - y[j]) for i, j, gap in pairs):
        raise ValueError('Incorrect molecule indices or activity differences from mmpdb')
    results = len(y), len({(i, j) for i, j, _ in pairs}), len({k for i, j, _ in pairs for k in (i, j)})
    print(f'CHEMBL1862 Ki | {results[0]} molecules | {results[1]} pairs | '
          f'{results[2]} paired molecules', flush=True)
    if results != (794, 15679, 632) or len(pairs) != results[1]:
        raise ValueError('Expected 794 molecules, 15,679 distinct pairs and 632 paired molecules')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--data-dir', type=Path, help='directory of 30 MoleculeACE CSV files')
    choice.add_argument('--noise-only', action='store_true', help='check grouped_flip only')
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[3]
    # Match the search paths and Paper 3 switch in worker.command_for.
    sys.path[:0] = [str(repo / folder) for folder in
                    ('src/noise_inject', 'tests/experiments', 'tests', 'src')]
    os.environ['KIRBY_PAPER3'] = '1'
    import noiseInject
    from experiments.noise.noise_helpers import inject_condition, noise_spec_for
    print(f'noiseInject | {noiseInject.__file__}', flush=True)
    spec = noise_spec_for('bace', 'grouped_flip', .05, is_clf=True)
    if spec.strategy != 'grouped_flip' or spec.param_dict != {'group_fraction': .5}:
        raise ValueError('Expected grouped_flip with group_fraction 0.5')
    count = check_flip(inject_condition, spec.spec_id)
    print(f'grouped_flip | 5 folds | 400 synthetic samples | {count} changed labels', flush=True)
    if not args.noise_only:
        from experiments.cliffs.definitions import matched_pairs
        command = shutil.which('mmpdb')
        if not command:
            raise ValueError('mmpdb is missing from PATH')
        print(f'mmpdb | version {metadata.version("mmpdb")} | {command}', flush=True)
        check_pairs(args.data_dir, matched_pairs)


if __name__ == '__main__':
    main()
