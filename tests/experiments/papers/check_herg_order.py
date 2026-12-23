"""Compare hERG blocking inputs with the saved sample order without building views."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import representation_cache as views


def _source():
    from kirby.datasets.herg import _resolve_fluid_dir
    return (Path(_resolve_fluid_dir()) / 'hERG_lhasa_training.pkl').resolve(strict=True)


def _keys(smiles):
    from rdkit import Chem
    from rdkit.Chem.inchi import InchiToInchiKey, MolToInchi

    keys = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        inchi = MolToInchi(mol) if mol is not None else None
        key = InchiToInchiKey(inchi) if inchi else None
        if not key:
            raise ValueError(f'No InChIKey for hERG molecule at index {i}')
        keys.append(key)
    return keys


def _split_summary(labels, groups):
    """Compare who shares a scaffold separately from scaffold names and fold assignments."""
    import numpy as np
    import sklearn
    from experiments.papers.search_inputs import digest
    from kirby.find_best_hybrid import nested_cv_outer_folds

    first = {}
    membership = [first.setdefault(g, i) for i, g in enumerate(groups)]
    result = dict(membership=digest(np.asarray(membership, dtype='<i8')), sklearn=sklearn.__version__)
    if len(first) < 5:
        return result
    # The production search splits on the original group numbers. Renumbering
    # is for comparing membership only and must never change the split.
    splits = nested_cv_outer_folds({}, labels, groups, 5, 42, 'classification',
                                   input_kind='vector', label_horizon=0)
    held_out = np.full(len(labels), -1, dtype=np.int8)
    for fold, (train, test) in enumerate(splits):
        if (len(test) == 0 or np.any(held_out[test] != -1)
                or set(groups[train]).intersection(groups[test])):
            raise ValueError(f'Check hERG blocking scaffold separation on fold {fold}')
        held_out[test] = fold
    if len(splits) != 5 or np.any(held_out == -1):
        raise ValueError('Incomplete hERG blocking test folds')
    result.update(folds=digest(held_out), sizes=[len(test) for _, test in splits])
    return result


def inspect(cache, *, compare_folds=False):
    from experiments._shared import _rep_identity
    from experiments.papers.search_inputs import digest
    import find_best_hybrid_molecular as loader
    from rdkit import rdBase

    source = _source()
    folder = Path(cache) / 'rep_cache' / 'herg'
    record = folder / '_identity.json'
    before = views._stamp(source), views._stamp(record)
    sha = hashlib.sha256()
    with source.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            sha.update(block)
    # An earlier measurement dataset must not disable InChIKey deduplication.
    with patch.multiple(loader, _LAST_REPLICATE_GROUPS=None, _LAST_MMP_PAIRS=None), rdBase.BlockLogs():
        smiles, labels, task = loader.load_dataset('herg')
        groups, count = loader.assign_scaffold_groups(smiles)
        keys = _keys(smiles)
    if (task != 'classification' or not smiles or len(smiles) != len(labels)
            or len(groups) != len(smiles) or set(labels) - {0, 1} or len(set(keys)) != len(keys)):
        raise ValueError('Check hERG blocking molecules, labels and scaffold groups')
    current = _rep_identity(smiles)
    if source != _source() or before != (views._stamp(source), views._stamp(record)):
        raise ValueError('hERG source or sample order record changed during the check')
    n, saved = views._stored_order(folder)
    if before[1] != views._stamp(record):
        raise ValueError('hERG sample order record changed during the check')
    data = dict(path=str(source), rdkit=rdBase.rdkitVersion, file=sha.hexdigest(),
                current=current, keys=digest(keys), active=int(sum(labels)), labels=digest(labels),
                count=count, groups=digest(groups), saved=dict(n_rows=n, sha1=saved))
    if compare_folds:
        data.update(_split_summary(labels, groups))
    return data


def check(cache):
    data = inspect(cache, compare_folds=True)
    current, saved = data['current'], data['saved']
    print(f'FLuID | {data["path"]} | RDKit {data["rdkit"]}')
    print(f'Source SHA256 | {data["file"]}')
    print(f'Current SMILES | {current["n_rows"]} molecules | SHA1 {current["sha1"]}')
    print(f'Ordered InChIKeys SHA256 | {data["keys"]}')
    print(f'Labels | {data["active"]} active molecules | SHA256 {data["labels"]}')
    print(f'Scaffolds | {data["count"]} groups | SHA256 {data["groups"]}')
    print(f'Scaffold membership ignoring group numbers | SHA256 {data["membership"]}')
    if 'folds' in data:
        print(f'Outer test folds | scikit-learn {data["sklearn"]} | {data["sizes"]} molecules | SHA256 {data["folds"]}')
    print(f'Saved SMILES | {saved["n_rows"]} molecules | SHA1 {saved["sha1"]}')
    match = current == saved
    print('Ordered SMILES match' if match else 'Ordered SMILES differ')
    print('No view values checked. No files changed.')
    return 0 if match else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument('--cache', type=Path, help='Cache containing rep_cache/herg')
    paths.add_argument('--run', type=Path, help='Papers run containing RUN_SETTINGS.json')
    args = parser.parse_args(argv)
    cache = args.cache
    if args.run is not None:
        settings = json.loads((args.run / 'RUN_SETTINGS.json').read_bytes())
        cache = Path(settings['cache_dir'])
    return check(cache)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(str(exc))
