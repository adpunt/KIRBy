"""Write the fixed molecule list a pretraining set is built from.

Reads a downloaded file of molecules, drops every molecule whose InChIKey is in the
exclusion list (the molecules of the eleven datasets the network is tested on), and
writes the remaining SMILES once, in the downloaded file's own order, through
`kirby.datasets.molecule_download.write_molecule_list`. That writer records the
count and the key the representation cache files the set under, and refuses to
overwrite a list that already exists, because reordering a list rebuilds every
representation.

The SMILES are kept exactly as the downloaded file gives them. The InChIKey is
computed with `chembl_bioactivity._standardize_and_inchikey`, the same function that
wrote the exclusion list, so a key here matches a key there. A molecule RDKit cannot
read is dropped and counted, because a molecule with no InChIKey cannot be checked
against the exclusion list.

Run:
  python scripts/build_pretraining_molecule_list.py \
      --molecules <downloaded file> --smiles-field <name or position> \
      --sep <separator> --has-header <true|false> \
      --exclude <inchikey file> --out <list path> --source <short name> \
      --processes <n> --corpus <chembl|chembl_zinc15> [--activity-field pActivity]
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import math
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import pretraining_inputs as inputs
from experiments.papers.plan import PRETRAINING_DATASETS


def _keys(smiles_chunk):
    import pandas as pd
    from kirby.datasets.chembl_bioactivity import _standardize_and_inchikey
    _, keys = _standardize_and_inchikey(pd.Series(list(smiles_chunk), dtype=object))
    return list(keys)


def read_source(path, field, sep, header, activity):
    """Keep SMILES and activity in the same order through exclusions."""
    smiles, labels = [], []
    with path.open(newline='') as stream:
        records = csv.reader(stream, delimiter=sep) if sep else ([line.strip()] for line in stream)
        names = [x.strip().lower() for x in next(records)] if header else []
        def position(key):
            if str(key).isdigit():
                return int(key)
            if names.count(key.lower()) != 1:
                raise ValueError(f'Missing or ambiguous source field {key}')
            return names.index(key.lower())
        i = position(field)
        j = position(activity) if activity else None
        for fields in records:
            if not fields:
                continue
            smi = fields[i].strip()
            if not smi or any(c in smi for c in '\n\r'):
                raise ValueError('Missing or multiline SMILES')
            smiles.append(smi)
            if j is not None:
                value = float(fields[j])
                if not math.isfinite(value):
                    raise ValueError('A pActivity value is not finite')
                labels.append(value)
    return smiles, labels


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True, choices=sorted(inputs.CORPORA))
    ap.add_argument('--activity-field', help='Source field containing measured pActivity')
    ap.add_argument('--molecules', required=True)
    ap.add_argument('--smiles-field', required=True)
    ap.add_argument('--sep', required=True)
    ap.add_argument('--has-header', required=True, choices=['true', 'false'])
    ap.add_argument('--exclude', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--processes', type=int, required=True)
    args = ap.parse_args(argv)

    if args.activity_field and args.corpus != 'chembl':
        ap.error('Measured activities belong to the ChEMBL list')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep one writer for the molecule order, activity labels and both records.
    # The OS releases the lock if a job reaches its wall during the build.
    with out.with_name(f'.{out.name}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(f'Another job is building {out}') from exc
        return _build(args, out)


def _build(args, out):
    for suffix in ('', '.build.json', '.record.json', '.pActivity'):
        destination = Path(str(out) + suffix)
        if destination.is_symlink() or destination.exists():
            raise FileExistsError(destination)
    from kirby.datasets.molecule_download import write_molecule_list

    excluded = inputs.exclusions(args.exclude)
    exclusion_hash = inputs.digest(args.exclude)
    sep = {'tab': '\t', 'comma': ',', 'space': ' ', 'none': ''}.get(
        args.sep.lower(), args.sep)

    path = Path(args.molecules)
    smiles, labels = read_source(path, args.smiles_field, sep,
                                 args.has_header == 'true', args.activity_field)
    print(f'[list] {len(smiles)} molecules read from {path}', flush=True)

    print(f'[list] {len(excluded)} InChIKeys in the exclusion list', flush=True)

    size = 5000
    chunks = [smiles[i:i + size] for i in range(0, len(smiles), size)]
    started = time.time()
    keys = []
    with mp.Pool(args.processes) as pool:
        for n, part in enumerate(pool.imap(_keys, chunks), start=1):
            keys.extend(part)
            if n % 50 == 0 or n == len(chunks):
                done = len(keys)
                rate = done / max(time.time() - started, 1e-9)
                print(f'[list] {done} of {len(smiles)} molecules keyed, '
                      f'{rate:.0f} per second', flush=True)

    kept, unreadable, removed = [], 0, 0
    activities = []
    if len(smiles) != len(keys):
        raise ValueError('Missing exclusion checks')
    for index, (smi, key) in enumerate(zip(smiles, keys)):
        if not key:
            unreadable += 1
            continue
        if key in excluded:
            removed += 1
            continue
        kept.append(smi)
        if labels:
            activities.append(labels[index])

    print(f'[list] {unreadable} molecules RDKit could not read', flush=True)
    print(f'[list] {removed} molecules removed by the exclusion list', flush=True)
    print(f'[list] {len(kept)} molecules left', flush=True)

    if not kept:
        raise ValueError('Every molecule was excluded or unreadable. No list written.')
    if inputs.digest(args.exclude) != exclusion_hash:
        raise ValueError('Exclusions changed during the build')
    write_molecule_list(kept, out, source=args.source)
    activity_path = Path(str(out) + '.pActivity')
    if activities:
        with activity_path.open('x') as fh:
            fh.writelines(f'{value}\n' for value in activities)
    (out.parent / (out.name + '.build.json')).write_text(json.dumps({
        'corpus': args.corpus,
        'source': args.source,
        'excluded_tasks': sorted(PRETRAINING_DATASETS),
        'molecules_sha256': inputs.digest(out),
        'activity_field': args.activity_field,
        'activity_sha256': inputs.digest(activity_path) if activities else None,
        'exclusion_sha256': exclusion_hash,
        'downloaded_file': str(path.resolve()),
        'molecules_in_downloaded_file': len(smiles),
        'exclusion_list': str(Path(args.exclude).resolve()),
        'inchikeys_in_exclusion_list': len(excluded),
        'molecules_rdkit_could_not_read': unreadable,
        'molecules_removed_by_exclusion': removed,
        'molecules_in_fixed_list': len(kept),
        'smiles_taken_as_the_file_gives_them': True,
    }, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
