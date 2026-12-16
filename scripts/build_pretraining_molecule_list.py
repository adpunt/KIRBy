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
      --processes <n>
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _keys(smiles_chunk):
    import pandas as pd
    from kirby.datasets.chembl_bioactivity import _standardize_and_inchikey
    _, keys = _standardize_and_inchikey(pd.Series(list(smiles_chunk), dtype=object))
    return list(keys)


def _read_smiles(path: Path, field, sep: str, has_header: bool):
    """The SMILES of the downloaded file, in the file's own order."""
    out = []
    with path.open() as fh:
        for i, raw in enumerate(fh):
            line = raw.rstrip('\n').rstrip('\r')
            if not line.strip():
                continue
            parts = [line] if sep == '' else line.split(sep)
            if i == 0 and has_header:
                names = [x.strip().strip('"').lower() for x in parts]
                field = field if isinstance(field, int) else names.index(
                    str(field).strip().lower())
                continue
            out.append(parts[int(field)].strip().strip('"'))
    return out, field


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--molecules', required=True)
    ap.add_argument('--smiles-field', required=True)
    ap.add_argument('--sep', required=True)
    ap.add_argument('--has-header', required=True, choices=['true', 'false'])
    ap.add_argument('--exclude', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--processes', type=int, required=True)
    args = ap.parse_args()

    from kirby.datasets.molecule_download import write_molecule_list

    field = args.smiles_field
    field = int(field) if field.lstrip('-').isdigit() else field
    sep = {'tab': '\t', 'comma': ',', 'space': ' ', 'none': ''}.get(
        args.sep.lower(), args.sep)

    path = Path(args.molecules)
    smiles, field = _read_smiles(path, field, sep, args.has_header == 'true')
    print(f'[list] {len(smiles)} molecules read from {path}', flush=True)

    excluded = {line.strip() for line in Path(args.exclude).read_text().splitlines()
                if line.strip()}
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
    for smi, key in zip(smiles, keys):
        if not key:
            unreadable += 1
            continue
        if key in excluded:
            removed += 1
            continue
        kept.append(smi)

    print(f'[list] {unreadable} molecules RDKit could not read', flush=True)
    print(f'[list] {removed} molecules removed by the exclusion list', flush=True)
    print(f'[list] {len(kept)} molecules left', flush=True)

    out = Path(args.out)
    write_molecule_list(kept, out, source=args.source)
    (out.parent / (out.name + '.build.json')).write_text(json.dumps({
        'downloaded_file': str(path),
        'molecules_in_downloaded_file': len(smiles),
        'exclusion_list': str(args.exclude),
        'inchikeys_in_exclusion_list': len(excluded),
        'molecules_rdkit_could_not_read': unreadable,
        'molecules_removed_by_exclusion': removed,
        'molecules_in_fixed_list': len(kept),
        'smiles_taken_as_the_file_gives_them': True,
    }, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
