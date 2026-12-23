"""Write the InChIKeys of the eleven datasets the experiment predicts on.

The hard rule of PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md section 2: the
molecules a network pretrains on are never the molecules of these eleven. This
script writes the list that enforces it, one InChIKey per line, and a record of how
many molecules each dataset contributed.

The InChIKey is computed with the same function the ChEMBL path uses,
chembl_bioactivity._standardize_and_inchikey, so a key here matches a key computed
for a pretraining molecule. A SMILES RDKit cannot read is counted, not dropped
silently.

Run: python scripts/build_pretraining_exclusion_list.py --out <new folder> [--datasets a,b,c]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ELEVEN = ['logd', 'caco2', 'herg_ki', 'herg_ic50', 'adme_hlm', 'adme_rlm',
          'adme_mdr1', 'chembl_qsar_d2', 'chembl_qsar_fxa', 'chembl_qsar_mpro',
          'qm9']


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', default=','.join(ELEVEN))
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo / 'tests'), str(repo / 'src'), str(repo)]
    import pandas as pd
    from find_best_hybrid_molecular import load_dataset
    from experiments.papers import qm9_structures
    from kirby.datasets.chembl_bioactivity import _standardize_and_inchikey

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [d.strip() for d in args.datasets.split(',') if d.strip()]
    if not names or set(names) - set(ELEVEN) or len(set(names)) != len(names):
        ap.error('Expected distinct pretraining prediction tasks')
    outputs = [out_dir / (name + '.inchikeys.txt') for name in [*names, 'eleven_datasets']]
    if any(p.exists() or p.is_symlink() for p in [*outputs, out_dir / 'eleven_datasets.record.json']):
        ap.error('Choose a new output folder to preserve earlier exclusion lists')

    per_dataset = {}
    all_keys: set[str] = set()
    for name in names:
        print(f'[exclusion] {name}: loading', flush=True)
        if name == 'qm9':
            # The published GDB structures, including stereochemistry, supply
            # the same ordered sample as the three Papers prediction tasks.
            _, records = qm9_structures.reference()
            first = {}
            for _, text, key in records:
                first.setdefault(key, text)
            smiles = list(first.values())
            qm9_structures.check_retained(smiles)
        else:
            smiles, _, _ = load_dataset(name)
        series = pd.Series(list(smiles), dtype=object)
        _, keys = _standardize_and_inchikey(series)
        good = [k for k in keys if isinstance(k, str) and k]
        unreadable = len(keys) - len(good)
        unique = set(good)
        if name == 'qm9' and (unreadable or unique != qm9_structures.exclusion_keys()):
            raise ValueError('Current RDKit and the verified QM9 InChIKeys differ')
        per_dataset[name] = {
            'molecules_loaded': int(len(smiles)),
            'inchikeys': int(len(good)),
            'unique_inchikeys': int(len(unique)),
            'smiles_rdkit_could_not_read': int(unreadable),
        }
        all_keys |= unique
        print(f'[exclusion] {name}: {len(smiles)} molecules loaded, '
              f'{len(unique)} unique InChIKeys, {unreadable} unreadable',
              flush=True)
        (out_dir / f'{name}.inchikeys.txt').write_text(
            '\n'.join(sorted(unique)) + '\n')

    list_path = out_dir / 'eleven_datasets.inchikeys.txt'
    list_path.write_text('\n'.join(sorted(all_keys)) + '\n')
    record = {'datasets': per_dataset,
              'unique_inchikeys_across_all': int(len(all_keys)),
              'path': str(list_path)}
    (out_dir / 'eleven_datasets.record.json').write_text(
        json.dumps(record, indent=1) + '\n')
    print(f'[exclusion] wrote {len(all_keys)} unique InChIKeys to {list_path}',
          flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
