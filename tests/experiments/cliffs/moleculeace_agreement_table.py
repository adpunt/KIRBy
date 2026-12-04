"""TBD6's candidate table, read off a moleculeace_agreement.json.

One table per reading, printed, nothing written and nothing fitted.

TABLE 1. One row is one cliff share. The number is the per-target median of
the best Matthews correlation reached at that share, against MoleculeACE's own
per-molecule cliff flag. Two columns: her own definitions (her coefficients on
representations) and MoleculeACE's own any-of-three rule with the gap moved.
Her instruction of 2026-11-28 is that the best is what she would use: "I've
never cared about averages. I would only in practice use the BEST one ...
This is a TOOL."

TABLE 2. One row is one target. The share printed is the one reaching the best
Matthews correlation on that target among her own definitions, beside that
target's own share of molecules MoleculeACE flags. The 2026-12-01 reading of
the 15-target run was that the two track each other, which is why the median
of table 1 cannot choose a share.

Usage, on the server:
    python3 tests/experiments/cliffs/moleculeace_agreement_table.py
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict

DEFAULT = ('/data/stat-ecr/scat9264/cliff_tbd6_mace30/'
           'moleculeace_agreement.json')


def read(path):
    """{(share, whose): {target: best matthews}} from one results file."""
    doc = json.load(open(path))
    best = defaultdict(dict)
    for t in doc['per_target']:
        for r in t['rows']:
            key = r.get('definition') or ''
            m = re.search(r'solved@(\d+)pct', key)
            v = r.get('matthews_correlation')
            if not m or v is None:
                continue
            whose = 'theirs' if key.startswith('moleculeace_') else 'hers'
            share = int(m.group(1))
            cur = best[(share, whose)].get(t['target'])
            if cur is None or float(v) > cur:
                best[(share, whose)][t['target']] = float(v)
    return doc, best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse
                                 .RawDescriptionHelpFormatter)
    ap.add_argument('--input', default=DEFAULT)
    a = ap.parse_args(argv)
    doc, best = read(a.input)
    shares = sorted({k[0] for k in best})
    print(f"\n{doc['n_targets']} targets, {doc['seconds']}s, {a.input}")
    print('\none row is one cliff share, in per cent of molecules. the number')
    print('is the per-target median of the best Matthews correlation there.')
    print('\nshare  her_defs   n  their_rule   n')
    for s in shares:
        h = list(best.get((s, 'hers'), {}).values())
        o = list(best.get((s, 'theirs'), {}).values())
        hm = f'{st.median(h):.4f}' if h else '-'
        om = f'{st.median(o):.4f}' if o else '-'
        print(f'{s:5d}  {hm:>8}  {len(h):2d}  {om:>10}  {len(o):2d}')

    print('\none row is one target. best_share is the share reaching the')
    print('highest Matthews correlation on that target, among her own')
    print('definitions. their_flag_pct is the share of that target\'s')
    print('molecules MoleculeACE flags.')
    print('\ntarget              mols  their_flag_pct  best_share  matthews')
    rows = sorted(doc['per_target'],
                  key=lambda x: x['pct_cliff_molecules_moleculeace'])
    for t in rows:
        got = [(s, best[(s, 'hers')][t['target']]) for s in shares
               if t['target'] in best.get((s, 'hers'), {})]
        head = (f"{t['target']:18s} {t['n_molecules']:5d}  "
                f"{t['pct_cliff_molecules_moleculeace']:13.1f}")
        if not got:
            print(f'{head}  no definition of hers ran')
            continue
        s, v = max(got, key=lambda g: g[1])
        print(f'{head}  {s:10d}  {v:.4f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
