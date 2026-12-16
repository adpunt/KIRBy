#!/usr/bin/env python3
"""Print what is in hybrid_metric_scores' scores.jsonl, as one table per
dataset per metric.

WHAT THIS IS FOR. TBD2 asks which representations and which hybrids the
activity cliff study runs on. hybrid_metric_scores.py produced the numbers;
this reads them back and prints them. It fits nothing, scores nothing and
recommends nothing, so it is safe on the login node while jobs are running.

ONE ROW of a printed table is one candidate hybrid. The number is that
hybrid's score under one metric on one dataset, averaged over the outer folds
present in the file, at whichever distance coefficient scored it highest. The
coefficient that won is named in the row, because a coefficient is TBD1 and a
cutoff on it is TBD3, and collapsing the coefficient silently would hide
which one the number came from.

Folds are never averaged with each other across datasets, and datasets are
never averaged together.

    python tests/experiments/cliffs/hybrid_metric_scores_table.py
    python tests/experiments/cliffs/hybrid_metric_scores_table.py --coverage-only

Pass --path to read a file somewhere else. The default is the server's own.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

SERVER_PATH = '/data/stat-ecr/scat9264/cliff_tbd2/scores.jsonl'

#: The seven numbers that read no injected noise, and what each one's unit is.
#: Taken from the names hybrid_metric_scores writes, not from simeval, so this
#: script needs no import of the experiment code and runs on a login node.
ACTIVITY_METRICS = {
    'knn_neg_rmse': 'minus RMSE in label units, higher is better',
    'modi': 'MODI, higher is better',
    'violation_neg': 'minus the violation rate, higher is better',
    'bedroc': 'BEDROC, higher is better',
}

#: The two numbers that read injected noise. These carry a noise condition, a
#: level and a repetition, so they are kept apart from the seven above.
NOISE_METRICS = {
    'noise_detect_auroc': 'AUROC, higher is better',
    'noise_recovery': 'recovered share, higher is better',
}

#: The flag hybrid_metric_scores writes beside each noise number to say
#: whether that number exists on this row at all.
DEFINED_FLAG = {
    'noise_detect_auroc': 'noise_detect_defined',
    'noise_recovery': 'noise_recovery_defined',
}


def read_rows(path):
    """Every row of the file, and how many lines could not be parsed."""
    rows, bad = [], 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                bad += 1
    return rows, bad


def coverage(rows):
    """What the file holds: datasets, folds, hybrids, coefficients, counts."""
    by_ds = defaultdict(lambda: {'folds': set(), 'hybrids': set(),
                                 'coefficients': set(), 'activity': 0,
                                 'noise': 0})
    for r in rows:
        d = by_ds[r.get('dataset')]
        d['folds'].add(r.get('fold'))
        d['hybrids'].add(r.get('hybrid'))
        d['coefficients'].add(r.get('coefficient'))
        if r.get('noise_condition') is None:
            d['activity'] += 1
        else:
            d['noise'] += 1
    return by_ds


def print_coverage(by_ds, n_rows, bad):
    print('=' * 78)
    print('WHAT IS IN THE FILE')
    print('=' * 78)
    print(f'rows parsed: {n_rows}' + (f'; lines that would not parse: {bad}'
                                      if bad else ''))
    print()
    print('One row below is one dataset. The counts are rows in the file.')
    print(f'{"dataset":<12}{"folds":<22}{"hybrids":<9}{"coefficients":<14}'
          f'{"rows, no noise":<16}{"rows, noise":<12}')
    for ds in sorted(by_ds, key=lambda x: str(x)):
        d = by_ds[ds]
        folds = ','.join(str(f) for f in sorted(
            f for f in d['folds'] if f is not None))
        print(f'{str(ds):<12}{folds:<22}{len(d["hybrids"]):<9}'
              f'{len(d["coefficients"]):<14}{d["activity"]:<16}'
              f'{d["noise"]:<12}')
    print()
    for ds in sorted(by_ds, key=lambda x: str(x)):
        print(f'{ds} hybrids: '
              + ', '.join(sorted(str(h) for h in by_ds[ds]['hybrids'])))
    print()


def best_by_coefficient(rows, metric, noise=False):
    """{(dataset, hybrid): (best coefficient, mean over folds, lowest fold,
    highest fold, how many folds)} for one metric.

    The mean is over the folds present for that coefficient. The best
    coefficient is the one with the highest mean, since every metric in
    ACTIVITY_METRICS and NOISE_METRICS is written so that higher is better.
    """
    per = defaultdict(list)
    for r in rows:
        if (r.get('noise_condition') is None) is noise:
            continue
        v = r.get(metric)
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        # A noise number that does not exist is written with its own
        # ..._defined flag set false, so it is dropped rather than read as a
        # bad score.
        if noise and r.get(DEFINED_FLAG.get(metric, '')) is False:
            continue
        per[(r.get('dataset'), r.get('hybrid'), r.get('coefficient'))
            ].append(float(v))
    out = {}
    for (ds, hyb, coef), vals in per.items():
        mean = sum(vals) / len(vals)
        key = (ds, hyb)
        prev = out.get(key)
        if prev is None or mean > prev[1]:
            out[key] = (coef, mean, min(vals), max(vals), len(vals))
    return out


def print_metric_tables(rows, metrics, noise=False):
    label = ('THE TWO METRICS THAT READ INJECTED NOISE' if noise
             else 'THE METRICS THAT READ NO INJECTED NOISE')
    print('=' * 78)
    print(label)
    print('=' * 78)
    if noise:
        print('These rows carry a noise condition, a level and a repetition,')
        print('so each number below is also a mean over those.')
        print()
    for metric, unit in metrics.items():
        table = best_by_coefficient(rows, metric, noise=noise)
        if not table:
            print(f'{metric}: no row in the file carries this metric')
            print()
            continue
        datasets = sorted({ds for ds, _h in table}, key=lambda x: str(x))
        for ds in datasets:
            picked = {h: v for (d, h), v in table.items() if d == ds}
            print(f'--- {ds}, {metric} ({unit})')
            print('One row is one candidate hybrid, at its best coefficient.')
            print(f'{"hybrid":<26}{"coefficient":<14}{"mean":>10}'
                  f'{"lowest":>10}{"highest":>10}{"n":>4}')
            for hyb in sorted(picked, key=lambda h: -picked[h][1]):
                coef, mean, lo, hi, n = picked[hyb]
                print(f'{str(hyb):<26}{str(coef):<14}{mean:>10.4f}'
                      f'{lo:>10.4f}{hi:>10.4f}{n:>4}')
            print()


def print_refused(path):
    """The hybrids the run refused to build, if the file is beside scores."""
    folder = Path(path).parent
    files = sorted(folder.glob('*__refused.json'))
    if not files:
        return
    print('=' * 78)
    print('HYBRIDS THE RUN REFUSED TO BUILD')
    print('=' * 78)
    for f in files:
        try:
            data = json.loads(f.read_text())
        except Exception as exc:
            print(f'{f.name}: could not be read ({exc})')
            continue
        items = data if isinstance(data, list) else data.get('refused', data)
        print(f'{f.name}: {len(items) if hasattr(items, "__len__") else "?"} '
              f'entries')
        text = json.dumps(items, indent=2)
        print(text[:4000])
        if len(text) > 4000:
            print('... truncated')
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--path', default=SERVER_PATH,
                    help=f'the scores.jsonl to read (default {SERVER_PATH})')
    ap.add_argument('--coverage-only', action='store_true',
                    help='print only what is in the file, no metric tables')
    args = ap.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f'no file at {path}')
        return 1
    rows, bad = read_rows(path)
    if not rows:
        print(f'{path} holds no parsable row')
        return 1
    print_coverage(coverage(rows), len(rows), bad)
    if args.coverage_only:
        return 0
    print_metric_tables(rows, ACTIVITY_METRICS, noise=False)
    print('Diagnostics by dataset, fold, representation and coefficient')
    for r in rows:
        key = [r.get(k) for k in ('dataset', 'fold', 'hybrid', 'coefficient')]
        if r.get('noise_condition') is None:
            print(*key, 'ECFP4 agreement', r.get('diag_ecfp_agreement'),
                  'cliff AUROC', r.get('cliff_auroc'))
        for record in r.get('recovery_percent', []):
            print(*key, r['noise_condition'], r['noise_level'], r['repetition'],
                  json.dumps(record, sort_keys=True))
    print_refused(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
