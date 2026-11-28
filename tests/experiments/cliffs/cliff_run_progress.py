#!/usr/bin/env python3
"""How far the three cliff runs have got, read from their output files only.

HER ASK, 2026-11-28: "I set those up, but I need to get a sense of progres".

This script fits and scores nothing. It opens the files the three runs write and prints what
is in them, so it is safe to run on the login node while all three jobs are going:

  the eight-hybrid comparison      <root>/cliff_tbd2/scores.jsonl
  cliff_sets, definition_agreement <root>/cliff_tbd3/<unit>/<dataset>.json
  the pair-classifier sweep        <root>/cliff_pair_sweep/cliff_classifier_sweep.partial.jsonl

"Last wrote" is minutes since the file was last changed. A run that is working writes within
the last few minutes; a run whose last write was an hour ago has either finished or died, and
the shell it ran in is what says which.

    python tests/experiments/cliffs/cliff_run_progress.py

Pass --root to read somewhere else. The defaults are the server's own paths.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

SERVER_ROOT = '/data/stat-ecr/scat9264'

#: The datasets the eight-hybrid comparison and the two cliff units were started on.
EXPECTED_DATASETS = ('herg_ki', 'caco2', 'logd', 'qm9')

#: The two units run_dataset.py was given, in the order they were asked for.
EXPECTED_UNITS = ('cliff_sets', 'definition_agreement')

#: MoleculeACE ships 30 targets, so the pair sweep's denominator is 30 unless --targets cut it.
MOLECULEACE_TARGETS = 30


def _age(path):
    """Minutes since this file was last written, or None if it is not there."""
    path = Path(path)
    if not path.exists():
        return None
    return (time.time() - path.stat().st_mtime) / 60.0


def _age_text(minutes):
    if minutes is None:
        return 'no file yet'
    if minutes < 90:
        return f'last wrote {minutes:.0f} min ago'
    return f'last wrote {minutes / 60:.1f} hours ago'


def eight_hybrid(root):
    """The eight-hybrid comparison, which feeds TBD2, which representations."""
    path = Path(root) / 'cliff_tbd2' / 'scores.jsonl'
    print('=' * 72)
    print('The eight-hybrid comparison, feeds TBD2 (which representations)')
    print(f'  {path}')
    if not path.exists():
        print('  no file yet: this run has written no scores')
        return

    per_dataset = {}
    broken = 0
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                broken += 1          # a line cut off by a killed session
                continue
            seen = per_dataset.setdefault(
                row.get('dataset', '?'),
                {'rows': 0, 'folds': set(), 'hybrids': set()})
            seen['rows'] += 1
            seen['folds'].add(row.get('fold'))
            seen['hybrids'].add(row.get('hybrid'))

    total = sum(entry['rows'] for entry in per_dataset.values())
    print(f'  {total} rows, {_age_text(_age(path))}')
    if broken:
        print(f'  {broken} line(s) cut off mid-write, which a rerun redoes')
    print('  One row is one hybrid, on one dataset, on one fold, under one coefficient,')
    print('  for one noise condition, level and repetition.')
    for name in sorted(per_dataset):
        entry = per_dataset[name]
        folds = sorted(f for f in entry['folds'] if f is not None)
        names = sorted(h for h in entry['hybrids'] if h)
        print(f'    {name}: {entry["rows"]} rows, folds {folds}, '
              f'{len(names)} hybrid names')
        for hybrid in names:
            print(f'      {hybrid}')
    missing = [d for d in EXPECTED_DATASETS if d not in per_dataset]
    if missing:
        print(f'    not started: {", ".join(missing)}')


def cliff_units(root):
    """cliff_sets and definition_agreement, which feed TBD3 and TBD6."""
    out = Path(root) / 'cliff_tbd3'
    print('=' * 72)
    print('cliff_sets and definition_agreement, feed TBD3 and TBD6')
    print(f'  {out}')
    if not out.exists():
        print('  no directory yet: this run has written nothing')
        return
    print('  Each unit writes one file per dataset, at the end of that dataset.')
    print('  A dataset that is running has no file until it finishes.')
    for unit in EXPECTED_UNITS:
        done, missing = [], []
        for dataset in EXPECTED_DATASETS:
            path = out / unit / f'{dataset}.json'
            if path.exists():
                size = path.stat().st_size / 1024
                done.append(f'{dataset} ({size:.0f} KB, '
                            f'{_age_text(_age(path))})')
            else:
                missing.append(dataset)
        print(f'    {unit}: {len(done)} of {len(EXPECTED_DATASETS)} datasets written')
        for text in done:
            print(f'      {text}')
        if missing:
            print(f'      no file yet: {", ".join(missing)}')

    errors = out / '_errors'
    if errors.exists():
        files = sorted(p.name for p in errors.glob('*.json'))
        if files:
            print(f'    error reports in {errors}: {", ".join(files)}')


def pair_sweep(root):
    """The sweep over her four is-this-a-cliff classifiers."""
    out = Path(root) / 'cliff_pair_sweep'
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    finished = out / 'cliff_classifier_sweep.json'
    print('=' * 72)
    print('The pair-classifier sweep, her four is-this-a-cliff classifiers')
    print(f'  {partial}')
    if not partial.exists():
        print('  no file yet: no target has finished. A target takes about 85 minutes')
        print('  at the full grid, measured from its parts on CHEMBL4203_Ki, so the')
        print('  first write is not expected inside the first hour.')
        return

    done, refused, rows = [], [], 0
    for line in partial.read_text().splitlines():
        if not line.strip():
            continue
        try:
            got = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = got.get('target', '?')
        if got.get('refused'):
            refused.append(f'{name}: {got["refused"]}')
        n = len(got.get('rows') or [])
        rows += n
        done.append((name, n))

    print(f'  {len(done)} of {MOLECULEACE_TARGETS} targets, {rows} rows, '
          f'{_age_text(_age(partial))}')
    print('  One row is one classifier, on one target, on one fold, scored on one')
    print('  group of held-out pairs.')
    for name, n in done:
        print(f'    {name}: {n} rows')
    for text in refused:
        print(f'    REFUSED {text}')
    if finished.exists():
        print(f'  every target this session covered is also in {finished}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=SERVER_ROOT,
                    help='the directory holding cliff_tbd2, cliff_tbd3 and '
                         f'cliff_pair_sweep (default {SERVER_ROOT})')
    a = ap.parse_args(argv)
    eight_hybrid(a.root)
    cliff_units(a.root)
    pair_sweep(a.root)
    print('=' * 72)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
