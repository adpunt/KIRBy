#!/usr/bin/env python3
"""Seconds per configuration and best score per fold, for each dataset's
whole-dataset searches against its random-draw searches (search_unit.py
--n-sequences N). Read-only: opens every result store in mode=ro.

    python tests/experiments/orchestrate/subset_size_seconds_and_scores.py \
        nt_H3K27me3 nt_H3K4me3 nt_H3K9ac nt_H3K9me3 nt_promoter_tata gb_human_enhancers_cohn

Rows are told apart by the `tier` field of the result store: a random-draw
search carries "__cond-random_<N>_rows_seed<seed>" in it, a whole-dataset
search carries no "__cond-". A fold is one labels_hash within one size: each
outer fold trains on different rows, so it has its own labels_hash.

Configurations under 1 second are left out of the seconds: they are a score
reused from an earlier configuration that picked the same features.
"""
import glob
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict

BASE = os.path.join(os.environ.get('KIRBY_CACHE_DIR',
                                   '/data/stat-ecr/scat9264/.cache/kirby'),
                    'result_db')
SIZE_RE = re.compile(r'__cond-random_(\d+)_rows_seed\d+')


def size_of(tier):
    m = SIZE_RE.search(tier or '')
    if m:
        return m.group(1)
    if '__cond-' in (tier or ''):
        return None            # some other condition: not part of this comparison
    return 'whole'


def main(names):
    for d in names:
        files = sorted(glob.glob(os.path.join(BASE, d + '.db'))
                       + glob.glob(os.path.join(BASE, d + '__*.db')))
        if not files:
            print(f'== {d}: no result store under {BASE}')
            continue
        secs = defaultdict(list)            # (size, objective part, model, budget) -> seconds
        best = defaultdict(lambda: None)    # (size, objective part, fold) -> (score, config)
        folds = defaultdict(set)
        for f in files:
            c = sqlite3.connect('file:' + f + '?mode=ro', uri=True)
            q = ('select tier, labels_hash, model, budget, internal_evaluator, '
                 'allocation_method, rep_count, score_mean, ranking_metric, '
                 'time_seconds from results')
            for (tier, lh, model, budget, ev, alloc, rc, score, metric,
                 t) in c.execute(q):
                size = size_of(tier)
                if size is None:
                    continue
                obj = 'similarity' if '__obj-' in (tier or '') else 'predictive'
                if t is not None and t > 1:
                    secs[(size, obj, model, int(budget))].append(t)
                if score is None:
                    continue
                folds[(size, obj)].add(lh)
                key = (size, obj, lh)
                cfg = f'{model}/{alloc}/b={budget}/ev={ev}/reps={rc or "all"}'
                lower_better = (metric or '').lower() in ('rmse', 'mae', 'mse')
                cur = best[key]
                if (cur is None or (score < cur[0] if lower_better
                                    else score > cur[0])):
                    best[key] = (score, cfg, metric)
        print(f'== {d}')
        print('  one line = one size, objective, model and budget: '
              'configurations timed, mean seconds per configuration')
        for k in sorted(secs, key=lambda k: (k[1], k[2], k[3], k[0] != 'whole',
                                             int(k[0]) if k[0] != 'whole' else 0)):
            v = secs[k]
            print(f'    {k[0]:>6} {k[1]:<10} {k[2]:<9} budget {k[3]:>5}: '
                  f'{len(v):>4} configurations, {sum(v) / len(v):8.1f} s')
        print('  one line = one fold of one size: best score and the configuration that gave it')
        for (size, obj), lhs in sorted(folds.items()):
            for i, lh in enumerate(sorted(lhs)):
                s, cfg, metric = best[(size, obj, lh)]
                print(f'    {size:>6} {obj:<10} fold id {lh[:8]}: {metric} '
                      f'{s:.4f}  {cfg}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
