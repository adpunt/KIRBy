"""List each cutoff that changes a retained setting, with measured consequences."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.framework.noisy_hybrid_reachability import noisy_cases


def noise_losses(cases, lists):
    for case in cases:
        sign = -1 if case['lower'] else 1
        winning = [s for s, _ in case['hybrids'] if sign*(s.mean-case['base']) > 0]
        if winning:
            yield case, winning, [s for s in winning if s.inside(lists)]


def read_events(path):
    by_rule = defaultdict(list)
    with gzip.open(path, 'rt') as f:
        for line in f:
            record = json.loads(line)
            key = record['criterion'], record['budgets'], record['protect']
            by_rule[key].append(record)
    return by_rule


def states(events):
    current = {}
    for threshold, changes in groupby(sorted(events, key=lambda r:r['cutoff']),
                                      key=lambda r:r['cutoff']):
        for r in changes:
            current[r['origin'], r['dataset'], r['fold']] = r
        yield threshold, current


def summary(records, cases):
    result = defaultdict(float)
    for (origin, ds, fold), r in records.items():
        group = origin if r['coverage'] == 'complete' else 'partial'
        if not r['models']:
            result[group+'_undefined'] += 1
            continue
        for m,v in r['models'].items():
            result[group+'_comparisons'] += 1
            if v['seconds'] is not None and v['full_seconds'] is not None:
                result[group+'_saved_hours'] += (v['full_seconds']-v['seconds'])/3600
            else:
                result[group+'_time_unknown'] += 1
            result[group+'_changed'] += v['best'] != v['reduced']
            result[group+'_budgets_changed'] += len(v['budgets_changed'])
            result[group+'_known_wins'] += v['advantage'] in ('advantage lost','advantage retained')
            result[group+'_wins_lost'] += v['advantage']=='advantage lost'
            result[group+'_unknown_changed'] += v['single'] is None and v['best']!=v['reduced']
            result[group+'_budget_wins_lost'] += sum(b[-1]=='advantage lost' for b in v['budgets_changed'])
            result[group+'_omitted'] += v['total']-v['kept']
        if origin in ('hand', 'calibrated', 'ledger') and cases:
            for case, winners, kept in noise_losses(cases(ds), r['kept']):
                result[group+'_noise_wins'] += 1
                result[group+'_noise_lost'] += not kept
                result[group+'_only_winner_lost'] += len(winners)==1 and not kept
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('events',type=Path)
    ap.add_argument('--n15',type=Path)
    args = ap.parse_args()
    @lru_cache(None)
    def cases(ds):
        return noisy_cases(ds,args.n15)
    table = []
    for (criterion, count, protect), events in read_events(args.events).items():
        for threshold, records in states(events):
            metrics = summary(records, cases if args.n15 else None)
            table.append(dict(criterion=criterion, budgets=count, protect=protect,
                              cutoff=threshold, **metrics))
    keys = sorted({k for r in table for k in r}-{'criterion','budgets','protect','cutoff'})
    writer = csv.DictWriter(sys.stdout,['criterion','budgets','protect','cutoff']+keys,
                            restval=0, delimiter='\t')
    writer.writeheader()
    writer.writerows(table)


if __name__ == '__main__':
    main()
