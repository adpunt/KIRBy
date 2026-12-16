"""Replay score gaps on finished searches. Supply a JSON list of dataset/fold records.

Each record names dataset, fold, source (SQLite path), optional full (matched
unpruned SQLite path), and optional single (best single view score by model).
Paths are relative to the list. source_filters and full_filters select a search
by identity when several share one file. No full comparison means no safety claim.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from experiments.reduced_search import clean_tier, gaps, read_search, retained


def separation(groups):
    counts = []
    for i in range(len(next(iter(groups.values()))[0].folds)):
        distinct = [len({round(s.folds[i], 12) for s in group}) for group in groups.values()]
        counts.append(dict(fold=i, groups=len(distinct),
                           separated=sum(n > 1 for n in distinct),
                           distinct_scores=distinct))
    return counts


def compare(source, full, grid, models, baselines, cutoffs):
    if full:
        for key in source.identity.keys() & full.identity.keys():
            if source.identity[key] != full.identity[key]:
                raise ValueError(f'source and full differ in {key}')
    reference = full or source
    direction = reference.direction
    for scope in [models, *([m] for m in models)]:
        observed = gaps(source, scope, grid)
        candidates = cutoffs or sorted({0.0} | {gap for d in observed.values()
                                               for gap in d.values()})
        source_groups = source.groups(scope)
        if not source_groups:
            raise ValueError(f'no scores for {scope}')
        groups = reference.groups(scope)
        missing = sorted(set(source_groups) - set(groups))
        if missing:
            raise ValueError(f'full lacks model and budget pairs {missing}')
        diagnostic = separation(source_groups)
        for cutoff in candidates:
            lists = retained(grid, observed, cutoff)
            deleted = {k: [v for v in grid[k] if v not in vs] for k, vs in lists.items()}
            unknown = {k: [v for v in grid[k] if v not in vs] for k, vs in observed.items()}
            for model in scope:
                comparisons = []
                total = kept = lost = 0
                seconds = saved = per_fold = 0.
                timing = True
                for (m, budget), configs in sorted(groups.items()):
                    if model != m:
                        continue
                    total += len(configs)
                    survivors = [s for s in configs if s.inside(lists)]
                    kept += len(survivors)
                    for s in configs:
                        if s.seconds is None or not math.isfinite(s.seconds):
                            timing = False
                        else:
                            seconds += s.seconds
                            if not s.inside(lists):
                                saved += s.seconds
                                per_fold += s.seconds / len(s.folds)
                    best = max(configs, key=lambda s: direction * s.mean).mean
                    after = max((s.mean for s in survivors), key=lambda x: direction*x,
                                default=None)
                    lost += int(after != best)
                    comparisons.append(dict(budget=budget, best=best, reduced=after,
                                            drop=direction*(best-after) if after is not None else None,
                                            source_available=(m, budget) in source_groups))
                if not comparisons:
                    raise ValueError(f'no reference for {model}')
                best = max((c['best'] for c in comparisons), key=lambda x: direction*x)
                after = max((c['reduced'] for c in comparisons if c['reduced'] is not None),
                            key=lambda x: direction*x, default=None)
                base = baselines.get(model)
                gain = direction*(best-base) if base is not None else None
                comparable = full is not None and source is not full
                status = ('no independent comparison' if not comparable else
                          'lost' if lost else 'trivial' if kept == total else 'preserved')
                yield dict(scope='both' if len(scope) > 1 else 'one', model=model,
                           cutoff=cutoff, metric=source.metric, best=best, reduced=after,
                           drop=direction*(best-after) if after is not None else None,
                           single=base, gain_kept_percent=(
                               100*direction*(after-base)/gain
                               if gain and gain > 0 and after is not None and full else None),
                           configurations_left=kept, configurations_scored=total,
                           nominal_left=len(grid['budgets'])*math.prod(map(len, lists.values())),
                           nominal_total=len(grid['budgets'])*math.prod(len(grid[k]) for k in lists),
                           lost=lost, status=status, trivial=best == after,
                           compute_percent=100*(seconds-saved)/seconds if timing and seconds else None,
                           seconds_saved_per_inner_fold=per_fold if timing else None,
                           deleted=deleted, untested=unknown, budgets=comparisons,
                           separation=diagnostic, incomplete_source=source.incomplete,
                           incomplete_reference=reference.incomplete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('--cutoffs', nargs='+', type=float)
    args = parser.parse_args()
    from experiments.decided_grid import _table, ROW_ALIASES, full_space_lists
    grid = full_space_lists()
    records = json.loads(args.inputs.read_text())
    if not records:
        parser.error('no searches supplied')
    print('Each line compares one cutoff for one dataset, outer fold and model. '
          'Scores are fold means. Without full, best refers to the supplied search.')
    print('dataset fold scope model cutoff metric best reduced drop single gain_kept_% '
          'left scored nominal_left nominal_total lost compute_% status details')
    summary = defaultdict(list)
    for rec in records:
        ds = rec['dataset']
        models = _table()[ROW_ALIASES.get(ds, ds)]['general']['models']

        def load(key):
            path = args.inputs.parent / rec[key]
            return read_search(path, models, tier=rec.get('tier', clean_tier(ds)),
                               filters=rec.get(key + '_filters'))
        source = load('source')
        full = load('full') if rec.get('full') else None
        if full and rec['full'] == rec['source'] and rec.get('full_filters') == rec.get('source_filters'):
            full = source
        for result in compare(source, full, grid, models, rec.get('single', {}), args.cutoffs):
            key = result['scope'], result['metric'], result['cutoff']
            summary[key].append(result['status'])
            fields = ('scope', 'model', 'cutoff', 'metric', 'best', 'reduced', 'drop',
                      'single', 'gain_kept_percent', 'configurations_left', 'configurations_scored',
                      'nominal_left', 'nominal_total', 'lost', 'compute_percent', 'status')
            print(ds, rec['fold'], *(result.pop(k) for k in fields),
                  json.dumps(result, allow_nan=False))
    for (scope, metric, cutoff), states in sorted(summary.items()):
        status = ('winner lost' if 'lost' in states else
                  'incomplete comparison' if 'no independent comparison' in states else
                  'never tested' if 'preserved' not in states else 'all tested winners preserved')
        print(f'{scope} {metric} cutoff {cutoff}: {status}', file=sys.stderr)


if __name__ == '__main__':
    main()
