"""Replay score gaps on finished searches. Supply a JSON list of dataset/fold records.

Each record names dataset, fold, source (SQLite path), optional full (matched
unpruned SQLite path), and optional single (best single view score by model).
Paths are relative to the list. source_filters and full_filters select a search
by identity when several share one file. No full comparison means no safety claim.
"""
import argparse
import ast
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from experiments.reduced_search import Search, clean_tier, dataset_gaps, gaps, read_search, retained


def separation(groups):
    counts = []
    for i in range(len(next(iter(groups.values()))[0].folds)):
        distinct = [len({round(s.folds[i], 12) for s in group}) for group in groups.values()]
        counts.append(dict(fold=i, groups=len(distinct),
                           separated=sum(n > 1 for n in distinct),
                           distinct_scores=distinct))
    return counts


def against_single(best, after, base, direction):
    """A tie with the best single view loses a previously strict improvement."""
    if base is None:
        return 'unknown'
    if not math.isfinite(base):
        raise ValueError('single view score must be finite')
    if direction * (best - base) <= 0:
        return 'no original advantage'
    if after is None or direction * (after - base) <= 0:
        return 'advantage lost'
    return 'advantage retained'


def compare(source, full, grid, models, baselines, cutoffs, *, evidence=None):
    if full:
        if len(source.scores[0].folds) != len(full.scores[0].folds):
            raise ValueError('source and full have different completed fold counts')
        for key in source.identity.keys() & full.identity.keys():
            if source.identity[key] != full.identity[key]:
                raise ValueError(f'source and full differ in {key}')
    reference = full or source
    direction = reference.direction
    scopes = [models] + ([[m] for m in models] if len(models) > 1 else [])
    for scope in scopes:
        observed = evidence[tuple(scope)] if evidence else gaps(source, scope, grid)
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
        previous = None
        cached = []
        for cutoff in candidates:
            lists = retained(grid, observed, cutoff)
            if lists == previous:
                for result in cached:
                    yield dict(result, cutoff=cutoff)
                continue
            previous = lists
            cached = []
            deleted = {k: [v for v in grid[k] if v not in vs] for k, vs in lists.items()}
            unknown = {k: [v for v in grid[k] if v not in vs] for k, vs in observed.items()}
            for model in scope:
                base = baselines.get(model)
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
                    source_scores = source_groups.get((m, budget), [])
                    best_source = max((direction * s.mean for s in source_scores), default=None)
                    observed_configs = {s.values for s in source_scores
                                        if direction * s.mean == best_source}
                    winners = {s.values for s in configs if s.mean == best}
                    comparisons.append(dict(budget=budget, best=best, reduced=after,
                                            against_single=against_single(best, after, base, direction),
                                            winner_already_best=bool(winners & observed_configs),
                                            winners_lost=[s.values for s in configs
                                                          if s.mean == best and not s.inside(lists)],
                                            drop=direction*(best-after) if after is not None else None,
                                            source_available=(m, budget) in source_groups))
                if not comparisons:
                    raise ValueError(f'no reference for {model}')
                best = max((c['best'] for c in comparisons), key=lambda x: direction*x)
                after = max((c['reduced'] for c in comparisons if c['reduced'] is not None),
                            key=lambda x: direction*x, default=None)
                worst = max(comparisons, key=lambda c: (
                    c['reduced'] is None, c['drop'] or 0.))
                gain = direction*(best-base) if base is not None else None
                comparable = full is not None and source is not full
                missing_budgets = sorted(set(grid['budgets']) - {c['budget'] for c in comparisons})
                already_won = all(c['winner_already_best'] for c in comparisons)
                status = ('no independent comparison' if not comparable else
                          'no survivor' if after is None else
                          'best score changed' if best != after else
                          'budget scores changed' if lost else
                          'incomplete comparison' if missing_budgets else
                          'trivial' if kept == total or already_won else 'preserved')
                result = dict(scope='both' if len(scope) > 1 else 'one', model=model,
                           cutoff=cutoff, metric=source.metric, best=best, reduced=after,
                           drop=direction*(best-after) if after is not None else None,
                           single=base, against_single=against_single(best, after, base, direction),
                           worst_budget=worst['budget'] if lost else None,
                           budget_best=worst['best'] if lost else None,
                           budget_reduced=worst['reduced'] if lost else None,
                           worst_drop=worst['drop'],
                           budgets_losing_advantage=(sum(c['against_single'] == 'advantage lost'
                                                        for c in comparisons) if base is not None else None),
                           gain_kept_percent=(
                               100*direction*(after-base)/gain
                               if gain and gain > 0 and after is not None and full else None),
                           configurations_left=kept, configurations_scored=total,
                           nominal_left=len(grid['budgets'])*math.prod(map(len, lists.values())),
                           nominal_total=len(grid['budgets'])*math.prod(len(grid[k]) for k in lists),
                           lost=lost, status=status, trivial=best == after,
                           compute_percent=100*(seconds-saved)/seconds if timing and seconds else None,
                           seconds_saved_per_inner_fold=per_fold if timing else None,
                           deleted=deleted, untested=unknown, budgets=comparisons,
                           missing_reference_budgets=missing_budgets,
                           separation=diagnostic, incomplete_source=source.incomplete,
                           incomplete_reference=reference.incomplete)
                cached.append(result)
                yield dict(result)


def replay_hand_cuts(reference, manual, grid):
    """Apply the recorded hand cuts to the same scores used for the comparison."""
    from kirby.find_best_hybrid import _expected_config_count
    views = ast.literal_eval(reference.identity['rep_pool'])
    expected = _expected_config_count(views, manual['models'], grid['internal_evaluators'],
                                      grid['allocation_methods'], grid['importance_methods'],
                                      grid['budgets'], grid['rep_counts'])
    scored = {(s.group, s.values) for s in reference.scores
              if s.budget in grid['budgets'] and s.inside(grid)}
    selected = [s for s in reference.scores if s.budget in manual['budgets']
                and s.inside(manual)]
    return Search(reference.identity, selected, reference.incomplete), len(scored) == expected


def earlier_searches(directory):
    from experiments.papers.plan import PAPER2_DATASETS
    for dataset in PAPER2_DATASETS:
        path = directory.resolve() / (dataset + '.slim.db')
        if path.is_file():
            yield dict(dataset=dataset, fold='whole', source=str(path), hand_cuts=True)
        else:
            print(f'{dataset} missing {path.name}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, help='JSON list or directory of earlier .slim.db searches')
    parser.add_argument('--replay-hand-cuts', action='store_true',
                        help='apply the hand cuts in decided_grid.json to each earlier search')
    parser.add_argument('--all-budgets', action='store_true',
                        help='apply only the four hand cuts across all available budgets')
    parser.add_argument('--cutoffs', nargs='+', type=float)
    args = parser.parse_args()
    from experiments.decided_grid import _table, ROW_ALIASES, full_space_lists
    from experiments._shared import FULL_BUDGETS
    grid = full_space_lists()
    grid['budgets'] = list(FULL_BUDGETS)
    records = (list(earlier_searches(args.inputs)) if args.replay_hand_cuts
               else json.loads(args.inputs.read_text()))
    if not records:
        parser.error('no searches supplied')
    loaded = []
    choices = defaultdict(set)
    inputs = defaultdict(lambda: defaultdict(list))
    for rec in records:
        ds = rec['dataset']
        if ds.lower().startswith(('tcga', 'annitia', 'nhanes', 'connectome')):
            parser.error('excluded dataset')
        models = _table()[ROW_ALIASES.get(ds, ds)]['general']['models']

        def load(key):
            path = args.inputs.parent / rec[key]
            return read_search(path, models, tier=rec.get('tier', clean_tier(ds)),
                               filters=rec.get(key + '_filters'))

        source = load('source')
        full = load('full') if rec.get('full') else None
        if (full and (args.inputs.parent / rec['full']).samefile(args.inputs.parent / rec['source'])
                and rec.get('source_filters') == rec.get('full_filters')):
            full = source
        if rec.get('hand_cuts'):
            full = source
            manual = _table()[ROW_ALIASES.get(ds, ds)]['general']
            if args.all_budgets:
                manual = dict(manual, budgets=grid['budgets'])
            source, complete = replay_hand_cuts(full, manual, grid)
            rec['coverage'] = 'full' if complete else 'partial'
        loaded.append((rec, models, source, full))
        for scope in [models, *([m] for m in models)]:
            inputs[ds, source.metric][tuple(scope)].append(gaps(source, scope, grid))
    evidence = {}
    for key, scopes in inputs.items():
        evidence[key] = {scope: dataset_gaps(folds) for scope, folds in scopes.items()}
        choices[key[1]].add(0.)
        for observed in evidence[key].values():
            for values in observed.values():
                choices[key[1]].update(values.values())

    print('Each line compares one cutoff for one dataset, outer fold and model. '
          'Scores are fold means. Without full, best refers to the supplied search.')
    writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
    fields = ('scope', 'model', 'cutoff', 'metric', 'best', 'reduced', 'drop',
              'single', 'against_single', 'gain_kept_percent', 'worst_budget', 'budget_best',
              'budget_reduced', 'worst_drop', 'budgets_losing_advantage',
              'configurations_left', 'configurations_scored',
              'nominal_left', 'nominal_total', 'lost', 'compute_percent', 'status')
    writer.writerow(['dataset', 'fold', 'source', 'coverage', *fields, 'details'])
    for rec, models, source, full in loaded:
        candidates = sorted(set(args.cutoffs or choices[source.metric]))
        for result in compare(source, full, grid, models, rec.get('single', {}), candidates,
                              evidence=evidence[rec['dataset'], source.metric]):
            coverage = rec.get('coverage', 'full' if full else 'source only')
            if coverage == 'partial':
                result['status'] = 'partial ' + result['status']
            writer.writerow([rec['dataset'], rec['fold'], rec['source'], coverage,
                             *(result.pop(k) for k in fields), json.dumps(result, allow_nan=False)])
    print('Score losses are reported in the dataset metric. No acceptable loss is assumed. '
          'Missing single view scores are marked unknown.', file=sys.stderr)


if __name__ == '__main__':
    main()
