"""Compare automatic rules on saved fold scores. No model fits or changes to a run.

With --ledger, read completed pairs of general searches and the same fold's
base scores from a trusted local papers run. With --export, read the gzip JSON
Lines file written by export_reduction_scores.py. Otherwise read earlier .slim.db
files and replay both the recorded hand cuts and calibrated pruning.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
from itertools import groupby
import json
import math
from pathlib import Path

from statistics import fmean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'tests'), str(ROOT/'tests/experiments'), str(ROOT/'src')]
from experiments.reduced_search import (Score, Search, read_search, setting_evidence,
                                         entry_cutoffs, lists_at)
from experiments.framework.export_reduction_scores import paired_searches, validate_pair
from experiments.framework.matched_single_scores import singles
from experiments.framework.reduced_search import replay_hand_cuts, against_single


def calibrated(search, grid):
    """Replay the clean engine's checkpoint and votes on complete fold scores."""
    from kirby.find_best_hybrid import DEFAULT_PRUNING_SCHEDULE as schedule, _compute_tail_prunes
    n = schedule['vote_folds']
    if len(search.scores[0].folds) < n:
        raise ValueError('not enough folds for calibrated pruning')
    ordered = sorted(search.scores, key=lambda s: (
        s.budget, s.model, s.values[2], s.values[1], s.values[0],
        grid['rep_counts'].index(s.values[3])))
    records = []
    dropped = defaultdict(set)
    def excluded(s):
        imp, alloc, ev, count = s.values
        return (alloc, imp) in dropped.get((s.model, ev, count), ())
    for b in sorted(grid['budgets']):
        for s in ordered:
            if s.budget != b or excluded(s):
                continue
            imp, alloc, ev, count = s.values
            records.append((('all', alloc, b, imp, s.model, ev, count),
                            {'score_mean': float(np.mean(s.folds[:n]))}))
        if b in schedule['checkpoints']:
            for key, pairs in _compute_tail_prunes(
                    records, b, schedule['tail_drop_per_checkpoint'],
                    schedule['min_configs_per_model'], search.direction < 0).items():
                dropped[key].update(pairs)
    votes = dict(schedule['axis_vote_rules'], allocation_method=dict(
        top_n=schedule['strategy_top_n'], threshold=schedule['final_strategy_threshold']))
    positions = dict(allocation_method=1, importance_method=3, internal_evaluator=5, rep_count=6)
    cut = {}
    for field, rule in votes.items():
        i = positions[field]
        groups = defaultdict(list)
        for key, data in records:
            _, alloc, _, imp, model, ev, count = key
            if (alloc, imp) not in dropped.get((model, ev, count), ()):
                groups[key[:i] + key[i+1:]].append((key[i], data['score_mean']))
        members = {v for group in groups.values() for v, _ in group}
        if len(members) <= rule['top_n']:
            continue
        points = Counter()
        for group in groups.values():
            group.sort(key=lambda pair: -search.direction * pair[1])
            points.update(v for v, _ in group[:rule['top_n']])
        removed = {v for v in members if points[v] < rule['threshold'] * len(groups)}
        if field != 'allocation_method' and removed == members:
            removed = set(sorted(removed, key=str)[:-1])
        cut[field] = removed
    keep = [s for s in ordered if not excluded(s) and
            all(v not in cut.get(k, ()) for k, v in zip(
                ('importance_method', 'allocation_method', 'internal_evaluator', 'rep_count'), s.values))]
    return Search(search.identity, keep, 0)


def fold_scores(search, held, training):
    def score(s):
        return fmean(x for i, x in enumerate(s.folds) if i != held) if training else s.folds[held]
    return replace(search, scores=[replace(s, mean=score(s),
                      seconds=s.seconds if training or s.seconds is None else s.seconds/len(s.folds))
                      for s in search.scores])


def assess(reference, source, grid, single, *, paired=False):
    """Measure the reachable score on each model and budget, with ties retained."""
    scores = reference.scores
    direction = reference.direction
    y = direction * np.array([s.mean for s in scores])
    measured = np.array([s.seconds if s.seconds is not None else np.nan for s in scores])
    masks = {}
    for i, k in enumerate(('importance_methods','allocation_methods','internal_evaluators','rep_counts')):
        masks[k] = {v: np.array([s.values[i] == v or (i == 2 and v == 'match'
                               and s.values[i] == s.model) for s in scores]) for v in grid[k]}
    ids = defaultdict(list)
    for i, s in enumerate(scores):
        ids[s.group].append(i)
    groups = {k: np.array(v) for k, v in ids.items()}
    original = {k: y[v].max() for k, v in groups.items()}
    source_keys = {(s.group, s.values) for s in source.scores}
    # Withheld scores must always come from the withheld fold. Paired runs
    # also have their own measured scores for the same configurations.
    rescored = {m: max((s.mean for s in scores if s.model == m and
                        (s.group, s.values) in source_keys), key=lambda x: direction*x, default=None)
                for m in grid['models']}
    if paired:
        source_best = {m: max((s.mean for s in source.scores if s.model == m),
                              key=lambda x: direction*x) for m in grid['models']}
    else:
        source_best = rescored
    cache = {}
    def evaluate(lists):
        key = tuple(tuple(v) for v in lists.values())
        if key in cache:
            return cache[key]
        keep = np.ones(len(y), dtype=bool)
        for field, vals in lists.items():
            keep &= np.logical_or.reduce([masks[field][v] for v in vals])
        result = {}
        for model in grid['models']:
            by_budget = []
            for group, idx in groups.items():
                if group[0] != model:
                    continue
                sub = idx[keep[idx]]
                if not len(sub):
                    cache[key] = None
                    return None
                a, b = float(original[group]*direction), float(y[sub].max()*direction)
                if a != b:
                    by_budget.append([group[1], a, b, against_single(a, b, single.get(model), direction)])
            idx = np.concatenate([v for k,v in groups.items() if k[0] == model])
            sub = idx[keep[idx]]
            a, b = float(y[idx].max()*direction), float(y[sub].max()*direction)
            base = single.get(model)
            gain = direction*(a-base) if base is not None else None
            result[model] = dict(best=a, reduced=b, single=base,
                advantage=against_single(a,b,base,direction),
                gain_kept=100*direction*(b-base)/gain if gain and gain > 0 else None,
                budgets_changed=by_budget, kept=len(sub), total=len(idx),
                seconds=float(measured[sub].sum()) if np.isfinite(measured[sub]).all() else None,
                full_seconds=float(measured[idx].sum()) if np.isfinite(measured[idx]).all() else None,
                source_best=source_best[model])
            if paired:
                result[model]['source_best_on_full'] = rescored[model]
        cache[key] = result
        return result
    return evaluate


def sweep(dataset, grid, data, origin, coverage):
    evidence = setting_evidence([source for _, source, _, _ in data], grid)
    for fold, source, ref, single in data:
        evaluate = assess(ref, source, grid, single, paired=origin == 'ledger')
        common = dict(dataset=dataset, metric=ref.metric, fold=fold, origin=origin,
                      coverage=coverage, observed=len(source.scores))
        for criterion in ('absolute', 'relative', 'rank'):
            for count in range(1, len(grid['budgets']) + 1):
                for protect in (True, False):
                    entry = entry_cutoffs(evidence, criterion, count, protect)
                    start = 1 if criterion == 'rank' else 0
                    for cutoff in sorted({start} | {x for x in entry.values()
                                                   if math.isfinite(x) and x >= start}):
                        lists = lists_at(grid, entry, cutoff)
                        result = evaluate(lists) if all(lists.values()) else None
                        yield dict(common, criterion=criterion, budgets=count, protect=protect,
                                   cutoff=cutoff, kept=lists, models=result)


def historical(directory, dataset, manual, grid, baseline):
    path = directory/(dataset+'.slim.db')
    if not path.exists():
        print(dataset, 'no earlier general search', file=sys.stderr)
        return
    ref = read_search(path, grid['models'], tier='general')
    hand, complete = replay_hand_cuts(ref, dict(manual, budgets=grid['budgets']), grid)
    coverage = 'complete' if complete else 'partial'
    single = singles(baseline, dataset, ref, grid['models']) if baseline else {}
    yield from sweep(dataset, grid, [('whole', hand, ref, single)], 'hand', coverage)
    if not complete:
        return
    clean = calibrated(ref, grid)
    yield from sweep(dataset, grid, [('whole', clean, ref, single)], 'calibrated', coverage)
    for i in range(len(ref.scores[0].folds)):
        train, test = fold_scores(ref, i, True), fold_scores(ref, i, False)
        if len(train.scores[0].folds) > 2:
            train = replace(train, scores=[replace(s, folds=s.folds[:i]+s.folds[i+1:])
                                           for s in train.scores])
            held_base = singles(baseline, dataset, ref, grid['models'], held=i) if baseline else {}
            yield from sweep(dataset, grid, [(i, calibrated(train, grid), test, held_base)],
                             'withheld', coverage)
        else:
            print(dataset, 'too few folds to repeat calibrated vote with one withheld', file=sys.stderr)


def _from_export(payload):
    scores = []
    for row in payload['scores']:
        score = Score(**dict(row, values=tuple(row['values']), folds=tuple(row['folds'])))
        if (not all(math.isfinite(v) for v in score.folds)
                or score.mean != fmean(score.folds)
                or (score.seconds is not None and not math.isfinite(score.seconds))):
            raise ValueError('invalid exported score')
        scores.append(score)
    return Search(payload['identity'], scores, payload['incomplete'])


def exported_searches(path, grid):
    """Read one dataset at a time, requiring every outer fold exactly once."""
    from experiments.papers.plan import PAPER2_DATASETS
    from experiments.decided_grid import _table, ROW_ALIASES
    seen = set()
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for ds, rows in groupby(map(json.loads, stream), key=lambda row: row['dataset']):
            if ds not in PAPER2_DATASETS or ds in seen:
                raise ValueError('unexpected or repeated dataset in export')
            seen.add(ds)
            models = _table()[ROW_ALIASES.get(ds, ds)]['general']['models']
            data = []
            for i, row in enumerate(rows):
                if i == 0:
                    n = row['n_outer_folds']
                if (type(n) is not int or n < 2 or row['n_outer_folds'] != n
                        or type(row['fold']) is not int or row['fold'] != i):
                    raise ValueError(f'{ds} has inconsistent outer folds')
                if models != row['models']:
                    raise ValueError(f'{ds} has different models from the general search')
                source, full = _from_export(row['source']), _from_export(row['full'])
                validate_pair(f'{ds} fold {i}', source, full, models, grid)
                single = row['single']
                if not single.keys() <= set(models) or not all(map(math.isfinite, single.values())):
                    raise ValueError(f'{ds} fold {i} has invalid single view scores')
                data.append((i, source, full, single))
            if len(data) != n:
                raise ValueError(f'{ds} expected {n} outer folds, found {len(data)}')
            yield ds, models, data
    if not seen:
        raise ValueError('empty export')


def comparisons(path, *, ledger=False, export=False, baselines=None):
    from experiments.papers.plan import PAPER2_DATASETS
    from experiments.decided_grid import _table, ROW_ALIASES, full_space_lists
    from experiments._shared import FULL_BUDGETS
    grid = dict(full_space_lists(), budgets=FULL_BUDGETS)
    if ledger or export:
        pairs = paired_searches(path) if ledger else exported_searches(path, grid)
        for ds, models, data in pairs:
            current = dict(grid, models=models)
            complete = all(replay_hand_cuts(ref, current, current)[1] for _, _, ref, _ in data)
            yield from sweep(ds, current, data, 'ledger', 'complete' if complete else 'partial')
        return
    for ds in PAPER2_DATASETS:
        manual = _table()[ROW_ALIASES.get(ds, ds)]['general']
        current = dict(grid, models=manual['models'])
        yield from historical(path, ds, manual, current, baselines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ledger', action='store_true')
    mode.add_argument('--export', action='store_true')
    mode.add_argument('--baselines', type=Path, help='trusted earlier KIRBy baseline cache')
    args = parser.parse_args()
    for record in comparisons(**vars(args)):
        print(json.dumps(record, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
