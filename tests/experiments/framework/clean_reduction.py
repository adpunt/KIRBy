"""Clean same-data comparison. Each output row is one model across all budgets."""
import argparse
import ast
import csv
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.framework.compare_reduction_rules import (
    calibrated, replay_hand_cuts, singles, read_search, exported_searches, _from_export)
from experiments.framework.reduced_search import against_single
from experiments.framework.clean_cutoffs import candidates, sizes
from experiments.decided_grid import _table, ROW_ALIASES, full_space_lists
from experiments._shared import FULL_BUDGETS
from experiments.reduced_search import FIELDS


def best(rows, sign):
    return max(rows,key=lambda s:sign*s.mean,default=None)


def describe(s):
    return json.dumps((s.budget,*s.values),separators=(',',':')) if s else None


def result(src, ref, model, base, lists, planned):
    sign = ref.direction
    before = [s for s in src.scores if s.model==model]
    available = [s for s in ref.scores if s.model==model]
    surviving = [s for s in before if s.inside(lists)]
    after = [s for s in available if s.inside(lists)]
    original, kept, full, reduced = [best(rows,sign) for rows in (before,surviving,available,after)]
    def loss(x,y):
        return sign*(x.mean-y.mean) if y else None
    def gain(x,y):
        if base is not None and y and sign*(x.mean-base)>0:
            return 100*(y.mean-base)/(x.mean-base)
    def advantage(x,y):
        return against_single(x.mean,y.mean,base,sign) if y else 'unscored'
    def ties(rows):
        return sum(s.mean==original.mean for s in rows)
    return dict(model=model,metric=ref.metric,original=original.mean,
                survivor=kept.mean if kept else None,loss=loss(original,kept),
                base=base,advantage=advantage(original,kept),gain_pct=gain(original,kept),
                reference=full.mean,reduced=reduced.mean if reduced else None,
                loss_vs_reference=loss(full,reduced),reference_gain_pct=gain(full,reduced),
                reference_advantage=advantage(full,reduced),source_rows=len(before),
                surviving_rows=len(surviving),planned_rows=planned,scored_rows=len(after),
                reference_rows=len(available),original_ties=ties(before),ties_kept=ties(surviving),
                original_settings=describe(original),survivor_settings=describe(kept),
                reference_settings=describe(full),reduced_settings=describe(reduced))


def historical(directory,baseline,cache,grid):
    from experiments.papers.plan import PAPER2_DATASETS
    for ds in PAPER2_DATASETS:
        path = directory/(ds+'.slim.db')
        if not path.exists():
            print(ds,'missing',file=sys.stderr)
            continue
        manual = _table()[ROW_ALIASES.get(ds,ds)]['general']
        current = dict(grid,models=manual['models'])
        if cache:
            with gzip.open(cache/f'{ds}-{path.stat().st_mtime_ns}.json.gz','rt') as f:
                data = json.load(f)
            if data['models']!=manual['models'] or data['path']!=str(path.resolve()):
                raise ValueError('score cache from a different search')
            ref = _from_export(data)
        else:
            ref = read_search(path,current['models'],tier='general')
        if len({(s.group,s.values) for s in ref.scores})!=len(ref.scores) or any(
                not s.inside(current) for s in ref.scores):
            raise ValueError(f'{ds} duplicate or out of grid')
        hand,complete = replay_hand_cuts(ref,dict(manual,budgets=FULL_BUDGETS),current)
        bases = singles(baseline,ds,ref,current['models'])
        origin,src = ('calibrated',calibrated(ref,current)) if complete else ('partial',ref)
        yield ds,current,origin,complete,[('whole',src,ref,bases)]
        yield ds,current,'hand',complete,[('whole',hand,ref,bases)]


def rows(ds,grid,origin,complete,data):
    from kirby.find_best_hybrid import _matched_evaluator_name
    searches = [src for _,src,_,_ in data]
    if any(_matched_evaluator_name(m)!=m for m in grid['models']):
        raise ValueError('unsupported evaluator mapping')
    if any(len(ast.literal_eval(s.identity['rep_pool']))<=max(v for v in grid['rep_counts']
           if v is not None) for s in searches):
        raise ValueError('representation counts overlap for this pool')
    expected = {(m,b) for m in grid['models'] for b in grid['budgets']}
    if any({s.group for s in src.scores}!=expected for src in searches):
        raise ValueError(f'{ds} missing model or budget')
    cache = {}
    for rule,lists in candidates(searches,grid,[b for _,_,_,b in data]):
        if rule in ('best 1','conditional 3'):
            verify_winners(data,grid,lists,minimum=rule=='best 1')
        planned = sizes(lists,grid)
        for fold,src,ref,bases in data:
            for m in grid['models']:
                key = (fold,m,tuple(tuple(lists[f+'s']) for f in FIELDS))
                if key not in cache:
                    cache[key] = result(src,ref,m,bases.get(m),lists,planned[m])
                row = cache[key]
                if complete and planned[m]!=row['scored_rows']:
                    raise ValueError(f'{ds} count mismatch')
                yield dict(dataset=ds,source=origin,complete=complete,fold=fold,rule=rule,
                           **row,lists=json.dumps(lists,separators=(',',':')))


def verify_winners(data,grid,lists,minimum=True):
    """Independent enumeration and score check for the proposed exact rule."""
    from experiments.framework.clean_reduction_audit import audit, minimum_planned
    planned = sizes(lists,grid)
    for _,src,ref,bases in data:
        if minimum and len(data)==1 and minimum_planned(src,grid)!=sum(planned.values()):
            raise ValueError('smaller winner-preserving space found')
        for table in (src,ref):
            independent = audit(table,lists,grid,bases)
            for m,v in independent.items():
                row = result(table,table,m,bases.get(m),lists,planned[m])
                if (v['gap']!=row['loss'] or v['kept']!=row['surviving_rows'] or
                        v['ties_kept']!=row['ties_kept'] or (table is src and v['gap']!=0)):
                    raise ValueError(f'{m} winner audit failed')


def inputs(args):
    grid = dict(full_space_lists(),budgets=FULL_BUDGETS)
    if args.export:
        for ds,models,data in exported_searches(args.path,grid):
            current = dict(grid,models=models)
            complete = all(replay_hand_cuts(ref,current,current)[1] for _,_,ref,_ in data)
            yield ds,current,'pruned',complete,data
    else:
        yield from historical(args.path,args.baseline,args.cache,grid)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--export',action='store_true')
    args = p.parse_args()
    if not args.export and not args.baseline:
        p.error('supply the trusted historical baseline directory')
    writer = None
    for data in inputs(args):
        for row in rows(*data):
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
