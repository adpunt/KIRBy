"""Test rank and scaled score thresholds by leaving out related datasets together.

For each budget count find the smallest rank preserving all tied best scores
on training datasets and every recorded hybrid beating both bases under noise.
Compare one common threshold with separate thresholds for the four lists.
No threshold is installed. Partial searches constrain the rules but contribute
no timing estimates to the choice. Scores from withheld folds are used only
for assessment of a list derived without those scores.
"""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys
import json
import gzip
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.framework.compare_reduction_rules import (
    calibrated, fold_scores, read_search, replay_hand_cuts, setting_evidence,
    entry_cutoffs, singles, assess)
from experiments.framework.summarise_reduction_rules import noise_losses, noisy_cases
from experiments.reduced_search import FIELDS, Score, Search
from experiments.decided_grid import _table, ROW_ALIASES, full_space_lists
from experiments._shared import FULL_BUDGETS
from experiments.framework.selected_reduction_scores import selected_scores, selected_singles
from experiments.framework.matched_single_scores import matched_folds


def family(ds):
    for group in ('herg', 'adme_', 'abagym_', 'flab_', 'nt_', 'tz_', 'ginkgo_'):
        if ds.startswith(group):
            return group.rstrip('_')
    if ds in ('bh_doyle_plates', 'buchwald_hartwig'):
        return 'buchwald'
    return ds


def saved_scores(directory, ds, grid, cache):
    """Cache only extracted scores. Invalidate when the source database changes."""
    path = directory/(ds+'.slim.db')
    target = cache/f'{ds}-{path.stat().st_mtime_ns}.json.gz' if cache else None
    if target and target.exists():
        with gzip.open(target,'rt') as f:
            data = json.load(f)
        if data['models'] != list(grid['models']) or data['path']!=str(path.resolve()):
            raise ValueError('score cache from a different search')
        rows = [Score(**dict(s,values=tuple(s['values']),folds=tuple(s['folds'])))
                for s in data['scores']]
        return Search(data['identity'],rows,data['incomplete'])
    ref = read_search(path,grid['models'],tier='general')
    if target:
        with gzip.open(target,'xt',compresslevel=1) as f:
            json.dump(dict(asdict(ref),models=grid['models'],path=str(path.resolve())),f)
    return ref


def experiments(directory, baseline, noise, cache=None):
    from experiments.papers.plan import PAPER2_DATASETS
    for ds in PAPER2_DATASETS:
        path = directory/(ds+'.slim.db')
        if not path.is_file():
            continue
        manual = _table()[ROW_ALIASES.get(ds,ds)]['general']
        grid = dict(full_space_lists(), models=manual['models'], budgets=FULL_BUDGETS)
        print(ds,file=sys.stderr,flush=True)
        ref = saved_scores(directory,ds,grid,cache)
        hand, complete = replay_hand_cuts(ref, dict(manual, budgets=FULL_BUDGETS), grid)
        cases = noisy_cases(ds,noise)
        for held in [None, *range(len(ref.scores[0].folds))]:
            base = singles(baseline, ds, ref, grid['models'], held=held)
            test = ref if held is None else fold_scores(ref,held,False)
            for kind in (['hand','calibrated'] if complete else ['partial']):
                train = ref if kind=='calibrated' else hand
                if held is not None:
                    train = fold_scores(train,held,True)
                    train = replace(train, scores=[replace(s,folds=s.folds[:held]+s.folds[held+1:])
                                                   for s in train.scores])
                src = calibrated(train,grid) if kind=='calibrated' else train
                trial = Trial(ds,kind,grid,ref,src,test,base,held,cases if held is None else [])
                if kind=='calibrated' and held is not None:
                    trial.selected_base = selected_singles(ref, held, matched_folds(
                        baseline, ds, ref, grid['models']))
                    trial.selected = {}
                yield trial


def scaled_entries(src, grid, evidence):
    """Divide the shortfall by the distance from best to median at this budget.

    A tied median gives no usable scale. Count only exact wins in this case.
    """
    scale = {}
    for group, scores in src.groups(grid['models']).items():
        y = [src.direction*s.mean for s in scores]
        scale[group] = max(y)-median(y)
    values,protected = evidence
    scaled = {}
    for key,models in values.items():
        scaled[key] = {}
        for m, budgets in models.items():
            scaled[key][m] = {}
            for b,(gap,rel,rank) in budgets.items():
                d = scale[m,b]
                scaled[key][m][b] = (gap/d if d else (float('inf') if gap else 0),rel,rank)
    return {k:entry_cutoffs((scaled,protected),'absolute',k,True) for k in range(1,9)}


class Trial:
    def __init__(self,ds,kind,grid,ref,src,test,base,held,cases):
        self.ds, self.kind, self.held = ds,kind,held
        self.grid, self.ref, self.base, self.cases = grid,ref,base,cases
        self.evaluate = assess(test,src,grid,base)
        self.evidence = setting_evidence([src],grid)
        self.entries = {k:entry_cutoffs(self.evidence,'rank',k,True) for k in range(1,9)}
        self.rank = self.entries
        self.guarded = {k:{key:0 if any(len(budgets)<k for budgets in
                             self.evidence[0][key].values()) else value
                           for key,value in entries.items()} for k,entries in self.rank.items()}
        self.scaled = scaled_entries(src, grid, self.evidence)
        self.required = []
        self.scales = {}
        for model in grid['models']:
            rows = [s for s in test.scores if s.model==model]
            best = max(test.direction*s.mean for s in rows)
            self.scales[model] = best-median(test.direction*s.mean for s in rows)
            self.required.extend(s for s in rows if test.direction*s.mean==best)
        for _,winners,_ in noise_losses(cases,grid):
            self.required.extend(winners)

    def lists(self, rules):
        result = {}
        for field,(k,n) in zip(FIELDS,rules):
            name = field+'s'
            result[name] = [v for v in self.grid[name] if not k or self.entries[k][field,v]<=n]
        return result

    def minimum(self, field, k):
        i = FIELDS.index(field)
        entry = self.entries[k]
        def rank(s):
            v = s.values[i]
            r = entry.get((field,v),float('inf'))
            if i==2 and v==s.model:
                r = min(r,entry[field,'match'])
            return r
        return max([0 if self.entries is self.scaled else 1]+[rank(s) for s in self.required])

    def passes(self,k,n,tolerance):
        lists = self.lists([(k,n)]*4)
        models = self.evaluate(lists)
        if not models or any(not kept for _,_,kept in noise_losses(self.cases,lists)):
            return False
        return all(v['advantage']!='advantage lost' and
                   abs(v['best']-v['reduced'])<=tolerance*self.scales[m]
                   for m,v in models.items())

    def threshold(self,k,tolerance):
        """Membership grows monotonically. Find the first admissible threshold."""
        start = 0 if self.entries is self.scaled else 1
        points = sorted({start}|{x for x in self.entries[k].values()
                                 if start<=x<float('inf')})
        lo,hi = 0,len(points)
        while lo<hi:
            mid = (lo+hi)//2
            if self.passes(k,points[mid],tolerance):
                hi = mid
            else:
                lo = mid+1
        return points[lo] if lo<len(points) else float('inf')


def choose(trials, separate):
    """Maximise mean fraction of full fit time saved across complete datasets.

    For separate thresholds optimise each list alone, then check the joint
    effect. This is not an exhaustive search over combinations of four rules.
    """
    timed = [t for t in trials if t.kind=='calibrated' and t.held is None]
    def optimise(fields):
        candidates = [(0,0,0)]
        for k in range(1,9):
            n = max(t.minimum(f,k) for t in trials for f in fields)
            if n==float('inf'):
                continue
            rule = [(k,n) if f in fields else (0,0) for f in FIELDS]
            saved = 0
            for t in timed:
                rows = t.evaluate(t.lists(rule)).values()
                saved += 1-sum(r['seconds'] for r in rows)/sum(r['full_seconds'] for r in rows)
            candidates.append((-saved,k,n))
        return min(candidates)[1:]
    return [optimise([f]) for f in FIELDS] if separate else [optimise(FIELDS)]*4


def report(t, rules, name, excluded):
    lists = t.lists(rules)
    result = t.evaluate(lists)
    if not excluded and name.endswith(('common','separate')):
        assert all(s.inside(lists) for s in t.required)
    noise = []
    for case,winners,kept in noise_losses(t.cases,lists):
        noise.append([len(winners),len(kept),max(abs(s.mean-case['base']) for s in winners)])
    selected = None
    if hasattr(t,'selected'):
        key = tuple(tuple(v) for v in lists.values())
        if key not in t.selected:
            t.selected[key] = selected_scores(t.ref,t.held,lists,t.grid,t.selected_base)
        selected = t.selected[key]
    return dict(dataset=t.ds, family=family(t.ds), origin=t.kind, held=t.held, selected=selected,
                metric=t.ref.metric, excluded=excluded, name=name, rules=rules, kept=lists,
                models=result, noise=noise, cases=len(t.cases), scales=t.scales)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('directory','baseline','noise'):
        p.add_argument(arg,type=Path)
    p.add_argument('--cache',type=Path)
    a = p.parse_args()
    if a.cache:
        a.cache.mkdir(exist_ok=True)
    trials = list(experiments(a.directory,a.baseline,a.noise,a.cache))
    for criterion in ('rank','scaled','guarded'):
        for t in trials:
            t.entries = getattr(t,criterion)
        compare(trials,criterion)


def compare(trials,criterion):
    tolerances = (0,.01,.05,.10,.25)
    limits = {(t,k,tol):t.threshold(k,tol) for t in trials
              for k in range(1,9) for tol in tolerances}
    for excluded in [None,*sorted({family(t.ds) for t in trials})]:
        train = [t for t in trials if family(t.ds)!=excluded]
        choices = {name:choose(train,sep) for name,sep in [('common',False),('separate',True)]}
        if not excluded and criterion!='scaled':
            choices.update({f'rank{n}at{k}':[(k,n)]*4 for k,n in [(1,1),(6,4),(2,5),(3,9)]})
        if criterion!='rank':
            choices = {criterion+'_'+key:value for key,value in choices.items()}
        for tol in tolerances:
            candidates = [(0,0,0)]
            for k in range(1,9):
                n = max(limits[t,k,tol] for t in train)
                if n==float('inf'):
                    continue
                saved = 0
                for t in train:
                    if t.kind=='calibrated' and t.held is None:
                        rows = t.evaluate(t.lists([(k,n)]*4)).values()
                        saved += 1-sum(r['seconds'] for r in rows)/sum(r['full_seconds'] for r in rows)
                candidates.append((-saved,k,n))
            key = criterion+f'_loss_{tol}'
            choices[key] = [min(candidates)[1:]]*4
        for t in trials:
            if excluded and family(t.ds)!=excluded:
                continue
            for name,rules in choices.items():
                print(json.dumps(report(t,rules,name,excluded),allow_nan=False))


if __name__=='__main__':
    main()
