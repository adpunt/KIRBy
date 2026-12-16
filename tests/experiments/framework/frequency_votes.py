"""Frequency of settings among the top X clean configurations at each budget."""
import argparse
import gzip
import json
from math import lcm
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.framework.clean_reduction import inputs
from experiments.reduced_search import FIELDS, Score, Search


def members(grid):
    return [(f,v) for f in FIELDS for v in grid[f+'s']]


def votes(search,grid,max_top,weight='equal'):
    """Return [rank cutoff, model, value, statistic]. Count all boundary ties."""
    keys = members(grid)
    result = np.zeros((max_top,len(grid['models']),len(keys),6),dtype=np.int64)
    ranks = np.arange(1,max_top+1)
    groups = search.groups(grid['models'])
    peak = {key:max(search.direction*s.mean for s in group) for key,group in groups.items()}
    for (m,b),rows in groups.items():
        rank = 1+sum(v>peak[m,b] for (model,_),v in peak.items() if model==m)
        n = len(grid['budgets'])
        # Use integer multiples for reciprocal ranks so exact ties stay equal.
        multiplier = {'equal':1,'linear':n+1-rank,
                      'inverse':lcm(*range(1,n+1))//rank}[weight]
        rows.sort(key=lambda s:-search.direction*s.mean)
        scores = np.array([-search.direction*s.mean for s in rows])
        end = np.searchsorted(scores,scores[np.minimum(ranks,len(rows))-1],side='right')
        count = result[:,grid['models'].index(m)]
        count[:,:,1] += end[:,None]*multiplier
        count[:,:,3] += multiplier
        for i,(field,value) in enumerate(keys):
            j = FIELDS.index(field)
            target = m if j==2 and value=='match' else value
            eligible = np.fromiter((s.values[j]==target for s in rows),int)
            if not eligible.any():
                continue
            hits = np.cumsum(eligible)[end-1]
            count[:,i,0] += hits*multiplier
            count[:,i,2] += (hits>0)*multiplier
            count[:,i,4] += multiplier
            count[:,i,5] += end*multiplier
    return result


def rates(matrix,method,models,unseen):
    """Fold observations are summed before computing each model's rate."""
    numerator,denominator = {
        'count':(0,None),'share':(0,1),'budgets':(2,3),'budget_count':(2,None),
        'eligible_share':(0,5),'eligible_budgets':(2,4),
        'axis':(0,1),'eligible_axis':(0,1)}[method]
    present = matrix[...,4].sum(axis=-2)>0
    if models=='pooled':
        matrix = matrix.sum(axis=-3,keepdims=True)
    hits = matrix[...,numerator]
    if denominator is None:
        scores = hits.astype(float)
    else:
        denom = matrix[...,denominator]
        scores = np.divide(hits,denom,out=np.zeros_like(hits,dtype=float),where=denom>0)
    return np.where(present,scores.max(axis=-2),np.inf if unseen else -1.)


def save(args):
    with gzip.open(args.output,'xt',compresslevel=1) as out:
        for ds,grid,source,complete,data in inputs(args):
            for fold,src,ref,base in data:
                index = {(s.group,s.values):i for i,s in enumerate(ref.scores)}
                ids = [index[s.group,s.values] for s in src.scores]
                if any(ref.scores[i].mean!=s.mean for i,s in zip(ids,src.scores)):
                    raise ValueError('historical replay requires identical scores')
                row = dict(ds=ds,grid=grid,source=source,complete=complete,fold=fold,base=base,
                           ids=ids,metric=ref.metric,pool=ref.identity['rep_pool'],
                           ref=[[s.model,s.budget,s.values,s.mean] for s in ref.scores])
                print(json.dumps(row,separators=(',',':'),allow_nan=False),file=out)


def read(path):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            r = json.loads(line)
            scores = [Score(m,b,tuple(v),x,(x,),None) for m,b,v,x in r.pop('ref')]
            identity = dict(metric=r['metric'],rep_pool=r['pool'])
            r['ref'] = Search(identity,scores,0)
            r['src'] = Search(identity,[scores[i] for i in r.pop('ids')],0)
            yield r


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Extract historical clean scores for comparisons')
    parser.add_argument('path',type=Path)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.set_defaults(export=False)
    save(parser.parse_args())


def matrices(searches,grid,max_top,check=False):
    """Sum votes over outer folds before applying a dataset-wide threshold."""
    from experiments.framework.axis_frequency import axis_frequency
    from experiments.framework.audit_frequency import audit_votes
    keys = members(grid)
    def ordered(d):
        return np.array([[d[k,v,m] for k,v in keys] for m in grid['models']])
    total = 0
    axis = np.zeros((2,5,len(grid["models"]),len(keys),6),dtype=np.int32)
    for search in searches:
        if set(search.groups(grid['models']))!={(m,b) for m in grid['models'] for b in grid['budgets']}:
            raise ValueError('need both models at every budget')
        table = votes(search,grid,max_top)
        if check:
            for x in (1,3,10,max_top):
                if x<=max_top:
                    np.testing.assert_array_equal(table[x-1],ordered(audit_votes(search,grid,x)))
        total += table
        for i in range(5):
            for mode in range(2):
                data = ordered(axis_frequency(search,grid,i+1,bool(mode)))
                axis[mode,i,:,:,:2] += data
                if mode:
                    axis[:,i,:,:,4] += data[:,:,1]
    return total,axis


def frequency_lists(searches,grid,rules,weight,restore):
    """One shared set of lists. A setting may qualify on any outer fold.

    Each rule is (method, model aggregation, top X, threshold). Raw inverse
    votes are expressed in units of the highest-ranked budget. The caller
    supplies the entire ordered set of clean searches and their eligible grid.
    """
    if not searches or len(rules)!=4:
        raise ValueError('expected clean searches and four rules')
    keys = members(grid)
    passed = np.zeros(len(keys),bool)
    seen = np.zeros(len(keys),bool)
    for search in searches:
        if set(search.groups(grid['models']))!={(m,b) for m in grid['models'] for b in grid['budgets']}:
            raise ValueError('missing model or budget')
        max_top = max(x for _,_,x,_ in rules)
        if any(method.endswith('axis') for method,_,_,_ in rules):
            if weight!='equal':
                raise ValueError('grouped votes use equal budgets')
            table,axis = matrices([search],grid,max_top)
        else:
            table = votes(search,grid,max_top,weight)
        seen |= table[0,:,:,4].sum(axis=0)>0
        for f,(method,aggregation,x,threshold) in zip(FIELDS,rules):
            tensor = axis[int(method=='eligible_axis')] if method.endswith('axis') else table
            score = rates(tensor[x-1],method,aggregation,False)
            if weight=='inverse' and method in ('count','budget_count'):
                score = score/lcm(*range(1,len(grid['budgets'])+1))
            passed |= np.array([name==f for name,v in keys]) & (score>=threshold)
    if restore:
        passed |= ~seen
    return {f+'s':[v for (key,v),keep in zip(keys,passed) if key==f and keep] for f in FIELDS}
