"""Calibrate only from same-data clean searches. No defaults are installed."""
from pathlib import Path
import sys
import argparse
import csv
import json
from itertools import product
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.framework.frequency_votes import read, members, matrices, rates, FIELDS
from experiments.framework.clean_reduction import result, sizes, best


def prepare(directory):
    tables,axis = [],[]
    for row in read(directory/'frequency.jsonl.gz'):
        t,a = matrices([row['src']],row['grid'],240,check=True)
        tables.append(t)
        axis.append(a)
    np.savez_compressed(directory/'votes.npz',tables=np.stack(tables,axis=1),
                        axis=np.stack(axis,axis=2))


def studies(directory,weight='equal',eligible=False):
    rows = list(read(directory/'frequency.jsonl.gz'))
    with np.load(directory/'votes.npz') as db:
        tables,axis = db['tables'],db['axis']
    if weight!='equal':
        with np.load(directory/(weight+'.npz')) as db:
            tables = db['tables']
    for method in ('count','share','eligible_share','budgets','eligible_budgets','axis','eligible_axis'):
        if weight!='equal' and method.endswith('axis'):
            continue
        matrix = axis[int(method=='eligible_axis')] if method.endswith('axis') else tables
        for models,unseen in product(('either','pooled'),(True,False)):
            if eligible and unseen:
                continue
            data = rates(matrix,method,models,unseen)
            if eligible:
                restore = np.array([r['source'] in ('pruned','calibrated') for r in rows])
                data = np.where((data<0)&restore[None,:,None],np.inf,data)
            yield rows,(method,models,'eligible' if eligible else unseen),data


class Panel:
    def __init__(self,rows):
        self.rows = rows
        self.main = np.array([r['source']!='hand' for r in rows])
        self.complete = self.main & np.array([r['complete'] for r in rows])
        self.keys = members(rows[0]['grid'])
        self.axes = [np.array([i for i,(f,_) in enumerate(self.keys) if f==field]) for field in FIELDS]
        self.own = np.array([[self.keys.index((FIELDS[2],m)) if (FIELDS[2],m) in self.keys
                              else -1 for m in r['grid']['models']] for r in rows])
        self.match = self.keys.index((FIELDS[2],'match'))
        self.winners = {}
        for table in ['src','ref']:
            requirements = []
            for j,r in enumerate(rows):
                search = r[table]
                for m in r['grid']['models']:
                    group = [s for s in search.scores if s.model==m]
                    score = best(group,search.direction)
                    # These particular tables have unique winners. General
                    # tied tables require a union over tied configurations.
                    if sum(s.mean==score.mean for s in group)!=1:
                        raise ValueError('tied winner in calibration data')
                    for a,(field,value) in enumerate(zip(FIELDS,score.values)):
                        ix = [i for i,(f,v) in enumerate(self.keys) if field==f and
                              (v==value or (v=='match' and value==m and a==2))]
                        requirements.append((j,a,ix[0],ix[-1]))
            self.winners[table] = np.array(requirements).T

    def strength(self,data,table):
        j,a,i,k = self.winners[table]
        return np.maximum(data[:,j,i],data[:,j,k]).reshape(len(data),len(self.rows),2,4)

    def factors(self,keep):
        counts = [keep[:,:,ix].sum(axis=2) for ix in self.axes]
        counts[2] *= 2
        for m in range(2):
            own = self.own[:,m]
            counts[2] -= (keep[:,:,self.match] & (own>=0) &
                          keep[:,np.arange(len(own)),own])
        return np.stack(counts,axis=-1)

    def limits(self,data,full,mask=None):
        mask = self.main if mask is None else mask
        low = self.strength(data,'src')
        if full:
            low = np.minimum(low,self.strength(data,'ref'))
        return low[:,mask].min(axis=(1,2))

    def lists(self,keep):
        return {f+'s':[v for (field,v),yes in zip(self.keys,keep) if field==f and yes]
                for f in FIELDS}

    def metrics(self,keep):
        factor = self.factors(keep)
        counts = np.prod(factor,axis=2)*8
        out = dict(planned=counts[:,self.main].sum(axis=1),
                   complete=counts[:,self.complete].sum(axis=1),
                   hand=counts[:,~self.main].sum(axis=1))
        for table in ['src','ref']:
            lost = ~self.strength(keep,table).all(axis=-1)
            out[table] = lost[:,self.main].sum(axis=(1,2))
            out['full_'+table] = lost[:,self.complete].sum(axis=(1,2))
            out['hand_'+table] = lost[:,~self.main].sum(axis=(1,2))
        return out


def screen(directory):
    panel = None
    for rows,key,data in studies(directory):
        if panel is None:
            panel = Panel(rows)
        for full in (False,True):
            limits = panel.limits(data,full)
            for separate in (False,True):
                cuts = limits if separate else np.repeat(limits.min(axis=1)[:,None],4,axis=1)
                valid = (cuts>0).all(axis=1)
                if not valid.any():
                    continue
                keep = np.zeros_like(data,dtype=bool)
                for a,ix in enumerate(panel.axes):
                    keep[:,:,ix] = data[:,:,ix]>=cuts[:,a,None,None]
                scores = panel.metrics(keep)
                for i in np.flatnonzero(valid):
                    yield dict(method=key[0],models=key[1],unseen=key[2],full=full,
                               separate=separate,x=int(i+1),cuts=cuts[i].tolist(),
                               **{k:int(v[i]) for k,v in scores.items()})


def options(directory,full,hand=False,rounded=False,max_x=240,weight='equal',eligible=False):
    """All per-axis upper cutoffs that keep the observed winners reachable.

    Any stricter threshold for the same method and X drops a required value.
    """
    panel = None
    for rows,key,data in studies(directory,weight,eligible):
        if panel is None:
            panel = Panel(rows)
        data = data[:max_x]
        limits = panel.limits(data,full)
        if hand:
            limits = np.minimum(limits,panel.limits(data,False,~panel.main))
        if rounded and key[0]!='count':
            limits = np.floor(limits*100+1e-9)/100
        keep = np.zeros_like(data,dtype=bool)
        for a,ix in enumerate(panel.axes):
            keep[:,:,ix] = data[:,:,ix]>=limits[:,a,None,None]
        factors = panel.factors(keep)
        for a in range(4):
            for x in np.flatnonzero((limits[:,a]>0)&np.isfinite(limits[:,a])):
                yield panel,a,(*key,int(x+1),float(limits[x,a])),factors[x,:,a],keep[x]


def frontier(items,mask):
    """Remove choices whose counts are no smaller on every calibration dataset."""
    result = []
    for rule,cost,keep in items:
        x = cost[mask]
        if any(np.all(other[1][mask]<=x) for other in result):
            continue
        result = [other for other in result if not np.all(x<=other[1][mask])]
        result.append((rule,cost,keep))
    return result


def optimize(directory,full,hand=False,rounded=False,max_x=240,weight='equal',eligible=False):
    """Exact minimum total count over independent frequency rules for four axes."""
    axes = [[] for _ in FIELDS]
    for panel,a,rule,cost,keep in options(directory,full,hand,rounded,max_x,weight,eligible):
        axes[a].append((rule,cost,keep))
    def solve(allowed):
        parts = [frontier((t for t in items if allowed(t[0])),panel.main) for items in axes]
        if any(not p for p in parts):
            return None
        best_cost = np.inf
        last = np.stack([t[1][panel.main] for t in parts[3]])
        for i,j,k in product(*parts[:3]):
            cost = last @ ((i[1]*j[1]*k[1])[panel.main])
            if cost.min()<best_cost:
                best_cost = cost.min()
                chosen = (i,j,k,parts[3][cost.argmin()])
        keep = np.zeros_like(chosen[0][2])
        for ix,(_,_,mask) in zip(panel.axes,chosen):
            keep[:,ix] = mask[:,ix]
        scores = {k:int(v[0]) for k,v in panel.metrics(keep[None]).items()}
        assert scores['planned']==best_cost*8
        return [t[0] for t in chosen],scores
    for name,allowed in [('counts',lambda r:r[0]=='count'),('placements',lambda r:not r[0].endswith('axis')),
                         ('axis',lambda r:r[0].endswith('axis')),('all',lambda r:True)]:
        yield name,solve(allowed)
