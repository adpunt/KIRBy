"""Candidate rules for two models sharing one dataset-wide search space.

Only the supplied clean source scores influence the lists. No base, full
comparison score or score from another dataset enters the decision.
"""
from math import prod

from experiments.reduced_search import FIELDS, entry_cutoffs, lists_at, setting_evidence


def sizes(lists, grid):
    factor = len(grid['budgets'])*prod(len(lists[k+'s']) for k in FIELDS if k!='internal_evaluator')
    return {m:factor*len({m if v=='match' else v for v in lists['internal_evaluators']})
            for m in grid['models']}


def restore_unseen(lists,grid,evidence):
    return {k+'s':[v for v in grid[k+'s'] if v in lists[k+'s'] or not evidence[0][k,v]]
            for k in FIELDS}


def conditional_space(searches,grid,depth):
    """Try successively smaller expansions until each model benefits."""
    evidence = setting_evidence(searches,grid)
    exact = minimum_space(searches,grid)
    if restore_unseen(exact,grid,evidence)==exact:
        return exact
    counts = {m:sum(s.model==m for search in searches for s in search.scores)
              for m in grid['models']}
    for n in range(depth,0,-1):
        expanded = restore_unseen(minimum_space(searches,grid,n),grid,evidence)
        if all(len(searches)*size<counts[m] for m,size in sizes(expanded,grid).items()):
            return expanded
    return exact


def ranked(search, model):
    """One entry per distinct setting combination, scored at its best budget."""
    rows = sorted((s for s in search.scores if s.model==model),
                  key=lambda s:(-search.direction*s.mean,s.budget,str(s.values)))
    return unique(rows)


def unique(rows):
    seen = {}
    for row in rows:
        seen.setdefault(row.values,row)
    return list(seen.values())


def minimum_space(searches, grid, depth=1, *, allowed=None):
    """Minimise the actual grid size while covering each model on every fold.

    For depth one, one tied winner is enough. Higher depths require that
    many distinct settings at least as good as the depth-th best. For ties
    at the boundary at depth >1 retain all ties. Keep both valid evaluator
    encodings during optimisation because 'match' can cover both models.
    """
    if not searches or len(set(grid['models']))!=2 or depth<1:
        raise ValueError('need clean searches for two models and a positive depth')
    axes = [k+'s' for k in FIELDS]
    bits = {(k,v):1<<i for i,(k,v) in enumerate((k,v) for k in axes for v in grid[k])}
    def encode(s):
        imp,alloc,ev,count = s.values
        fixed = bits[axes[0],imp]|bits[axes[1],alloc]|bits[axes[3],count]
        return {fixed|bits[axes[2],e] for e in grid[axes[2]]
                if (s.model if e=='match' else e)==ev}
    def decode(mask):
        return {k:[v for v in grid[k] if mask & bits[k,v]] for k in axes}
    requirements = []
    for i,search in enumerate(searches):
        for model in grid['models']:
            rows = ranked(search,model)
            if not rows:
                raise ValueError('missing clean model')
            limit = rows[min(depth,len(rows))-1].mean
            if allowed is not None:
                limit = allowed[i][model]
            candidates = [encode(s) for s in rows if search.direction*(s.mean-limit)>=0]
            requirements.extend([set.union(*candidates)] if depth==1 else candidates)
    # Each solution is a union of settings covering the requirements so far.
    # Adding settings cannot decrease cost. Once a requirement is covered
    # by a partial solution no strict superset is needed for that step.
    states = {0}
    for choices in sorted(requirements,key=len):
        if not choices:
            raise ValueError('unsupported evaluator')
        next_states = set()
        for mask in states:
            if any(mask & option==option for option in choices):
                next_states.add(mask)
            else:
                next_states.update(mask|option for option in choices)
        states = next_states
    def cost(mask):
        return sum(sizes(decode(mask),grid).values()), mask.bit_count(), mask
    return decode(min(states,key=cost))


def margin_limits(search, grid, bases, fraction):
    """Without a matched positive improvement allow no deterioration."""
    limits = {}
    for m in grid['models']:
        best = ranked(search,m)[0].mean
        base = bases.get(m)
        limits[m] = best
        if base is not None and search.direction*(best-base)>0:
            limits[m] = best+(base-best)*(1-fraction)
    return limits


def candidates(searches,grid,bases):
    evidence = setting_evidence(searches,grid)
    for k in range(1,len(grid['budgets'])+1):
        for n in (1,2,3,4,5,9):
            for protect in (False,True):
                entries = entry_cutoffs(evidence,'rank',k,protect)
                yield f'top {n} at {k}'+(' protected' if protect else ''),lists_at(grid,entries,n)
    for depth in (1,2,3,4,5,8,10):
        lists = minimum_space(searches,grid,depth)
        yield f'best {depth}',lists
        yield f'best {depth} plus unseen',restore_unseen(lists,grid,evidence)
    for depth in (1,2,3,4,5):
        yield f'conditional {depth}',conditional_space(searches,grid,depth)
    for pct in (99,95,90,75,50):
        limits = [margin_limits(s,grid,b,pct/100) for s,b in zip(searches,bases)]
        yield f'keep {pct}% gain',minimum_space(searches,grid,allowed=limits)
