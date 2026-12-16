"""Candidate rules for two models sharing one dataset-wide search space.

Only the supplied clean source scores influence the lists. No base, full
comparison score or score from another dataset enters the decision.
"""
from experiments.reduced_search import FIELDS, entry_cutoffs, lists_at, setting_evidence
from experiments.reduced_space import conditional_space, minimum_space, ranked, restore_unseen, sizes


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
