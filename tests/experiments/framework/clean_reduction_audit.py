"""Independent counts and same-search score comparisons for the two winners.

Counts in audit() are observed configurations. They can differ from planned()
when an earlier search was already restricted. No estimate for missing scores.
"""
from ast import literal_eval
from functools import lru_cache
from itertools import product
from math import isfinite


@lru_cache(maxsize=None)
def _match(model):
    # Share only the engine's model registry. Expand the lists independently.
    from kirby.find_best_hybrid import _matched_evaluator_name
    return _matched_evaluator_name(model)


def _axes(lists, model, pool_size):
    evaluators = set(lists['internal_evaluators'])
    if 'match' in evaluators:
        evaluators.remove('match')
        if _match(model) is not None:
            evaluators.add(_match(model))
        if not evaluators:
            evaluators.add('rf')
    counts = {None if c is None or c >= pool_size else c for c in lists['rep_counts']}
    return (set(lists['importance_methods']), set(lists['allocation_methods']),
            evaluators, counts)


def planned(lists, grid, pool_size):
    """Count distinct planned combinations at all requested budgets by model."""
    result = {}
    for model in grid['models']:
        n = len(set(grid['budgets']))
        for axis in _axes(lists, model, pool_size):
            n *= len(axis)
        result[model] = n
    return result


def minimum_planned(src, grid):
    """Enumerate exact tied winners and equivalent evaluator choices for both models.

    Repeated wins at different budgets need only one entry because every budget
    runs with the same lists. Representation counts refer to effective counts.
    """
    if len(set(grid['models'])) != 2:
        raise ValueError('expected two models')
    size = len(literal_eval(src.identity['rep_pool']))
    options = []
    for model in grid['models']:
        scores = [s for s in src.scores if s.model == model]
        best = max(src.direction * s.mean for s in scores)
        winners = {s.values for s in scores if src.direction * s.mean == best}
        encodings = set()
        for imp, alloc, ev, count in winners:
            for name in grid['internal_evaluators']:
                if (name == 'match' and ev == _match(model)) or name == ev:
                    encodings.add((imp, alloc, name, count))
        if not encodings:
            raise ValueError(f'{model} winner has no supported evaluator')
        options.append(encodings)
    keys = ('importance_methods', 'allocation_methods', 'internal_evaluators', 'rep_counts')
    return min(sum(planned(dict(zip(keys, zip(a, b))), grid, size).values())
               for a, b in product(*options))


def audit(ref, lists, grid, single):
    """Compare the best recorded score and the best surviving score per model.

    Positive gap is loss in the metric's own units. Unknown base or no surviving
    scored configuration gives unknown advantage loss. A tie erases a strict win.
    """
    size = len(literal_eval(ref.identity['rep_pool']))
    result = {}
    for model in grid['models']:
        axes = _axes(lists, model, size)
        rows = [s for s in ref.scores if s.model == model]
        if not rows or any(not isfinite(s.mean) for s in rows):
            raise ValueError(f'{model} needs finite scores')
        unique = {(s.budget, s.values) for s in rows}
        if len(unique) != len(rows):
            raise ValueError(f'{model} duplicate configurations')
        survivors = [s for s in rows if all(value in axis for value, axis in zip(s.values, axes))]
        best = (min if ref.direction < 0 else max)(s.mean for s in rows)
        reduced = (min if ref.direction < 0 else max)((s.mean for s in survivors), default=None)
        base = single.get(model)
        if base is not None and not isfinite(base):
            raise ValueError(f'{model} needs a finite base')
        lost = None
        if base is not None and reduced is not None:
            lost = (best < base <= reduced if ref.direction < 0 else best > base >= reduced)
        result[model] = dict(best=best, reduced=reduced,
                             gap=None if reduced is None else abs(best - reduced),
                             advantage_lost=lost, kept=len(survivors), total=len(rows),
                             ties=sum(s.mean == best for s in rows),
                             ties_kept=sum(s.mean == best for s in survivors))
    return result
