"""Count placements of each setting in clean, otherwise identical searches."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from math import isfinite

from experiments.reduced_search import FIELDS


def axis_frequency(search, grid, top, opportunity):
    """Return (hits, possible) for every (field, grid value, downstream model).

    Compare observed settings at fixed model, budget and other three settings.
    The score is the clean mean. All ties at the last qualifying place count.
    A group with only one observed candidate gives it a hit. With opportunity
    true, only groups containing the candidate enter its denominator. Otherwise
    every observed group for this model and field enters the denominator.

    Supply one positive integer for top or one per singular field name.
    A zero denominator means the search gave no comparisons for this value.
    """
    depth = {k: top[k] if isinstance(top, Mapping) else top for k in FIELDS}
    if any(type(n) is not int or n < 1 for n in depth.values()):
        raise ValueError('top must be a positive integer for each field')
    direction = search.direction
    allowed = {model: [{model if field == 'internal_evaluator' and v == 'match' else v
                        for v in grid[field + 's']} for field in FIELDS]
               for model in grid['models']}
    rows = defaultdict(dict)
    for score in search.scores:
        if score.model not in grid['models'] or score.budget not in grid['budgets']:
            continue
        imp, alloc, ev, count = score.values
        values = (imp, alloc, score.model if ev == 'match' else ev, count)
        if any(v not in axis for v, axis in zip(values, allowed[score.model])):
            continue
        if not isfinite(score.mean):
            raise ValueError('nonfinite score in clean search')
        key = score.budget, values
        recorded = rows[score.model].setdefault(key, direction * score.mean)
        if recorded != direction * score.mean:
            raise ValueError('conflicting scores for one configuration')

    result = {}
    for model in grid['models']:
        for i, field in enumerate(FIELDS):
            groups = defaultdict(dict)
            for (budget, values), score in rows[model].items():
                groups[budget, values[:i] + values[i+1:]][values[i]] = score
            hits, appearances = Counter(), Counter()
            for group in groups.values():
                ordered = sorted(group.values(), reverse=True)
                boundary = ordered[min(depth[field], len(ordered)) - 1]
                appearances.update(group.keys())
                hits.update(v for v, score in group.items() if score >= boundary)
            for value in grid[field + 's']:
                # Rank an own-model evaluator once and credit both encodings.
                actual = model if field == 'internal_evaluator' and value == 'match' else value
                possible = appearances[actual] if opportunity else len(groups)
                result[field, value, model] = hits[actual], possible
    return result
