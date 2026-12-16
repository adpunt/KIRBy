"""Count appearances near the top of a clean search separately by model.

All configurations at a budget compete together. A budget contributes as many
slots as there are selected rows, including every tie at the boundary. A value
is eligible at a budget if at least one scored row there used it. Missing
budgets cannot be counted as losses.
"""
from ast import literal_eval
from collections import Counter
from heapq import nlargest
from math import isfinite

from experiments.reduced_search import FIELDS


def audit_votes(search, grid, top):
    """Return six counts by (field, value, model).

    The counts are occurrences, total top slots, budget hits, observed budgets,
    eligible budgets and eligible top slots. The last counts all top slots
    at eligible budgets, including those occupied by competing values.
    """
    if type(top) is not int or top < 1:
        raise ValueError('top must be a positive integer')
    direction = search.direction
    size = len(literal_eval(search.identity.get('rep_pool', '{}')))
    result = {}
    for model in grid['models']:
        def effective(field, value):
            if field == 'internal_evaluator' and value == 'match':
                return model
            if field == 'rep_count' and size and value is not None and value >= size:
                return None
            return value

        # Count effective settings once. If 'match' and an explicit evaluator
        # refer to the same thing, both names receive the same counts.
        names = {(field, v): (field, effective(field, v))
                 for field in FIELDS for v in grid[field + 's']}
        supported = set(names.values())
        groups = {}
        for row in search.scores:
            if row.model != model or row.budget not in grid['budgets']:
                continue
            key = tuple((f, effective(f, v)) for f, v in zip(FIELDS, row.values))
            if not supported.issuperset(key):
                continue
            if not isfinite(row.mean):
                raise ValueError('expected finite configuration scores')
            group = groups.setdefault(row.budget, {})
            if key in group and group[key] != direction * row.mean:
                raise ValueError(f'conflicting scores for {model} at budget {row.budget}')
            group[key] = direction * row.mean

        occurrences, hits, eligible, eligible_slots = (Counter() for _ in range(4))
        slots = 0
        for group in groups.values():
            cutoff = nlargest(top, group.values())[-1]
            selected = [config for config, score in group.items() if score >= cutoff]
            slots += len(selected)
            for config in selected:
                occurrences.update(config)
            hits.update({key for config in selected for key in config})
            for key in {k for config in group for k in config}:
                eligible[key] += 1
                eligible_slots[key] += len(selected)
        for (field, value), key in names.items():
            result[field, value, model] = (occurrences[key], slots, hits[key], len(groups),
                                           eligible[key], eligible_slots[key])
    return result
