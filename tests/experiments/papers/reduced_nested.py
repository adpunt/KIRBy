"""Carry the clean search decision into independent nested searches."""
import json
import os


def apply(grid, dataset, experiment, *, outer_count=None):
    """Return result metadata and isolate each fold's search and checkpoint."""
    raw = os.environ.get('KIRBY_REDUCED_SEARCH')
    if not raw:
        return {}
    from experiments.reduced_search import reduce_search

    request = json.loads(raw)
    expected = (request.get('records') or {}).get(dataset)
    if not expected:
        raise ValueError(f'{dataset}: missing prepared reduced search')
    from experiments.papers import budget_training
    if budget_training.FIELD in request:
        if experiment != 'c33' or type(outer_count) is not int:
            raise ValueError(f'{dataset}: expected the C33 outer folds')
        return budget_training.prepare(grid, dataset, outer_count, request)
    record_id = reduce_search(grid, dataset, request)
    if expected != record_id:
        raise ValueError(f'{dataset}: changed prepared reduced search')
    # nested_cv_evaluate prepends the outer fold's namespace.
    grid['cache_namespace'] = f'reduced_{record_id}_{experiment}'
    return {'reduced_search_id': record_id}
