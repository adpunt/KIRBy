"""Carry the clean search decision into independent nested searches."""
import json
import os


def apply(grid, dataset, experiment):
    """Return result metadata and isolate each fold's search and checkpoint."""
    raw = os.environ.get('KIRBY_REDUCED_SEARCH')
    if not raw:
        return {}
    from experiments.reduced_search import reduce_search

    request = json.loads(raw)
    expected = (request.get('records') or {}).get(dataset)
    if not expected:
        raise ValueError(f'{dataset}: missing prepared reduced search')
    record_id = reduce_search(grid, dataset, request)
    if expected != record_id:
        raise ValueError(f'{dataset}: changed prepared reduced search')
    # nested_cv_evaluate prepends the outer fold's namespace.
    grid['cache_namespace'] = f'reduced_{record_id}_{experiment}'
    return {'reduced_search_id': record_id}
