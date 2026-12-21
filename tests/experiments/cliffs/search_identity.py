"""Bind cliff outputs to the reduced searches dispatched by the Papers worker."""
import json
from pathlib import Path

from experiments.papers.additional_search import (
    IMPORTANCE_FIELD, dispatched_ids, importance_identity, require_importance, worker_importance)


def stamp():
    ids = dispatched_ids()
    return {'reduced_search_ids': ids, **worker_importance()} if ids else {}


def check(record, expected, path):
    if expected is not None and (not expected or not isinstance(record, dict)
                                 or record.get('reduced_search_ids') != expected):
        raise ValueError(f'{path} has missing or different reduced search IDs. Preserve the earlier results.')
    if expected and len(expected) == 1:
        require_importance(record, next(iter(expected)))


def arrays():
    return {key: json.dumps(value, sort_keys=True) for key, value in stamp().items()}


def check_arrays(store, expected, path):
    if expected is not None:
        ids = json.loads(str(store.get('reduced_search_ids', 'null')))
        record = {'reduced_search_ids': ids}
        if len(expected) == 1 and importance_identity(next(iter(expected))):
            record[IMPORTANCE_FIELD] = json.loads(str(store.get(IMPORTANCE_FIELD, 'null')))
        check(record, expected, path)


def before_resume(output_dir, experiment, task, expected):
    """Refuse stale outputs before a resume, forced rerun or replacement of partial files."""
    if expected is None:
        return
    folder = Path(output_dir) / experiment
    summary = folder / f'{task}.json'
    if summary.exists():
        check(json.loads(summary.read_text()).get('input_fingerprint') or {}, expected, summary)
    if experiment == 'cliff_sets':
        import numpy as np
        # Matched pairs depend only on structures and molecule order.
        for suffix in ('molecule_flags', 'cliff_pairs'):
            path = folder / f'{task}__{suffix}.npz'
            if path.exists():
                with np.load(path, allow_pickle=False) as store:
                    check_arrays(store, expected, path)
    else:
        suffixes = ('rows', 'pair_agreement') if experiment == 'definition_agreement' else ('rows',)
        for suffix in suffixes:
            path = folder / f'{task}__{suffix}.jsonl'
            if path.exists():
                with path.open() as source:
                    for line in source:
                        if line.strip():
                            check(json.loads(line), expected, path)
