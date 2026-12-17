"""Bind Paper 3 noise scores to the reduced search, folds and restricted hybrids."""
import json
import os
from pathlib import Path

from experiments.papers.additional_search import dispatched_ids


def hybrid_roles(dataset, options):
    """Use the same recorded models at dispatch, at completion and during review."""
    from experiments.decided_grid import decided_models

    names = ['hybrid_bits', *('hybrid_counts__' + m for m in decided_models(dataset))]
    roles = (options or {}).get('hybrid_roles')
    if roles is not None and not isinstance(roles, dict):
        raise ValueError(f'Invalid hybrid roles for {dataset}')
    selected = roles if roles and 'hybrid_bits' in roles else (roles or {}).get(dataset)
    if selected is None:
        return dict.fromkeys(names, 'neighbors')
    if (not isinstance(selected, dict) or set(selected) != set(names)
            or any(v not in ('neighbors', 'configuration', 'both') for v in selected.values())):
        raise ValueError(f'Expected hybrid roles for {dataset} covering {names}')
    return {name: selected[name] for name in names}


def worker_inputs():
    """Read only the settings dispatched for a Papers noise experiment."""
    if not os.environ.get('KIRBY_PAPERS_RUN'):
        return {}
    roles = os.environ.get('KIRBY_NOISE_HYBRID_ROLES')
    raw = os.environ.get('KIRBY_NOISE_ONLY_FOLDS')
    if not roles and not raw:
        return {}
    inputs = {}
    if roles:
        inputs['noise_hybrid_roles'] = json.loads(roles)
    if raw:
        folds = sorted(int(f) for f in raw.split(','))
        if len(folds) != len(set(folds)) or any(f not in range(5) for f in folds):
            raise ValueError('Invalid noise folds')
        inputs['only_folds'] = folds
    return inputs


def _identity(expected, inputs):
    # Outside the Papers noise worker the earlier format remains unchanged.
    if inputs is None:
        inputs = worker_inputs()
    return dict(reduced_search_ids=expected, **inputs) if inputs else expected


def expected_ids(experiment, dataset):
    if (not os.environ.get('KIRBY_PAPERS_RUN')
            or experiment.split('_', 1)[0] not in ('n43', 'n44', 'n45', 'n46', 'n47')):
        return None
    ids = dispatched_ids()
    if not ids or set(ids) != {dataset}:
        raise ValueError(f'{experiment} requires a verified reduced search for {dataset}')
    return ids


def guard_summary(path, expected):
    """Check before a skip or forced rerun can reuse or replace a previous summary."""
    if not expected:
        return
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f'Linked noise summary at {path}')
    if path.exists() and path.stat().st_size:
        try:
            summary = json.loads(path.read_text())
            fp = summary.get('input_fingerprint') or {}
            ids = fp.get('reduced_search_ids')
        except (AttributeError, ValueError) as exc:
            raise ValueError(f'Unreadable noise summary at {path}') from exc
        if ids != expected:
            raise ValueError(f'Missing or stale reduced search in {path}')
        for name, value in worker_inputs().items():
            if fp.get(name) != value:
                raise ValueError(f'Missing or stale {name} in {path}')


def _marker(path):
    # Summary readers list *.json. A marker must never appear in that list.
    return Path(str(path) + '.reduced')


def check_ids(path, expected, *, inputs=None):
    """Read-only check for the ledger and the worker."""
    marker = _marker(path)
    if Path(path).is_symlink() or marker.is_symlink():
        raise ValueError(f'Linked noise scores or reduced search identity at {path}')
    try:
        ids = json.loads(marker.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'Missing or unreadable reduced search identity at {marker}') from exc
    if not expected or ids != _identity(expected, inputs):
        raise ValueError(f'Stale reduced search, folds or hybrid roles at {marker}')


def bind_scores(path, expected):
    """Publish the identity before the first append. Never stamp an existing score file."""
    path = Path(path)
    marker = _marker(path)
    if marker.exists() or marker.is_symlink():
        return check_ids(path, expected)
    if not expected:
        return
    if path.is_symlink() or path.exists() and path.stat().st_size:
        return check_ids(path, expected)
    marker.parent.mkdir(exist_ok=True, parents=True)
    try:
        with marker.open('x') as stream:
            json.dump(_identity(expected, None), stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        check_ids(path, expected)
