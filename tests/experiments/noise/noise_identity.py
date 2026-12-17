"""Bind resumable Paper 3 noise scores to the worker's reduced search."""
import json
import os
from pathlib import Path

from experiments.papers.additional_search import dispatched_ids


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
            ids = (summary.get('input_fingerprint') or {}).get('reduced_search_ids')
        except (AttributeError, ValueError) as exc:
            raise ValueError(f'Unreadable noise summary at {path}') from exc
        if ids != expected:
            raise ValueError(f'Missing or stale reduced search in {path}')


def _marker(path):
    # Summary readers list *.json. A marker must never appear in that list.
    return Path(str(path) + '.reduced')


def check_ids(path, expected):
    """Read-only check for the ledger and the worker."""
    marker = _marker(path)
    if Path(path).is_symlink() or marker.is_symlink():
        raise ValueError(f'Linked noise scores or reduced search identity at {path}')
    try:
        ids = json.loads(marker.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'Missing or unreadable reduced search identity at {marker}') from exc
    if not expected or ids != expected:
        raise ValueError(f'Stale reduced search identity at {marker}')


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
            json.dump(expected, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        check_ids(path, expected)
