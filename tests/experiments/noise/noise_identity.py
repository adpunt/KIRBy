"""Bind Paper 3 noise scores to the reduced search, folds and restricted hybrids."""
import hashlib
import json
import os
from pathlib import Path

from experiments.papers.additional_search import dispatched_ids


def key_digest(key):
    """Compact reference to every field of a d_vs_dprime.row_key."""
    return hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()


def archive_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_arrays(path, arrays):
    """Publish all arrays together, keeping the last complete file on interruption."""
    import tempfile
    import numpy as np
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink() or not arrays:
        raise ValueError(f'Linked or empty noise score archive at {path}')
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            digest = archive_sha256(temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return digest


def model_inputs(dataset, roles):
    """The general models and requested input spaces in n45, n46 and n47."""
    from experiments.decided_grid import decided_models
    models = [m for m in decided_models(dataset, 'general') if m != 'knn']
    spaces = ['base_1', 'hybrid', 'hybrid__general2']
    spaces.extend(k for k, v in roles.items() if v in ('configuration', 'both'))
    return models, spaces


def unavailable_input(space, reason):
    """A failed search or build cannot stand in for a genuinely absent configuration."""
    if space in ('hybrid', 'hybrid__general2'):
        rank = 1 if space == 'hybrid' else 2
        return reason == (f'the per-fold general search gave this model fewer than {rank} '
                          'hybrids with distinct features')
    return (space.startswith(('hybrid_counts__', 'hybrid_bits'))
            and reason == f'{space} unavailable on this fold')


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
    request_id = os.environ.get('KIRBY_N44_REQUEST_ID')
    if not roles and not raw and not request_id:
        return {}
    from experiments.papers.additional_search import worker_importance
    inputs = worker_importance()
    ids = dispatched_ids()
    if ids:
        from experiments.noise.noise_views import identity
        if len(ids) != 1:
            raise ValueError('Each noise experiment needs one prediction task')
        inputs.update(identity(next(iter(ids))))
    if request_id:
        inputs['n44_request_id'] = request_id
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


def guard_summary(path, expected, training=None):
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
        if training and any(fp.get(name) != training.get(name)
                            for name in ('labels_hash', 'groups_hash', 'n_splits')):
            raise ValueError(f'Changed training labels, groups or split count in {path}')


def reuse_problem(path, experiment, dataset, condition, summary, ids):
    """Run the same checks before skipping as the ledger runs before accepting a result."""
    exp = experiment.split('_', 1)[0]
    if not ids or exp not in ('n43', 'n44', 'n45', 'n46', 'n47'):
        return None
    if exp == 'n44' and os.environ.get('KIRBY_N44_CUTOFF_SWEEP'):
        # The cutoff sweep has separate settings and evidence checks.
        return None
    from experiments.papers.check_noise import validate_result
    key = f'{exp}__{condition}' if condition else exp
    inputs = worker_inputs()
    options = {'hybrid_roles': inputs.get('noise_hybrid_roles')}
    try:
        if exp == 'n44' and os.environ.get('KIRBY_N44_SECOND_RUN'):
            options.update(variant_cleanups=os.environ['KIRBY_N44_SECOND_RUN'],
                           cliff_settings=os.environ.get('KIRBY_CLIFF_SETTINGS'))
            key = f'n44_variant_cleanups__{condition}__{Path(path).parent.parent.name}'
        validate_result(Path(path), dataset, key, inputs['only_folds'], summary,
                        options=options, reduced_search_ids=ids)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return f'incomplete noise result ({exc})'
    return None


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
