"""Check saved pretraining inputs before claiming work, without loading molecules."""
from functools import lru_cache
import json
import math
from pathlib import Path
import stat

from experiments.papers import plan, pretraining_inputs as inputs


def normalized(pt):
    """Anchor molecule paths to the worker directory, keeping side files beside each list."""
    result = dict(pt)
    if isinstance(pt.get('molecule_lists'), dict):
        lists = result['molecule_lists'] = pt['molecule_lists'].copy()
        for code in inputs.CORPORA:
            path = lists.get(code)
            if isinstance(path, str) and path.strip():
                lists[code] = str(plan.REPO / path)
    return result


def _signature(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Expected a file at {path}')
    return (path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@lru_cache(maxsize=16)
def _record(signature):
    return json.loads(signature[0].read_text())


@lru_cache(maxsize=32)
def _exclusion_count(signatures):
    # Retain only the count. All objectives and folds share these same files.
    try:
        return len(inputs.exclusions(signatures[0][0])), None
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return None, str(exc)


@lru_cache(maxsize=64)
def _check(settings, objective, signatures):
    return inputs.hold(json.loads(settings), objective)


@lru_cache(maxsize=16)
def _length(signature, *, activity=False):
    """Count a checked file once without keeping a molecule list in memory."""
    path, count = signature[0], 0
    with path.open('rb') as stream:
        for line in stream:
            if not line.strip():
                return None, f'Empty entry in {path}'
            if activity:
                try:
                    valid = math.isfinite(float(line))
                except ValueError:
                    valid = False
                if not valid:
                    return None, f'Expected one finite pActivity per molecule in {path}'
            count += 1
    if _signature(path) != signature:
        return None, f'File changed while checking {path}'
    return count, None


def list_size(pt, code):
    """Read the count after exclusions and compare with the actual file."""
    objective = next(k for k, v in inputs.CORPUS.items() if v == code and k != 'chembl_activity')
    path = inputs.molecule_path(normalized(pt), objective)
    record = inputs.manifest(path, objective)
    count, reason = _length(_signature(path))
    if reason or count != record['molecules_in_fixed_list']:
        raise ValueError(reason or f'Molecule count differs from the build for {path}')
    return count


def hold(pt, objective):
    """Return the reason for holding this objective, or None for verified files.

    Call only for an open step. The first check hashes files and should run
    outside the ledger lock. Relative settings use the worker's directory.
    """
    try:
        pt = normalized(pt)
        path = inputs.molecule_path(pt, objective)
        inputs.options(pt, objective)
        settings = json.dumps(pt, sort_keys=True)
        build = _signature(Path(str(path) + '.build.json'))
        record = _record(build)
        keys = Path(record['exclusion_list'])
        # The builder records an absolute path. Never hash a different
        # exclusion list if a manual record uses a relative path.
        if not keys.is_absolute() and Path.cwd() != plan.REPO:
            raise ValueError('Relative exclusion path requires the worker directory')
        keys = plan.REPO / keys
        union = _signature(keys)
        files = [build, _signature(path), union]
        if objective == 'chembl_activity':
            files.append(_signature(Path(str(path) + '.pActivity')))
        for code in inputs.CORPORA:
            other = pt['molecule_lists'].get(code)
            if other and code != inputs.CORPUS[objective]:
                companion = Path(str(other) + '.build.json')
                if companion.exists():
                    files.append(_signature(companion))
        reason = _check(settings, objective, tuple(files))
        if reason:
            return reason
        count, error = _length(files[1])
        if error or count != record['molecules_in_fixed_list']:
            raise ValueError(error or f'Molecule count differs from the build for {path}')
        if objective == 'chembl_activity':
            values, error = _length(files[3], activity=True)
            if error or values != count:
                raise ValueError(error or 'Expected one pActivity per molecule')
        exclusions = [union, _signature(keys.parent / 'eleven_datasets.record.json')]
        exclusions.extend(_signature(keys.parent / f'{task}.inchikeys.txt')
                          for task in plan.PRETRAINING_DATASETS)
        count, error = _exclusion_count(tuple(exclusions))
        if error:
            raise ValueError(error)
        if count != record['inchikeys_in_exclusion_list']:
            raise ValueError('Exclusion count differs from the eleven prediction tasks')
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError,
            RecursionError) as exc:
        return f'Pretraining held for {objective}: {exc}'
    return None
