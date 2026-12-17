"""Check saved pretraining inputs before claiming work, without loading molecules."""
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import stat

from experiments.papers import plan, pretraining_inputs as inputs


_SERVER_TEST = 'smoke_api_1000.list'
_TEST_ID = re.compile(r'(?<![a-z0-9])smoke_api_1000(?![a-z0-9])', re.I)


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


def _check_source(path, record):
    source = record.get('source')
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f'Missing molecule source at {path}')
    side = Path(str(path) + '.record.json')
    written = {}
    present = side.exists() or side.is_symlink()
    if present:
        written = _record(_signature(side))
        if not isinstance(written, dict):
            raise ValueError(f'Invalid molecule record at {side}')
    for value in (source, record.get('downloaded_file'), written.get('source'), written.get('path')):
        if isinstance(value, str) and _TEST_ID.search(value):
            raise ValueError(f'{_SERVER_TEST} is only for the separate server test')
    if present:
        if written.get('source') != source.strip():
            raise ValueError(f'Molecule source differs from the build at {side}')
        count = written.get('n_molecules')
        if type(count) is not int or count != record['molecules_in_fixed_list']:
            raise ValueError(f'Molecule count differs from the build at {side}')


def _check_distinct(pt, objective, path, record):
    """Compare file identities and recorded hashes without reading the other list."""
    for code in inputs.CORPORA:
        other = pt['molecule_lists'].get(code)
        if code == inputs.CORPUS[objective] or not isinstance(other, str) or not other.strip():
            continue
        if not Path(other).is_file():
            continue
        companion = Path(other + '.build.json')
        if (path.is_file() and path.samefile(other) or
                companion.is_file() and record.get('molecules_sha256')
                and _record(_signature(companion)).get('molecules_sha256') == record['molecules_sha256']):
            raise ValueError('ChEMBL and ChEMBL plus ZINC15 require distinct molecule lists')


def ledger_settings(pt, objective, *, list_only=False):
    """Keep the separate API test outside both Papers molecule lists."""
    pt = normalized(pt)
    path = inputs.molecule_path(pt, objective)
    reason = f'{_SERVER_TEST} is only for the separate server test'
    try:
        resolved = path.resolve()
    except RuntimeError as exc:
        raise ValueError(f'Cannot resolve the molecule list at {path}') from exc
    if _SERVER_TEST in (path.name, resolved.name):
        raise ValueError(reason)
    # A link can have a different name from the original file.
    tests = {path.with_name(_SERVER_TEST), plan.REPO / 'pretraining_lists' / _SERVER_TEST}
    for known in tests:
        if known.is_file() and path.is_file() and known.samefile(path):
            raise ValueError(reason)
    build = Path(str(path) + '.build.json')
    if build.is_file():
        record = _record(_signature(build))
        _check_source(path, record)
        _check_distinct(pt, objective, path, record)
        # A renamed copy can retain the recorded digest. Never read test molecules.
        for known in tests:
            try:
                test = _record(_signature(Path(str(known) + '.build.json')))
            except (OSError, ValueError):
                continue
            if (isinstance(test, dict) and test.get('molecules_sha256')
                    and test['molecules_sha256'] == record.get('molecules_sha256')):
                raise ValueError(reason)
    if not list_only:
        inputs.options(pt, objective, ledger=True)
    return pt


def _signature(path):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Expected a file at {path}')
    # Equal-length edits can share both timestamps on the external drive.
    # Include the small build and source records in the cached checks.
    contents = path.read_bytes() if path.name.endswith(('.build.json', '.record.json')) else None
    return (path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            contents)


@lru_cache(maxsize=16)
def _record(signature):
    return json.loads(signature[-1])


@lru_cache(maxsize=32)
def _exclusion_count(signatures):
    # Retain only the count. All objectives and folds share these same files.
    try:
        return len(inputs.exclusions(signatures[0][0])), None
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return None, str(exc)


@lru_cache(maxsize=64)
def _check(settings, objective, signatures):
    return inputs.hold(json.loads(settings), objective, list_only=True)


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
    path = inputs.molecule_path(ledger_settings(pt, objective, list_only=True), objective)
    record = inputs.manifest(path, objective)
    count, reason = _length(_signature(path))
    if reason or count != record['molecules_in_fixed_list']:
        raise ValueError(reason or f'Molecule count differs from the build for {path}')
    return count


def hold(pt, objective, *, list_only=False):
    """Return the reason for holding this objective, or None for verified files.

    The audit can check files while the gate is closed. The first check hashes
    files outside the ledger lock. Relative paths use the worker's directory.
    """
    try:
        pt = ledger_settings(pt, objective, list_only=list_only)
        path = inputs.molecule_path(pt, objective)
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
                if not isinstance(other, str) or not other.strip() or not Path(other).is_file():
                    # Ignore an orphaned build record for the absent list.
                    pt['molecule_lists'][code] = None
                    continue
                companion = Path(str(other) + '.build.json')
                if companion.exists():
                    files.append(_signature(companion))
        settings = json.dumps(pt, sort_keys=True)
        reason = _check(settings, objective, tuple(files))
        if reason:
            return reason
        count, error = _length(files[1])
        if error or count != record['molecules_in_fixed_list']:
            raise ValueError(error or f'Molecule count differs from the build for {path}')
        from experiments.papers.pretraining import training_count
        if not 0 < training_count(count) < count:
            raise ValueError(f'{count} molecules leave no training samples or early stopping holdout')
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


def report_lists(chembl, chembl_zinc15):
    """Check both proposed lists without selecting inputs or opening a gate."""
    pt = normalized(dict(molecule_lists=dict(chembl=str(chembl), chembl_zinc15=str(chembl_zinc15))))
    failed = False
    for code, objective in (('chembl', 'chembl_activity'), ('chembl_zinc15', 'rdkit_descriptors')):
        reason = hold(pt, objective, list_only=True)
        if reason:
            print(f'{code} | {reason}')
            failed = True
            continue
        try:
            path = inputs.molecule_path(pt, objective)
            record = inputs.manifest(path, objective)
            count = list_size(pt, code)
            print(f"{code} | {path} | source {record['source']} | "
                  f"{record['molecules_in_downloaded_file']:,} molecules before exclusions | "
                  f"{record['molecules_removed_by_exclusion']:,} molecules excluded | "
                  f"{record['molecules_rdkit_could_not_read']:,} molecules unreadable | "
                  f"{count:,} molecules retained | {count * 2000 * 4 / 1e9:.2f} GB at 2,000 features")
            print(f"{code} | {len(plan.PRETRAINING_DATASETS)} exclusion files | "
                  f"{record['inchikeys_in_exclusion_list']:,} distinct InChIKeys"
                  + (f' | {count:,} finite activity labels' if code == 'chembl' else ''))
        except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            print(f'{code} | {exc}')
            failed = True
    print('Read only. Check the recorded sources against the downloads before using either list.')
    return int(failed)
