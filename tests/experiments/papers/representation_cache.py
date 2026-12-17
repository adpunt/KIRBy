"""Reuse vector views only with the sample order from the original build."""
from functools import lru_cache
import json
from pathlib import Path
import re


def folder_name(task):
    """All QM9 prediction tasks read views of the same molecules."""
    return 'qm9' if task.startswith('qm9_') else task


def arrays(folder):
    """Ignore incomplete builds and metadata created by macOS on external drives."""
    return (p for p in folder.glob('*.npy')
            if not p.name.startswith('._') and not p.name.endswith('.tmp.npy'))


def _stamp(path):
    try:
        s = path.stat()
    except FileNotFoundError:
        return None
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=512)
def _read(folder, directory_stamp, stamp):
    if directory_stamp is None or next(arrays(folder), None) is None:
        return None
    path = folder / '_identity.json'
    try:
        if stamp is None or stamp[2] > 65536 or not path.is_file():
            raise ValueError('missing or invalid file')
        record = json.loads(path.read_text())
        if (not isinstance(record, dict)
                or type(record.get('n_rows')) is not int or record['n_rows'] <= 0
                or not isinstance(record.get('sha1'), str)
                or not re.fullmatch('[0-9a-f]{40}', record['sha1'])
                or record.get('stamped_by') != 'the run that built the arrays'):
            raise ValueError('missing sample order from the original build')
        return record['n_rows'], record['sha1']
    except (ValueError, OSError, RecursionError) as err:
        raise ValueError(f'Unverified representation cache at {path}. {err}') from err


def build_order(folder, expected=None):
    """An empty folder can be built. Never infer the original order from a later load."""
    folder = Path(folder)
    order = _read(folder, _stamp(folder), _stamp(folder / '_identity.json'))
    if order is not None and expected is not None and order != (expected['n_rows'], expected['sha1']):
        raise ValueError(f'The original sample order at {folder} differs from the current samples')
    return order


def check_arrays(folder, names):
    """Read the array headers. The actual sample order is checked when loading."""
    import numpy as np

    order = build_order(folder)
    missing = [f'{key}.npy' for key in names if not (folder / f'{key}.npy').is_file()]
    if missing:
        raise ValueError(f'Missing views in {folder} | {", ".join(missing)}')
    for name in names:
        path = folder / f'{name}.npy'
        values = np.load(path, mmap_mode='r', allow_pickle=False)
        if (not order or not isinstance(values, np.ndarray) or not values.ndim
                or values.shape[0] != order[0]):
            raise ValueError(f'Cached sample count disagrees with the original build at {path}')
        del values
    return order


def report(root):
    """Check only the registered vector tasks in this run, without launching a loader."""
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.noise.noise_helpers import REP_LIST_FROM
    from experiments.papers import ledger, plan

    current = ledger.PapersLedger(root)
    state = current.load()
    if state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    settings = current.settings()
    requests = [task for task in plan.PAPER2_DATASETS
                if state['rows'].get(task, {}).get('kind') == 'dataset']
    if not requests:
        raise ValueError('No registered vector prediction tasks in this run')
    passed = 0
    for task in requests:
        folder = Path(settings['cache_dir']) / 'rep_cache' / folder_name(task)
        try:
            views = DATASET_REPS[REP_LIST_FROM.get(task, task)]
            names = list(views['general'])
            if task not in REP_LIST_FROM:
                names.extend(k for k in views.get('augmentation', []) if k not in names)
            if not names:
                raise ValueError('No registered views')
            for search in plan.ACTIVE_SEARCH_STEPS:
                ledger._search_reps(settings, search[len('search_'):], create=False)
            order = check_arrays(folder, names)
        except (OSError, ValueError, KeyError, EOFError) as exc:
            print(f'{task} | check required | {exc}')
            continue
        passed += 1
        print(f'{task} | {len(names)} views | {order[0]} samples | original build record present')
    print(f'{passed} of {len(requests)} prediction tasks passed the build record and header checks.')
    print('The loader checks the sample order before fitting.')
    return int(passed != len(requests))


def link_verified(cache, shared, names):
    """Give new runs a writable directory, preserving all of the earlier files."""
    reps = Path(cache) / 'rep_cache'
    if reps.is_symlink():
        raise ValueError(f'Expected a new representation directory at {reps}')
    reps.mkdir(parents=True, exist_ok=True)
    if not shared:
        return reps
    for task in sorted({folder_name(ds) for ds in names}):
        folder = Path(shared) / 'rep_cache' / task
        dest = reps / task
        if dest.exists() or dest.is_symlink():
            continue
        try:
            order = build_order(folder)
        except ValueError as exc:
            print(f'{exc}. Build the views in {dest} before searching.')
            continue
        if order is None:
            continue
        dest.mkdir()
        for file in arrays(folder):
            if file.is_file():
                (dest / file.name).symlink_to(file.absolute())
        (dest / '_identity.json').write_bytes((folder / '_identity.json').read_bytes())
        if build_order(dest) != order:
            raise ValueError(f'Sample order changed while linking {folder}')
    return reps
