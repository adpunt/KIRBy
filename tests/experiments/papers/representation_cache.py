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
def _read(path, contents):
    try:
        record = json.loads(contents)
        if (not isinstance(record, dict)
                or type(record.get('n_rows')) is not int or record['n_rows'] <= 0
                or not isinstance(record.get('sha1'), str)
                or not re.fullmatch('[0-9a-f]{40}', record['sha1'])
                or record.get('stamped_by') != 'the run that built the arrays'):
            raise ValueError('missing sample order from the original build')
        return record['n_rows'], record['sha1']
    except (ValueError, OSError, RecursionError) as err:
        raise ValueError(f'Unverified representation cache at {path}. {err}') from err


def _stored_order(folder):
    path = folder / '_identity.json'
    stamp = _stamp(path)
    if stamp is None or stamp[2] > 65536 or not path.is_file():
        raise ValueError(f'Unverified representation cache at {path}. missing or invalid file')
    # A changed sample hash has the same size and can share the earlier file timestamps.
    return _read(path, path.read_bytes())


def build_order(folder, expected=None):
    """An empty folder can be built. Never infer the original order from a later load."""
    folder = Path(folder)
    if next(arrays(folder), None) is None:
        return None
    order = _stored_order(folder)
    if expected is not None and order != (expected['n_rows'], expected['sha1']):
        raise ValueError(f'The original sample order at {folder} differs from the current samples')
    return order


def check_vector(path, values, n_samples):
    """The Papers vector tasks store a matrix of samples by features."""
    import numpy as np

    if not isinstance(values, np.ndarray) or values.ndim != 2 or not values.shape[1]:
        raise ValueError(f'Expected a vector view with at least one feature at {path}')
    if not n_samples or values.shape[0] != n_samples:
        raise ValueError(f'Cached sample count disagrees with the original build at {path}')
    if values.dtype.kind not in 'biuf':
        raise ValueError(f'Expected numeric or binary features at {path}')


@lru_cache(maxsize=4096)
def _header(path, stamp, samples):
    """Avoid reopening unchanged arrays on each claim. Never retain the mapping."""
    import numpy as np

    values = np.load(path, mmap_mode='r', allow_pickle=False)
    check_vector(path, values, samples)
    if _stamp(path) != stamp:
        raise ValueError(f'View changed during verification at {path}')


def check_arrays(folder, names):
    """Read the array headers. The actual sample order is checked when loading."""
    files = [(folder / f'{name}.npy') for name in names]
    stamps = [(path, _stamp(path)) for path in files]
    # A requested view proves the folder contains arrays without listing the directory.
    order = _stored_order(folder) if any(stamp for _, stamp in stamps) else build_order(folder)
    missing = [path.name for path, stamp in stamps if stamp is None]
    if missing:
        raise ValueError(f'Missing views in {folder} | {", ".join(missing)}')
    for path, stamp in stamps:
        _header(path, stamp, order[0] if order else None)
    return order


def _check_link(reps, search_cache):
    actual = Path(search_cache) / 'rep_cache'
    if not actual.is_dir() or actual.resolve() != reps.resolve():
        raise ValueError(f'Missing or mismatched representation directory at {actual}')


def check_complete(cache, task, search_cache=None):
    """A recorded build can outlive a file or the link used by the search."""
    reps = Path(cache) / 'rep_cache'
    if search_cache is not None:
        _check_link(reps, search_cache)
    return check_arrays(reps / folder_name(task), required_views(task))


def required_views(task):
    """Use the same general and augmentation lists as load_noise_data."""
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM

    views = DATASET_REPS[REP_LIST_FROM.get(task, task)]
    if not views['general']:
        raise ValueError(f'No registered general views for {task}')
    return list(dict.fromkeys([*views['general'], *views.get('augmentation', [])]))


def report(root):
    """Check only the registered vector tasks in this run, without launching a loader."""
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
        try:
            reps = Path(settings['cache_dir']) / 'rep_cache'
            names = required_views(task)
            order = check_arrays(reps / folder_name(task), names)
            for stage in state['rows'][task]['stages']:
                name = stage['name']
                if name == 'reps' and stage['status'] != 'done':
                    raise ValueError(f"Representation build is {stage['status']}")
                if name in plan.ACTIVE_SEARCH_STEPS and stage['units']:
                    _check_link(reps, ledger.search_cache(settings, name[len('search_'):]))
        except (OSError, ValueError, KeyError, EOFError, OverflowError) as exc:
            print(f'{task} | check required | {exc}')
            continue
        passed += 1
        print(f'{task} | {len(names)} views | {order[0]} samples | original build record present')
    print(f'{passed} of {len(requests)} prediction tasks passed the build record and header checks.')
    print('The loader checks the sample order before fitting.')
    return int(passed != len(requests))


def _replace_conflict(folder, source, name, smiles):
    """Use the current calculation in a new run. Never pick one of two differing files."""
    import os
    from experiments._shared import _publish_papers_view, as_rep_dtype
    from experiments.papers import ledger
    from find_best_hybrid_molecular import get_representations

    settings = ledger.read_settings(os.environ['KIRBY_PAPERS_RUN'])
    private = Path(settings['cache_dir'])
    shared = Path(settings['shared_cache'])
    dest = folder / f'{name}.npy'
    if (folder != private / 'rep_cache' / folder.name or private.is_symlink()
            or folder.is_symlink() or folder.parent.is_symlink()
            or private.resolve().is_relative_to(shared.resolve())
            or source != shared.absolute() / 'rep_cache' / folder.name / dest.name
            or not dest.is_symlink() or not dest.samefile(source)):
        raise ValueError(f'Cannot rebuild outside a private Papers cache at {dest}')
    print(f'  Earlier copies disagree for {name}. Rebuilding in {folder}.', flush=True)
    values = get_representations(smiles, name, cache=False)
    if name not in values:
        raise ValueError(f'Failed to rebuild {name} for {folder.name}')
    return _publish_papers_view(dest, as_rep_dtype(values[name]), smiles, replace_link=source)


def verify_loaded(folder, names, data, *, rebuild=False):
    """Check the current loader, including the all-cached path of precompute_reps."""
    import hashlib
    import os
    import numpy as np
    from experiments._shared import as_rep_dtype

    missing = set(names).difference(data['reps'])
    if missing:
        raise ValueError(f'The loader omitted requested views at {folder} | {sorted(missing)}')
    # The nucleotide loader has already checked the complete sequence order,
    # before the selection of 5,000. Only molecular tasks have this second
    # cache keyed by the entire ordered list of input SMILES.
    if data.get('domain') != 'molecular' or data.get('smiles') is None:
        return
    smiles = list(data['smiles'])
    key = hashlib.sha256('\n'.join(smiles).encode()).hexdigest()[:16]
    matched, unavailable = [], []
    for name in names:
        linked = folder / f'{name}.npy'
        if not linked.is_symlink():
            continue
        source = Path(os.readlink(linked))
        if not source.is_absolute() or source.parent.parent.name != 'rep_cache':
            raise ValueError(f'Check linked view source at {linked}')
        original = 'graph_kernel_filtered' if name == 'graph_kernel' else name
        other = source.parents[2] / 'reps' / key / f'{original}.npy'
        before = _stamp(other)
        if before is None or other.samefile(linked):
            unavailable.append(name)
            continue
        values = data['reps'][name]
        stored = np.load(other, mmap_mode='r', allow_pickle=False)
        check_vector(other, stored, len(smiles))
        batch = max(1, (4 * 1024 * 1024) // max(1, stored.nbytes // len(stored)))
        difference = None
        if values.shape != stored.shape:
            difference = 'widths'
        else:
            for start in range(0, len(stored), batch):
                block = slice(start, start + batch)
                if not np.array_equal(values[block], as_rep_dtype(stored[block]), equal_nan=True):
                    difference = 'feature values'
                    break
        if before != _stamp(other):
            raise ValueError(f'View changed during verification at {other}')
        if difference:
            if not rebuild:
                raise ValueError(f'Different {difference} in {linked} and {other}')
            data['reps'][name] = _replace_conflict(folder, source, name, smiles)
            continue
        matched.append(name)
    print(f'  Ordered SMILES cache matches {len(matched)} linked view' +
          ('s.' if len(matched) != 1 else '.'))
    if unavailable:
        print(f'  No independent ordered SMILES cache for {", ".join(unavailable)}.')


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
        except (ValueError, OSError) as exc:
            print(f'{exc}. Build the views in {dest} before searching.')
            continue
        if order is None:
            continue
        for file in arrays(folder):
            if not file.is_file():
                continue
            # Older pdv files in both caches could contain whole-dataset
            # scaling. Reaction SMILES do not bind the component names.
            # Build these two views from their inputs in the new run only.
            if file.stem in ('pdv', 'onehot_components'):
                continue
            try:
                check_arrays(folder, [file.stem])
            except (ValueError, OSError, EOFError, OverflowError) as exc:
                print(f'{file} failed the view check ({exc}). Build the view in {dest}.')
                continue
            dest.mkdir(exist_ok=True)
            (dest / file.name).symlink_to(file.absolute())
        if not dest.exists():
            continue
        (dest / '_identity.json').write_bytes((folder / '_identity.json').read_bytes())
        if build_order(dest) != order:
            raise ValueError(f'Sample order changed while linking {folder}')
    return reps
