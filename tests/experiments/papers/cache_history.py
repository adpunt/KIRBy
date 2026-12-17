"""Bounded, read-only checks on a previous Papers run.

The job revision identifies the worker, not necessarily the writer of a
cached view. A directory identity can have been replaced on a partial build.
Never approve reuse from times, headers or a job revision.
"""
from collections import Counter, defaultdict
from pathlib import Path
import re
import stat

from experiments.papers import ledger, plan, representation_cache as views


def _start(path):
    """Only small prefixes of ordinary files at known log paths."""
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return ''
        with path.open('rb') as source:
            return source.read(16384).decode('utf-8', errors='replace')
    except OSError:
        return ''


def _revision(logs, root, task, job, known):
    match = re.fullmatch(r'(arc|htc):([0-9]+)(?::[0-9]+)?', str(job))
    if not match:
        return 'unknown'
    cluster, job_id = match.groups()
    for name in ('kp', f'kp_{cluster}', f'kp_{task}'):
        path = logs / f'{name}_{job_id}.out'
        key = (cluster, path)
        if key not in known:
            header = _start(path)
            found = re.search(r'^commit ([a-f0-9]{7,40}) +run (.+)$', header, re.M)
            right_job = re.search(rf'^papers job {job_id} cluster {cluster} ', header, re.M)
            known[key] = found[1] if found and right_job and Path(found[2].strip()) == root else None
        if known[key]:
            return known[key]
    return 'unknown'


def _initial(root, task):
    """The November precompute script records the cache hits before building."""
    start = _start(root / 'logs' / f'{task}__reps__reps.log')
    match = re.search(rf'^=== {re.escape(task)}: (\d+) representations, (\d+) cached, '
                      r'(?:(\d+) built on load, )?(\d+) to build$', start, re.M)
    if not match:
        return 'initial log unknown'
    return f'{match[2]}/{match[1]} views already cached, {match[4]} requested for build'


def _folder(folder, names):
    record = folder / '_identity.json'
    try:
        before = views._stamp(record)
        samples, _ = views._stored_order(folder)
        label = f'{samples} samples'
    except (ValueError, OSError):
        before, label = None, 'unverified sample order'
    earlier, absent, size = [], [], 0
    for name in names:
        try:
            info = (folder / f'{name}.npy').stat()
        except OSError:
            info = None
        if info is None or not stat.S_ISREG(info.st_mode) or not info.st_size:
            absent.append(name)
            continue
        size += info.st_size
        if before and info.st_mtime_ns < before[3]:
            earlier.append(name)
    if before and before != views._stamp(record):
        return 'build record changed during check', size
    if earlier:
        label += ' | older than folder record ' + (f'all {len(names)} views' if len(earlier) == len(names)
                                                    else ','.join(earlier))
    if absent:
        label += ' | missing or unreadable ' + ','.join(absent)
    return label, size


def report(root, *, worker_logs=None):
    """Read only registered tasks. Never enumerate the shared cache or log tree."""
    current = ledger.PapersLedger(root)
    state = current.load()
    if state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    registered = [t for t in plan.PAPER2_DATASETS if state['rows'].get(t, {}).get('kind') == 'dataset']
    if not registered:
        raise ValueError('No registered vector prediction tasks in this run')
    reps = Path(current.settings()['cache_dir']) / 'rep_cache'
    logs = worker_logs or ledger.REPO / 'logs' / 'papers_workers'
    known, folders = {}, {}
    revisions = defaultdict(Counter)
    print('Worker revisions describe the jobs. Earlier views can predate those jobs.', flush=True)
    for task in registered:
        name = views.folder_name(task)
        names = views.required_views(task)
        key = (name, tuple(sorted(names)))
        if key not in folders:
            folders[key] = _folder(reps / name, names)
        details, size = folders[key]
        built = 'unknown'
        for step in state['rows'][task]['stages']:
            label = step['name']
            if label != 'reps' and label not in plan.SEARCH_STEPS:
                continue
            for unit in step['units'].values():
                if unit.get('status') != 'ok':
                    continue
                rev = _revision(logs, current.root, task, unit.get('job'), known)
                revisions[label][rev] += 1
                if label == 'reps':
                    built = rev
        print(f'{task} | reps worker {built} | {_initial(current.root, task)} | '
              f'{details} | {size / 2**20:.1f} MiB in {name}', flush=True)
    for step, counts in sorted(revisions.items()):
        print(f'{step} | completed units by worker revision | ' +
              ', '.join(f'{rev} {count} unit' + ('s' if count != 1 else '')
                        for rev, count in sorted(counts.items())))
    print(f'{len(registered)} prediction task' + ('s' if len(registered) != 1 else '') +
          '. No files changed. '
          'Dates alone cannot verify sample order or feature values.')
    return 0
