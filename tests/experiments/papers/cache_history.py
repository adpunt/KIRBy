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
            prefix = source.read(16384)
            if len(prefix) == 16384:
                prefix = prefix.rpartition(b'\n')[0]
            return prefix.decode('utf-8', errors='replace')
    except OSError:
        return ''


# The November worker records cluster:job:host:pid. Its shell script writes
# these two lines together, including when the screening worker ran first.
_JOB = re.compile(r'(arc|htc):([0-9]+)(?::(?:([A-Za-z0-9_][A-Za-z0-9_.-]*):)?[0-9]+)?')
_PAPERS_HEADER = re.compile(
    r'^papers job ([0-9]+) cluster (arc|htc) node ([^ \r\n]+)(?: [^\r\n]*)?\r?\n'
    r'commit ([a-f0-9]{7,40}) +run ([^\r\n]+)\r?$', re.M)
_MISSING = 'worker log missing'
_UNREADABLE = 'worker log unreadable or linked'
_NO_HEADER = 'no matching Papers header'
_LIMIT = 'no matching Papers header within read limit'


def _worker_headers(path, *, combined):
    """Read each named log once. Keep only complete Papers headers."""
    limit = (128 if combined else 16) * 1024
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return (), _UNREADABLE
        with path.open('rb') as source:
            parts = [source.read(limit)]
            truncated = info.st_size > limit
            if truncated:
                parts[0] = parts[0].rpartition(b'\n')[0]
                if combined:
                    # A long screening job can put the Papers header near
                    # the end. Never join partial lines across the gap.
                    source.seek(-16384, 2)
                    parts.append(source.read(16384).partition(b'\n')[2])
    except FileNotFoundError:
        return (), _MISSING
    except OSError:
        return (), _UNREADABLE
    headers = [match.groups() for part in parts
               for match in _PAPERS_HEADER.finditer(part.decode('utf-8', errors='replace'))]
    return headers, _LIMIT if truncated else _NO_HEADER


def array_log(root, cluster, job_id):
    """The original study owns Slurm output. Link this launch to its Papers run."""
    if cluster not in ('arc', 'htc') or not re.fullmatch(r'[0-9]+', job_id):
        raise ValueError('Expected an individual Slurm allocation ID')
    return Path(root) / 'logs' / 'array_workers' / f'{cluster}_{job_id}.out'


def interactive_log(root, cluster, job_id):
    """Identify an interactive worker during and after its calculation."""
    if cluster != 'arc' or not re.fullmatch(r'[0-9]+', job_id):
        raise ValueError('Expected an ARC allocation ID')
    return Path(root) / 'logs' / 'interactive_workers' / f'{cluster}_{job_id}.out'


def array_workers(root, jobs):
    """Find active array workers between claims without counting pending assignments."""
    for job in jobs:
        raw = job.get('allocation_id')
        if not raw or job['state'] in ('PD', 'PENDING'):
            continue
        path = array_log(root, job['cluster'], raw)
        if path.exists():
            yield job['cluster'], raw


def _revision(logs, root, task, job, known, unknown=None):
    match = _JOB.fullmatch(str(job))
    reason = 'unrecognized job identifier'
    if match:
        cluster, job_id, host = match.groups()
        paths = [logs / f'{name}_{job_id}.out' for name in ('kp', f'kp_{cluster}', f'kp_{task}')]
        array = array_log(root, cluster, job_id)
        if array.parent.resolve() == array.parent:
            paths.append(array)
        if cluster == 'arc':
            interactive = interactive_log(root, cluster, job_id)
            if interactive.parent.resolve() == interactive.parent:
                paths.append(interactive)
        combined = logs.parent / 'ledger_workers' / f'kl_{job_id}.out'
        revisions, reasons = set(), set()
        for path in (*paths, combined):
            if path not in known:
                known[path] = _worker_headers(path, combined=path == combined)
            headers, why = known[path]
            reasons.add(why)
            for number, site, node, revision, run in headers:
                if (number == job_id and site == cluster and (host is None or host == node)
                        and Path(run) == root):
                    revisions.add(revision)
        if len(revisions) == 1:
            return revisions.pop()
        reason = ('conflicting worker revisions' if revisions else
                  next(r for r in (_LIMIT, _NO_HEADER, _UNREADABLE, _MISSING) if r in reasons))
    if unknown is not None:
        unknown[reason] += 1
    return 'unknown'


def _initial(root, task):
    """Read the first request, including the view names used by that worker.

    The current lists can differ. Importing the current loader also delays
    even the first task on a login node. Use --representations for those lists.
    """
    start = _start(root / 'logs' / f'{task}__reps__reps.log')
    match = re.search(rf'^=== {re.escape(task)}: (\d{{1,5}}) representations, (\d{{1,5}}) cached, '
                      r'(?:(\d{1,5}) built on load, )?(\d{1,5}) to build$', start, re.M)
    if not match:
        return 'initial log unknown', None
    total, cached, on_load, missing = map(int, match.groups('0'))
    if not total or total != cached + on_load + missing:
        return 'inconsistent initial log', None
    summary = f'{cached}/{total} views already cached, {missing} requested for build'
    if on_load:
        summary += f', {on_load} built on load'
    lines = iter(start[match.end():].lstrip('\r\n').splitlines())
    names, seen = [], set()
    for label, count in (('cached', cached), ('built on load', on_load), ('to build', missing)):
        if not count:
            continue
        prefix, _, value = next(lines, '').strip().partition(':')
        if label == 'built on load':
            prefix = prefix.partition(' (')[0]
        listed = [s.strip() for s in value.split(',')]
        if (prefix != label or len(listed) != count
                or any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_+.-]{0,199}', s) for s in listed)
                or len(seen.union(listed)) != len(seen) + count):
            return summary, None
        seen.update(listed)
        if label != 'built on load':
            names.extend(listed)
    return summary, names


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
    revisions, unknown = defaultdict(Counter), Counter()
    print('Worker revisions describe the jobs. Earlier views can predate those jobs.', flush=True)
    print('Checking the original view lists in the build logs. '
          'Use audit --representations for the current lists.', flush=True)
    checked = 0
    for task in registered:
        name = views.folder_name(task)
        summary, names = _initial(current.root, task)
        if names is None:
            details = 'original view list unavailable | file dates unchecked'
        elif not names:
            details = 'no view files expected'
        else:
            key = (name, tuple(sorted(names)))
            if key not in folders:
                folders[key] = _folder(reps / name, names)
            label, size = folders[key]
            details = f'{label} | {size / 2**20:.1f} MiB in {name}'
            checked += 1
        built = 'unknown'
        for step in state['rows'][task]['stages']:
            label = step['name']
            if label != 'reps' and label not in plan.SEARCH_STEPS:
                continue
            for unit in step['units'].values():
                if unit.get('status') != 'ok':
                    continue
                rev = _revision(logs, current.root, task, unit.get('job'), known, unknown)
                revisions[label][rev] += 1
                if label == 'reps':
                    built = rev
        print(f'{task} | reps worker {built} | {summary} | {details}', flush=True)
    for step, counts in sorted(revisions.items()):
        print(f'{step} | completed units by worker revision | ' +
              ', '.join(f'{rev} {count} unit' + ('s' if count != 1 else '')
                        for rev, count in sorted(counts.items())))
    for reason, count in sorted(unknown.items()):
        print(f'Unknown worker revision | {reason} | {count} completed unit' + ('s' if count != 1 else ''))
    print(f'File dates requested for {checked} of {len(registered)} prediction task' +
          ('s' if len(registered) != 1 else '') +
          '. No files changed. '
          'Dates alone cannot verify sample order or feature values.')
    return 0
