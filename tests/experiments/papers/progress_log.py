"""Small observations from Papers unit logs. Each attempt has its own history."""
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

from experiments.orchestrate import runner


# Cap the work per running unit on login and compute nodes.
TAIL = 65536
_HEADER = re.compile(r'^=== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ')
_HEADER_LENGTH = len(b'=== YYYY-MM-DD HH:MM:SS ')
_PASS = re.compile(r'^(?:Models: \[|\[dedup\] |Loading \S+ \()')
_BASELINE = re.compile(r'^([\w.+-]{1,128}) \(dim=\d+(?:, (?:geometry|fine-tuned))?\): \S')
_SEARCH_MESSAGES = {
    'Evaluating full-dimension baselines': 'baseline scoring started',
    'Pre-computing importance: ': 'feature importance started',
    'Importance pre-computed in ': 'feature importance reported',
    'Allocation scores pre-computed in ': 'allocation scores reported',
    'Adaptive pruning: evaluating fold 0 ': 'adaptive pruning started',
}
_ACROSS_FOLDS = re.compile(r'^Evaluating \d+ configs \(all ')
_SCORE = re.compile(r'^\[(\d{1,10})/(\d{1,10})\] ([^\s/]+)/.*?/b=(\d+)/ev=\S+: (score=|FAILED)')
_PRUNE = re.compile(r'^fold 0: (\d{1,10})/(\d{1,10})$')
_RESTORED = re.compile(r'^fold 0: RESUMED from checkpoint -- (\d+)/(\d+) already scored\b')
_SEEDED = re.compile(r'^fold 0: (\d+)/(\d+) read from the result database\b')
_REPLAYED = re.compile(r'^Pruning restart \| (\d+) scores reused$')
_REUSED = re.compile(r'^ResultCache: (\d+) stored configs reused; computing only the remainder of (\d+)\b')
_VIEW = re.compile(r'^(?:([\w.+-]+) )?[Pp]rogress: (\d{1,10})/(\d{1,10})\b')
_VIEW_START = re.compile(r'^(?:\[dedup\] (?:embed_)?([\w.+-]+):|([\w.+-]+) \| .+\. Rebuilding in |Loading ([\w.+-]+) \()')
NOISE_RECORDS = 'noise records saved'
_SAVED = re.compile(r'^Noise records saved \| (\d{1,15}) \| (\d{1,15}) earlier \| '
                    r'(fold \S+ level \S+ repetition \S+ \S+)$')
_NOISE = re.compile(r'^fold (\d+) level ([\d.eE+-]+) draw (\d+)(?: (\S+))?: \d+ (?:rows|graded)\b')
_EPOCH = re.compile(r'^([\w .+-]*?)epoch (\d{1,10}): train ')
_FIT = re.compile(r'^step seconds: .* total (\d{1,9}(?:\.\d+)?)$')


@dataclass
class Sample:
    at: int
    inode: int
    size: int
    modified: int
    since: int
    label: str = ''
    count: int = 0
    total: int = 0
    part: str = ''
    event: int = 0
    # A new comparison may use exactly the same model and number of configurations.
    boundary: int = 0
    # The job records CPU time on the compute node. Login checks have no reading.
    pid: int = 0
    cpu_ms: int = 0


def timestamp(value):
    try:
        return int(datetime.fromisoformat(value).timestamp())
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def _tail(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f'Expected a regular file at {path}')
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        offset = max(0, info.st_size - TAIL)
        stream.seek(offset)
        data = stream.read(TAIL)
    if offset:
        # Do not treat a cut line as a fresh count.
        cut = data.find(b'\n') + 1 or len(data)
        offset += cut
        data = data[cut:]
    return info, offset, data


def _history(path, started, now):
    try:
        _, _, data = _tail(path)
    except FileNotFoundError:
        return []
    samples = []
    for line in data.splitlines():
        try:
            point = Sample(**json.loads(line))
        except (ValueError, TypeError, RecursionError):
            continue  # A writer may still be appending the final line.
        if (not all(type(v) is int and v >= 0 for k, v in vars(point).items()
                    if k not in ('label', 'part'))
                or not all(isinstance(v, str) for v in (point.label, point.part))
                or not started <= point.since <= point.at <= now
                or (samples and point.at <= samples[-1].at)):
            continue
        if samples and (samples[-1].inode != point.inode or samples[-1].size > point.size
                        or samples[-1].boundary != point.boundary):
            samples.clear()
        samples.append(point)
    return samples


def _append(path, record):
    path.parent.mkdir(exist_ok=True)
    flags = os.O_APPEND | os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f'Expected a private progress log at {path}')
        data = (json.dumps(record, separators=(',', ':')) + '\n').encode()
        # A previous writer may have stopped before the newline. Keep that fragment
        # separate so the first complete observation after a restart remains readable.
        if info.st_size and os.pread(fd, 1, info.st_size - 1) != b'\n':
            data = b'\n' + data
        if os.write(fd, data) != len(data):
            raise OSError('Short write to the progress log')
    finally:
        os.close(fd)


def _directory(root):
    logs = Path(root) / 'logs'
    if logs.is_symlink() or (logs / 'progress').is_symlink():
        raise ValueError('Use the private logs directory for this run')
    return logs / 'progress'


def _writable(root):
    if Path(root).resolve().name == 'run_2026_11_03':
        raise ValueError('The November run is read only')


def recent_views(root, name, started, now):
    """File dates only. Do not read any arrays or follow links to shared views."""
    from experiments.papers.representation_cache import folder_name

    if started is None or not re.fullmatch(r'[\w-]+', name):
        return []
    folder = Path(root)
    for component in ('cache', 'rep_cache', folder_name(name)):
        folder /= component
        if folder.is_symlink() or not folder.is_dir():
            return []
    saved = []
    for record in folder.glob('*.build.json'):
        view = record.name.removesuffix('.build.json')
        if not re.fullmatch(r'[\w+-]+', view):
            continue
        try:
            meta, array = record.lstat(), (folder / (view + '.npy')).lstat()
        except FileNotFoundError:
            continue
        if (all(stat.S_ISREG(f.st_mode) and f.st_nlink == 1 and f.st_size > 0
                and started <= int(f.st_mtime) <= now for f in (meta, array))):
            saved.append((int(array.st_mtime), view))
    return sorted(saved)


def step_counts(root, state, now):
    """Compare completions when no queue count was requested."""
    return record_counts(root, state, now, coverage=None)[0]


def _valid_coverage(counts):
    return (isinstance(counts, dict) and counts.keys() == {'waiting', 'active', 'ready', 'uncovered'}
            and all(type(v) is int and v >= 0 for v in counts.values())
            and 0 <= counts['ready'] - counts['uncovered'] <= counts['waiting'])


def record_counts(root, state, now, *, coverage):
    """Compare completed work and live queue counts with their own last observations."""
    _writable(root)
    folder = _directory(root)
    path = folder / 'checks.jsonl'
    counts = {}
    for row in state['rows'].values():
        for step in row['stages']:
            counts[step['name']] = counts.get(step['name'], 0) + sum(
                work['status'] == 'ok' for work in step['units'].values())
    record = dict(at=now, ok=counts)
    if coverage is not None:
        if not _valid_coverage(coverage):
            raise ValueError('Inconsistent counts for waiting jobs and ready work')
        record['queue'] = coverage
    prior = previous_queue = None
    try:
        _, _, data = _tail(path)
    except FileNotFoundError:
        data = b''
    for line in reversed(data.splitlines()):
        try:
            prev = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if (isinstance(prev, dict) and type(prev.get('at')) is int and 0 < prev['at'] <= now
                and isinstance(prev.get('ok'), dict)
                and all(type(n) is int for n in prev['ok'].values())):
            if prior is None:
                prior = prev
            if coverage is None:
                break
            # Older checks and reports that only examine scores have no queue counts.
            if _valid_coverage(prev.get('queue')):
                previous_queue = now - prev['at'], prev['queue']
                break
    if prior != record and (coverage is not None or not prior or prior['at'] != now):
        _append(path, record)
    change = None
    if prior:
        change = now - prior['at'], {k: v - prior['ok'].get(k, 0) for k, v in counts.items()}
    return change, previous_queue


def _search_part(line):
    """Describe the latest message without treating a printed score as a verified result."""
    if match := _RESTORED.match(line):
        return f'{match[1]} pruning scores found in the progress file'
    if match := _SEEDED.match(line):
        return f'{match[1]} pruning scores read from the database'
    if match := _REPLAYED.match(line):
        return f'{match[1]} pruning scores reused'
    if baseline := _BASELINE.match(line):
        return f'last baseline reported for {baseline[1]}'
    if _ACROSS_FOLDS.match(line):
        return 'scoring across folds started'
    for prefix, description in _SEARCH_MESSAGES.items():
        if line.startswith(prefix):
            return description
    return ''


def retry_scores(root, name, step, key, work):
    """Read the latest attempt only. Keep counts from successive searches separate."""
    started = timestamp(work.get('started'))
    ended = timestamp(work.get('ended'))
    if not root or started is None or not work.get('log'):
        return []
    path = runner.log_path(root, name, step, key)
    if (path.parent != _directory(root).parent or str(path) != work['log']
            or not stat.S_ISREG(path.lstat().st_mode)):
        raise ValueError('unexpected retry log')
    notes = []
    current = False
    # Reuse is printed near the start, often well outside the last 64 KiB.
    # Limit each read even when an interrupted process left a very long line.
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        carry = b''
        while raw := stream.readline(TAIL):
            raw = carry + raw
            carry = b'' if raw.endswith(b'\n') else raw[-_HEADER_LENGTH:]
            if b'=== ' in raw:
                header = _HEADER.match(raw[raw.rfind(b'=== '):].decode(errors='replace'))
                if header:
                    at = timestamp(header[1])
                    current = at is not None and started <= at and (ended is None or at <= ended)
                    notes.clear()
            if (not current or carry or not raw.lstrip().startswith(
                    (b'fold 0:', b'Pruning restart |', b'ResultCache:'))):
                continue
            line = raw.decode(errors='replace').strip()
            if match := _REUSED.match(line):
                notes.append(f'{match[1]}/{match[2]} scores reused across all inner folds')
            elif _RESTORED.match(line) or _SEEDED.match(line) or _REPLAYED.match(line):
                notes.append(_search_part(line))
    after = path.lstat()
    if (info.st_ino, info.st_size, info.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('retry log changed during this check')
    return notes


def _measure(info, offset, data, started, now, history):
    """Only compare counters when the intervening output is visible."""
    point = Sample(now, info.st_ino, offset + len(data), int(info.st_mtime), now)
    previous = history[-1] if history else None
    if previous and (point.inode != previous.inode or not offset <= previous.size <= point.size):
        history.clear()
        previous = None
    point.boundary = offset
    if point.modified < started:
        raise ValueError('waiting for the current attempt to write its log')
    timings = []
    seconds = None
    current = True
    for raw in data.splitlines(keepends=True):
        end = offset + len(raw)
        line = raw.decode(errors='replace').strip()
        # A killed worker may have left a partial line before the next command.
        header = _HEADER.match(line[line.rfind('=== '):]) if '=== ' in line else None
        if header:
            # The command is appended to the same log on every retry.
            current = (timestamp(header[1]) or 0) >= started
        offset = end
        if not current:
            continue
        view = _VIEW_START.match(line)
        noise = _NOISE.match(line)
        search = _search_part(line)
        if header or view or noise or search or _PASS.match(line):
            point.label = point.part = ''
            if view:
                point.part = 'last view mentioned ' + next(v for v in view.groups() if v)
            elif noise:
                method = f' {noise[4]}' if noise[4] else ''
                point.part = f'fold {noise[1]} level {noise[2]} repetition {noise[3]}{method}'
            elif search:
                point.part = search
            point.count = point.total = 0
            point.event = point.boundary = end
            timings.clear()
            seconds = None
        elif match := _FIT.match(line):
            seconds = float(match[1])
            point.event = end
        else:
            if match := _SCORE.match(line):
                count, total = int(match[1]), int(match[2])
                part = f'{match[3]} {match[4]} features'
                label = 'configuration'
                if match[5] == 'FAILED':
                    label = 'failed configuration'
            elif match := _PRUNE.match(line):
                label, part = 'pruning configuration', ''
                count, total = int(match[1]), int(match[2])
            elif match := _VIEW.match(line):
                label, part = match[1] or 'view', ''
                count, total = int(match[2]), int(match[3])
            elif match := _SAVED.match(line):
                count, earlier = int(match[1]), int(match[2])
                if count <= earlier:
                    continue
                label, total, part = NOISE_RECORDS, 0, match[3]
                if earlier:
                    part += f' | {earlier} saved before this attempt'
            elif match := _EPOCH.match(line):
                label, part = 'epoch', match[1].strip()
                count, total = int(match[2]), 0
            else:
                continue
            if (point.label and (point.label != label or point.total != total or count < point.count
                                 or (label in ('epoch', NOISE_RECORDS) and point.part != part))):
                point.boundary = end
            if (point.part != part or point.label != label or point.total != total
                    or count != point.count + 1):
                timings.clear()
            if label == 'configuration' and seconds:
                timings.append(seconds)
            seconds = None
            if (point.count != count or point.label != label or point.total != total
                    or (label == NOISE_RECORDS and point.part != part)):
                point.event = end
            point.label, point.part, point.count, point.total = label, part, count, total
    if not current:
        raise ValueError('waiting for the current attempt to write its log')
    if previous:
        if point.boundary > previous.size:
            history.clear()
        else:
            point.boundary = previous.boundary
            if point.event <= previous.size:
                point.since = previous.since
                point.event = previous.event
                if not point.label and not point.part:
                    point.label, point.part = previous.label, previous.part
                    point.count, point.total = previous.count, previous.total
    return point, timings


def _cpu_time(pid):
    """Read the experiment process on its compute node. Ignore unavailable counters."""
    if type(pid) is not int or pid <= 0:
        return 0, 0
    try:
        # Linux proc_pid_stat(5). The executable name can contain spaces and ')'.
        data = Path(f'/proc/{pid}/stat').read_bytes()
        fields = data.rsplit(b') ', 1)[1].split()  # starts at field 3, state
        if int(fields[1]) != os.getpid():
            return 0, 0
        ticks = int(fields[11]) + int(fields[12])  # fields 14 and 15, user and system
        hz = os.sysconf('SC_CLK_TCK')
        if ticks >= 0 and hz > 0:
            return pid, ticks * 1000 // hz
    except (OSError, IndexError, ValueError, AttributeError):
        pass
    return 0, 0


def observe(root, name, step, key, work, now, *, record=False, pid=None):
    """Return the current position, earlier checks and recent per-configuration seconds."""
    started = timestamp(work.get('started'))
    if started is None or started > now:
        raise ValueError('unit start time unavailable')
    folder = _directory(root)
    log = runner.log_path(root, name, step, key)
    if log.parent != folder.parent or (work.get('log') and Path(work['log']) != log):
        raise ValueError('unexpected unit log path')
    identity = (name, step, key, work.get('job'), work.get('attempts'), work['started'])
    token = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    path = folder / f'{token}.jsonl'
    info, offset, data = _tail(log)
    history = _history(path, started, now)
    point, timings = _measure(info, offset, data, started, now, history)
    if record and (not history or point.at > history[-1].at):
        _writable(root)
        point.pid, point.cpu_ms = _cpu_time(pid)
        data = asdict(point)
        if not point.pid:
            # Jobs started before CPU reporting still read observations from login checks.
            del data['pid'], data['cpu_ms']
        _append(path, data)
    return point, history, timings


def record(root, name, row, step, key, *, pid=None):
    """Called outside the ledger lock at the usual five-minute update."""
    work = next(s for s in row['stages'] if s['name'] == step)['units'][key]
    if work.get('status') == 'running':
        observe(root, name, step, key, work, int(time.time()), record=True, pid=pid)
