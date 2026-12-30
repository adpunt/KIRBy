"""Report work since the last check without altering a Papers unit or its priority."""
from collections import Counter
from copy import deepcopy
import math
import time

from experiments.orchestrate.runner import PROGRESS_EVERY_S
from experiments.papers import progress_log as logs
from experiments.papers.worker_queue import fold_group, repeated
from experiments.worker import parse_slurm_time


# Reporting only. The ledger's rules for claiming or retrying work are independent.
QUIET_SECONDS = 2 * PROGRESS_EVERY_S
SLOW_FACTOR = 2
SEQUENCE_COUNTS = frozenset(('ProstT5', 'ESM-C-heavy', 'ESM-C-light',
                             'ESM-C-CDR-heavy', 'ESM-C-CDR-light'))


def _duration(seconds):
    if seconds is None:
        return 'unknown'
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f'{seconds} s'
    if seconds < 3600:
        return f'{seconds // 60} min'
    return f'{seconds // 3600} h {seconds // 60 % 60} min'


def _longest(step, key, cluster, *, first_only=False):
    """Compare successful folds of the same task, step, model and objective."""
    group = fold_group(key)
    if group is None:
        return None
    times = []
    for other, work in step['units'].items():
        seconds = work.get('seconds')
        if (work['status'] == 'ok' and fold_group(other) == group
                and not (first_only and repeated(work))
                and (work.get('job') or '').partition(':')[0] == cluster
                and type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0):
            times.append(seconds)
    return max(times, default=None)


def _interval(new, old):
    # ProstT5 and ESM-C report every 20 sequences. If both log tails end at
    # those counts, their file dates give the interval between reports.
    # A check may have been made long after either report.
    if new.label in SEQUENCE_COUNTS and new.event == new.size:
        return new.modified - old.modified if old.event == old.size else 0
    return new.at - old.at


def _pace(point, history, timings):
    """Get seconds per position in this part of the search or view build."""
    # Different MoleculeACE targets have different sizes and costs.
    if not point.label or point.label in ('failed configuration', 'MoleculeACE'):
        return None, None
    later = point
    intervals = []
    for old in reversed(history):
        if (old.label, old.total, old.part) != (point.label, point.total, point.part):
            break
        if old.count > later.count:
            break
        elapsed = _interval(later, old)
        if elapsed >= PROGRESS_EVERY_S and old.count < later.count:
            intervals.append(elapsed / (later.count - old.count))
            later = old
            if len(intervals) == 2:
                return tuple(intervals)
    if intervals:
        return intervals[0], None
    # Existing jobs can already have timings before the first ledger check.
    # Use consecutive scores of one model and feature budget only.
    if len(timings) >= 2:
        return sum(timings) / len(timings), None
    return None, None


def _cpu_change(point, history, flags):
    """Compare two compute node observations from the same quiet calculation."""
    latest = None
    for old in reversed(history):
        if old.event != point.event:
            break
        if not old.pid:
            continue  # A manual status check has no compute node counters.
        if latest is None:
            if point.at - old.at >= QUIET_SECONDS:
                break
            latest = old
            continue
        if old.pid != latest.pid or old.cpu_ms > latest.cpu_ms:
            break
        elapsed = latest.at - old.at
        if elapsed >= QUIET_SECONDS:
            delta = latest.cpu_ms - old.cpu_ms
            if not delta:
                flags.append('CHECK CPU')
            return (f'main process used {delta / 1000:g} CPU seconds in {_duration(elapsed)} '
                    f'ending {_duration(point.at - latest.at)} ago')
    return None


def _position(point, history, timings, left, flags):
    details = []
    if point.label:
        total = f'/{point.total}' if point.total else ''
        part = 'targets saved' if point.label == 'MoleculeACE' else point.part
        details.append(f'{point.label} {point.count}{total} {part}'.rstrip())
        if point.label == 'failed configuration':
            flags.append('FAILED FIT')
    elif point.part:
        details.append(point.part)
    if history and point.label:
        before = next((old for old in reversed(history) if _interval(point, old) >= PROGRESS_EVERY_S),
                      history[0])
        elapsed = _interval(point, before)
        if (before.label == point.label and before.total == point.total
                and point.count > before.count and elapsed > 0):
            details.append(f'{before.count} to {point.count} in {_duration(elapsed)}')
    gap = point.at - point.modified
    if gap >= QUIET_SECONDS:
        flags.append('QUIET')
        details.append(f'no log output for {_duration(gap)}')
    elif point.at - point.since >= QUIET_SECONDS:
        flags.append('CHECK PROGRESS')
        details.append(f'log active, no measured advance for {_duration(point.at - point.since)}')
    elif not point.label:
        details.append(f'last output {_duration(gap)} ago, no count')
    if 'QUIET' in flags or 'CHECK PROGRESS' in flags:
        change = _cpu_change(point, history, flags)
        if change:
            details.append(change)
    pace, earlier = _pace(point, history, timings)
    sequences = point.label in SEQUENCE_COUNTS
    timed_count = sequences and point.event == point.size
    if sequences and left and point.total > point.count and pace is None:
        needed = left / (point.total - point.count)
        details.append(f'wall allows {needed:.2f} s per sequence from the last count')
    if pace is not None:
        unit = ('configuration' if 'configuration' in point.label else
                'epoch' if point.label == 'epoch' else
                'saved record' if point.label == logs.NOISE_RECORDS else
                'sequence' if sequences else 'sample')
        details.append(f'{pace:.2f} s per {unit}')
        if timed_count and 'QUIET' in flags and point.count + 20 <= point.total:
            interval = 20 * pace
            details.append(f'20 sequences between reports take about {_duration(interval)} at recent speed')
            if gap > interval:
                details.append(f'next count overdue by {_duration(gap - interval)} at recent speed')
        if earlier is not None and pace >= SLOW_FACTOR * earlier:
            flags.append('SLOW')
            details.append(f'previously {earlier:.2f} s per {unit}')
        if (left is not None and point.total > point.count and 'CHECK PROGRESS' not in flags
                and ('QUIET' not in flags or timed_count)):
            remaining = (point.total - point.count) * pace
            if timed_count:
                # Silence cannot establish progress past the next expected count.
                remaining -= min(max(gap, 0), 20 * pace)
            if remaining > left:
                flags.append('WALL RISK')
                details.append(f'about {_duration(remaining)} left in this part at recent speed')
    return details


def _unit(root, name, step, key, work, jobs, now, record, *, read_at=None):
    cluster, _, suffix = (work.get('job') or '').partition(':')
    number = suffix.partition(':')[0]
    started = logs.timestamp(work.get('started'))
    elapsed = now - started if started is not None and started <= now else None
    flags = []
    who = f'{cluster} job {number}' if number else 'job unknown'
    details = [f'{name} {step["name"]} {key}', who, f'elapsed {_duration(elapsed)}']
    left = None
    if jobs is not None and cluster != 'local':
        job = jobs.get((cluster, number))
        start = logs.timestamp(job.get('start')) if job else None
        if not job or (job.get('start') and (not start or not started or start > started)):
            return ['CHECK JOB'], details + ['no matching allocation, check audit --jobs']
        details[1] += ' ' + job['partition']
        if job['state'] not in ('R', 'RUNNING'):
            return ['CHECK JOB'], details + [f'Slurm state {job["state"]}']
        try:
            left = parse_slurm_time(job.get('left'))
            if left is not None and left < 0:
                left = None
        except (ValueError, TypeError):
            left = None
        details.append(f'wall left {_duration(left)}')
        if left is not None and left <= PROGRESS_EVERY_S:
            flags.append('WALL RISK')
    heartbeat = logs.timestamp(work.get('heartbeat'))
    # Check the saved update against the time the ledger was read. Eligibility
    # checks can run for minutes. The log below has its own observation time.
    seen = now if read_at is None else read_at
    if heartbeat is None or seen - heartbeat >= QUIET_SECONDS:
        flags.append('CHECK JOB')
        details.append(f'last job update {_duration(seen - heartbeat)} ago' if heartbeat else 'no job update')
    # A short retry with saved predictions cannot establish the speed of a
    # normal fit. A long retry still matters when assessing the time limit.
    longest = _longest(step, key, cluster)
    if longest and elapsed is not None:
        if elapsed > longest * 1.2 and _longest(step, key, cluster, first_only=True):
            flags.append('SLOW')
            details.append(f'longest completed fold {_duration(longest)}')
        elif left is not None and elapsed + left < longest:
            flags.append('WALL RISK')
            details.append(f'longest completed fold {_duration(longest)}')
    try:
        point, history, timings = logs.observe(root, name, step['name'], key, work,
                                                now, record=record)
    except (ValueError, OSError) as exc:
        details.append('no log for this attempt' if isinstance(exc, FileNotFoundError) else str(exc))
        if elapsed is None or elapsed >= QUIET_SECONDS or not isinstance(exc, FileNotFoundError):
            flags.append('CHECK LOG')
    else:
        details.extend(_position(point, history, timings, left, flags))
    if step['name'] == 'reps' and ('QUIET' in flags or 'CHECK PROGRESS' in flags):
        try:
            saved = logs.recent_views(root, name, started, now)
        except OSError:
            details.append('private view dates unavailable')
        else:
            if saved:
                when, view = saved[-1]
                noun = 'file' if len(saved) == 1 else 'files'
                details.append(f'{len(saved)} private view {noun} since start, '
                               f'latest {view} {_duration(now - when)} ago')
    return list(dict.fromkeys(flags)), details


def report_changes(before, after, message):
    """Distinguish a later heartbeat from a changed claim, attempt or result."""
    if before == after:
        return

    def advance(old, new):
        if not old or not new or not isinstance(new, dict):
            return
        left, right = logs.timestamp(old.get('heartbeat')), logs.timestamp(new.get('heartbeat'))
        if left is not None and right is not None and left < right:
            old['heartbeat'] = new['heartbeat']

    # Adjust only a private copy. Every other field has to match, including
    # the allocation, task, attempt number and order of the steps.
    snapshot = deepcopy(before)
    for name, row in snapshot['rows'].items():
        later = after['rows'].get(name, {})
        advance(row.get('claim'), later.get('claim'))
        for stage, other in zip(row['stages'], later.get('stages', [])):
            for key, work in stage['units'].items():
                if work['status'] == 'running':
                    advance(work, other['units'].get(key))
    if snapshot == after:
        print('Only job update times changed. The work counts are unchanged.')
    else:
        print(message)


def _queue_change(previous, current):
    if previous is None:
        print('Queue counts saved. Repeat status --track to compare waiting jobs and ready work.')
        return
    seconds, before = previous
    labels = {'waiting': 'waiting ARC jobs', 'active': 'active calculations',
              'ready': 'ready', 'uncovered': 'uncovered'}
    changes = [f'{label} {before[key]:,} to {current[key]:,}'
               for key, label in labels.items() if before[key] != current[key]]
    print(f'Queue over {_duration(seconds)} | ' + (' | '.join(changes) or 'counts unchanged'))


def report(root, state, jobs=None, *, record=False, details=False, now=None, active_ids=None,
           brief=False, coverage=None, read_at=None):
    """Show every warning by default. --details also lists the other running units."""
    now = int(time.time()) if now is None else now
    allocations = None
    if jobs is not None:
        allocations = {(job['cluster'], job.get('allocation_id', job['id'])): job for job in jobs}
    issues, other = [], []
    warnings = {}
    counts = Counter()
    for name, row in state['rows'].items():
        for step in row['stages']:
            for key, work in step['units'].items():
                if work['status'] != 'running' or (active_ids is not None and id(work) not in active_ids):
                    continue
                flags, values = _unit(root, name, step, key, work, allocations, now, record,
                                      read_at=read_at)
                counts.update(flags)
                if brief:
                    for flag in flags:
                        warnings.setdefault(flag, []).append(':'.join((work.get('job') or '?').split(':')[:2]))
                if flags:
                    issues.append(' | '.join([', '.join(flags), *values]))
                else:
                    other.append(' | '.join(values))
    if record:
        try:
            if coverage is None:
                change = logs.step_counts(root, state, now)
            else:
                change, previous = logs.record_counts(root, state, now, coverage=coverage)
        except (OSError, ValueError) as exc:
            print(f'Could not save the step counts. {exc}')
        else:
            if change is None:
                what = 'completed units and the queue' if coverage is not None else 'completed units'
                print(f'First progress check saved in logs/progress. Repeat --track to compare {what}.')
            else:
                elapsed, differences = change
                summary = ' | '.join(f'{step} {count:+d}' for step, count in differences.items() if count)
                print(f'Change in completed units over {_duration(elapsed)} | {summary or "none"}')
            if coverage is not None and change is not None:
                _queue_change(previous, coverage)
    if not issues and not other:
        return
    total = len(issues) + len(other)
    if brief:
        print(f'Progress | {total} active | {len(issues)} needing attention')
        for label, ids in warnings.items():
            print(f'{label} | {len(ids)} affected | ' + ', '.join(ids))
        if issues:
            print('Use --details in place of --summary for the task, speed and time left on each job.')
        return
    noun = 'unit' if total == 1 else 'units'
    print(f'Progress | {total} running {noun} | {len(issues)} needing attention')
    if issues:
        print(' | '.join(f'{label} {n}' for label, n in counts.items()))
        if sum(counts.values()) > len(issues):
            print('Some units have more than one warning.')
        for line in issues:
            print(line)
    if details:
        for line in other:
            print(line)
    elif other:
        print('Use --details for all running units.')
    if counts['QUIET'] or counts['CHECK PROGRESS']:
        print('A quiet log or unchanged count can also mean one long fit.')
    if counts['CHECK CPU']:
        print('Main process CPU time excludes separate processes and GPU work. Check before assuming a stall.')
