"""Match waiting Papers workers to distinct eligible units before another batch."""
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys


# Apply the same five minutes used for an isolated worker check. The worker
# still tests the actual remaining allocation immediately before claiming.
SETUP_SECONDS = 300


def fold_group(key):
    """Keep the search method, model or objective when comparing fold times."""
    from experiments.papers import main_augmentation

    search = main_augmentation.UNIT_RE.fullmatch(key)
    if search:
        return 'search', search[2]
    stem, marker, number = key.rpartition('_f')
    if marker and number.isdigit():
        return stem, None
    return None


def usable_seconds(wall):
    return max(0, wall - SETUP_SECONDS)


def prefix(root):
    token = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:12]
    return f'kpw_{token}_'


def large_gb():
    from experiments.papers import plan
    return plan.OP.MEM_GB['big']


def large_unit(row):
    return row.get('mem') == 'big'


def pending(root, jobs, *, large=False):
    """Reserve the large allocations for calculations that need them."""
    expected = prefix(root)
    threshold = large_gb() * 1024
    workers = {}
    memory = {}
    for job in jobs:
        if (not job['name'].startswith(expected) or job['cluster'] != 'arc'
                or job['state'] not in ('PD', 'CF')
                or job.get('reason', '').startswith('JobHeld')):
            continue
        # Older general jobs all requested 64G. Current squeue returns %m.
        mb = job.get('mem_mb', 64 * 1024)
        if not mb or memory.setdefault(job['id'], mb) != mb:
            raise ValueError(f'Cannot confirm memory for Papers job {job["id"]}')
        if (mb >= threshold) != large:
            continue
        seconds = job['name'][len(expected):]
        if not seconds.isdigit() or int(seconds) <= 0:
            raise ValueError(f'Unrecognised Papers worker wall for job {job["id"]}')
        previous = workers.setdefault(job['id'], int(seconds))
        if previous != int(seconds):
            raise ValueError(f'Different walls reported for job {job["id"]}')
    return workers


def unmatched(requirements, workers):
    """Spend each pending wall once, longest fitting unit first."""
    remaining = sorted(requirements)
    for seconds in sorted(workers.values()):
        index = bisect_left(remaining, usable_seconds(seconds)) - 1
        if index >= 0:
            remaining.pop(index)
    return remaining


def ready_breakdown(candidates):
    """Explain which attempts count toward demand without adding retries twice."""
    totals = Counter()
    for _, step, key in candidates:
        unit = step['units'][key]
        reason = unit['status']
        if reason == 'pending' and unit.get('attempts'):
            reason = 'returned'
        totals[reason] += 1
    # Both callers use the Slurm-confirmed timeout list. Other running
    # calculations cannot enter candidates.
    return (f"Included in ready work | first attempts {totals['pending']} | "
            f"returned to pending {totals['returned']} | retries after timeout {totals['running']} | "
            f"retries after failure {totals['failed']}")


def pending_rebuilds(current, candidates, holds):
    """Explain all returned builds, even when only one job can write shared files."""
    ready = {id(step['units'][key]) for _, step, key in candidates if step['name'] == 'reps'}
    groups = defaultdict(list)
    for task, row in current.state['rows'].items():
        for step in row['stages']:
            if step['name'] != 'reps':
                continue
            work = step['units'].get('reps', {})
            attempts = work.get('attempts')
            if work.get('status') != 'pending' or not attempts:
                continue
            reason = 'ready for ARC' if id(work) in ready else holds.get(task, 'check build requirements')
            groups[reason, attempts].append(task)
    for (reason, attempts), tasks in groups.items():
        count = '1 previous attempt' if attempts == 1 else f'{attempts} previous attempts'
        if len(tasks) > 1:
            count += ' each'
        print(f'Rebuild | {", ".join(sorted(tasks))} | {count} | {reason}')


def report(current, jobs, candidates):
    """Count distinct units and jobs for this run, without assigning work."""
    from experiments.papers.resources import view_job_name

    root = current.root
    rows = current.state['rows']
    names = {view_job_name(root, name) for name, row in rows.items() if row['kind'] == 'dataset'}
    general = prefix(root)
    active = {}
    for job in jobs:
        if job['cluster'] == 'arc' and job['name'].startswith(general):
            kind = 'general'
        elif job['name'] in names:
            kind = 'views'
        else:
            continue
        key = job['cluster'], job['id']
        description = kind, job['cluster'], job['partition'], job['state'], job['reason']
        if active.setdefault(key, description) != description:
            raise ValueError(f'Conflicting listings for {key[0]} job {key[1]}')
    waiting = pending(root, jobs)
    bigger = pending(root, jobs, large=True)
    counts = defaultdict(Counter)
    failures = []
    for name, row in rows.items():
        for step in row['stages']:
            for key, unit in step['units'].items():
                counts[step['name']][unit['status']] += 1
                if unit['status'] == 'failed':
                    failures.append(f"{name} {step['name']} {key} | {unit.get('error') or 'unknown cause'}"
                                    f" | log {unit.get('log') or 'unknown'}")
    times, heavy = [], []
    for row, step, key in candidates:
        target = heavy if large_unit(row) else times
        target.append(current.required_wall(row, step['name'], key))
        counts[step['name']]['eligible'] += 1

    print(f'Papers run {root}')
    if 'search_pruned' in counts:
        from experiments.papers import main_augmentation
        print(main_augmentation.progress(current.state, current.settings(False)))
    print('Step | ok | running | failed | skipped | pending | eligible including retries')
    for title, tally in counts.items():
        print(title, *(tally[k] for k in ('ok', 'running', 'failed', 'skipped', 'pending', 'eligible')),
              sep=' | ')
    for failure in failures:
        print(failure)
    print('Jobs for this run | cluster | partition | state | reason | count')
    for group, total in sorted(Counter(active.values()).items()):
        print(*group, total, sep=' | ')
    if not active:
        print('No matching general or named view jobs in the queues.')
    large_left = unmatched(heavy, bigger)
    remaining = unmatched(times, waiting) + large_left
    times += heavy
    waiting.update(bigger)
    covered = len(times) - len(remaining)

    def count(n, noun):
        return f'{n} {noun}' + ('' if n == 1 else 's')

    print(f"{count(len(times), 'eligible unit')} now | {times.count(0)} without matching times")
    print(ready_breakdown(candidates))
    print(f"{count(len(waiting), 'waiting ARC job')} | {covered} with distinct eligible work by wall time"
          f" | {len(waiting) - covered} without current work | {count(len(remaining), 'unit')} beyond waiting jobs")
    if heavy or bigger:
        print(f'Memory | at least {large_gb()}G needed for {count(len(heavy), "calculation")} | '
              f'{len(bigger)} waiting ARC jobs with that memory | {len(large_left)} uncovered')
    print('Running jobs can take further units. Use ledger.py audit --jobs to check running claims.')


def claims_report(checked, candidates):
    """Report actual jobs separately from saved attempts that still say running."""
    eligible = {id(step['units'][key]) for _, step, key in candidates}
    active = set()
    retries = 0
    for cluster, step, name, key, unit, status, reason, _, _ in checked:
        if status == 'active':
            active.add(id(unit))
            continue
        retry = id(unit) in eligible
        retries += int(retry)
        job = (unit.get('job') or '?').split(':')
        number = job[1] if len(job) > 1 else job[0]
        print(f'CHECK | {name} {step} {key} | {cluster} job {number} | {reason} | '
              f'{"eligible retry" if retry else "excluded from ready work"} | attempt {unit.get("attempts")}')
    if checked:
        noun = 'retry' if retries == 1 else 'retries'
        print(f'Claims | {len(checked)} recorded running | {len(active)} active in Slurm | '
              f'{retries} eligible {noun} | {len(checked) - len(active) - retries} other or unconfirmed')
    return active


def remaining(requirements, workers, n):
    """Estimate walls only. Allocated workers keep the ledger's priority order."""
    if not workers:
        return requirements
    remaining = unmatched(requirements, workers)
    covered = len(requirements) - len(remaining)
    print(f'{len(workers)} waiting ARC workers cover {covered} distinct eligible units '
          f'by wall time. {len(remaining)} units remain for the next batch.')
    if n > len(remaining):
        print(f'Warning: {n} more jobs requested for {len(remaining)} units after the waiting workers. '
              'Request unchanged.', file=sys.stderr)
    return remaining


def recheck(available, latest, waiting, walls):
    """Do the proposed jobs still fit after running workers have advanced?"""
    free = unmatched(latest, waiting)
    count = len(walls)
    if not latest or len(free) < min(count, len(available)):
        raise ValueError('Fewer eligible units after checking start times. Nothing submitted.')
    # Only an explicit request beyond the initial work may include future jobs.
    # Check even those walls against the current longest unit.
    needed = free[:count] + [max(latest)] * max(0, count - len(free))
    if any(seconds >= usable_seconds(wall) for seconds, wall in zip(needed, sorted(walls))):
        raise ValueError('The proposed walls no longer fit the eligible units. Nothing submitted.')
    return free
