"""Match waiting Papers workers to distinct eligible units before another batch."""
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import math
from pathlib import Path
import re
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


def repeated(unit):
    """The elapsed seconds on a completed retry omit its earlier attempts."""
    return bool(unit.get('previous_failures')) or (unit.get('attempts') or 0) > 1


def timing_group(step, key):
    group = fold_group(key)
    if group is not None:
        return group
    return key.partition('__')[0] if step in ('paper3', 'paper3_noise_rest') else key


def report_retry_times(candidates):
    """Identify first attempts whose only successful timing comes from a retry."""
    from experiments.papers import plan

    sources = {}
    counts = Counter()
    for task, step, key in candidates:
        units = step.get('units', {})
        unit = units.get(key)
        if not unit or unit['status'] != 'pending' or unit.get('attempts') or unit.get('previous_failures'):
            continue
        name = step['name']
        if id(step) not in sources:
            sources[id(step)] = defaultdict(set)
            for other, work in units.items():
                seconds = work.get('seconds')
                if (work['status'] != 'ok' or type(seconds) not in (int, float)
                        or not math.isfinite(seconds) or seconds <= 0):
                    continue
                if (name == 'paper3' and other.partition('__')[0] in plan.PAPER3_FULL_GRID_NOISE
                        and not work.get('verified_fold0')):
                    continue
                sources[id(step)][timing_group(name, other)].add(repeated(work))
        if sources[id(step)].get(timing_group(name, key)) == {True}:
            counts[task['dataset'], name] += 1
    if counts:
        details = ', '.join(f'{task} {name} ({n})' for (task, name), n in sorted(counts.items()))
        print(f'Only retry times available for {sum(counts.values())} first attempts | {details}')
        print('The worker uses these times for matching jobs. A fresh start can take longer.')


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


def _pending_seconds(job, requested):
    """The job name records the initial request. The worker uses its current allocation."""
    from experiments.worker import parse_slurm_time

    left = job.get('left')
    if left is None or left == 'UNLIMITED':
        # Older queue listings did not include %L. Keep the original bound.
        return requested
    if not isinstance(left, str) or not re.fullmatch(r'(?:(?:\d+-)?\d+:)?[0-5]?\d:[0-5]\d', left):
        raise ValueError(f'Cannot confirm time left for Papers job {job["id"]} ({left!r})')
    return parse_slurm_time(left)


def _waiting(expected, jobs):
    for job in jobs:
        if (job['name'].startswith(expected) and job['cluster'] == 'arc'
                and job['state'] in ('PD', 'CF')
                and not job.get('reason', '').startswith('JobHeld')):
            yield job


def pending(root, jobs, *, large=False):
    """Reserve the large allocations for calculations that need them."""
    expected = prefix(root)
    threshold = large_gb() * 1024
    workers = {}
    requests = {}
    for job in _waiting(expected, jobs):
        # Older general jobs all requested 64G. Current squeue returns %m.
        mb = job.get('mem_mb', 64 * 1024)
        if not mb:
            raise ValueError(f'Cannot confirm memory for Papers job {job["id"]}')
        request = mb, job['name']
        if requests.setdefault(job['id'], request) != request:
            raise ValueError(f'Conflicting requests for Papers job {job["id"]}')
        if (mb >= threshold) != large:
            continue
        seconds = job['name'][len(expected):]
        if not seconds.isdigit() or int(seconds) <= 0:
            raise ValueError(f'Unrecognised Papers worker wall for job {job["id"]}')
        duration = _pending_seconds(job, int(seconds))
        if workers.setdefault(job['id'], duration) != duration:
            raise ValueError(f'Different walls reported for job {job["id"]}')
    return workers


def _waiting_report(root, jobs, workers, size, *, now=None):
    """Show the scheduler's existing estimates once per job, without probing new starts."""
    now = now or datetime.now()
    reasons, future = Counter(), []
    seen = set()
    past = unknown = 0
    for job in _waiting(prefix(root), jobs):
        jid = job['id']
        if jid not in workers or jid in seen:
            continue
        seen.add(jid)
        partition = job.get('partition') or 'unknown'
        if job['state'] == 'CF':
            reasons[partition, 'Configuring'] += 1
            continue
        reasons[partition, job.get('reason') or 'unknown'] += 1
        try:
            start = datetime.strptime(job.get('start') or '', '%Y-%m-%dT%H:%M:%S')
        except (TypeError, ValueError):
            unknown += 1
            continue
        if start < now:
            past += 1
        else:
            future.append((start, jid))
    if reasons:
        print(f'ARC waiting | {size} | ' + ' | '.join(
            f'{part} {reason} {n}' for (part, reason), n in sorted(reasons.items())))
    if future or past or unknown:
        parts = [f'Slurm start estimates | {size}']
        if future:
            start, jid = min(future)
            parts.append(f'{len(future)} with future times, earliest {start} for job {jid}, subject to change')
        if past:
            parts.append(f'{past} still pending after the listed time')
        if unknown:
            parts.append(f'{unknown} without a start estimate')
        print(' | '.join(parts))


def _match(requirements, workers):
    """Use each waiting job once. Keep the longer jobs for work that needs them."""
    remaining = sorted(requirements)
    spare = {}
    for jid, seconds in sorted(workers.items(), key=lambda pair: pair[1]):
        index = bisect_left(remaining, usable_seconds(seconds)) - 1
        if index >= 0:
            remaining.pop(index)
        else:
            spare[jid] = seconds
    return remaining, spare


def unmatched(requirements, workers):
    return _match(requirements, workers)[0]


def advance_work(current, candidates, requirements):
    """Identify the attempt each waiting job could start, including timeout retries."""
    ready = {}
    for (row, step, key), seconds in zip(candidates, requirements, strict=True):
        unit = step['units'][key]
        identity = row['dataset'], step['name'], key
        ready[identity] = unit['attempts'] + 1, seconds
    if len(ready) != len(requirements):
        raise ValueError('Duplicate calculation in the queue preview.')
    claimed = []
    for row in current.state['rows'].values():
        if large_unit(row):
            continue
        for step in row['stages']:
            for key, unit in step['units'].items():
                identity = row['dataset'], step['name'], key
                if unit['status'] != 'running' or identity in ready:
                    continue
                match = re.fullmatch(r'arc:(\d+):[^:]+:\d+', unit.get('job') or '')
                if match:
                    claimed.append((match[1], unit.get('started'), identity, unit['attempts'],
                                    current.required_wall(row, step['name'], key)))
    return ready, claimed


def advance_inventory(root, jobs, workers, requirements, review):
    """Keep a preview valid across a confirmed start of the same calculation.

    The new request must still match the latest independent wall check.
    Count the original job and work together only for comparing previews.
    Never put an active job back in the list available for new work.
    """
    if not review:
        return workers, sorted(requirements)
    from experiments.papers.job_status import _covers

    ready, claimed = review['work']
    work = dict(ready)
    allocations = dict(workers)
    expected = prefix(root)
    running = {}
    for job in jobs:
        if (job['cluster'] != 'arc' or job['state'] != 'R'
                or not job['name'].startswith(expected)
                or job.get('mem_mb') != 64 * 1024):
            continue
        jid = job['id']
        if jid in workers or jid in running:
            raise ValueError(f'Check multiple Slurm records for ARC job {jid}.')
        running[jid] = job
    for jid, started, identity, attempt, seconds in claimed:
        job = running.get(jid)
        if not job or not _covers(started, job.get('start')):
            continue
        requested = job['name'][len(expected):]
        if not requested.isdigit() or int(requested) <= 0:
            raise ValueError(f'Cannot confirm initial time for ARC job {jid}.')
        if jid in allocations or identity in work:
            raise ValueError(f'Check multiple claims for ARC job {jid}.')
        allocations[jid] = int(requested)
        work[identity] = attempt, seconds
    # A newly allocated job may still be loading the environment. It has
    # no verified claim to pair with a start. A previous request must then
    # expire even if no longer visible among the waiting jobs.
    unpaired = sorted((jid, job['name'], job.get('start')) for jid, job in running.items()
                      if jid not in allocations)
    return allocations, sorted(work.items()), review['settings'], unpaired


def ahead_plan(requirements, workers, requested, ahead, longer=None):
    """Count additional waiting jobs after matching the current calculations."""
    free, spare = _match(requirements, workers)
    regular = bisect_left(free, usable_seconds(requested))
    long = len(free) - regular
    existing = sum(t >= requested for t in spare.values())
    extra = max(0, ahead - existing)
    if long and (longer is None or free[-1] >= usable_seconds(longer)):
        seconds = math.floor(free[-1]) + SETUP_SECONDS + 1
        minutes = (seconds + 59) // 60
        raise ValueError(f'Uncovered calculations needing longer | {long}. '
                         f'Use --longer with at least {minutes // 60:02}:{minutes % 60:02}:00 '
                         'including setup. Nothing submitted.')
    return regular, long, extra, existing


def pending_review(root, jobs, requirements, workers, requested, ahead):
    """Identify spare pending jobs for review. Never change a Slurm job."""
    expected = prefix(root)
    held = set()
    possible = {}
    excluded = set()
    for job in jobs:
        if job['cluster'] != 'arc' or not job['name'].startswith(expected):
            continue
        jid = job['id']
        if job.get('reason') == 'JobHeldUser' and job['state'] == 'PD':
            held.add(jid)
        if (jid in workers and job['state'] == 'PD' and jid.isdecimal()
                and job.get('reason') in ('Priority', 'Resources', 'None')
                and job.get('dep') in ('', '(null)')):
            possible[jid] = workers[jid]
        else:
            excluded.add(jid)
    if held:
        print('Held by user on this run, excluded from waiting | ' + ', '.join(sorted(held)))
    # Keep all ready work and the requested advance jobs covered together.
    free, spare = _match(requirements, workers)
    if not possible or free or not spare:
        return
    keep = dict(workers)
    review = []
    for jid in sorted(possible.keys() - excluded, key=lambda j: (possible[j], -int(j))):
        wall = keep.pop(jid)
        free, spare = _match(requirements, keep)
        if free or sum(t >= requested for t in spare.values()) < ahead:
            keep[jid] = wall
        else:
            review.append(jid)
    if review:
        print('Pending ARC jobs beyond current work and the requested advance count | '
              + ', '.join(review))
        print('Review pending jobs again before a hold. Work and start estimates can change. '
              'No jobs held or released.')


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


def _later_priority(current, assigned):
    """Which lower-priority steps could start once the ready work has been claimed?"""
    from experiments.papers import audit, plan

    if not assigned:
        return []
    settings = current.settings(False)

    class AfterClaims(audit.Snapshot):
        # Leave every dependency, failure and result in place. The only change
        # is that another job cannot take the same calculation a second time.
        def unit_runnable(self, unit):
            return id(unit) not in assigned and current.unit_runnable(unit)

        def settings(self, reload=True):
            return settings

    # A fresh snapshot recomputes which work still has priority. In particular,
    # the original snapshot may have cached its answer before these claims.
    later = AfterClaims(current.root)
    later._settings = settings
    later.state = current.state
    later.n43_checks.update(current.n43_checks)
    return [(task, step, key) for task in later.state['rows'].values()
            for step in task['stages']
            if step['name'] in plan.BACK_OF_QUEUE and not later.step_hold(task, step)
            for key in later.runnable_units(task, step)]


def _step_counts(items):
    counts = Counter(step['name'] for _, step, _ in items)
    return ' | '.join(f'{name} {count:,}' for name, count in sorted(counts.items())) or 'none'


def _capacity(current, jobs, items, label, *, show_limits=False):
    requirements = {False: [], True: []}
    for task, step, key in items:
        requirements[large_unit(task)].append(current.required_wall(task, step['name'], key))
    waiting = uncovered = 0
    for large, times in requirements.items():
        workers = pending(current.root, jobs, large=large)
        if large and not (workers or times):
            continue
        size = f'at least {large_gb()}G' if large else '64G'
        missing = unmatched(times, workers)
        waiting += len(workers)
        uncovered += len(missing)
        unit_word = 'calculation' if len(times) == 1 else 'calculations'
        job_word = 'job' if len(workers) == 1 else 'jobs'
        print(f'{label} | {size} | {len(times):,} {unit_word} | {len(workers):,} waiting ARC {job_word} | '
              f'{len(times) - len(missing):,} matched | {len(missing):,} uncovered | '
              f'{times.count(0):,} without measured times')
        if workers and show_limits:
            _waiting_report(current.root, jobs, workers, size)
            print(f'Time limits | {size} | {sum(workers.values()) / 3600:,.1f} h '
                  'across waiting jobs before setup and checks')
    return dict(waiting=waiting, ready=len(items), uncovered=uncovered)


def _unavailable(current, active, ready, extra):
    """Explain the outstanding work once, using the same attempts as the job count."""
    from experiments.papers import early_experiments, plan

    settings = current.settings(False)
    opened = settings.get('open') or {}
    later = {id(step['units'][key]) for _, step, key in extra}
    counts = Counter()
    reasons = Counter()
    failed = defaultdict(list)
    for task, item in current.state['rows'].items():
        reps = current.stage_of(item, 'reps')
        for step in item['stages']:
            name = step['name']
            switch = 'paper3' if name == plan.NOISE_REST_STEP else name
            closed = switch in plan.GATED_STEPS and opened.get(switch) is not True
            if closed and name == 'paper2' and (
                    'c33_before_prediction' in settings
                    or 'c01_tasks' in settings.get('early_experiments', {})):
                from experiments.papers import budget_schedule
                individual = budget_schedule.allowed(settings, name, item['dataset'])
            else:
                individual = early_experiments.chosen(settings, name) if closed else ()
            for key, work in step['units'].items():
                status = work['status']
                counts[status] += 1
                if status in ('ok', 'skipped') or id(work) in active or id(work) in ready:
                    continue
                if id(work) in later:
                    reason = 'behind ready work'
                elif status == 'failed':
                    reason = 'failed'
                    failed[task, name, work['attempts']].append(key)
                elif status == 'running':
                    reason = 'other claims to check'
                elif closed and key not in individual:
                    reason = 'closed'
                elif name != 'reps' and reps and reps['status'] != 'done':
                    reason = 'waiting for views'
                else:
                    reason = 'other requirements'
                reasons[reason] += 1
    return counts, reasons, failed


def _failed_attempts(failed):
    from experiments.papers import main_augmentation

    for (task, step, attempts), keys in sorted(failed.items()):
        searches = [main_augmentation.UNIT_RE.fullmatch(key) for key in keys]
        if step == 'search_pruned' and all(match and not match[2] for match in searches):
            folds = sorted(int(match[1]) for match in searches)
            detail = ('fold ' if len(keys) == 1 else 'folds ') + ', '.join(map(str, folds))
        else:
            detail = ', '.join(sorted(keys))
        count = '1 attempt' if attempts == 1 else f'{attempts} attempts'
        print(f'Failed and not ready | {task} {step} | {detail} | {count}'
              + (' each' if len(keys) > 1 else ''))


def _timeout_cost(checked, ready):
    """Use time on the current calculation, even when it started partway through a job."""
    from experiments.papers.job_status import MAX_ATTEMPTS_STALE

    retries = {id(unit): (task, step, key, unit, elapsed)
               for _, step, task, key, unit, status, _, _, elapsed in checked
               if status == 'timeout' and id(unit) in ready}
    if not retries:
        return
    seconds = [duration for *_, duration in retries.values()
               if type(duration) in (float, int) and math.isfinite(duration) and duration >= 0]
    measured = (f'{sum(seconds) / 3600:,.1f} h used on the latest attempts'
                if seconds else 'time unavailable')
    print(f'Ready retries after time limits | {measured} | '
          f'{len(seconds)} of {len(retries)} timed | time still needed unknown')
    for task, step, key, unit, _ in sorted(retries.values(), key=lambda item: item[:3]):
        if unit.get('attempts') == MAX_ATTEMPTS_STALE - 1:
            print(f'Last automatic attempt next | {task} {step} {key} | check saved work')


def summary(current, jobs, checked, candidates, *, coverage=None):
    """Count each calculation once, including confirmed retries still marked running."""
    active = {id(unit) for _, _, _, _, unit, status, *_ in checked if status == 'active'}
    ready = {id(step['units'][key]) for _, step, key in candidates}
    if active & ready or len(ready) != len(candidates):
        raise ValueError('The active and ready calculations disagree. Check the claims again.')
    extra = _later_priority(current, ready)
    counts, reasons, failed = _unavailable(current, active, ready, extra)
    total = sum(counts.values())
    left = total - counts['ok'] - counts['skipped']
    if len(active) + len(ready) + sum(reasons.values()) != left:
        raise ValueError('The claims and outstanding work do not match. Repeat the status check.')
    print(f'Papers run {current.root}')
    print(f'Saved plan | {total:,} calculations | {counts["ok"]:,} recorded complete | '
          f'{counts["skipped"]:,} skipped | {left:,} remaining')
    print(f'Remaining | {len(active):,} confirmed active | {len(ready):,} ready | '
          f'{left - len(active) - len(ready):,} cannot start now')
    if reasons:
        print('Cannot start now | ' + ' | '.join(f'{n:,} {why}' for why, n in reasons.most_common()))
    print('Ready now | ' + _step_counts(candidates))
    print(ready_breakdown(candidates))
    if counts['running'] > len(active):
        ended = Counter(status for _, _, _, _, _, status, *_ in checked if status != 'active')
        why = ' | '.join(f'{name} {n:,}' for name, n in sorted(ended.items()))
        print(f'Claims | {counts["running"]:,} recorded running | {len(active):,} confirmed active | '
              f'{why} | eligible retries already counted above')
    _failed_attempts(failed)
    _timeout_cost(checked, ready)
    current_counts = _capacity(current, jobs, candidates, 'Now', show_limits=True)
    if coverage is not None:
        coverage.update(current_counts)
    report_retry_times(candidates)
    if extra:
        print('If jobs take all ready work before anything finishes | additional '
              + _step_counts(extra))
        _capacity(current, jobs, candidates + extra, 'Including those calculations')
    print('Each estimate matches a waiting job to one calculation by memory and time limit. '
          'A job can take more work after it finishes a calculation.')
    return active


def report(current, jobs, candidates, *, coverage=None):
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
    if coverage is not None:
        coverage.update(waiting=len(waiting), ready=len(times), uncovered=len(remaining))

    def count(n, noun):
        return f'{n} {noun}' + ('' if n == 1 else 's')

    print(f"{count(len(times), 'eligible unit')} now | {times.count(0)} without matching times")
    print(ready_breakdown(candidates))
    report_retry_times(candidates)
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
