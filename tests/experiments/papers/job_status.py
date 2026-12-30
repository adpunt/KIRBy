"""Read Slurm status for running Papers units. Never release or change a claim."""
from collections import Counter, defaultdict
from datetime import datetime
import getpass
import os
import re
import subprocess

from experiments.orchestrate.ledger import MAX_ATTEMPTS_STALE


_FINAL = {'TIMEOUT', 'COMPLETED', 'FAILED', 'CANCELLED', 'OUT_OF_MEMORY',
          'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


def _read(cluster, ids, *, accounting=False):
    """A failed query is different from a successful query with no records."""
    if not ids:
        return {}
    # Match SLURM_JOB_ID and JobIDRaw. For array workers %i would be
    # the parent and index, e.g. 700_3, instead of the allocation ID.
    args = ['sacct', '-X', '-n', '-P', '--duplicates',
            '--format=JobIDRaw,State%32,Partition,Start,End'] if accounting else [
                'squeue', '-h', '--states=all', '-o', '%A|%T|%P|%S']
    args += [f'--clusters={cluster}', '--jobs=' + ','.join(sorted(ids)),
             '--user=' + getpass.getuser()]
    try:
        response = subprocess.run(args, capture_output=True, text=True, timeout=30,
                                  env=dict(os.environ, SLURM_TIME_FORMAT='standard'))
    except (OSError, subprocess.TimeoutExpired):
        return None
    if response.returncode:
        return None
    records = defaultdict(set)
    for line in response.stdout.splitlines():
        fields = [v.strip() for v in line.split('|')]
        if len(fields) != (5 if accounting else 4) or fields[0] not in ids:
            continue
        job, state, partition, start, *end = fields
        records[job].add((state.partition(' ')[0], partition, start, end[0] if end else ''))
    return records


def _classify(job, started, live, history):
    """Only an allocation spanning the saved claim can confirm a final state."""
    queued = (live or {}).get(job)
    if queued:
        if len(queued) == 1:
            state, partition, start, _ = next(iter(queued))
            if state in ('RUNNING', 'COMPLETING', 'SUSPENDED'):
                if _covers(started, start):
                    return 'active', state, partition, None
        return 'unconfirmed', 'queue entry does not confirm this allocation', '?', None
    if history is None:
        return 'unconfirmed', 'accounting unavailable', '?', None
    matches = [(state, partition, end) for state, partition, start, end in history.get(job, ())
               if _covers(started, start, end)]
    if len(matches) == 1 and matches[0][0] in _FINAL:
        state, partition, end = matches[0]
        # Earlier units in the same allocation used part of the wall.
        elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(started)).total_seconds()
        return ('timeout' if state == 'TIMEOUT' else 'other final'), state, partition, elapsed
    return 'unconfirmed', 'no matching final accounting record', '?', None


def _covers(started, start, end=None):
    try:
        claim = datetime.fromisoformat(started)
        return (datetime.fromisoformat(start) <= claim
                and (end is None or claim <= datetime.fromisoformat(end)))
    except (TypeError, ValueError):
        return False


def _checked_claims(state, *, report_errors=False, listed=None):
    """Match each saved claim to the allocation on its own cluster."""
    claims = defaultdict(list)
    for name, row in state['rows'].items():
        for step in row['stages']:
            for key, unit in step['units'].items():
                if unit['status'] != 'running':
                    continue
                token = unit.get('job') or ''
                cluster, _, suffix = token.partition(':')
                job = suffix.partition(':')[0]
                if cluster not in ('arc', 'htc') or not re.fullmatch('[0-9]+', job):
                    cluster = 'local' if cluster == 'local' else 'unknown'
                if listed is not None and job in listed.get(cluster, ()):
                    # A worker already saw this allocation before taking the
                    # ledger lock. It cannot reclaim any of its units.
                    continue
                claims[cluster].append((step['name'], name, key, job, unit))
    for cluster, records in sorted(claims.items()):
        ids = {r[3] for r in records} if cluster in ('arc', 'htc') else set()
        live = _read(cluster, ids)
        history = _read(cluster, ids.difference(live or {}), accounting=True)
        if live is None and report_errors:
            print(f'Queue unavailable on {cluster}. Only matching final accounting records count.')
        for step, name, key, job, unit in records:
            details = (_classify(job, unit.get('started'), live, history)
                       if ids else ('unconfirmed', 'no Slurm cluster and job ID', '?', None))
            yield cluster, step, name, key, unit, *details


def timeout_retries(state, *, elapsed=None, checked=None):
    """An absent job alone never qualifies a running unit for the queue estimate."""
    for _, step, name, key, unit, status, _, _, seconds in (
            _checked_claims(state) if checked is None else checked):
        attempts = unit.get('attempts')
        if status == 'timeout' and type(attempts) is int and 0 < attempts < MAX_ATTEMPTS_STALE:
            if elapsed is not None:
                elapsed[name, step, key] = seconds
            yield name, step, key


def ended_workers(state, listed, *, elapsed=None):
    """Confirm missing allocations outside the lock. Keep the exact attempts checked."""
    ended = defaultdict(list)
    for _, step, name, key, unit, status, reason, _, seconds in _checked_claims(state, listed=listed):
        if status == 'timeout' and elapsed is not None and seconds is not None:
            elapsed[unit['job'], step, key] = seconds
        if status in ('timeout', 'other final'):
            ended[unit['job']].append((name, step, key, unit.copy(), reason))
    return ended


def earlier_attempts(unit):
    """Distinguish earlier job records from an attempt count in an older run."""
    attempts = unit.get('attempts')
    if type(attempts) is not int or attempts < 1 or unit.get('status') == 'skipped':
        return [], 0
    count = attempts if unit['status'] == 'pending' else attempts - 1
    saved = {}
    for attempt in unit.get('previous_failures') or ():
        number = attempt.get('attempts') if isinstance(attempt, dict) else None
        if type(number) is int and 1 <= number <= count:
            saved[number] = attempt
    return [saved[i] for i in sorted(saved)], count - len(saved)


def attempt_summary(attempt):
    seconds = attempt.get('seconds')
    duration = f' | {seconds:g} seconds' if type(seconds) in (int, float) else ''
    reason = ' '.join(str(attempt.get('error') or '').split())
    if reason:
        reason = ' | ' + (reason if len(reason) <= 180 else reason[:88] + ' ... ' + reason[-87:])
    elif attempt.get('rc') is not None:
        reason = f" | exit code {attempt['rc']}"
    return (f"attempt {attempt['attempts']} | {attempt.get('job') or 'unknown job'}"
            f" | {attempt.get('status') or 'unknown outcome'}{duration}{reason}")


def retry_history(state, checked, *, details=False):
    """Count calculations once and keep historical outcomes separate from live jobs."""
    active = {id(u) for _, _, _, _, u, status, *_ in checked if status == 'active'}
    outcomes, earlier = Counter(), Counter()
    for task, row in state['rows'].items():
        for step in row['stages']:
            for key, unit in step['units'].items():
                records, missing = earlier_attempts(unit)
                if not records and not missing:
                    continue
                outcome = unit['status']
                if outcome == 'running':
                    outcome = 'active' if id(unit) in active else 'check job'
                outcomes[outcome] += 1
                earlier.update(a.get('status') for a in records)
                earlier['missing'] += missing
                if details:
                    prefix = f"Earlier | {task} {step['name']} {key}"
                    for saved in records:
                        print(f'{prefix} | {attempt_summary(saved)}')
                    if missing:
                        print(f'{prefix} | attempts without details | {missing}')
                    if (unit['status'] in ('running', 'failed', 'ok') and step['name'] in
                            ('search_pruned', 'search_fast', 'search_reps_excluded',
                             'full_check', 'reduced_check', 'pretraining_searches')):
                        from experiments.papers.progress_log import retry_scores
                        try:
                            notes = retry_scores(state.get('root'), task, step['name'], key, unit)
                        except (OSError, ValueError) as exc:
                            notes = [f'Check the retry log. {exc}']
                        if notes:
                            print(f"Retry | {task} {step['name']} {key} | attempt {unit['attempts']} | "
                                  + ' | '.join(notes))
    if outcomes:
        print(f"After an earlier attempt | {outcomes['ok']} recorded complete"
              f" | {outcomes['active']} confirmed active | {outcomes['pending']} pending"
              f" | {outcomes['failed']} failed | {outcomes['check job']} to check")
        print(f"Earlier attempts | {earlier['timeout']} reached the time limit"
              f" | {earlier['failed']} failed | {earlier['interrupted']} interrupted"
              f" | {earlier['missing']} without details")


def report(state):
    """Return 1 for an ended or unconfirmed allocation, otherwise 0."""
    totals = defaultdict(Counter)
    problem = False
    for cluster, step, name, key, unit, status, reason, partition, elapsed in _checked_claims(
            state, report_errors=True):
        attempts = unit.get('attempts') or 0
        exhausted = status in ('timeout', 'other final') and attempts >= MAX_ATTEMPTS_STALE
        counts = totals[step, cluster]
        counts[status] += 1
        counts['exhausted'] += int(exhausted)
        problem |= status != 'active'
        detail = (f" | log {unit.get('log') or 'unknown'}" if status != 'active' else '')
        if elapsed is not None:
            detail += f' | {elapsed:g} seconds from unit start to job end'
        print(f"{step} | {name} | {key} | {cluster} {partition} | job {unit.get('job') or 'unknown'}"
              f" | {status} | {reason} | {attempts} of {MAX_ATTEMPTS_STALE} attempts"
              f"{' exhausted' if exhausted else ''}{detail}")
    if not totals:
        print('No running units in the Papers ledger.')
        return 0
    print('Step | cluster | active units | wall timeouts | other final units | '
          'unconfirmed units | ended units with exhausted attempts')
    for (step, cluster), n in sorted(totals.items()):
        print(f"{step} | {cluster} | {n['active']} | {n['timeout']} | {n['other final']} | "
              f"{n['unconfirmed']} | {n['exhausted']}")
    return int(problem)
