"""Match waiting Papers workers to distinct eligible units before another batch."""
from bisect import bisect_left
import hashlib
from pathlib import Path
import sys


# Apply the same five minutes used for an isolated worker check. The worker
# still tests the actual remaining allocation immediately before claiming.
SETUP_SECONDS = 300


def usable_seconds(wall):
    return max(0, wall - SETUP_SECONDS)


def prefix(root):
    token = hashlib.sha256(str(Path(root).resolve()).encode()).hexdigest()[:12]
    return f'kpw_{token}_'


def pending(root, jobs):
    """Only the waiting CPU jobs associated with this run have an unused wall."""
    expected = prefix(root)
    workers = {}
    for job in jobs:
        if (not job['name'].startswith(expected) or job['cluster'] != 'arc'
                or job['state'] not in ('PD', 'CF')
                or job.get('reason', '').startswith('JobHeld')):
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
