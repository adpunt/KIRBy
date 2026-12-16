#!/usr/bin/env python3
"""Queue jobs for both ledgers, and release the old held jobs into them.

    python3 tests/slurm_scripts/queue_ledgers.py check         submits and changes nothing
    python3 tests/slurm_scripts/queue_ledgers.py submit 20     20 jobs
    python3 tests/slurm_scripts/queue_ledgers.py check --interactive --cpus 8 --mem 64G --time 04:00:00
    python3 tests/slurm_scripts/queue_ledgers.py submit 60 --long   check long walls first
    python3 tests/slurm_scripts/queue_ledgers.py release 5     5 held jobs (or: release all)
    python3 tests/slurm_scripts/queue_ledgers.py estimate      how many jobs the remaining units need

Add --dry-run to submit or release to print the commands instead. Standard library
only, so it runs on the login node before setup.sh. No job names a dataset, and every
job runs ledgers_worker.sh.

QUEUE TIME. `sbatch --test-only` asks each cluster when a job of this shape would start,
and submits nothing. Each cluster supplies its partition limits. Of the requests
starting within PREFER_LONG_H hours of the earliest, prefer the longest.

MEMORY. Each job requests 8 CPUs and 64G. On 16 December 2026 the ARC
capacity check reported a memory footprint of 9 cores for this request.
Use where_to_submit.sh --fits 8 64G to check the current footprint.

Slurm selects the default billing association.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CPUS = 8
MEM = '64G'
MEM_MB = 64 * 1024
OLD_NAMES = ('x_', 'opig_', 'pc_')
# htc-g011 stops and restarts jobs about every four hours (WORKERS.md (in git history), 2026-11-02).
EXCLUDE = '--exclude=htc-g011'
CLUSTERS = ('arc', 'htc')
PARTITIONS = ('short', 'medium', 'long', 'legacy')
FULL_WALL = '47:59:00'
PREFER_LONG_H = 6
START_RE = re.compile(r'to start at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})')


def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        return 1, str(exc)
    return r.returncode, (r.stdout + r.stderr).strip()


def shape(cluster, partition, wall, cpus=CPUS, mem=MEM, *, gpu=False):
    return [f'--clusters={cluster}', '-p', partition, f'--time={wall}',
            f'--cpus-per-task={cpus}', f'--mem={mem}', EXCLUDE] + (['--gres=gpu:1'] if gpu else [])


def wall_seconds(value):
    if not re.fullmatch(r'(?:\d+-)?\d+:[0-5]\d:[0-5]\d', value):
        raise ValueError(value)
    days, _, time = value.rpartition('-')
    hours, minutes, seconds = map(int, time.split(':'))
    return ((int(days or 0) * 24 + hours) * 60 + minutes) * 60 + seconds


def cluster_options(cluster, cpus=CPUS, mem=MEM, wall=None, partitions=PARTITIONS, *, gpu=False):
    """Only consider partitions with a reported wall and a usable node of this size."""
    if gpu and cluster != 'htc':
        return ()
    rc, report = run(['sinfo', f'--clusters={cluster}', '-h', '-N', '-o',
                      '%P|%a|%l|%N|%c|%m|%t' + ('|%G' if gpu else '')])
    if rc:
        print(f'{cluster} capacity unknown. sinfo returned {report[:200]}', file=sys.stderr)
        return ()
    options = {}
    for line in report.splitlines():
        fields = [f.strip() for f in line.split('|')]
        if gpu:
            if len(fields) != 8 or not re.search(
                    r'(?:^|,)gpu:(?:[^:,()]+:)?[1-9]\d*(?:\(|,|$)', fields.pop()):
                continue
        if len(fields) != 7 or fields[1] != 'up':
            continue
        part, limit = fields[0].rstrip('*'), fields[2]
        node, cores, memory, state = fields[3:]
        if part not in partitions or node in ('', 'htc-g011'):
            continue
        if state not in ('idle', 'mix', 'alloc', 'comp'):
            continue
        if not cores.isdigit() or int(cores) < cpus or not memory.isdigit() or int(memory) < mem_mb(mem):
            continue
        try:
            maximum = wall_seconds(limit)
        except ValueError:
            if limit.lower() not in ('infinite', 'unlimited'):
                continue
            maximum = None
        if wall:
            if maximum is None or wall_seconds(wall) <= maximum:
                options[part, wall] = None
            continue
        for hours in (1, 6, 12, 24, 48, 72, 96, 120, 168):
            if maximum is None or hours * 3600 <= maximum:
                options[part, f'{hours - 1:02}:59:00'] = None
        if maximum:
            options[part, limit] = None
    return tuple(options)


def probe(cpus=CPUS, mem=MEM, wall=None, partitions=PARTITIONS, *, gpu=False):
    """[{cluster, partition, wall, start (datetime or None), said}] for every option."""
    out = []
    for cluster in (('htc',) if gpu else CLUSTERS):
        options = cluster_options(cluster, cpus, mem, wall, partitions, gpu=gpu)
        if not options:
            print(f'{cluster} has no verified capacity for this request.', file=sys.stderr)
        for partition, duration in options:
            rc, said = run(['sbatch', '--test-only'] + shape(cluster, partition, duration, cpus, mem, gpu=gpu)
                          + ['--wrap=hostname'])
            m = START_RE.search(said) if not rc else None
            try:
                start = datetime.fromisoformat(m.group(1)) if m else None
            except ValueError:
                start = None
            out.append({'cluster': cluster, 'partition': partition, 'wall': duration,
                        'start': start, 'said': said})
    return out


def choose(options):
    """cluster -> the option its jobs take. A cluster that gave no estimate for its
    full wall and for every other wall is left out."""
    chosen = {}
    for cluster in CLUSTERS:
        known = [o for o in options if o['cluster'] == cluster and o['start']]
        if not known:
            continue
        best = min(known, key=lambda o: o['start'])
        close = [o for o in known if (o['start'] - best['start']).total_seconds()
                 <= PREFER_LONG_H * 3600]
        chosen[cluster] = max(sorted(close, key=lambda o: o['start']),
                              key=lambda o: wall_seconds(o['wall']))
    return chosen


def split(n, clusters):
    """n jobs shared evenly; the first clusters take the remainder."""
    return {c: n // len(clusters) + (1 if i < n % len(clusters) else 0)
            for i, c in enumerate(clusters)}


def my_jobs():
    """Current jobs by cluster, partition and reason."""
    jobs = []
    for cluster in CLUSTERS:
        rc, text = run(['squeue', f'--clusters={cluster}', '-u', os.environ.get('USER', ''),
                        '-h', '-o', '%i|%j|%t|%r|%m|%E|%P'])
        if rc:
            sys.exit(f'Could not check jobs on {cluster}. squeue returned {text[:200]}')
        for line in text.splitlines():
            parts = line.split('|')
            if len(parts) != 7:
                continue            # a "CLUSTER: arc" line
            jid, name, state, reason, mem, dep, partition = parts
            jobs.append({'cluster': cluster, 'id': jid, 'name': name, 'state': state,
                         'reason': reason, 'mem_mb': mem_mb(mem), 'dep': dep, 'partition': partition})
    return jobs


def mem_mb(text):
    m = re.fullmatch(r'(\d+(?:\.\d+)?)([KMGT]?)B?', text.strip())
    if not m:
        return None
    return int(float(m.group(1)) * {'K': 1 / 1024, 'M': 1, '': 1, 'G': 1024, 'T': 1024 ** 2}[m.group(2)])


def paper_settings():
    """The Papers settings or None if unavailable."""
    try:
        run_root = (REPO / 'tests/results/CURRENT_PAPERS').read_text().strip()
        return json.loads((Path(run_root) / 'RUN_SETTINGS.json').read_text())
    except (OSError, ValueError):
        return None


def closed_steps():
    settings = paper_settings()
    return None if settings is None else [k for k, v in settings.get('open', {}).items() if not v]


def print_closed():
    closed = closed_steps()
    if closed is None:
        print('Papers steps open or closed: could not read RUN_SETTINGS.json')
    elif closed:
        print(f"Papers steps still closed, so no job runs them: {', '.join(closed)}")


def cmd_check(a):
    partitions = ('interactive', 'devel') if a.interactive else PARTITIONS
    if a.interactive and a.gpu:
        partitions = ('interactive', *PARTITIONS)
    options = probe(a.cpus, a.mem, a.time, partitions, gpu=a.gpu)
    chosen = choose(options)
    resource = ' and 1 GPU on htc' if a.gpu else ''
    print(f'One job requests {a.cpus} CPUs and {a.mem}{resource}. Slurm estimated the starts without submitting jobs.\n')
    print(f"{'cluster':8s}{'partition':13s}{'wall':14s}{'estimated start':21s}")
    for o in options:
        mark = 'takes this' if chosen.get(o['cluster']) is o else ''
        start = o['start'].isoformat(sep=' ') if o['start'] else 'no estimate'
        print(f"{o['cluster']:8s}{o['partition']:13s}{o['wall']:14s}{start:21s}{mark}")
        if not o['start']:
            print(f"    slurm said: {o['said'][:200]}")
    jobs = my_jobs()
    counts = {}
    for j in jobs:
        kind = 'old held' if j['reason'] == 'JobHeldUser' else ('running' if j['state'] == 'R' else 'waiting')
        counts[(j['cluster'], kind)] = counts.get((j['cluster'], kind), 0) + 1
    print('\nYour jobs now, all names:')
    for c in CLUSTERS:
        print(f"  {c}: {counts.get((c, 'running'), 0)} running, {counts.get((c, 'waiting'), 0)} waiting, "
              f"{counts.get((c, 'old held'), 0)} held")
    for j in jobs:
        if j['state'] != 'R':
            print(f"  {j['cluster']} {j['partition']} job {j['id']} {j['name']} {j['state']} {j['reason']}")
    print()
    print_closed()
    if not chosen:
        print('No verified start time on either cluster.')
    elif a.interactive:
        best = min(chosen.values(), key=lambda o: o['start'])
        args = shape(best['cluster'], best['partition'], best['wall'], a.cpus, a.mem, gpu=a.gpu)
        print(' '.join(['srun', *args, '--pty', '/bin/bash']))


def cmd_submit(a):
    smoke = getattr(a, 'paper3_smoke', None)
    if smoke:
        smoke = Path(smoke).resolve()
        pointer = REPO / 'tests/results/CURRENT_PAPERS'
        if pointer.exists():
            current = pointer.read_text().strip()
            if current and (REPO / Path(current).expanduser()).resolve() == smoke:
                sys.exit('CURRENT_PAPERS names the live run. Use a separate Paper 3 smoke run.')
        if json.loads((smoke / 'RUN_SETTINGS.json').read_text()).get('paper3_smoke') is not True:
            sys.exit('Expected a separate Paper 3 smoke run')
        if not (smoke / 'ledger.json').is_file():
            sys.exit('Missing smoke ledger')
    if a.long:
        chosen = choose(probe(wall=FULL_WALL, partitions=('medium', 'long')))
    else:
        options = probe()
        if smoke:
            options = [o for o in options if wall_seconds(o['wall']) > a.timeout]
        chosen = choose(options)
    if not chosen:
        sys.exit('No verified start time on either cluster. Nothing submitted.')
    log_dir = smoke / 'logs' if smoke else REPO / 'logs/ledger_workers'
    if not a.dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)
    stagger = 0
    failures = 0
    for cluster, n in split(a.n, list(chosen)).items():
        o = chosen[cluster]
        print(f"{n} jobs on {cluster} {o['partition']}, {o['wall']}, {CPUS} CPUs, {MEM}, "
              f"estimated start {o['start']}")
        for _ in range(n):
            cmd = (['sbatch', '--parsable'] + shape(cluster, o['partition'], o['wall'])
                   + ['--job-name=kl', f'--output={log_dir}/kl_%j.out',
                      f'--export=ALL,KW_SLEEP={stagger}',
                      str(REPO / 'tests/slurm_scripts/ledgers_worker.sh')])
            if smoke:
                cmd[-1:] = [str(REPO / 'tests/slurm_scripts/papers_worker.sh'),
                            '--run', str(smoke), '--unit-timeout', str(a.timeout)]
            stagger += 10
            if a.dry_run:
                print(' '.join(cmd))
                continue
            rc, said = run(cmd)
            failures += int(rc != 0)
            print(f'submitted {said}' if rc == 0 else f"FAILED: {' '.join(cmd)}\n  {said}")
    print_closed()
    if failures:
        sys.exit(f'Slurm rejected {failures} of {a.n} submissions.')


def cmd_release(a):
    if a.n != 'all' and int(a.n) == 0:
        print('Releasing 0 jobs.')
        return
    held = [j for j in my_jobs() if j['name'].startswith(OLD_NAMES)
            and j['state'] == 'PD' and j['reason'] == 'JobHeldUser']
    take = held if a.n == 'all' else held[:int(a.n)]
    print(f'{len(held)} held jobs with old names; releasing {len(take)}.')
    for j in take:
        changes = []
        if j['mem_mb'] and j['mem_mb'] > MEM_MB:
            changes.append(f'MinMemoryNode={MEM_MB}')
        if j['dep'] not in ('(null)', ''):
            # A copy made to wait for its twin (rewire_held_jobs.py). The ledger stops
            # two jobs repeating a unit, so the wait only delays it.
            changes.append('Dependency=')
        for change in changes:
            step(a, ['scontrol', '-M', j['cluster'], 'update', f"JobId={j['id']}", change], j)
    for j in take:
        step(a, ['scontrol', '-M', j['cluster'], 'release', j['id']], j)
    print_closed()


def load_rows(pointer):
    """The rows of the ledger a tests/results pointer file names, or {}."""
    try:
        root = (REPO / 'tests/results' / pointer).read_text().strip()
        return json.loads((Path(root) / 'ledger.json').read_text())['rows']
    except (OSError, ValueError, KeyError):
        return {}


def mean(values):
    return sum(values) / len(values) if values else None


def done_seconds(rows, names=None):
    """Return measured seconds for successful units on the requested datasets."""
    out = {}
    for name, row in rows.items():
        if names is not None and name not in names:
            continue
        for stage in row['stages']:
            for key, u in stage['units'].items():
                if (stage['name'] == 'paper3' and key.split('__')[0] in ('n43', 'n44', 'n45', 'n46', 'n47')
                        and not u.get('verified_fold0')):
                    continue
                seconds = u.get('seconds')
                if (u['status'] == 'ok' and isinstance(seconds, (float, int))
                        and seconds > 0 and math.isfinite(seconds)):
                    out[(name, stage['name'], key)] = seconds
    return out


def estimate_steps(rows, old_rows):
    """One entry per step of a ledger: units left and the hours they should take.

    Each unit left takes, in this order: the mean of this step on this dataset in this
    run; the same unit on the same dataset in the old run; the mean of this step on all
    datasets in this run; the mean of the same unit on the old run's datasets. A unit with
    none of these is counted as having no time. old_rows is read only for datasets in rows.
    """
    own = done_seconds(rows)
    old = done_seconds(old_rows, set(rows))
    local, by_step = {}, {}
    for (name, step, _), secs in own.items():
        local.setdefault((name, step), []).append(secs)
        by_step.setdefault(step, []).append(secs)
    step_means = {k: mean(v) for k, v in by_step.items()}
    old_by_key, old_same = {}, {}
    for (name, _, key), secs in old.items():
        old_same[(name, key)] = secs
        old_by_key.setdefault(key, []).append(secs)
    steps = {}
    for name, row in rows.items():
        for stage in row['stages']:
            st = steps.setdefault(stage['name'], {'left': 0, 'seconds': 0.0, 'no_time': 0, 'longest': 0.0})
            here = mean(local.get((name, stage['name'])))
            anywhere = step_means.get(stage['name'])
            for key, u in stage['units'].items():
                if u['status'] != 'pending':
                    continue
                st['left'] += 1
                secs = here or old_same.get((name, key)) or anywhere or mean(old_by_key.get(key, []))
                if secs is None:
                    st['no_time'] += 1
                    continue
                st['seconds'] += secs
                st['longest'] = max(st['longest'], secs)
    return steps


def estimate_group(step, settings):
    """Report broad holds only. The worker checks each unit before starting."""
    if settings is None:
        return 'unknown settings'
    gate = 'paper3' if step == 'paper3_noise_rest' else step
    if gate != 'reps' and not (settings.get('open') or {}).get(gate):
        return 'closed'
    if gate in ('paper2', 'paper3') and settings.get('experiments_search') not in ('fast', 'full', 'pruned'):
        return 'search unset'
    if step == 'paper3_noise_rest':
        return 'after fold 0'
    return 'open'


def cmd_estimate(_a):
    old = load_rows('CURRENT_RUN')
    settings = paper_settings()
    print('Times use successful units from this run or the earlier run with its own settings.')
    print('Only pending units contribute hours. Failed units may still have attempts left.')
    print('Open steps can still have holds on individual units. Folds 1 to 4 require the fold 0 check.')
    print('Job counts assume each unit fits the wall and omit units without times.\n')
    print(f"{'ledger':10s}{'step':24s}{'settings':18s}{'pending':>8s}{'running':>8s}"
          f"{'failed':>8s}{'skipped':>8s}{'held':>7s}{'no time':>9s}{'hours':>10s}{'longest h':>11s}")
    totals = {}
    for label, pointer in (('screening', 'CURRENT_SCREEN'), ('papers', 'CURRENT_PAPERS')):
        rows = load_rows(pointer)
        if not rows:
            print(f'{label} ledger unavailable')
        counts = {}
        for row in rows.values():
            for stage in row['stages']:
                tally = counts.setdefault(stage['name'], Counter())
                tally.update(u['status'] for u in stage['units'].values())
        for name, st in estimate_steps(rows, old).items():
            count = counts[name]
            if sum(count.values()) == count['ok']:
                continue
            group = estimate_group(name, settings) if label == 'papers' else 'screening'
            hours = st['seconds'] / 3600
            print(f"{label:10s}{name:24s}{group:18s}{st['left']:8d}{count['running']:8d}"
                  f"{count['failed']:8d}{count['skipped']:8d}{count['held']:7d}{st['no_time']:9d}"
                  f"{hours:10.1f}{st['longest'] / 3600:11.1f}")
            totals[group] = totals.get(group, 0) + hours
    for group, hours in totals.items():
        print(f"{group} steps have {hours:.1f} estimated hours, equivalent to "
              f"{math.ceil(hours / 12)} jobs at 12 hours or {math.ceil(hours / 48)} jobs at 48 hours.")


def step(a, cmd, job):
    if a.dry_run:
        print(' '.join(cmd))
        return
    rc, said = run(cmd)
    if rc:
        sys.exit(f"FAILED: {' '.join(cmd)}\n  {said}")
    print(f"{job['id']} {job['name']}: {cmd[4] if cmd[3] == 'update' else 'released'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    check = sub.add_parser('check')
    check.add_argument('--cpus', type=int, default=CPUS)
    check.add_argument('--mem', default=MEM)
    check.add_argument('--time', help='requested wall in [days-]HH:MM:SS')
    check.add_argument('--interactive', action='store_true', help='check interactive and devel')
    check.add_argument('--gpu', action='store_true', help='check 1 GPU on htc with the same CPU, memory and wall request')
    check.set_defaults(fn=cmd_check)
    sub.add_parser('estimate').set_defaults(fn=cmd_estimate)
    p = sub.add_parser('submit')
    p.add_argument('n', type=int)
    p.add_argument('--long', action='store_true', help='compare starts at 47:59:00 on medium and long')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--paper3-smoke', type=Path)
    p.add_argument('--timeout', type=int, help='seconds per Paper 3 smoke check')
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser('release')
    p.add_argument('n', help='how many, or all')
    p.add_argument('--dry-run', action='store_true')
    p.set_defaults(fn=cmd_release)
    a = ap.parse_args(argv)
    if a.cmd == 'submit' and a.n < 1:
        ap.error('Request a positive number of jobs')
    if a.cmd == 'submit' and a.timeout is not None and not a.paper3_smoke:
        ap.error('--timeout requires --paper3-smoke')
    if a.cmd == 'check':
        if a.cpus < 1 or not re.fullmatch(r'[1-9]\d*[MGT]?', a.mem):
            ap.error('Use positive CPU and memory counts, for example --cpus 8 --mem 64G')
        try:
            if (a.interactive or a.time is not None) and (not a.time or not wall_seconds(a.time)):
                raise ValueError
        except ValueError:
            ap.error('Give a positive wall with --time [days-]HH:MM:SS')
    if a.cmd == 'release' and a.n != 'all' and not a.n.isdigit():
        sys.exit('release takes a number or all')
    if getattr(a, 'paper3_smoke', None) and (not a.timeout or a.timeout < 1 or a.long):
        sys.exit('Paper 3 smoke checks require --timeout in seconds and live start estimates')
    a.fn(a)


if __name__ == '__main__':
    main()
