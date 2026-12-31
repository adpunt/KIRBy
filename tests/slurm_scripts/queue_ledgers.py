#!/usr/bin/env python3
"""Queue jobs for both ledgers, and release the old held jobs into them.

    python3 tests/slurm_scripts/queue_ledgers.py check         submits and changes nothing
    python3 tests/slurm_scripts/queue_ledgers.py status --run FOLDER    Papers units and jobs for this run
    python3 tests/slurm_scripts/queue_ledgers.py submit 20     20 jobs
    python3 tests/slurm_scripts/queue_ledgers.py submit 20 --papers-only --dry-run
    python3 tests/slurm_scripts/queue_ledgers.py submit ready --papers-only --run FOLDER --time 2-00:00:00 --dry-run
    python3 tests/slurm_scripts/queue_ledgers.py submit ready --papers-only --run FOLDER --time WALL --ahead N --longer WALL --dry-run
    python3 tests/slurm_scripts/queue_ledgers.py smoke --run FOLDER --dataset caco2 --step reps --unit reps --timeout 600
    python3 tests/slurm_scripts/queue_ledgers.py check --interactive --cpus 8 --mem 64G --time 04:00:00
    python3 tests/slurm_scripts/queue_ledgers.py submit 60 --long   check long walls first
    python3 tests/slurm_scripts/queue_ledgers.py release 5     5 held jobs (or: release all)
    python3 tests/slurm_scripts/queue_ledgers.py estimate      how many jobs the remaining units need

Add --dry-run to submit or release to print the commands instead. Jobs normally run both ledgers.
smoke checks one isolated worker unit and prints a proposal. Only --submit queues the check.
--papers-only needs the Papers audit environment from setup.sh on the login node.
The worker runs papers_worker.sh for the selected Papers run. Delayed eligibility
spaces requests by 10 seconds without charging that wait to a running job.

QUEUE TIME. CPU jobs default to ARC. HTC GPU workers take missing neural views and confirmed private rebuilds.
`sbatch --test-only` asks when a job of this shape would start and submits nothing.
Each cluster supplies its partition limits. Of the requests
starting within PREFER_LONG_H hours of the earliest, prefer the longest.

MEMORY. Each job requests 8 CPUs and 64G. On 16 December 2026 the ARC
capacity check reported a memory footprint of 9 cores for this request.
Use where_to_submit.sh --fits 8 64G to check the current footprint.

Slurm selects the default billing association.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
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
# ARC rejects HTC node names. Slurm chooses among the remaining nodes on HTC.
HTC_EXCLUDE = '--exclude=htc-g011'
CLUSTERS = ('arc', 'htc')
PARTITIONS = ('short', 'medium', 'long', 'legacy')
FULL_WALL = '47:59:00'
PREFER_LONG_H = 6
START_RE = re.compile(r'to start at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})')
COMPARISON_UNITS = {
    step: re.compile(prefix + r'__([a-zA-Z0-9_]+)__f(\d+)')
    for step, prefix in [('full_check', 'full'), ('reduced_check', 'reduced')]
}


def run(cmd, *, env=None, timeout=None):
    if cmd[0] == 'sbatch':
        # An inherited hold, account or constraint changes the queue estimate.
        source = os.environ if env is None else env
        env = {k: v for k, v in source.items() if not k.startswith('SBATCH_')}
    probe_only = cmd[0] in ('squeue', 'sinfo') or (cmd[0] == 'sbatch' and '--test-only' in cmd)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           timeout=30 if probe_only else timeout)
    except subprocess.TimeoutExpired:
        if not probe_only:
            raise
        return 1, f'{cmd[0]} gave no reply within 30 seconds'
    except OSError as exc:
        return 1, str(exc)
    return r.returncode, '\n'.join(part.strip() for part in (r.stdout, r.stderr) if part.strip())


def submit_worker(cmd, *, env, label, confirmed=0):
    """An unanswered request may already have a job. Stop the batch and never repeat the request."""
    cluster = next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('--clusters='))
    try:
        rc, said = run(cmd, env=env, timeout=30)
    except subprocess.TimeoutExpired:
        reason = 'No reply within 30 seconds.'
    except KeyboardInterrupt:
        reason = 'Interrupted while waiting for Slurm.'
    else:
        # --parsable returns a job ID with an optional cluster name. Ignore
        # separate warning lines, but never accept an ambiguous receipt.
        ids = re.findall(r'^([1-9]\d*)(?:;([^\s;]+))?$', said, re.MULTILINE)
        if not rc and len(ids) == 1 and ids[0][1] in ('', cluster):
            return rc, said
        if rc > 0 and not ids and not re.search(r'timed out|timeout|connection reset', said, re.I):
            return rc, said
        reason = f'Unexpected reply {said[:240]!r}.'
    noun = 'job' if confirmed == 1 else 'jobs'
    sys.exit(f'Slurm confirmed {confirmed} {noun}. Unconfirmed submission for {label} on {cluster}. '
             f'{reason} Check both queues before retrying.')


def shape(cluster, partition, wall, cpus=CPUS, mem=MEM, *, gpu=False):
    if gpu and cluster != 'htc':
        raise ValueError('A GPU request needs HTC')
    args = [f'--clusters={cluster}', '-p', partition, f'--time={wall}',
            f'--cpus-per-task={cpus}', f'--mem={mem}']
    if cluster == 'htc':
        args.append(HTC_EXCLUDE)
    if gpu:
        args.append('--gres=gpu:1')
    return args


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


def probe(cpus=CPUS, mem=MEM, wall=None, partitions=PARTITIONS, *, gpu=False, clusters=CLUSTERS):
    """[{cluster, partition, wall, start (datetime or None), said}] for every option."""
    out = []
    for cluster in (('htc',) if gpu else clusters):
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


def papers_batches(n, requirements, options, chosen):
    """Match proposed walls to distinct eligible units. Never assign tasks or alter priorities."""
    from bisect import bisect_left
    from experiments.papers.worker_queue import usable_seconds

    needed = sorted(requirements)[:n]
    # A request beyond today's work is explicit and carries a warning. Give
    # those future workers enough wall for the longest current requirement.
    needed.extend([needed[-1]] * (n - len(needed)))
    batches, covered = [], 0

    def assign(option, count):
        nonlocal covered
        fits = bisect_left(needed, usable_seconds(wall_seconds(option['wall'])))
        take = min(count, fits - covered)
        if take > 0:
            if batches and batches[-1][0] == option:
                batches[-1][1] += take
            else:
                batches.append([option, take])
            covered += take

    # Match short walls first so one short unit cannot justify several short allocations.
    counts = split(n, list(chosen))
    for option in sorted(chosen.values(), key=lambda o: wall_seconds(o['wall'])):
        assign(option, counts[option['cluster']])
    while covered < n:
        longer = choose([o for o in options if usable_seconds(wall_seconds(o['wall'])) > needed[covered]])
        if not longer:
            sys.exit(f'Verified walls cover only {covered} of {n} Papers jobs. Nothing submitted.')
        assign(min(longer.values(), key=lambda o: o['start']), n - covered)
    return batches


def my_jobs(*, strict=False):
    """Current jobs by cluster, partition and reason."""
    jobs = []
    for cluster in CLUSTERS:
        rc, text = run(['squeue', f'--clusters={cluster}', '-u', os.environ.get('USER', ''),
                        '-h', '-o', '%i|%j|%t|%r|%m|%E|%P|%a|%L|%S|%A'],
                       env=dict(os.environ, SLURM_TIME_FORMAT='standard'))
        if rc:
            sys.exit(f'Could not check jobs on {cluster}. squeue returned {text[:200]}')
        for line in text.splitlines():
            if not line.strip() or line.strip() == f'CLUSTER: {cluster}':
                continue
            parts = [value.strip() for value in line.split('|')]
            if strict and (len(parts) not in (7, 8, 10, 11) or not all(parts[:3])):
                raise ValueError(f'Incomplete job listing on {cluster}. {line[:200]}')
            if len(parts) not in (7, 8, 10, 11):
                continue
            jid, name, state, reason, mem, dep, partition = parts[:7]
            account = parts[7] if len(parts) >= 8 and parts[7] else 'unknown'
            jobs.append({'cluster': cluster, 'id': jid, 'name': name, 'state': state,
                         'reason': reason, 'mem_mb': mem_mb(mem), 'dep': dep,
                         'partition': partition, 'account': account,
                         'left': parts[8] if len(parts) >= 10 else None,
                         'start': parts[9] if len(parts) >= 10 else None})
            # Keep the displayed ID (%i) for Slurm control commands and
            # pending groups. A single array element claims work with %A.
            if len(parts) == 11 and re.fullmatch(r'[0-9]+_[0-9]+', jid) and parts[10].isdigit():
                jobs[-1]['allocation_id'] = parts[10]
    return jobs


def mem_mb(text):
    m = re.fullmatch(r'(\d+(?:\.\d+)?)([KMGT]?)B?', text.strip())
    if not m:
        return None
    return int(float(m.group(1)) * {'K': 1 / 1024, 'M': 1, '': 1, 'G': 1024, 'T': 1024 ** 2}[m.group(2)])


def named_run(value):
    """Empty variables must never redirect a request to CURRENT_PAPERS."""
    if not value.strip():
        raise argparse.ArgumentTypeError('Give a non-empty Papers run path')
    return (REPO / value).resolve()


def paper_settings(root=None):
    """The Papers settings or None if unavailable."""
    try:
        run_root = root if root is not None else (REPO / 'tests/results/CURRENT_PAPERS').read_text().strip()
        return json.loads((REPO / run_root / 'RUN_SETTINGS.json').read_text()) if run_root else None
    except (OSError, ValueError):
        return None


def _individual(settings, paper):
    if (paper not in ('paper2', 'paper3') or
            not (settings.get('early_experiments') or 'c33_before_prediction' in settings)):
        return ()
    tests = str(REPO / 'tests')
    if tests not in sys.path:
        sys.path.insert(0, tests)
    if ('c33_before_prediction' not in settings
            and 'c01_tasks' not in settings.get('early_experiments', {})):
        # Also used by the standalone queue preview with an older ARC checkout.
        from experiments.papers import early_experiments
        return early_experiments.chosen(settings, paper)
    from experiments.papers import budget_schedule
    return budget_schedule.individual(settings, paper)


def closed_steps(root=None):
    settings = paper_settings(root)
    if settings is None:
        return None
    return [k for k, v in settings.get('open', {}).items() if not v and not _individual(settings, k)]


def print_closed(root=None, *, settings=None):
    if settings is None:
        settings = paper_settings(root)
    if settings is None:
        print('Papers steps open or closed: could not read RUN_SETTINGS.json')
        return
    closed = []
    for step, enabled in settings.get('open', {}).items():
        if enabled:
            continue
        permitted = _individual(settings, step)
        if permitted:
            print(f'Paper {step[-1]} | only these experiments are open | {", ".join(permitted)}')
        else:
            closed.append(step)
    if closed:
        print(f"Papers steps still closed, so no job runs them: {', '.join(closed)}")


def cmd_check(a):
    if a.run is not None:
        if paper_settings(a.run) is None:
            sys.exit(f'Cannot read Papers settings at {a.run}')
        print(f'Papers run {a.run}')
    partitions = ('interactive', 'devel') if a.interactive else PARTITIONS
    if a.interactive and a.gpu:
        partitions = ('interactive', *PARTITIONS)
    options = probe(a.cpus, a.mem, a.time, partitions, gpu=a.gpu)
    chosen = choose(options)
    target = 'htc' if a.gpu else 'arc'
    resource = ' and 1 GPU on htc' if a.gpu else ''
    print(f'One job requests {a.cpus} CPUs and {a.mem}{resource}. Slurm estimated the starts without submitting jobs.\n')
    print(f"{'cluster':8s}{'partition':13s}{'wall':14s}{'estimated start':21s}")
    for o in options:
        mark = ('takes this' if o['cluster'] == target else 'comparison') if chosen.get(o['cluster']) is o else ''
        if a.summary and not mark and o['cluster'] in chosen:
            continue
        start = o['start'].isoformat(sep=' ') if o['start'] else 'no estimate'
        print(f"{o['cluster']:8s}{o['partition']:13s}{o['wall']:14s}{start:21s}{mark}")
        if not o['start']:
            print(f"    slurm said: {o['said'][:200]}")
    if a.views:
        if __package__:
            from . import papers_views
        else:
            import papers_views
        try:
            jobs = my_jobs(strict=True)
            papers_views.report(sys.modules[__name__], a.run, jobs)
        except (OSError, ImportError, KeyError, ValueError, TypeError, AttributeError) as exc:
            sys.exit(f'Cannot verify view requests. {exc}')
    else:
        jobs = my_jobs()
    counts = {}
    for j in jobs:
        kind = 'old held' if j['reason'] == 'JobHeldUser' else ('running' if j['state'] == 'R' else 'waiting')
        counts[(j['cluster'], kind)] = counts.get((j['cluster'], kind), 0) + 1
    print('\nYour jobs now, all names:')
    for c in CLUSTERS:
        print(f"  {c}: {counts.get((c, 'running'), 0)} running, {counts.get((c, 'waiting'), 0)} waiting, "
              f"{counts.get((c, 'old held'), 0)} held")
    if a.summary:
        groups = Counter((j['cluster'], j['account'], j['partition'], j['state'], j['reason']) for j in jobs)
        for (cluster, account, partition, state, reason), count in sorted(groups.items()):
            print(f'  {cluster} {account} {partition} {state} {reason} {count} job' + ('s' if count != 1 else ''))
    else:
        for j in jobs:
            if j['state'] != 'R':
                print(f"  {j['cluster']} {j['partition']} job {j['id']} {j['name']} "
                      f"{j['state']} {j['reason']} account {j['account']}")
    print()
    print_closed(a.run)
    if target not in chosen:
        print(f'No verified start time on {target}.')
    elif a.interactive:
        best = chosen[target]
        args = shape(best['cluster'], best['partition'], best['wall'], a.cpus, a.mem, gpu=a.gpu)
        print(' '.join(['srun', *args, '--pty', '/bin/bash']))


def papers_available(root, *, view_snapshot=False, large=False, review_wall=None, review=None):
    """Check the plan and holds without claiming work. Confirm timeouts through Slurm."""
    tests = REPO / 'tests'
    if not (tests / 'experiments/papers/audit.py').is_file():
        raise ValueError('Missing Papers audit in this checkout')
    sys.path.insert(0, str(tests))
    from experiments.papers import audit, job_status, ledger, plan, search_start

    timeouts = {}

    class SubmissionCheck(audit.Snapshot):
        def confirm_timeouts(self, checked=None):
            elapsed = {}
            for name, step, key in job_status.timeout_retries(self.state, elapsed=elapsed, checked=checked):
                if step != plan.LEGACY_FULL_STEP:
                    work = self.stage_of(self.row(name), step)['units'][key]
                    timeouts[id(work)] = name, elapsed[name, step, key]

        def unit_runnable(self, unit):
            # Only the specific saved claim was checked. The worker rechecks
            # liveness and attempt counts under the lock on allocation.
            return id(unit) in timeouts or super().unit_runnable(unit)

    current = SubmissionCheck(root)
    state = current.load()
    settings = current.settings()
    if state['kind'] != 'papers' or settings.get('worker_smoke') or settings.get('paper3_smoke'):
        raise ValueError('expected the live Papers run')
    if (not settings.get('cache_dir') or settings.get('n_outer_folds') != 5
            or search_start.missing_settings(current, settings, ())):
        raise ValueError('Outdated Papers settings. Check the extension preview')
    rows = state['rows']
    tasks = set(rows).intersection(plan.PAPER2_DATASETS)
    from experiments.papers import paper2_comparisons
    extra = dict(plan.comparison_rows(tasks))
    extra.update(paper2_comparisons.rows(tasks, settings))
    if set(settings[plan.model_sweep.STEP]) - plan.model_sweep.ADAPTERS.keys():
        raise ValueError('Unregistered model sweep')
    extra.update(plan.sweep_rows(settings))
    if set(rows) - tasks - extra.keys():
        raise ValueError('Unregistered Papers prediction task or comparison')
    running = 0
    for name, row in rows.items():
        expected = extra.get(name, {'kind': 'dataset', 'dataset': name})
        if (any(row.get(k) != expected.get(k) for k in ('kind', 'dataset', 'datasets'))
                or row['mem'] not in plan.OP.MEM_GB or 'claim' not in row or 'priority' not in row):
            raise ValueError('Outdated Papers row')
        allowed = plan.STEPS if name in tasks else [s['name'] for s in expected['stages']]
        seen = set()
        for step in row['stages']:
            title = step['name']
            if ((title not in allowed and title != plan.LEGACY_FULL_STEP) or title in seen
                    or step['status'] not in (*ledger.CLOSED, 'pending', 'running')):
                raise ValueError('Outdated Papers step')
            seen.add(title)
            for unit in step['units'].values():
                if unit['status'] not in audit.STATUSES or type(unit['attempts']) is not int:
                    raise ValueError('Outdated Papers unit')
                running += unit['status'] == 'running'
    errors = []
    audit._verify_plan(current, tasks, settings, errors, allow_earlier_cliffs=True)
    if errors:
        raise ValueError(f'Check the extension preview. {errors[0]}')
    if view_snapshot:
        # A first build accepts no retries or existing claims.
        return current
    if running:
        current.confirm_timeouts()
    from experiments.papers import worker_queue
    ready, retries = [], 0
    candidates = [item for item in papers_candidates(current, settings)
                  if worker_queue.large_unit(item[0]) == large]
    worker_queue.report_retry_times(candidates)
    for row, step, key in candidates:
        required = current.required_wall(row, step['name'], key)
        ready.append(required)
        if review_wall and required >= worker_queue.usable_seconds(review_wall):
            print(f"Longer time needed | {row['dataset']} {step['name']} {key} | "
                  f"more than {required + worker_queue.SETUP_SECONDS:g} seconds including setup")
        work = step['units'][key]
        if id(work) in timeouts:
            retries += 1
            if review_wall is not None:
                continue
            task, seconds = timeouts[id(work)]
            print(f"{task} | {step['name']} | {key} | {seconds:g} seconds from unit start to timeout "
                  f"on {work['job']} | attempt {work['attempts']} | log {work.get('log') or 'unknown'}")
    if current.settings() != settings:
        raise ValueError('Papers settings changed during the check')
    if retries and review_wall is None:
        print(f'Slurm confirmed timeouts for {retries} eligible retries. Attempt counts are unchanged.')
        print('Check saved progress before retrying. Elapsed time does not measure the work left.')
    if review_wall and retries:
        print(f'Included in ready work | {retries} confirmed timeout retries | attempts unchanged')
    if review is not None:
        review.update(work=worker_queue.advance_work(current, candidates, ready), settings=settings)
    return ready, running - retries


def papers_candidates(current, settings, jobs=None, build_holds=None):
    """List work once per available unit, including shared view builds."""
    from experiments.papers import plan

    eligible = []
    for row in current.state['rows'].values():
        if settings.get('open', {}).get('paper3'):
            from experiments.papers import n43_search
            why = n43_search.prepare(current, row)
            if why:
                print(f'Waiting | {why}')
        for step in row['stages']:
            if step['name'] == plan.LEGACY_FULL_STEP:
                continue
            hold = current.step_hold(row, step)
            if hold:
                if build_holds is not None and step['name'] == 'reps':
                    build_holds[row['dataset']] = hold
                continue
            for key in current.runnable_units(row, step, mem_gb=None):
                eligible.append((row, step, key))
    builds = [row['dataset'] for row, step, _ in eligible if step['name'] == 'reps']
    if builds:
        from experiments.papers.resources import view_candidates, view_files_ready
        if jobs is None:
            jobs = my_jobs(strict=True)
        queued = {job['name'] for job in jobs}
        live = {(job['cluster'], job['id'].split('_', 1)[0]) for job in jobs if 'id' in job}
        checked = [task for task in builds if view_files_ready(settings, task)]
        if build_holds is not None:
            for task in set(builds) - set(checked):
                build_holds[task] = 'check the view files listed above'
        builds = view_candidates(current, settings, checked, queued, live_jobs=live, holds=build_holds)
    for row, step, key in eligible:
        if step['name'] == 'reps' and row['dataset'] not in builds:
            continue
        yield row, step, key


def cmd_status(a):
    """Read one run and both queues. Do not probe starts, claim work or retry a timeout."""
    try:
        config = paper_settings(a.run) or {}
        if config.get('worker_smoke') is True or config.get('paper3_smoke') is True:
            sys.path.insert(0, str(REPO / 'tests'))
            from experiments.papers import job_progress, ledger

            current = ledger.PapersLedger(a.run)
            state = current.load()
            if state.get('kind') != 'papers' or current.settings() != config:
                raise ValueError('Check the isolated run and its settings')
            print(f'Isolated Papers check {a.run}')
            print(ledger.render_progress(state))
            job_progress.report(current.root, state, my_jobs(strict=True), record=a.track, details=True)
            return
        current = papers_available(a.run, view_snapshot=True)
        from experiments.papers import job_status, worker_queue

        settings = current.settings()
        jobs = my_jobs(strict=True)
        checked = list(job_status._checked_claims(current.state))
        if checked:
            current.confirm_timeouts(checked)
        build_holds = {}
        candidates = list(papers_candidates(current, settings, jobs, build_holds))
        if current.settings() != settings:
            raise ValueError('Settings changed during the check. Repeat the status command.')
        brief = getattr(a, 'summary', False)
        coverage = {} if a.track else None
        if brief:
            active = worker_queue.summary(current, jobs, checked, candidates, coverage=coverage)
        else:
            worker_queue.report(current, jobs, candidates, coverage=coverage)
            worker_queue.pending_rebuilds(current, candidates, build_holds)
            active = worker_queue.claims_report(checked, candidates)
            job_status.retry_history(current.state, checked, details=a.details)
        if coverage is not None:
            coverage['active'] = len(active)
        from experiments.papers import job_progress
        job_progress.report(current.root, current.state, jobs, record=a.track, details=a.details,
                            active_ids=active, brief=brief, coverage=coverage)
        if brief:
            initial = current.state
            if current.load() != initial:
                print('Work changed during this report. The counts describe the initial snapshot.')
            if current.settings() != settings:
                raise ValueError('Settings changed during the check. Repeat the status command.')
        print_closed(a.run)
    except (OSError, ImportError, KeyError, ValueError, TypeError, AttributeError) as exc:
        sys.exit(f'Cannot check Papers jobs for {a.run}. {exc}')


def _papers_root(selected):
    if selected is not None:
        return selected
    pointer = (REPO / 'tests/results/CURRENT_PAPERS').read_text().strip()
    if not pointer:
        raise ValueError('empty CURRENT_PAPERS')
    return (REPO / pointer).resolve()


def papers_run(n, selected=None, *, mem=MEM, review_wall=None, review=None):
    """Check eligibility before probing partitions. Workers recheck at claim time."""
    try:
        root = _papers_root(selected)
        extra = {} if review_wall is None else {'review_wall': review_wall}
        if review is not None:
            extra['review'] = review
        requirements, running = papers_available(root, large=mem != MEM, **extra)
    except (ImportError, OSError, ValueError, AttributeError, TypeError, KeyError) as exc:
        sys.exit(f'Cannot check {selected or "CURRENT_PAPERS"}. {exc}. Nothing submitted.')
    if n is not None and running:
        print(f'Excluded {running} units marked running. Use ledger.py audit --jobs to '
              'distinguish active jobs from stale claims.')
    count = len(requirements)
    if not count and review_wall is not None:
        return root, []
    if not count and n == 'ready':
        print(f'No eligible Papers work for {mem} jobs. Nothing submitted.')
        return root, []
    if not count:
        sys.exit(f'No eligible Papers work for {mem} jobs. Nothing submitted.')
    if n is None:
        return root, requirements
    print(f'Papers run {root} has {count} eligible units for {mem} jobs before wall checks.')
    if n != 'ready' and n > count:
        print(f'Warning: {n} jobs requested for {count} eligible units. Request unchanged.', file=sys.stderr)
    return root, requirements


def cmd_smoke(a):
    """Check the actual batch script, resources and isolated ledger before submitting one unit."""
    if __package__:
        from . import papers_smoke
    else:
        import papers_smoke

    root = a.run.expanduser().resolve()
    script = REPO / 'tests/slurm_scripts/papers_smoke.sh'
    if not script.is_file():
        sys.exit(f'Missing {script}. Nothing submitted.')
    identity = [str(root), a.dataset, a.step, a.unit]
    # Every unit for the same prediction task shares one claim.
    def smoke_job(task):
        return 'kp_' + hashlib.sha256(json.dumps([str(root), task]).encode()).hexdigest()[:12]

    job = smoke_job(a.dataset)

    def ready():
        try:
            seconds, attempt, tasks = papers_smoke.checked_request(
                root, a.dataset, a.step, a.unit, a.timeout, MEM_MB // 1024,
                retry_timeout=a.retry_timeout, gpu=a.gpu)
        except (OSError, ValueError) as exc:
            sys.exit(f'Worker check unavailable. {exc}. Nothing submitted.')
        try:
            jobs = my_jobs(strict=True)
        except ValueError as exc:
            sys.exit(f'Cannot check existing worker jobs. {exc}. Nothing submitted.')
        reserved = {smoke_job(task) for task in tasks}
        for other in jobs:
            if other['name'] in reserved:
                sys.exit(f"Already queued as {other['cluster']} job {other['id']}. Nothing submitted.")
        return seconds, attempt

    required, retry_id = ready()
    # A single check ends after the requested unit. Leave room for setup, the
    # ledger and output validation in addition to the actual subprocess timeout.
    from experiments.papers.worker_queue import SETUP_SECONDS
    overhead = SETUP_SECONDS
    cluster = 'htc' if a.gpu else 'arc'
    options = [o for o in probe(wall=a.time, gpu=a.gpu, clusters=(cluster,))
               if o['cluster'] == cluster and o['start'] and wall_seconds(o['wall']) > required + overhead]
    if not options:
        sys.exit(f'No measured batch start with more than {required + overhead:g} seconds. Nothing submitted.')
    chosen = min(options, key=lambda o: (o['start'], wall_seconds(o['wall'])))
    cluster, part, wall = chosen['cluster'], chosen['partition'], chosen['wall']
    export = '--export=ALL,KIRBY_PAPERS_GPU=1' if a.gpu else '--export=ALL'
    args = shape(cluster, part, wall, gpu=a.gpu) + [
        f'--job-name={job}', export, f'--chdir={REPO}', str(script), *identity, str(a.timeout)]
    if retry_id is not None:
        args.append(f'--retry-timeout={retry_id}')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('KIRBY_', 'KW_', 'SBATCH_'))}
    env['KIRBY_REPO'] = str(REPO)
    rc, said = run(['sbatch', '--test-only', *args], env=env)
    match = START_RE.search(said)
    if rc or not match:
        sys.exit(f'Cannot verify the isolated batch job. Nothing submitted. {said}')
    try:
        start = datetime.fromisoformat(match.group(1))
    except ValueError:
        sys.exit(f'Invalid Slurm start estimate. Nothing submitted. {said}')
    print(f'{a.dataset} {a.step} {a.unit} | {root}')
    device = ' | 1 GPU' if a.gpu else ''
    print(f'{cluster} {part} | {CPUS} CPUs | {MEM}{device} | wall {wall} | estimated start {start}')
    print(f'Worker timeout {a.timeout} seconds. Allow {overhead} seconds for setup and verification.')
    if retry_id is not None:
        print('Retrying one timed check. This uses the remaining attempt for a failed search.')
    if not a.submit:
        print('Preview only. Nothing submitted. Add --submit to check again and submit this unit.')
        return
    # Two checks on different clusters can both pass the initial queue lookup.
    # Keep the final lookup and submission together, leaving probes unlocked.
    from experiments.papers.resources import view_reservations
    try:
        with view_reservations(root, submitting=True) as acquired:
            if not acquired:
                sys.exit('Another submission is checking this run. Check both queues before retrying. '
                         'Nothing submitted.')
            current, latest = ready()
            if latest != retry_id:
                sys.exit('The search attempt or inputs changed during the queue check. Nothing submitted.')
            if current + overhead >= wall_seconds(wall):
                sys.exit('The required time changed. Nothing submitted.')
            rc, said = submit_worker(['sbatch', '--parsable', *args], env=env, label=job)
    except (OSError, ValueError) as exc:
        sys.exit(f'Cannot verify the isolated submission. {exc}. Check both queues before retrying.')
    if rc:
        sys.exit(f'Slurm rejected the worker check. {said}')
    print(f'Submitted {said} | {job}')
    print('Read the check on completion with ' + shlex.join([
        'python3', 'tests/experiments/papers/ledger.py', '--run', str(root), 'audit', '--verify']))


def _smoke_requirements(smoke, timeout):
    """Recheck the isolated plan and only count unclaimed work."""
    pointer = REPO / 'tests/results/CURRENT_PAPERS'
    if pointer.exists():
        current = pointer.read_text().strip()
        if current and (REPO / Path(current).expanduser()).resolve() == smoke:
            sys.exit('CURRENT_PAPERS names the live run. Use a separate Paper 3 smoke run.')
    try:
        from experiments.papers.ledger import check_paper3_smoke
        current = check_paper3_smoke(smoke)
        current.unit_timeout = timeout
        requirements = [current.required_wall(row, step['name'], key)
                        for row in current.state['rows'].values()
                        if row.get('claim') is None
                        for step in row['stages'] if not current.step_hold(row, step)
                        for key in current.runnable_units(row, step, mem_gb=MEM_MB // 1024)]
        if not requirements:
            raise ValueError(f'No eligible Paper 3 smoke work for {MEM} jobs')
        return requirements
    except (OSError, KeyError, ValueError, AttributeError, TypeError, ImportError) as exc:
        sys.exit(f'Cannot verify Paper 3 smoke run. {exc}. Nothing submitted.')


def _ahead_batches(a, papers, workers, requirements, jobs, review):
    from experiments.papers import worker_queue

    requested = wall_seconds(a.time)
    longer = wall_seconds(a.longer) if a.longer else None
    worker_queue.pending_review(papers, jobs, requirements, workers, requested, a.ahead)
    regular, long, extra, existing = worker_queue.ahead_plan(
        requirements, workers, requested, a.ahead, longer)
    print(f'{len(workers)} waiting ARC jobs | {len(requirements)} ready calculations | '
          f'{regular + long} uncovered | longer jobs needed {long} | '
          f'{requirements.count(0)} without matching times')
    print(f'Advance jobs of at least {a.time} | {a.ahead} requested | '
          f'{existing} already waiting beyond ready work | {extra} to add')
    if extra:
        print('Advance jobs can start before the next work opens and leave without a calculation.')
    if not (regular or long or extra):
        print('Nothing to submit. No jobs held or released.')
        return
    inventory = worker_queue.advance_inventory(papers, jobs, workers, requirements, review)
    # Check both time limits before sending any job. Put long requests first
    # so a partial submission prioritises the work that cannot run elsewhere.
    batches = []
    for wall, n in ((a.longer, long), (a.time, regular + extra)):
        if not n:
            continue
        options = [o for o in probe(wall=wall, clusters=('arc',))
                   if o['cluster'] == 'arc' and o['wall'] == wall]
        selected = choose(options)
        if 'arc' not in selected:
            sys.exit(f'No verified ARC start time for {wall}. Nothing submitted.')
        batches.append((selected['arc'], n))
    # A worker may start while Slurm estimates the next starts. Bind the
    # request to all the same jobs, attempts, timings, settings and sizes.
    sizes = [(o['cluster'], o['partition'], o['wall'], n) for o, n in batches]
    proposal = [str(papers), CPUS, MEM, a.ahead, a.time, a.longer, inventory, sizes]
    preview = hashlib.sha256(json.dumps(proposal, sort_keys=True).encode()).hexdigest()[:16]
    if a.preview_id and a.preview_id != preview:
        sys.exit('The advance request changed. Preview it again. Nothing submitted.')
    from copy import copy
    request = copy(a)
    request.checked_request = preview
    request.inventory = inventory
    request.n = regular + long + extra
    request.ready = True
    return _send_batches(request, papers, requirements, workers, batches)


def cmd_submit(a):
    if getattr(a, 'step', None) == 'reps':
        if __package__:
            from . import papers_views
        else:
            import papers_views
        return papers_views.submit(a, sys.modules[__name__])
    smoke = getattr(a, 'paper3_smoke', None)
    if not a.papers_only and not smoke:
        return _submit_batch(a, None, [])
    from contextlib import nullcontext
    sys.path.insert(0, str(REPO / 'tests'))
    # Named and general submissions share a lock. Running workers do not.
    try:
        if smoke:
            papers = Path(smoke).resolve()
            # Verify the destination before opening even the submission lock.
            requirements = _smoke_requirements(papers, a.timeout)
        else:
            papers = _papers_root(a.run)
        from experiments.papers import resources, worker_queue
        mem = getattr(a, 'mem', MEM)
        large = mem != MEM
        if large and mem_mb(mem) < worker_queue.large_gb() * 1024:
            sys.exit(f'Use {MEM} for regular work or at least {worker_queue.large_gb()}G for larger jobs.')
        lock = nullcontext(True) if a.dry_run else resources.worker_submissions(papers)
        with lock as acquired:
            if not acquired:
                sys.exit('Another batch is being submitted for this run. Nothing submitted.')
            if getattr(a, 'ahead', None) is not None:
                review = {}
                papers, requirements = papers_run(a.n, papers, review_wall=wall_seconds(a.time),
                                                  review=review)
                jobs = my_jobs(strict=True)
                workers = worker_queue.pending(papers, jobs)
                return _ahead_batches(a, papers, workers, requirements, jobs, review)
            if not smoke:
                papers, requirements = (papers_run(a.n, papers, mem=mem) if large
                                        else papers_run(a.n, papers))
            if a.n == 'ready' and not requirements:
                return
            workers = worker_queue.pending(papers, my_jobs(strict=True), large=large)
            if a.n == 'ready':
                # Estimate capacity only. General jobs still take whatever the
                # ledger assigns at their start, including newly ready work.
                available = worker_queue.unmatched(requirements, workers)
                wall = wall_seconds(a.time if a.time else FULL_WALL)
                fits = sum(t < worker_queue.usable_seconds(wall) for t in available)
                print(f'{len(workers)} waiting ARC jobs cover {len(requirements) - len(available)} '
                      f'of {len(requirements)} ready calculations. {fits} more fit the requested time. '
                      f'{len(available) - fits} need a longer job.')
                if not fits:
                    print('No additional jobs requested. Nothing submitted.')
                    return
                from copy import copy
                a = copy(a)
                a.n = fits
                a.ready = True
            else:
                available = (worker_queue.unmatched(requirements, workers) if smoke
                             else worker_queue.remaining(requirements, workers, a.n))
            if smoke and a.n > len(available):
                sys.exit(f'{len(available)} eligible Paper 3 checks after waiting workers. '
                         f'{a.n} jobs requested. Nothing submitted.')
            return _submit_batch(a, papers, available, workers=workers, longest=max(requirements))
    except (OSError, ValueError, ImportError) as exc:
        sys.exit(f'Cannot confirm the Papers batch. Check the queue before retrying. {exc}')


def _submit_batch(a, papers, requirements, *, workers=None, longest=0):
    mem = getattr(a, 'mem', MEM)
    resources = {'mem': mem} if mem != MEM else {}
    if a.long:
        options = probe(wall=FULL_WALL, partitions=('medium', 'long'), clusters=('arc',), **resources)
    elif getattr(a, 'time', None):
        options = probe(wall=a.time, clusters=('arc',), **resources)
    else:
        options = probe(clusters=('arc',), **resources)
    if papers:
        from experiments.papers import worker_queue

        shortest = min(requirements, default=longest)
        options = [o for o in options if worker_queue.usable_seconds(wall_seconds(o['wall'])) > shortest]
        if not options:
            sys.exit('No requested wall can fit an eligible Papers unit. Nothing submitted.')
    chosen = choose(options)
    if not chosen:
        sys.exit('No verified ARC start time. Nothing submitted.')
    if papers:
        # Explicit requests for future jobs still use the longest known
        # requirement, even if waiting jobs cover all long units.
        requested = requirements + [longest] * max(0, a.n - len(requirements))
        batches = papers_batches(a.n, requested, options, chosen)
    else:
        batches = [(chosen[c], n) for c, n in split(a.n, list(chosen)).items() if n]
    return _send_batches(a, papers, requirements, workers, batches)


def _send_batches(a, papers, requirements, workers, batches):
    smoke = getattr(a, 'paper3_smoke', None)
    mem = getattr(a, 'mem', MEM)
    resources = {'mem': mem} if mem != MEM else {}
    log_dir = REPO / 'logs/ledger_workers'
    ahead = getattr(a, 'ahead', None)
    if papers:
        from experiments.papers import worker_queue
        # Match ledgers_worker.sh's clean environment, including the worker's run in its log.
        env = {k: v for k, v in os.environ.items() if not k.startswith(('KIRBY_', 'KW_'))}
        env.update(KIRBY_REPO=str(REPO), KIRBY_PAPERS_RUN=str(papers))
        env['KW_SLEEP'] = '0'
        log_dir = papers / 'logs' if smoke else REPO / 'logs/papers_workers'
        # Verify delayed eligibility before launching the first job.
        last = -1
        for o, n in batches:
            last += n
            if n and last > 0:
                cluster = o['cluster']
                probe_cmd = ['sbatch', '--test-only'] + shape(cluster, o['partition'], o['wall'], **resources)
                rc, said = run(probe_cmd + [f'--begin=now+{last * 10}seconds', '--wrap=hostname'])
                if rc or not START_RE.search(said):
                    sys.exit(f'Cannot verify delayed starts on {cluster}. Nothing submitted. {said}')
        # A worker can take the last fold while Slurm estimates the starts,
        # even when the waiting list stays unchanged. Recheck the same run.
        review = {}
        check = {'review_wall': 0, 'review': review} if ahead is not None else resources
        latest = (_smoke_requirements(papers, a.timeout) if smoke
                  else papers_run(None, papers, **check)[1])
        jobs = my_jobs(strict=True)
        waiting = worker_queue.pending(papers, jobs, large=mem != MEM)
        if ahead is not None:
            same = worker_queue.advance_inventory(papers, jobs, waiting, latest, review) == a.inventory
        if waiting != workers and (ahead is None or not same):
            sys.exit('Waiting workers changed during the start checks. Check the queue again. Nothing submitted.')
        walls = [wall_seconds(o['wall']) for o, n in batches for _ in range(n)]
        if ahead is None:
            requirements = worker_queue.recheck(requirements, latest, workers, walls)
        else:
            wall = wall_seconds(a.time)
            longer = wall_seconds(a.longer) if a.longer else None
            regular, long, extra, _ = worker_queue.ahead_plan(latest, waiting, wall, ahead, longer)
            confirmed_walls = [wall] * (regular + extra) + [longer] * long
            if not same or sorted(walls) != confirmed_walls:
                sys.exit('Ready work changed during the start checks. Nothing submitted.')
            if waiting != workers:
                print(f'Rechecked after confirmed starts | {len(waiting)} waiting ARC jobs | '
                      f'{len(latest)} ready calculations | same request')
    if not a.dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)
    stagger = 0
    confirmed = 0
    failures = 0
    for o, n in batches:
        cluster = o['cluster']
        if papers and n:
            limit = wall_seconds(o['wall'])
        if papers and n and ahead is None:
            usable = worker_queue.usable_seconds(limit)
            fits = sum(seconds < usable for seconds in requirements)
            print(f"{cluster} wall {o['wall']} fits {fits} eligible units, "
                  f"including {requirements.count(0)} without matching timings. "
                  f"Allow {worker_queue.SETUP_SECONDS} seconds for setup and verification.")
        noun = 'job' if n == 1 and ahead is not None else 'jobs'
        print(f"{n} {noun} on {cluster} {o['partition']}, {o['wall']}, {CPUS} CPUs, {mem}, "
              f"estimated start {o['start']}")
        if a.dry_run and getattr(a, 'ready', False):
            if ahead is None:
                print('Preview only. Each job asks the ledger for work when it starts.')
            continue
        for _ in range(n):
            cmd = (['sbatch', '--parsable'] + shape(cluster, o['partition'], o['wall'], **resources)
                   + ['--job-name=kl', f'--output={log_dir}/kl_%j.out',
                      f'--export=ALL,KW_SLEEP={stagger}',
                      str(REPO / 'tests/slurm_scripts/ledgers_worker.sh')])
            if papers:
                cmd = ['sbatch', '--parsable'] + shape(cluster, o['partition'], o['wall'], **resources)
                if stagger:
                    cmd.append(f'--begin=now+{stagger}seconds')
                name = worker_queue.prefix(papers) + str(limit)
                cmd.extend([f'--job-name={name}', f'--output={log_dir}/kp_{cluster}_%j.out',
                            '--export=ALL,KW_SLEEP=0', str(REPO / 'tests/slurm_scripts/papers_worker.sh'),
                            '--run', str(papers)])
                if smoke:
                    cmd.extend(['--require-paper3-smoke', '--no-sync', '--unit-timeout', str(a.timeout)])
            stagger += 10
            if a.dry_run:
                print(' '.join(cmd))
                continue
            rc, said = submit_worker(cmd, env=env if papers else None,
                                     label='kp' if papers else 'kl', confirmed=confirmed)
            failures += int(rc != 0)
            confirmed += int(rc == 0)
            print(f'submitted {said}' if rc == 0 else f"FAILED: {' '.join(cmd)}\n  {said}", flush=True)
    if a.dry_run and ahead is not None:
        print(f'Preview only | {a.n} additional ARC jobs | --preview-id {a.checked_request}')
    print_closed(papers)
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
        return json.loads((REPO / root / 'ledger.json').read_text())['rows'] if root else {}
    except (OSError, ValueError, KeyError):
        return {}


def mean(values):
    return sum(values) / len(values) if values else None


def done_seconds(rows, names=None, *, first_attempts=False):
    """Use the last successful attempt for history, first successes for fresh work."""
    if first_attempts:
        from experiments.papers.worker_queue import repeated
    out = {}
    for name, row in rows.items():
        if names is not None and name not in names:
            continue
        for stage in row['stages']:
            if stage['name'] == 'search_full':
                continue
            for key, u in stage['units'].items():
                if (stage['name'] == 'paper3' and key.split('__')[0] in ('n43', 'n44', 'n45', 'n46', 'n47')
                        and not u.get('verified_fold0')):
                    continue
                if first_attempts and repeated(u):
                    continue
                seconds = u.get('seconds')
                if (u['status'] == 'ok' and type(seconds) in (float, int)
                        and seconds > 0 and math.isfinite(seconds)):
                    out[(name, stage['name'], key)] = seconds
    return out


def comparison_times(own):
    """Successful folds of each prediction task and model in the current run."""
    times = {}
    for (name, step, key), seconds in own.items():
        if step in COMPARISON_UNITS and (match := COMPARISON_UNITS[step].fullmatch(key)):
            times.setdefault((step, name, match[1]), {})[int(match[2])] = seconds
    return times


def estimate_steps(rows, old_rows, *, papers=False):
    """Estimate pending work from the mean of comparable successful attempts.

    Papers requires the same task and calculation in this run. Keep original,
    capped and uncapped searches separate. Other ledgers retain their earlier
    fallback to the same calculation in the old run or a mean across tasks.
    """
    def match_folds(step):
        return papers or step in ('search_fast', 'search_pruned', 'search_reps_excluded', 'pretraining_searches')

    def timing_key(name, step, key):
        if step not in COMPARISON_UNITS and match_folds(step):
            from experiments.papers.worker_queue import timing_group

            return name, step, timing_group(step, key)
        return name, step

    if str(REPO / 'tests') not in sys.path:
        sys.path.insert(0, str(REPO / 'tests'))
    own = done_seconds(rows, first_attempts=papers)
    comparisons = comparison_times(own)
    old = {} if papers else done_seconds(old_rows, set(rows))
    local, by_step = {}, {}
    for (name, step, key), secs in own.items():
        local.setdefault(timing_key(name, step, key), []).append(secs)
        by_step.setdefault(step, []).append(secs)
    step_means = {k: mean(v) for k, v in by_step.items()}
    old_by_key, old_same = {}, {}
    for (name, step, key), secs in old.items():
        if step in COMPARISON_UNITS:
            continue
        old_same[(name, key)] = secs
        old_by_key.setdefault(key, []).append(secs)
    steps = {}
    for name, row in rows.items():
        for stage in row['stages']:
            if stage['name'] == 'search_full':
                continue
            st = steps.setdefault(stage['name'], {'left': 0, 'seconds': 0.0, 'no_time': 0, 'longest': 0.0})
            anywhere = step_means.get(stage['name'])
            for key, u in stage['units'].items():
                if u['status'] != 'pending':
                    continue
                st['left'] += 1
                if papers and (u.get('attempts') or u.get('previous_failures')):
                    # A restart may use anything from none to all of its saved scores.
                    st['no_time'] += 1
                    continue
                if stage['name'] in COMPARISON_UNITS:
                    match = COMPARISON_UNITS[stage['name']].fullmatch(key)
                    folds = comparisons.get((stage['name'], name, match[1]), {}) if match else {}
                    secs = mean(folds.values())
                    longest = max(folds.values(), default=0)
                else:
                    group = timing_key(name, stage['name'], key)
                    samples = local.get(group, ())
                    secs = mean(samples)
                    if not match_folds(stage['name']):
                        secs = secs or old_same.get((name, key)) or anywhere or mean(old_by_key.get(key, []))
                        longest = secs
                    else:
                        longest = max(samples, default=0)
                if secs is None:
                    st['no_time'] += 1
                    continue
                st['seconds'] += secs
                st['longest'] = max(st['longest'], longest)
    return steps


def estimate_group(step, settings):
    """Report broad holds only. The worker checks each unit before starting."""
    if step == 'search_full':
        return 'historical'
    if settings is None:
        return 'unknown settings'
    gate = 'paper3' if step == 'paper3_noise_rest' else step
    if _individual(settings, step):
        return 'partly open'
    if gate != 'reps' and (settings.get('open') or {}).get(gate) is not True:
        return 'closed'
    if gate in ('paper2', 'paper3'):
        if settings.get('experiments_search') == 'full':
            return 'historical search'
        if settings.get('experiments_search') not in ('fast', 'pruned'):
            return 'search unset'
    if step == 'paper3_noise_rest':
        return 'after fold 0'
    return 'open'


def cmd_estimate(a):
    settings = paper_settings(a.run)
    if a.run is None:
        old = load_rows('CURRENT_RUN')
        sources = [('screening', 'CURRENT_SCREEN'), ('papers', 'CURRENT_PAPERS')]
        print('Screening times can also use the earlier run with its own settings.')
    else:
        try:
            saved = json.loads((a.run / 'ledger.json').read_text())
            if not settings or saved.get('kind') != 'papers' or not isinstance(saved.get('rows'), dict):
                raise ValueError('Expected a Papers ledger and settings')
        except (OSError, AttributeError, ValueError) as exc:
            sys.exit(f'Cannot check {a.run}. {exc}')
        old = {}
        sources = [('papers', None)]
        print(f'Estimated hours use only successful units from {a.run}')
    print('Papers times require the same task and calculation in this run. Original, capped and uncapped '
          'searches are timed separately.')
    print('full_check and reduced_check each use measured folds of the same prediction task and model in this run only.')
    print('Papers hours use successful first attempts for fresh work. Retry durations remain in the history.')
    print('Only pending calculations contribute hours. Failed calculations may still have attempts left.')
    print('Open steps can still have holds on individual calculations. Later noise folds need the fold 0 check.')
    if settings and (settings.get('early_experiments') or 'c33_before_prediction' in settings):
        print_closed(settings=settings)
        print('Partly open totals include all pending calculations in those steps.')
    print('Use status --summary to match waiting jobs to ready calculations, including confirmed retries.\n')
    print(f"{'ledger':10s}{'step':24s}{'settings':18s}{'pending':>8s}{'running':>8s}"
          f"{'failed':>8s}{'skipped':>8s}{'held':>7s}{'no time':>9s}{'hours':>10s}{'longest h':>11s}")
    totals = {}
    pending = Counter()
    measured = Counter()
    history = Counter()
    timings = {}
    for label, pointer in sources:
        rows = load_rows(pointer) if pointer else saved['rows']
        if not rows:
            print(f'{label} ledger unavailable')
        counts = {}
        for row in rows.values():
            for stage in row['stages']:
                tally = counts.setdefault(stage['name'], Counter())
                tally.update(u['status'] for u in stage['units'].values())
        if label == 'papers':
            history = counts.get('search_full', Counter())
            if counts.keys() & COMPARISON_UNITS.keys():
                timings = comparison_times(done_seconds(rows))
        for name, st in estimate_steps(rows, old, papers=label == 'papers').items():
            count = counts[name]
            if sum(count.values()) == count['ok']:
                continue
            group = estimate_group(name, settings) if label == 'papers' else 'screening'
            hours = st['seconds'] / 3600
            timed = st['left'] > st['no_time']
            duration = f"{hours:10.1f}{st['longest'] / 3600:11.1f}" if timed else f"{'—':>10s}{'—':>11s}"
            print(f"{label:10s}{name:24s}{group:18s}{st['left']:8d}{count['running']:8d}"
                  f"{count['failed']:8d}{count['skipped']:8d}{count['held']:7d}{st['no_time']:9d}"
                  f"{duration}")
            if group != 'historical search' and st['left']:
                pending[group] += st['left']
                measured[group] += st['left'] - st['no_time']
                if timed:
                    totals[group] = totals.get(group, 0) + hours
    if history:
        print('Historical search_full units excluded from estimates. ' +
              ', '.join(f'{n} {status}' for status, n in sorted(history.items())))
    for (step, name, model), folds in sorted(timings.items()):
        values = ', '.join(f'fold {i} took {seconds:g} seconds' for i, seconds in sorted(folds.items()))
        print(f'{step} {name} {model}  {values}')
    for group, count in pending.items():
        if not measured[group]:
            print(f'{group} steps have {count:,} pending calculations without matching times.')
            continue
        print(f"{group} steps have {totals[group]:.1f} estimated hours for "
              f"{measured[group]:,} of {count:,} pending calculations. "
              f"{count - measured[group]:,} without matching times.")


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
    check.add_argument('--summary', action='store_true', help='selected walls and job counts by account')
    check.add_argument('--run', type=named_run, help='show gates for this Papers run')
    check.add_argument('--views', action='store_true', help='inspect first view builds in the named Papers run')
    check.add_argument('--cpus', type=int, default=CPUS)
    check.add_argument('--mem', default=MEM)
    check.add_argument('--time', help='requested wall in [days-]HH:MM:SS')
    check.add_argument('--interactive', action='store_true', help='check interactive and devel')
    check.add_argument('--gpu', action='store_true', help='check 1 GPU on htc with the same CPU, memory and wall request')
    check.set_defaults(fn=cmd_check)
    status = sub.add_parser('status', help='count current Papers units and jobs without probing starts')
    status.add_argument('--run', required=True, type=named_run)
    style = status.add_mutually_exclusive_group()
    style.add_argument('--summary', action='store_true',
                       help='show the saved plan, ready work and how far the waiting jobs will go')
    status.add_argument('--track', action='store_true', help='save progress and queue counts under logs/progress and compare with the last check')
    style.add_argument('--details', action='store_true',
                       help='show active jobs, time left and the saved details of earlier attempts')
    status.set_defaults(fn=cmd_status)
    smoke = sub.add_parser('smoke', help='check one isolated Papers worker unit on a batch partition')
    smoke.add_argument('--run', required=True, type=Path, help='existing worker-smoke run')
    smoke.add_argument('--dataset', required=True)
    smoke.add_argument('--step', required=True)
    smoke.add_argument('--unit', required=True)
    smoke.add_argument('--timeout', required=True, type=int, help='seconds for this unit')
    smoke.add_argument('--time', help='check a specific batch wall [days-]HH:MM:SS')
    smoke.add_argument('--gpu', action='store_true', help='check a missing neural view, confirmed rebuild or isolated CUDA fit on HTC')
    smoke.add_argument('--retry-timeout', action='store_true',
                       help='retry one isolated search after checking the original timeout log')
    smoke.add_argument('--submit', action='store_true', help='submit after verifying the actual script')
    smoke.set_defaults(fn=cmd_smoke)
    estimate = sub.add_parser('estimate')
    estimate.add_argument('--run', type=named_run, help='estimate only this Papers run from its own timings')
    estimate.set_defaults(fn=cmd_estimate)
    p = sub.add_parser('submit')
    p.add_argument('n', type=lambda value: value if value == 'ready' else int(value),
                   help='number of jobs, or ready for the work beyond waiting ARC jobs')
    p.add_argument('--long', action='store_true', help='compare starts at 47:59:00 on medium and long')
    p.add_argument('--ahead', type=int, help='with submit ready, target this many additional waiting ARC jobs '
                   'of at least --time after covering the current work. Use --dry-run to check for surplus jobs.')
    p.add_argument('--longer', help='with --ahead, request this longer time only for uncovered work needing it')
    p.add_argument('--dry-run', action='store_true')
    scope = p.add_mutually_exclusive_group()
    scope.add_argument('--paper3-smoke', type=Path)
    scope.add_argument('--papers-only', action='store_true',
                       help='run only the selected Papers ledger, without screening')
    p.add_argument('--run', type=named_run, help='select a Papers run without changing CURRENT_PAPERS')
    p.add_argument('--step', choices=['reps'], help='first view builds only, one prediction task per job')
    p.add_argument('--preview-id', help='check the first builds or the advance request against this preview')
    p.add_argument('--gpu', action='store_true', help='request 1 HTC GPU per eligible first view build')
    p.add_argument('--cluster', choices=CLUSTERS, help='measured cluster for the first view builds')
    p.add_argument('--mem', default=MEM, help='64G for regular work. Supply a larger size for work needing more memory.')
    p.add_argument('--time', help='measured wall for general Papers jobs or first view builds in [days-]HH:MM:SS')
    p.add_argument('--timeout', type=int, help='seconds per Paper 3 smoke check')
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser('release')
    p.add_argument('n', help='how many, or all')
    p.add_argument('--dry-run', action='store_true')
    p.set_defaults(fn=cmd_release)
    a = ap.parse_args(argv)
    if a.cmd == 'submit' and a.run is not None and not a.papers_only:
        ap.error('--run requires --papers-only')
    if a.cmd == 'submit' and a.preview_id is not None and (
            (a.step != 'reps' and a.ahead is None) or not re.fullmatch('[a-f0-9]{16}', a.preview_id)):
        ap.error('Use --preview-id with --step reps or --ahead and the exact ID from the preview')
    if a.cmd == 'smoke' and a.gpu and a.step not in ('reps', 'model_sweep'):
        ap.error('GPU checks require a first view build or one isolated CUDA fit')
    if a.cmd == 'submit' and (a.gpu or a.step is not None or a.cluster is not None):
        cluster = 'htc' if a.gpu else 'arc'
        if a.cluster and a.cluster != cluster:
            ap.error('CPU view builds use ARC. Use --gpu for HTC')
        a.cluster = cluster
        if not (a.papers_only and a.run and a.step and a.cluster and a.time) or a.long:
            ap.error('Use --papers-only --run PATH --step reps --time WALL [--gpu] without --long')
    if a.cmd == 'submit' and a.time is not None:
        if not (a.papers_only and a.run) or a.long:
            ap.error('Use --time with --papers-only --run PATH without --long')
        try:
            if not wall_seconds(a.time):
                raise ValueError
        except ValueError:
            ap.error('Give a positive wall with --time [days-]HH:MM:SS')
    if a.cmd == 'submit' and (a.ahead is not None or a.longer is not None):
        if (a.n != 'ready' or a.ahead is None or a.ahead < 0 or a.mem != MEM
                or not a.time or a.step or a.gpu or a.paper3_smoke or not a.papers_only or not a.run):
            ap.error('Use submit ready --ahead N --papers-only --run PATH --time WALL for 64G jobs, N >= 0')
        sys.path.insert(0, str(REPO / 'tests'))
        from experiments.papers.worker_queue import SETUP_SECONDS
        if wall_seconds(a.time) <= SETUP_SECONDS:
            ap.error('Leave time for work after setup')
        if a.longer is not None:
            try:
                if wall_seconds(a.longer) <= wall_seconds(a.time):
                    raise ValueError
            except ValueError:
                ap.error('Give a longer wall with --longer [days-]HH:MM:SS')
    if a.cmd == 'submit' and a.mem != MEM:
        if a.n != 'ready' or not re.fullmatch(r'[1-9]\d*G', a.mem):
            ap.error('Use --mem with submit ready and a whole number of gigabytes ending in G')
    if a.cmd == 'submit' and a.n == 'ready':
        if (not a.papers_only or not a.run or a.step or a.gpu or a.paper3_smoke
                or not (a.time or a.long)):
            ap.error('Use submit ready --papers-only --run PATH with --time WALL or --long')
    elif a.cmd == 'submit' and a.n < 1:
        ap.error('Request a positive number of jobs')
    if a.cmd == 'submit' and a.timeout is not None and not a.paper3_smoke:
        ap.error('--timeout requires --paper3-smoke')
    if a.cmd == 'smoke' and a.timeout < 1:
        ap.error('Give a positive worker timeout in seconds')
    if a.cmd == 'check':
        if a.views and (not a.run or a.cpus != CPUS or a.mem != MEM or a.interactive):
            ap.error('Use check --views --run PATH with the normal batch resources')
        if a.cpus < 1 or not re.fullmatch(r'[1-9]\d*[MGT]?', a.mem):
            ap.error('Use positive CPU and memory counts, for example --cpus 8 --mem 64G')
    if a.cmd in ('check', 'smoke'):
        try:
            if (getattr(a, 'interactive', False) or a.time is not None) and (not a.time or not wall_seconds(a.time)):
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
