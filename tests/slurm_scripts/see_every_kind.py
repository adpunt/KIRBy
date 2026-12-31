#!/usr/bin/env python3
"""Check normal ledger units in an interactive Slurm session.

    python tests/slurm_scripts/see_every_kind.py screen
    python tests/slurm_scripts/see_every_kind.py reps --run FOLDER
    python tests/slurm_scripts/see_every_kind.py searches --run FOLDER
    python tests/slurm_scripts/see_every_kind.py paper2 --run FOLDER --dataset TASK
    python tests/slurm_scripts/see_every_kind.py reps --local --run FOLDER --dataset TASK --box 3

Papers checks need an isolated worker-smoke or Paper 3 smoke run. Without
--dataset the requested step covers the whole isolated plan. Paper 2 includes
the meta-learner. Paper 3 includes comparisons when checking the whole plan.
The comparisons command runs only the comparisons planned for Paper 3.
Searches include every planned fold. The run settings control which steps
are open. No command here opens folds 1 to 4 of the noise grid.

The worker times each unit. A timeout uses an attempt. Only FINISHED passes.
The JSONL reports are a history. Each invocation checks the ledger again.
"""
import argparse
from collections import Counter
import json
import math
import os
import socket
import subprocess
import sys
import time
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / 'tests'
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
DONE_WORDS = ('ok', 'skipped')


def pointer(name):
    return Path((TESTS / 'results' / name).read_text().strip())


def rows_of(run):
    return json.loads((Path(run) / 'ledger.json').read_text())['rows']


def screen_kinds(rows):
    """[(kind, dataset, step, unit, status)], one unit per kind with work left.
    A unit already running is preferred, because another job is already showing that kind."""
    kinds = {}
    for name, row in rows.items():
        for stage in row['stages']:
            for key, u in stage['units'].items():
                if u['status'] in DONE_WORDS:
                    continue
                parts = key.split('__')
                kind = f"{name} {stage['name']} {' '.join(parts[:2]) if len(parts) > 1 else key}"
                have = kinds.get(kind)
                if have is None or (u['status'] == 'running' and have[4] != 'running'):
                    kinds[kind] = (kind, name, stage['name'], key, u['status'])
    # Builds before evaluates before summaries: each needs the one before.
    order = {'build': 0, 'evaluate': 1, 'summarise': 2}
    return sorted(kinds.values(), key=lambda k: (order.get(k[2], 3), k[1], k[0]))


def unit_of(run, dataset, stage, unit):
    for s in rows_of(run)[dataset]['stages']:
        if s['name'] == stage:
            return s['units'].get(unit) or {}
    return {}


def last_lines(log, n=3):
    if not log:
        return ''
    try:
        with Path(log).open('rb') as stream:
            stream.seek(max(0, stream.seek(0, 2) - 16384))
            return ' / '.join(stream.read().decode(errors='replace').splitlines()[-n:])
    except OSError:
        return ''


def screen_unit_waits(run, dataset, stage, unit):
    """True when a unit this one needs has not finished. Naming a unit by hand skips that
    check in the worker, so without this an evaluate runs before its build and fails."""
    from experiments.screen.ledger import ScreenLedger
    L = ScreenLedger(run)
    L.load()
    row = L.row(dataset)
    if unit == 'summary':        # lists no dependencies: the job loop holds it until the rest closes
        return any(u['status'] not in DONE_WORDS for s in row['stages'] if s['name'] != stage
                   for u in s['units'].values())
    return L.deps_state(row, L.stage_of(row, stage), unit) != 'ok'


def papers_ledger(root):
    """Check the run and its cache paths before starting any worker."""
    from experiments.papers import ledger, plan

    if root is None:
        raise ValueError('Supply --run for an isolated Papers smoke check')
    root = root.expanduser().resolve(strict=True)
    pointer = ledger.CURRENT_PAPERS_FILE
    if pointer.exists():
        current = pointer.read_text().strip()
        if current and ledger.resolve_run(current).expanduser().resolve() == root:
            raise ValueError('CURRENT_PAPERS names the live run')
    if any((root / f).is_symlink() for f in ('ledger.json', ledger.SETTINGS_NAME, 'logs')):
        raise ValueError('An isolated run needs its own ledger, settings and logs')
    settings = ledger.read_settings(root)
    if not any(settings.get(k) is True for k in ('worker_smoke', 'paper3_smoke')):
        raise ValueError('Expected an isolated Papers smoke run')
    cache = Path(settings['cache_dir'])
    for directory in [cache, *(Path(ledger.search_cache(settings, s)) for s in plan.SEARCHES)]:
        if root not in directory.resolve().parents or root not in (directory / 'result_db').resolve().parents:
            raise ValueError('Search results must stay in the isolated run')
    current = ledger.PapersLedger(root)
    state = current.load()
    if state.get('kind') != 'papers' or Path(state['root']).resolve() != root:
        raise ValueError('Wrong ledger for this run')
    return current


def paper_groups(current, args):
    """Keep dependencies in order within a task. Run cross-dataset work last."""
    from experiments.papers import plan

    tasks = current.state['rows']
    if args.what == plan.model_sweep.STEP:
        name, key = plan.model_sweep.check_smoke(current, current.settings())
        if (args.dataset, args.unit) != (name, key):
            raise ValueError('Name the exact --dataset and --unit printed by sweep-smoke')
        return [[[(name, plan.model_sweep.STEP, key)]]]
    if args.dataset and args.dataset not in tasks:
        raise ValueError(f'Unknown prediction task {args.dataset}')
    steps = {'searches': plan.ACTIVE_SEARCH_STEPS, 'comparisons': ('paper3',)}.get(args.what, (args.what,))
    if args.search:
        steps = ('search_' + args.search,)
    groups = []
    for step in steps:
        regular, comparisons = [], []
        for name, task in tasks.items():
            if args.dataset and name != args.dataset:
                continue
            comparison = task['kind'] != 'dataset'
            if args.what == 'comparisons' and not comparison:
                continue
            stage = current.stage_of(task, step)
            if not stage:
                continue
            jobs = [(name, step, k) for k in stage['units'] if not args.unit or k == args.unit]
            if not jobs:
                continue
            if any(not p or p in ('.', '..') or Path(p).name != p for job in jobs for p in job):
                raise ValueError('Invalid task or unit name')
            if not comparison and (name != task['dataset'] or name not in plan.PAPER2_DATASETS):
                raise ValueError('Prediction task outside the Papers run list')
            if comparison:
                comparisons.extend(jobs)
            else:
                # The plan lists s09 after its inputs and definition_agreement after cliff_sets.
                if step == 'paper3' and name in plan.CHECKPOINT:
                    jobs.sort(key=lambda j: current.unit_exp(j[2]) not in plan.PAPER3_FULL_GRID_NOISE)
                regular.append(jobs)
        if regular:
            groups.append(regular)
        if comparisons:
            # The comparison plan puts the benchmark before its representation build.
            groups.append([comparisons])
    if not groups:
        raise ValueError('No units in the requested step for this run')
    return groups


def verify_cached(current, name, step, unit, log):
    """Representations and searches have no result JSON. Check their actual outputs."""
    if step == 'reps':
        st = current.settings(reload=False)
        from experiments.papers.representation_cache import check_complete
        check_complete(st['cache_dir'], name)
        summary = last_lines(log, 1).split()
        if not summary or summary[0] != name or summary[-1] != 'COMPLETE':
            raise ValueError('Missing representation build summary')
        return

    from experiments.papers.worker import verify_search
    verify_search(current.root, name, step, unit, log)


def paper_status(current, name, step, key):
    """Check saved results even when a previous report recorded a success."""
    from experiments.papers import plan
    from experiments.orchestrate import ledger as base

    task = current.row(name)
    stage = current.stage_of(task, step)
    work = stage['units'][key]
    status = work['status']
    detail = work.get('error') or status
    if status == 'ok':
        if work.get('rc') not in (None, 0):
            return 'FAILED', f"Ledger exit code {work['rc']}"
        if step in plan.RESULT_STEPS:
            path = plan.result_file(current.root, step, name, key)
            if path is None or not path.is_file():
                return 'FAILED', f'Missing result {path}'
            from experiments.papers import audit
            data = audit.checked_result(current, name, step, key, report_skipped=True)
            if data.get('skipped') or data.get('result_status') == 'skipped':
                return 'SKIPPED', str(data.get('reason') or 'Skipped result')
        else:
            verify_cached(current, name, step, key, work.get('log'))
        return 'FINISHED', 'Verified saved output'
    if status == 'running':
        return 'RUNNING', f"Job {work.get('job')}"
    if status == 'skipped':
        return 'SKIPPED', detail
    if status == 'failed':
        if work.get('rc') == 124:
            from experiments.papers.smoke_retry import timeout_log
            try:
                timeout_log(current.root, name, step, key, work)
            except (OSError, ValueError) as exc:
                return 'FAILED', f'Exit code 124 without a verified timeout. {exc}. {detail}'
            return 'TIMEOUT', detail
        return 'FAILED', detail
    if status != 'pending':
        return 'HELD', detail
    if step == plan.model_sweep.STEP:
        from experiments.papers import resources
        current.worker_device = resources.allocation(os.environ)
    why = current.hold_reason(task, stage) or current.unit_hold_reason(task, stage, key)
    if why:
        return 'HELD', why
    for dep, prior in stage.get('after', []):
        previous = current.stage_of(current.row(dep), prior)
        if not previous or previous['status'] != 'done':
            return 'WAITING', f'Needs {dep} {prior}'
    if current.deps_state(task, stage, key) != 'ok':
        return 'WAITING', 'Needs earlier units'
    if not current.runnable_units(task, stage, base.this_mem_gb(), key):
        return 'WAITING', 'Check representations, search folds and memory'
    return 'READY', ''


def worker_call(run, worker, job, seconds, log, *, expected_retry=None):
    name, step, key = job
    cmd = [sys.executable, '-u', str(worker), '--run', str(run), '--dataset', name,
           '--stage', step, '--unit', key, '--no-sync', '--max-units', '1',
           '--unit-timeout', str(seconds)]
    if expected_retry is not None:
        cmd.extend(['--expected-smoke-retry', expected_retry])
    env = dict(os.environ, KIRBY_LEDGER_MANAGED='1')
    if worker.parent.name == 'papers':
        env['KIRBY_PAPERS_RUN'] = str(run)
        env.pop('KIRBY_RUN', None)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        return subprocess.run(cmd, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode


def check_paper_unit(run, job, seconds, *, retry_timeout=False, expected_retry=None, activity=None):
    from experiments.orchestrate.runner import log_path

    worker = TESTS / 'experiments/papers/worker.py'
    name, step, key = job
    output = log_path(run, name, step, key)
    log = output.parent / 'see_every_kind' / output.name
    if activity is None:
        activity = {}
    activity['worker_called'] = False
    try:
        current = papers_ledger(run)
        word, detail = paper_status(current, *job)
        activity['previous'] = word
        options = {}
        if retry_timeout:
            if __package__:
                from . import papers_smoke
            else:
                import papers_smoke
            required, attempt = papers_smoke.prepare(run, *job, seconds, papers_smoke.base.this_mem_gb(),
                                                     retry_timeout=True)
            if expected_retry is not None:
                papers_smoke.smoke_retry.check(expected_retry, attempt)
            options['expected_retry'] = attempt
            remaining = papers_smoke.remaining_wall_s()
            if remaining is None or remaining <= required:
                raise ValueError(f'Cannot verify more than {required:g} seconds remaining')
            word = 'READY'
        elif expected_retry is not None:
            from experiments.papers import smoke_retry
            if word != 'TIMEOUT' or not smoke_retry.early_check(*job):
                raise ValueError(f'Expected a timed-out experiment check. Found {word}')
            options['expected_retry'] = expected_retry
            word = 'READY'
        if word == 'READY':
            previous = current.stage_of(current.row(name), step)['units'][key]['attempts']
            activity['worker_called'] = True
            rc = worker_call(run, worker, job, seconds, log, **options)
            current = papers_ledger(run)
            word, detail = paper_status(current, *job)
            attempts = current.stage_of(current.row(name), step)['units'][key]['attempts']
            if 'expected_retry' in options and attempts <= previous:
                word = 'FAILED'
                detail = f'No new retry attempt recorded. Worker exit {rc}. {last_lines(log, 2)}'
            elif rc and word not in ('FAILED', 'TIMEOUT'):
                word, detail = 'FAILED', f'Worker exit {rc}. {last_lines(log, 2)}'
            elif word == 'READY':
                word, detail = 'WAITING', last_lines(log, 2) or 'Worker did not start the unit'
    except Exception as exc:
        word, detail = 'FAILED', f'{type(exc).__name__} {exc}'
    return word, f'{detail}  log {output}  worker log {log}'


def check_label(word, activity):
    """Tell a new attempt from a previous outcome read in this session."""
    if not activity.get('worker_called') and activity.get('previous') == word:
        if word == 'TIMEOUT':
            return 'PREVIOUS TIMEOUT'
        if word == 'FINISHED':
            return 'VERIFIED SAVED RESULT'
    return word


def cmd_papers(args):
    if os.environ.get('KW_RUNNER_CMD'):
        raise ValueError('Unset KW_RUNNER_CMD for a worker smoke check')
    current = papers_ledger(args.run)
    run = current.root
    groups = paper_groups(current, args)
    report = run / f'seen_{args.what}.jsonl'
    counts = Counter()
    lock = Lock()

    def check_task(jobs):
        for job in jobs:
            kind = ' '.join(job)
            print(f'Start {kind}', flush=True)
            start = time.monotonic()
            activity = {}
            word, detail = check_paper_unit(run, job, args.seconds, retry_timeout=args.retry_timeout,
                                            expected_retry=args.expected_retry, activity=activity)
            record = dict(kind=kind, word=word, detail=detail, host=socket.gethostname(),
                          time=time.ctime(), seconds=time.monotonic() - start, **activity)
            print(f'{check_label(word, activity)} {kind}  {detail}', flush=True)
            with lock, report.open('a') as stream:
                stream.write(json.dumps(record) + '\n')
                counts[word] += 1

    with ThreadPoolExecutor(args.parallel) as workers:
        for group in groups:
            list(workers.map(check_task, group))
    print(', '.join(f'{n} {word}' for word, n in sorted(counts.items())))
    print(f'Report {report}')
    return int(not counts or set(counts) != {'FINISHED'})


def cmd_screen(args):
    run = pointer('CURRENT_SCREEN')
    worker = TESTS / 'experiments/screen/worker.py'
    jobs = screen_kinds(rows_of(run))
    report = run / 'seen_running.jsonl'
    counts = Counter()

    def check(item):
        kind, name, step, key, _ = item
        log = run / 'logs' / 'see_every_kind' / (kind.replace(' ', '__') + '.log')
        try:
            work = unit_of(run, name, step, key)
            if work['status'] == 'pending':
                if screen_unit_waits(run, name, step, key):
                    return 'WAITING', f'{key} needs earlier work'
                rc = worker_call(run, worker, (name, step, key), args.seconds, log)
                if rc:
                    return 'FAILED', f'Worker exit {rc}, log {log}'
                work = unit_of(run, name, step, key)
            if work.get('rc') == 124:
                return 'TIMEOUT', f'log {log}'
            status = {'ok': 'FINISHED', 'running': 'RUNNING', 'skipped': 'SKIPPED',
                      'failed': 'FAILED'}.get(work['status'], 'WAITING')
            return status, f"{work.get('error') or work.get('job') or ''}  log {work.get('log') or log}"
        except Exception as exc:
            return 'FAILED', f'{exc}  log {log}'

    with ThreadPoolExecutor(args.parallel) as workers:
        for item, (word, detail) in zip(jobs, workers.map(check, jobs)):
            print(f'{word} {item[0]}  {detail}', flush=True)
            counts[word] += 1
            with report.open('a') as stream:
                stream.write(json.dumps(dict(kind=item[0], word=word, detail=detail,
                                             host=socket.gethostname(), time=time.ctime())) + '\n')
    print(f'Report {report}')
    return int(bool(set(counts) - {'FINISHED'}))


def main(argv=None, *, expected_retry=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=('screen', 'reps', 'model_sweep', 'searches', 'paper2', 'paper3',
                                     'comparisons', 'pretraining', 'pretraining_searches', 'full_check', 'reduced_check'))
    ap.add_argument('--run', type=Path, help='isolated Papers run folder')
    ap.add_argument('--dataset', help='one prediction task or comparison name in the ledger')
    ap.add_argument('--unit', help='one planned Papers unit')
    ap.add_argument('--search', choices=('pruned', 'fast', 'reps_excluded'),
                    help='limit searches to one search')
    ap.add_argument('--retry-timeout', action='store_true',
                    help='retry one timed-out search in an isolated Slurm session')
    duration = ap.add_mutually_exclusive_group()
    duration.add_argument('--box', type=float, help='minutes per unit')
    duration.add_argument('--unit-timeout', type=float, help='seconds per unit')
    ap.add_argument('--local', action='store_true',
                    help='one Papers task at a time on the Mac in an isolated run')
    ap.add_argument('--parallel', type=int, help='simultaneous tasks, 1 for Papers and 4 for Screen')
    args = ap.parse_args(argv)
    if expected_retry is not None and not args.retry_timeout:
        ap.error('An expected search attempt requires --retry-timeout')
    args.expected_retry = expected_retry
    if args.parallel is None:
        args.parallel = 4 if args.what == 'screen' else 1
    if args.box is None:
        args.box = 3 if args.local else 10
    args.seconds = args.box * 60 if args.unit_timeout is None else args.unit_timeout
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.parallel <= 0:
        ap.error('Supply a positive time limit and number of simultaneous tasks')
    if args.what == 'screen':
        if args.run or args.dataset or args.unit or args.search:
            ap.error('Screen uses CURRENT_SCREEN and checks every remaining kind')
    elif not args.run:
        ap.error('Papers checks require --run pointing to an isolated smoke run')
    if args.search and args.what != 'searches':
        ap.error('--search applies to searches only. Paper 2 and Paper 3 read experiments_search.')
    if args.retry_timeout and (args.what != 'searches' or not args.search or not args.dataset
                               or not args.unit or args.unit_timeout is None or args.local):
        ap.error('--retry-timeout requires searches, --search, --dataset, --unit and '
                 '--unit-timeout in an allocated Slurm session')
    if args.local:
        if sys.platform != 'darwin' or os.environ.get('SLURM_JOB_ID') or args.what == 'screen':
            ap.error('--local is for an isolated Papers check on the Mac')
        if args.parallel != 1 or not args.dataset:
            ap.error('Choose one --dataset for a local check with --parallel 1')
        if not args.run.resolve().is_relative_to(Path('/Volumes/seagate').resolve()):
            ap.error('Choose a local smoke run under /Volumes/seagate')
    elif not os.environ.get('SLURM_JOB_ID'):
        ap.error('Start an interactive Slurm session before checking units')
    try:
        return cmd_screen(args) if args.what == 'screen' else cmd_papers(args)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        ap.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
