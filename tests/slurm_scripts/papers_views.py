"""First Papers view builds, one pending prediction task per Slurm job."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys

# setup.sh clears PYTHONPATH in the server environment. Both the command
# line and the allocated worker need tests/ before the first Papers import.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def worker_args(root, task):
    return ['--run', str(root), '--dataset', task, '--stage', 'reps', '--unit', 'reps',
            '--max-units', '1', '--no-sync']


def job_name(root, task):
    from experiments.papers.resources import view_job_name
    return view_job_name(root, task)


def _private(path):
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
        raise ValueError(f'Linked worker output at {path}')


def _snapshot(queue, root, *, gpu=False, only_task=None, mem_gb=None):
    """Read the current plan and all holds without reclaiming earlier attempts."""
    current = queue.papers_available(root, view_snapshot=True)
    from experiments.papers import ledger, plan, representation_cache as views, resources

    settings = current.settings()
    cache = root / 'cache'
    reps = cache / 'rep_cache'
    if (Path(current.state.get('root') or '').resolve() != root
            or Path(settings['cache_dir']) != cache or not reps.is_dir()
            or not (root / 'logs').is_dir() or settings.get('aug_conditions') != ['none']):
        raise ValueError('Expected a named Papers run with private view and log directories')
    for path in (current.path, current.events, current.lock_path, current.md, root / 'logs',
                 root / ledger.SETTINGS_NAME, cache, reps):
        _private(path)
    shared = settings.get('shared_cache')
    if shared and (root.is_relative_to(Path(shared).resolve())
                   or Path(shared).resolve().is_relative_to(root)):
        raise ValueError('The new run and shared cache must be separate')
    ledger.check_extension_caches(settings)
    for search in plan.SEARCHES:
        link = Path(ledger.search_cache(settings, search)) / 'rep_cache'
        if not link.is_dir() or link.resolve() != reps:
            raise ValueError(f'Check the view directory at {link}')
    pending = {}
    if mem_gb is None:
        mem_gb = queue.MEM_MB // 1024
    rows = current.state['rows']
    for task in sorted(rows, key=lambda k: (rows[k]['priority'], k)):
        if only_task is not None and task != only_task:
            continue
        row = rows[task]
        if row['kind'] != 'dataset' or row.get('claim') is not None:
            continue
        stage = current.stage_of(row, 'reps')
        if (not views.first_build_pending(stage)
                or current.step_hold(row, stage)
                or not current.runnable_units(row, stage, mem_gb, 'reps')):
            continue
        if gpu and not resources.first_cuda_views(current, settings, task):
            continue
        dest = reps / views.folder_name(task)
        for path in (dest, dest / '_identity.json', dest / '.build.lock',
                     root / 'logs' / f'{task}__reps__reps.log'):
            _private(path)
        # Named workers repeat this check for their own task on allocation.
        if only_task is None and not resources.view_files_ready(settings, task):
            continue
        pending[task] = views.first_build_request(root, settings, task)
    if settings != current.settings():
        raise ValueError('Settings changed during the check')
    return current, settings, pending


def _available(queue, current, settings, pending, jobs):
    """Leave enough distinct work for the general ARC workers already waiting."""
    from experiments.papers import resources, worker_queue

    queued = {job['name'] for job in jobs}
    candidates = resources.view_candidates(current, settings, pending, queued)
    available = [task for task in pending if task in candidates]
    workers = {job: wall for job, wall in worker_queue.pending(current.root, jobs).items()
               if worker_queue.usable_seconds(wall)}
    if not workers or not available:
        return available, 0
    # First builds on a fresh allocation have no measured wall requirement.
    # Count other units only when a distinct waiting worker can fit each one.
    other = [current.required_wall(row, step['name'], key)
             for row, step, key in queue.papers_candidates(current, settings, jobs)
             if step['name'] != 'reps' or row['dataset'] not in candidates]
    covered = len(other) - len(worker_queue.unmatched(other, workers))
    return available, min(len(available), len(workers) - covered)


def _requests(queue, root, n, *, gpu=False, named=None):
    current, settings, pending = _snapshot(queue, root, mem_gb=named.memory if named else None)
    from experiments.papers.resources import first_cuda_views

    available, reserved = _available(queue, current, settings, pending, queue.my_jobs(strict=True))
    limit = len(available) - reserved
    eligible = [task for task in available if (not named or task == named.dataset)
                and (not gpu or first_cuda_views(current, settings, task))][:limit]
    if len(eligible) < n:
        prefix = f'{named.dataset} | ' if named else ''
        raise ValueError(f'{prefix}{len(eligible)} first builds available for {n} jobs. '
                         f'{len(pending) - len(available)} already queued or waiting for shared views. '
                         f'{reserved} builds needed by waiting ARC workers.')
    return [(task, pending[task]) for task in eligible[:n]]


def report(queue, root, jobs):
    """Report the current options without reserving a job or moving a priority."""
    current, settings, pending = _snapshot(queue, root)
    from experiments.papers import representation_cache as views, resources

    queued = {job['name'] for job in jobs}
    reserved = sum(job_name(root, task) in queued for task in pending)
    available, general = _available(queue, current, settings, pending, jobs)
    limit = len(available) - general
    missing = {task: resources.first_cuda_views(current, settings, task) for task in available}
    optional = [task for task in available if missing[task]][:limit]
    print(f'First view builds | {limit} available on ARC CPU | '
          f'{reserved} already queued | '
          f'{len(optional)} of the available builds can use HTC GPU')
    waiting = len(pending) - reserved - len(available)
    if waiting:
        print(f'{waiting} prediction tasks waiting for shared views')
    if general:
        print(f'{general} first builds needed by waiting ARC workers')
    for task in optional:
        folder = Path(settings['cache_dir']) / 'rep_cache' / views.folder_name(task)
        builds = [name for name in missing[task] if not (folder / f'{name}.npy').is_file()]
        rebuilds = [name for name in missing[task] if name not in builds]
        if builds:
            print(f'{task} | missing GPU-capable views | {", ".join(builds)}')
        if rebuilds:
            print(f'{task} | GPU-capable views requiring private builds | {", ".join(rebuilds)}')
    print('The worker verifies the order and values before reuse. '
          'Check older antibody links on an allocated CPU with check_antibody_views.py.')


def _checked_commands(queue, args):
    from experiments.papers.worker_queue import SETUP_SECONDS, usable_seconds

    usable = usable_seconds(queue.wall_seconds(args.time))
    if not usable:
        raise ValueError(f'The first build needs more than {SETUP_SECONDS} seconds for setup and verification')
    root = args.run
    worker = queue.REPO / 'tests/slurm_scripts/papers_worker.sh'
    if not worker.is_file() or not (queue.REPO / 'setup.sh').is_file():
        raise ValueError('Missing Papers worker or setup script')
    named = getattr(args, 'named', None)
    if named and (named.sleep or 0) + (named.unit_timeout or 0) >= usable:
        raise ValueError('The worker delay and timeout do not fit after setup and verification')
    tasks = _requests(queue, root, args.n, gpu=args.gpu, named=named)
    if named:
        # The separate launcher already supplies the chosen partition,
        # memory and wall. Test the exact request below before reserving.
        partition = named.partition or '(default partition)'
        base = named.flags
    else:
        options = queue.probe(wall=args.time, gpu=args.gpu, clusters=(args.cluster,))
        best = queue.choose(options).get(args.cluster)
        if not best:
            raise ValueError(f'No verified start on {args.cluster} for {args.time}')
        partition = best['partition']
        base = queue.shape(args.cluster, partition, args.time, gpu=args.gpu)
    commands = []
    env = {k: v for k, v in os.environ.items() if not k.startswith(('KIRBY_', 'KW_'))}
    env.update(KIRBY_REPO=str(queue.REPO), KIRBY_PAPERS_RUN=str(root), KW_SLEEP='0')
    if args.gpu:
        env['KIRBY_PAPERS_GPU'] = '1'
    export = ',KIRBY_PAPERS_GPU=1' if args.gpu else ''
    for index, (task, key) in enumerate(tasks):
        name = job_name(root, task)
        job_env = dict(env, KIRBY_VIEW_REQUEST=key)
        flags = list(base)
        if index:
            flags.append(f'--begin=now+{index * 10}seconds')
        flags.append(f'--job-name={name}')
        if not named or not named.output:
            flags.append(f'--output={root}/logs/{name}_{args.cluster}_%j.out')
        flags.extend([f'--export=ALL,KW_SLEEP=0,KIRBY_VIEW_REQUEST={key}{export}', str(worker),
                      *worker_args(root, task)])
        if named:
            flags.extend(named.extra)
        rc, said = queue.run(['sbatch', '--test-only', *flags], env=job_env)
        found = queue.START_RE.search(said) if not rc else None
        if not found:
            raise ValueError(f'No verified start for {task} on {args.cluster}. {said[:240]}')
        start = datetime.fromisoformat(found.group(1))
        print(f'{task} | {name} | {args.cluster} {partition} | '
              f'{args.time} wall | estimated start {start}')
        commands.append((['sbatch', '--parsable', *flags], job_env, task))
    return tasks, commands


def submit(args, queue):
    # Probes can take a long time. Workers can claim work until the final
    # comparison of the requested tasks, after all probes have finished.
    sent = 0
    try:
        tasks, commands = _checked_commands(queue, args)
        # A repeated count alone could select the next tasks after the
        # first batch enters the queue. Bind an optional preview to both
        # the requested builds and the exact checked Slurm arguments.
        preview = hashlib.sha256(json.dumps(
            [tasks, [cmd for cmd, _, _ in commands]]).encode()).hexdigest()[:16]
        if getattr(args, 'preview_id', None) is not None and args.preview_id != preview:
            raise ValueError('The tasks, views or job requests differ from the preview. Check both queues.')
        from experiments.papers.resources import view_reservations, worker_submissions
        batch = nullcontext(True) if args.dry_run else worker_submissions(args.run)
        lock = nullcontext(True) if args.dry_run else view_reservations(args.run, submitting=True)
        with batch as free, lock as acquired:
            if not free:
                raise ValueError('Another batch is being submitted for this run')
            if not acquired:
                raise ValueError('Another worker or submission is checking the view builds. '
                                 'Check the queue again.')
            if tasks != _requests(queue, args.run, args.n, gpu=args.gpu,
                                  named=getattr(args, 'named', None)):
                raise ValueError('Pending tasks changed while checking start times')
            if args.dry_run:
                for cmd, _, _ in commands:
                    print(shlex.join(cmd))
                print('Preview only. Nothing submitted.')
                print('After the server checks pass, submit only these builds with')
                print(shlex.join(['python3', 'tests/slurm_scripts/queue_ledgers.py',
                                  'submit', str(args.n), '--papers-only', '--run', str(args.run),
                                  '--step', 'reps', *(['--gpu'] if args.gpu else []),
                                  '--time', args.time, '--preview-id', preview]))
                return
            for index, (cmd, env, task) in enumerate(commands):
                label = f'{task} ({job_name(args.run, task)})'
                rc, said = queue.submit_worker(cmd, env=env, label=label, confirmed=sent)
                if rc:
                    sys.exit(f'After {index} submissions Slurm rejected {task}. {said}')
                sent += 1
                print(f'Submitted {said} | {task} | {args.run}', flush=True)
    except (ImportError, OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        if sent:
            sys.exit(f'Error after {sent} confirmed submissions. Check the queue. {exc}')
        sys.exit(f'Cannot verify the first view builds. {exc}. Nothing submitted.')


def _named_worker(queue, argv):
    """Canonicalise the launcher's worker options, including worker.py abbreviations."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run', type=queue.named_run, default=os.environ.get('KIRBY_PAPERS_RUN') or None)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--stage', choices=['reps'])
    parser.add_argument('--unit', choices=['reps'])
    parser.add_argument('--max-units', type=int, default=1)
    parser.add_argument('--no-sync', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--require-paper3-smoke', action='store_true')
    for option in ('--sleep', '--mem-gb', '--unit-timeout'):
        parser.add_argument(option, type=float)
    worker = parser.parse_args(argv)
    if (not worker.dataset or worker.max_units < 1 or worker.require_paper3_smoke
            or worker.dry_run):
        parser.error('Expected one first GPU build. Use DRY=1 to preview the launcher.')
    worker.extra = []
    for option in ('sleep', 'mem_gb', 'unit_timeout'):
        value = getattr(worker, option)
        if value is not None:
            if not math.isfinite(value) or value < 0 or (value == 0 and option != 'sleep'):
                parser.error(f'Invalid --{option.replace("_", "-")}')
            worker.extra.append(f'--{option.replace("_", "-")}={value}')
    return worker


def _launcher_time(value):
    """Convert Slurm's minutes, minutes:seconds and days-hours forms for the setup check."""
    days, sep, clock = value.rpartition('-')
    parts = clock.split(':')
    if len(parts) > 3 or not all(p.isdigit() for p in parts):
        return value  # wall_seconds rejects malformed values
    if not sep and len(parts) < 3:
        parts.insert(0, '0')
    hours, minutes, seconds = map(int, parts + ['0'] * (3 - len(parts)))
    return f'{days}{sep}{hours + minutes // 60:02d}:{minutes % 60:02d}:{seconds:02d}'


def submit_named_gpu(queue, argv):
    """The launcher has already added the HTC exclusion and resource defaults."""
    split = argv.index('--')
    worker = _named_worker(queue, argv[:split])
    flags = argv[split + 1:]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('-p', '--partition')
    parser.add_argument('-t', '--time', required=True)
    parser.add_argument('-o', '--output')
    memory_options = parser.add_mutually_exclusive_group()
    memory_options.add_argument('--mem')
    memory_options.add_argument('--mem-per-cpu')
    memory_options.add_argument('--mem-per-gpu')
    parser.add_argument('-c', '--cpus-per-task', type=int, default=1)
    shape, _ = parser.parse_known_args(flags)
    memory = queue.mem_mb((shape.mem or shape.mem_per_cpu or shape.mem_per_gpu or '').upper())
    if memory is None or shape.cpus_per_task <= 0:
        parser.error('Check the requested memory and CPU count')
    if memory and shape.mem_per_cpu:
        memory *= shape.cpus_per_task
    if memory and worker.mem_gb and worker.mem_gb > memory / 1024:
        parser.error('The worker memory exceeds the Slurm request')
    worker.memory = worker.mem_gb or (memory / 1024 if memory else None)
    worker.partition, worker.output, worker.flags = shape.partition, shape.output, flags
    try:
        root = queue._papers_root(worker.run)
    except (OSError, ValueError) as exc:
        sys.exit(f'Cannot find the Papers run. {exc}. Nothing submitted.')
    submit(argparse.Namespace(run=root, named=worker, cluster='htc', gpu=True,
                              n=1, time=_launcher_time(shape.time), dry_run=False), queue)


def check_on_allocation(args, queue, expected):
    """Do not convert a delayed first build into an unreviewed retry."""
    gpu = os.environ.get('KIRBY_PAPERS_GPU') == '1'
    canonical = worker_args(Path(args[1]), args[3]) if len(args) >= 4 else []
    memory = None
    if gpu and len(args) > len(canonical):
        worker = _named_worker(queue, args)
        canonical.extend(worker.extra)
        memory = worker.mem_gb
    if not canonical or args != canonical:
        raise ValueError('Unexpected arguments for a first view build')
    root, task = Path(args[1]), args[3]
    if root.is_absolute() and root == root.resolve() and expected:
        if gpu:
            from experiments.orchestrate.ledger import this_mem_gb
            granted = this_mem_gb()
            if granted and memory and memory > granted:
                raise ValueError('The worker memory exceeds the allocation. No work claimed.')
            memory = memory or granted
        current, settings, pending = _snapshot(
            queue, root, gpu=gpu, only_task=task, mem_gb=memory)
        from experiments.papers.resources import check_view_dependencies, view_candidates

        if pending.get(task) == expected and task in view_candidates(current, settings, [task], set()):
            check_view_dependencies(root, settings, task)
            return
    raise ValueError(f'Check the plan and prior attempts for {task}. No work claimed.')


if __name__ == '__main__':
    import queue_ledgers

    check_on_allocation(sys.argv[1:], queue_ledgers, os.environ.get('KIRBY_VIEW_REQUEST'))
