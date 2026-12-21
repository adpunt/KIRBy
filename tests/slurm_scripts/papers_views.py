"""First Papers view builds, one pending prediction task per Slurm job."""
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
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


def _snapshot(queue, root, *, gpu=False, only_task=None):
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
                or not current.runnable_units(row, stage, queue.MEM_MB // 1024, 'reps')):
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


def _requests(queue, root, n, *, gpu=False):
    current, settings, pending = _snapshot(queue, root)
    from experiments.papers.resources import first_cuda_views

    available, reserved = _available(queue, current, settings, pending, queue.my_jobs(strict=True))
    limit = len(available) - reserved
    eligible = [task for task in available if not gpu or first_cuda_views(current, settings, task)][:limit]
    if len(eligible) < n:
        raise ValueError(f'{len(eligible)} first builds available for {n} jobs. '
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

    if not usable_seconds(queue.wall_seconds(args.time)):
        raise ValueError(f'The first build needs more than {SETUP_SECONDS} seconds for setup and verification')
    root = args.run
    worker = queue.REPO / 'tests/slurm_scripts/papers_worker.sh'
    if not worker.is_file() or not (queue.REPO / 'setup.sh').is_file():
        raise ValueError('Missing Papers worker or setup script')
    tasks = _requests(queue, root, args.n, gpu=args.gpu)
    options = queue.probe(wall=args.time, gpu=args.gpu, clusters=(args.cluster,))
    best = queue.choose(options).get(args.cluster)
    if not best:
        raise ValueError(f'No verified start on {args.cluster} for {args.time}')
    commands = []
    env = {k: v for k, v in os.environ.items() if not k.startswith(('KIRBY_', 'KW_'))}
    env.update(KIRBY_REPO=str(queue.REPO), KIRBY_PAPERS_RUN=str(root), KW_SLEEP='0')
    if args.gpu:
        env['KIRBY_PAPERS_GPU'] = '1'
    export = ',KIRBY_PAPERS_GPU=1' if args.gpu else ''
    for index, (task, key) in enumerate(tasks):
        name = job_name(root, task)
        job_env = dict(env, KIRBY_VIEW_REQUEST=key)
        flags = queue.shape(args.cluster, best['partition'], args.time, gpu=args.gpu)
        if index:
            flags.append(f'--begin=now+{index * 10}seconds')
        flags.extend([f'--job-name={name}', f'--output={root}/logs/{name}_{args.cluster}_%j.out',
                      f'--export=ALL,KW_SLEEP=0,KIRBY_VIEW_REQUEST={key}{export}', str(worker),
                      *worker_args(root, task)])
        rc, said = queue.run(['sbatch', '--test-only', *flags], env=job_env)
        found = queue.START_RE.search(said) if not rc else None
        if not found:
            raise ValueError(f'No verified start for {task} on {args.cluster}. {said[:240]}')
        start = datetime.fromisoformat(found.group(1))
        print(f'{task} | {name} | {args.cluster} {best["partition"]} | '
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
            if tasks != _requests(queue, args.run, args.n, gpu=args.gpu):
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


def check_on_allocation(args, queue, expected):
    """Do not convert a delayed first build into an unreviewed retry."""
    if len(args) < 4 or args != worker_args(Path(args[1]), args[3]):
        raise ValueError('Unexpected arguments for a first view build')
    root, task = Path(args[1]), args[3]
    if root.is_absolute() and root == root.resolve() and expected:
        current, settings, pending = _snapshot(
            queue, root, gpu=os.environ.get('KIRBY_PAPERS_GPU') == '1', only_task=task)
        from experiments.papers.resources import check_view_dependencies, view_candidates

        if pending.get(task) == expected and task in view_candidates(current, settings, [task], set()):
            check_view_dependencies(root, settings, task)
            return
    raise ValueError(f'Check the plan and prior attempts for {task}. No work claimed.')


if __name__ == '__main__':
    import queue_ledgers

    check_on_allocation(sys.argv[1:], queue_ledgers, os.environ.get('KIRBY_VIEW_REQUEST'))
