"""One isolated Papers worker check. Preflight never claims a unit or writes a report."""
import argparse
import math
import os
from pathlib import Path

if __package__:
    from . import see_every_kind as checks
else:
    import see_every_kind as checks

from experiments.orchestrate import ledger as base, runner
from experiments.papers import audit, ledger, plan, representation_cache, search_start, smoke_retry
from experiments.worker import remaining_wall_s


def _command(step):
    if step == plan.model_sweep.STEP:
        return [step]
    if step in plan.ACTIVE_SEARCH_STEPS:
        return ['searches', '--search', step.removeprefix('search_')]
    if step in ('reps', *plan.COMPARISON_STEPS):
        return [step]
    raise ValueError(f'Unsupported worker check {step}')


def _isolated(root, dataset, step, unit):
    current = checks.papers_ledger(Path(root))
    # Snapshot never asks Slurm to decide whether another unit can be reclaimed.
    view = audit.Snapshot(current.root)
    view.state = current.state
    settings = view.settings()
    if (settings.get('worker_smoke') is not True or settings.get('paper3_smoke', False) is not False
            or type(settings.get('n_outer_folds')) is not int or settings['n_outer_folds'] != 5
            or settings.get('aug_conditions') != ['none']
            or not isinstance(settings.get('future_work'), list)
            or search_start.missing_settings(view, settings, (step,))
            or any(type(settings['open'][s]) is not bool for s in plan.GATED_STEPS
                   if s in settings['open'])):
        raise ValueError('Expected current worker-smoke settings with all 5 outer folds')
    root = view.root
    cache = Path(settings['cache_dir'])
    reps = cache / 'rep_cache'
    views = reps if step == plan.model_sweep.STEP else reps / representation_cache.folder_name(dataset)
    if (not cache.is_absolute() or cache.resolve() != root / 'cache'
            or not reps.is_dir() or reps.is_symlink() or views.is_symlink()
            or (views / '_identity.json').is_symlink()):
        raise ValueError('Expected the isolated representation cache')
    ledger.check_cache(cache, settings.get('shared_cache'))
    ledger.check_extension_caches(settings)
    for search in plan.SEARCHES:
        why = ledger.search_settings_hold(settings, search)
        if why:
            raise ValueError(why)
        folder = Path(ledger.search_cache(settings, search))
        if not (folder / 'rep_cache').is_dir():
            raise ValueError(f'Missing representation link for {search}')
    log = runner.log_path(root, dataset, step, unit)
    paths = (view.events, view.lock_path, view.md, root / f'seen_{_command(step)[0]}.jsonl',
             log, log.parent / 'see_every_kind', log.parent / 'see_every_kind' / log.name)
    for path in paths:
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError(f'Linked worker output at {path}')
    return view


def require_views(view, dataset):
    word, detail = checks.paper_status(view, dataset, 'reps', 'reps')
    if word != 'FINISHED':
        raise ValueError(f'Representation check {word}. {detail}')


def _check(root, dataset, step, unit, seconds, mem_gb, *, retry_timeout, gpu):
    _command(step)
    if os.environ.get('KW_RUNNER_CMD'):
        raise ValueError('Unset KW_RUNNER_CMD for a worker smoke check')
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
           for x in (seconds, mem_gb)):
        raise ValueError('Specify a positive timeout and memory request')
    sweep = step == plan.model_sweep.STEP
    if sweep:
        if retry_timeout or not dataset.startswith(plan.model_sweep.PREFIX):
            raise ValueError('Expected one isolated check for a named initial model fit')
        expected = {unit}
    elif dataset not in plan.PAPER2_DATASETS:
        raise ValueError(f'Unknown prediction task {dataset}')
    elif step == 'reps':
        expected = {'reps'}
    elif step in plan.COMPARISON_STEPS:
        expected = set(plan.comparison_units(step, dataset, 5))
    elif step == 'search_pruned':
        from experiments.papers import main_augmentation
        expected = set(main_augmentation.keys(ledger.read_settings(root), dataset, range(5)))
    else:
        expected = {plan.SEARCH_UNIT.format(fold=i) for i in range(5)}
    if unit not in expected:
        raise ValueError(f'Unknown unit {dataset} {step} {unit}')
    view = _isolated(root, dataset, step, unit)
    if sweep and plan.model_sweep.check_smoke(view, view.settings(False)) != (dataset, unit):
        raise ValueError('Worker request differs from the isolated sweep fit')
    row = view.row(dataset)
    if sweep:
        from experiments.papers import sweep_resources
        # Only this private snapshot may stand in for a proposed allocation.
        view.worker_device = 'gpu' if gpu else 'cpu'
        sweep_resources.check(view.settings(False), row['dataset'], unit, view.worker_device)
    if ((not sweep and (row['kind'] != 'dataset' or row['dataset'] != dataset)) or row['claim'] is not None
            or any(work['status'] == 'running'
                   for stage in row['stages'] for work in stage['units'].values())):
        raise ValueError(f'Wrong or claimed prediction task {dataset}')
    stages = [s for s in row['stages'] if s['name'] == step]
    if (len(stages) != 1 or stages[0]['units'].keys() != expected
            or stages[0]['status'] not in ('pending', 'running')):
        raise ValueError(f'Expected an open current plan for {dataset} {step}')
    stage = stages[0]
    work = stage['units'][unit]
    attempt = None
    if retry_timeout:
        attempt = smoke_retry.attempt_id(view.root, view.settings(), dataset, step, unit, work)
    elif (work['status'] != 'pending' or type(work['attempts']) is not int or work['attempts']
            or any(work.get(k) is not None for k in ('job', 'started', 'ended', 'rc', 'error'))):
        raise ValueError(f'Expected an unattempted unit. {unit} is {work["status"]}')
    why = view.step_hold(row, stage) or view.unit_hold(row, stage, unit)
    if why:
        raise ValueError(why)
    if not view.runnable_units(row, stage, mem_gb, unit):
        raise ValueError(f'{unit} unavailable for {mem_gb:g} GB')
    peers = ()
    if step == 'reps':
        from experiments.papers import resources
        settings = view.settings()
        # A broken link cannot be rebuilt in place, even on a GPU.
        resources.check_view_files(settings, dataset)
        peers = resources.view_build_peers(view, settings, dataset)
        if gpu and not resources.first_cuda_views(view, settings, dataset):
            raise ValueError('No missing neural views or confirmed private rebuilds eligible for a first GPU check')
    elif not sweep:
        if gpu:
            raise ValueError('GPU checks require a first view build')
        require_views(view, dataset)
    view.unit_timeout = seconds
    return view.required_wall(row, step, unit), attempt, (dataset, *peers)


def preflight(root, dataset, step, unit, seconds, mem_gb, *, retry_timeout=False):
    """Return the worker's minimum wall in seconds, before dispatch overhead."""
    return prepare(root, dataset, step, unit, seconds, mem_gb, retry_timeout=retry_timeout)[0]


def prepare(root, dataset, step, unit, seconds, mem_gb, *, retry_timeout=False):
    """Bind a requested retry to one specific failed attempt and its search inputs."""
    return checked_request(root, dataset, step, unit, seconds, mem_gb, retry_timeout=retry_timeout)[:2]


def checked_request(root, dataset, step, unit, seconds, mem_gb, *, retry_timeout=False, gpu=False):
    """Check the wall, retry and tasks sharing writable views from the same snapshot."""
    try:
        return _check(root, dataset, step, unit, seconds, mem_gb, retry_timeout=retry_timeout, gpu=gpu)
    except (OSError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError,
            ImportError, SystemExit) as exc:
        raise ValueError(f'Cannot verify isolated worker check. {exc}') from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('dataset')
    parser.add_argument('step')
    parser.add_argument('unit')
    parser.add_argument('seconds', type=float)
    parser.add_argument('--retry-timeout', metavar='ATTEMPT', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('An allocated Slurm job is required')
    try:
        required, attempt, _ = checked_request(args.run, args.dataset, args.step, args.unit,
                                               args.seconds, base.this_mem_gb(),
                                               retry_timeout=args.retry_timeout is not None,
                                               gpu=os.environ.get('KIRBY_PAPERS_GPU') == '1')
        smoke_retry.check(args.retry_timeout, attempt)
        remaining = remaining_wall_s()
        if remaining is None or remaining <= required:
            raise ValueError(f'Cannot verify more than {required:g} seconds remaining')
    except ValueError as exc:
        parser.error(str(exc))
    log = runner.log_path(args.run, args.dataset, args.step, args.unit)
    print(f'Unit log {log}\nWorker log {log.parent / "see_every_kind" / log.name}', flush=True)
    argv = [*_command(args.step), '--run', str(args.run), '--dataset', args.dataset,
            '--unit', args.unit, '--unit-timeout', str(args.seconds)]
    if attempt is not None:
        return checks.main([*argv, '--retry-timeout'], expected_retry=attempt)
    return checks.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
