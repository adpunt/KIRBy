"""Choose Papers work from the actual allocation. No model or grid changes."""
import hashlib
import os
from pathlib import Path


# The builders for these views explicitly select CUDA when available. Do not
# assume an external library uses a GPU because a dependency imports torch.
CUDA_VIEWS = frozenset("""
    grover molformer chembert chemberta selformer graphmvp molclr
    reactant_grover reactiont5 cgr_morgan rxnfp
    nt_v2_250m nt_v2_500m mistral_dna grover_dna hyenadna dnabert2
    ablang2 igt5 esmc esmc_cdr esm3 esm3_cdr saprot saprot_cdr
    esm2 esm2_early esm2_concat esm2_layer24 esm2_midlayers esm2_per_cdr
    esm2_cdr esm2_entropy_top20 esm2_llr esm2_mutsite esm2_wt_delta
    abroberta abroberta_cdr antiberty_llr prot_t5 prot_t5_cdr
""".split())


def view_job_name(root, task):
    identity = f'{Path(root).resolve()}\0reps\0{task}'
    return 'kpv_' + hashlib.sha256(identity.encode()).hexdigest()[:12]


def _view_groups(current):
    from experiments.papers.representation_cache import folder_name

    groups = {}
    for task, row in current.state['rows'].items():
        if row['kind'] == 'dataset':
            groups.setdefault(folder_name(task), []).append(task)
    return groups


def _first_task(current, tasks):
    return min(tasks, key=lambda task: (current.row(task)['priority'], task))


def _checks_only(settings, folder, tasks):
    """A linked view can still require a private rebuild after loading."""
    from experiments.papers.representation_cache import check_arrays, required_views

    dest = Path(settings['cache_dir']) / 'rep_cache' / folder
    names = dict.fromkeys(name for task in tasks for name in required_views(task))
    try:
        if dest.is_symlink() or dest.parent.is_symlink() or not dest.is_dir():
            return False
        for path in [dest / '_identity.json', *(dest / f'{name}.npy' for name in names)]:
            if path.is_symlink() or path.stat().st_nlink != 1:
                return False
        return check_arrays(dest, names) is not None
    except (OSError, ValueError, OverflowError, EOFError):
        return False


def _building(current, task, *, worker=False, retry=False):
    """Cover the interval between a claim and start_unit, too."""
    from experiments.orchestrate.ledger import job_alive
    from experiments.papers.ledger import CLOSED

    row = current.row(task)
    stage = current.stage_of(row, 'reps')
    if not stage or stage['status'] in CLOSED:
        return False
    unit = stage['units']['reps']
    claim = row.get('claim')
    if unit['status'] == 'running':
        # Only the submission check can pass a Slurm-confirmed retry here.
        if retry and (not claim or claim['job'] == unit.get('job')):
            return False
        if not worker or not current.unit_runnable(unit):
            return True
    return bool(claim and (not worker or job_alive(claim['job'], claim.get('heartbeat'))))


def view_candidates(current, settings, ready_tasks, queued):
    """Reserve one builder per incomplete folder, keeping each task's own check."""
    ready = set(ready_tasks)
    allowed = set()
    for folder, tasks in _view_groups(current).items():
        if ready.isdisjoint(tasks):
            continue
        reserved = {task for task in tasks if view_job_name(current.root, task) in queued}
        candidates = ready.intersection(tasks) - reserved
        if not candidates:
            continue
        if len(tasks) == 1 or _checks_only(settings, folder, tasks):
            allowed.update(candidates)
        elif not reserved and not any(_building(current, t, retry=t in ready) for t in tasks):
            allowed.add(_first_task(current, candidates))
    return allowed


def missing_cuda_views(settings, task):
    """Only missing views can use a GPU. Comparing even a large cache is CPU work."""
    from experiments.papers.representation_cache import folder_name, required_views

    folder = Path(settings['cache_dir']) / 'rep_cache' / folder_name(task)
    return tuple(name for name in required_views(task)
                 if name in CUDA_VIEWS and not (folder / f'{name}.npy').is_file())


def check_view_dependencies(root, settings, task):
    """Use only missing views. Run controls outside the shared ledger lock."""
    from experiments.papers import check_numbering, check_reaction, representation_cache as views

    folder = Path(settings['cache_dir']) / 'rep_cache' / views.folder_name(task)
    missing = [name for name in views.required_views(task)
               if not (folder / f'{name}.npy').is_file()]
    check_numbering.require_for(missing)
    check_reaction.require_for(missing, root)


def allocation(env, cuda_ready=None):
    """Check Slurm's GPU reservation and the worker environment before any claim."""
    requested = env.get('KIRBY_PAPERS_GPU') == '1'
    if not env.get('SLURM_JOB_ID'):
        if requested:
            raise ValueError('A Papers GPU worker needs a Slurm allocation')
        return None
    # SLURM_JOB_GPUS and SLURM_STEP_GPUS are device IDs. GPU 0 is a device.
    identifiers = any(env.get(k, '').strip().lower() not in
                      ('', '-1', '(null)', 'none', 'n/a', 'nodevfiles')
                      for k in ('SLURM_JOB_GPUS', 'SLURM_STEP_GPUS'))
    count = any(env.get(k, '').rsplit(':', 1)[-1].isdigit()
                and int(env[k].rsplit(':', 1)[-1]) > 0
                for k in ('SLURM_GPUS_ON_NODE', 'SLURM_GPUS', 'SLURM_GPUS_PER_NODE'))
    if not identifiers and not count:
        if requested:
            raise ValueError('Slurm did not confirm a GPU for this Papers job')
        return 'cpu'
    if env.get('SLURM_CLUSTER_NAME') != 'htc':
        raise ValueError('A Papers GPU allocation must be on HTC')
    if cuda_ready is None:
        import torch
        cuda_ready = torch.cuda.is_available
    if not cuda_ready():
        raise ValueError('PyTorch cannot use the allocated GPU')
    return 'gpu'


def start_worker(ledger, env):
    """Keep searches and retries on CPU. A GPU worker takes only view builds."""
    ledger.worker_device = allocation(env)
    if ledger.worker_device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['KIRBY_DNN_DEVICE'] = 'cpu'
    elif ledger.worker_device == 'gpu':
        # Interactive allocations can have a GPU without a submission option.
        env['KIRBY_PAPERS_GPU'] = '1'
    if ledger.worker_device:
        # Direct interactive workers can supply --run without exporting the
        # directory. Use the same cross-cluster listing as a batch worker.
        env['KIRBY_PAPERS_RUN'] = str(ledger.root)
        print(f'Papers worker | {env.get("SLURM_CLUSTER_NAME", "Slurm")} | '
              f'{ledger.worker_device.upper()}', flush=True)


def worker_allows(ledger, row, step, settings, occupied):
    """Called by the worker under the lock. Audits can still inspect every step."""
    if step != 'reps':
        return ledger.worker_device != 'gpu'
    task = row['dataset']
    targeted = bool(os.environ.get('KIRBY_VIEW_REQUEST'))
    # A missing cluster may hold this task's named job. Isolated runs
    # cannot be targeted by production view submissions.
    if (occupied is None and not targeted
            and not settings.get('worker_smoke') and not settings.get('paper3_smoke')):
        return False
    if occupied and not targeted and view_job_name(ledger.root, task) in occupied:
        return False
    if row['kind'] == 'dataset':
        from experiments.papers.representation_cache import folder_name

        folder = folder_name(task)
        tasks = _view_groups(ledger)[folder]
        if len(tasks) > 1 and not _checks_only(settings, folder, tasks):
            # Older named submissions can overlap. Respect their priority
            # without interrupting a named worker that already has a claim.
            if occupied and not (targeted and row.get('claim')):
                reserved = [t for t in tasks if view_job_name(ledger.root, t) in occupied]
                if reserved and (not targeted or task != _first_task(ledger, reserved)):
                    return False
            if any(_building(ledger, t, worker=True) for t in tasks if t != task):
                return False
    if ledger.worker_device == 'gpu':
        return row['kind'] == 'dataset' and bool(missing_cuda_views(settings, task))
    return True
