"""Choose Papers work from the actual allocation. No model or grid changes."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import time


# The builders for these views explicitly select CUDA when available. Do not
# assume an external library uses a GPU because a dependency imports torch.
CUDA_VIEWS = frozenset("""
    grover molformer chembert chemberta selformer graphmvp molclr smited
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
    from experiments.papers.representation_cache import ENTROPY_VIEW, check_arrays, required_views

    dest = Path(settings['cache_dir']) / 'rep_cache' / folder
    names = dict.fromkeys(name for task in tasks for name in required_views(task))
    try:
        if dest.is_symlink() or dest.parent.is_symlink() or not dest.is_dir():
            return False
        arrays = (dest / f'{name}.npy' for name in names if name != ENTROPY_VIEW)
        for path in [dest / '_identity.json', *arrays]:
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


def view_candidates(current, settings, ready_tasks, queued, *, live_jobs=(), holds=None):
    """Reserve one builder per incomplete folder, keeping each task's own check."""
    if holds is None:
        holds = {}
    ready = set(ready_tasks)
    # A worker checking dependencies has a claim but no running unit yet.
    for task in ready_tasks:
        claim = current.row(task).get('claim')
        if claim and tuple(claim['job'].split(':', 2)[:2]) in live_jobs:
            ready.discard(task)
            holds[task] = f"already claimed by {claim['job']}"
    allowed = set()
    for folder, tasks in _view_groups(current).items():
        if ready.isdisjoint(tasks):
            continue
        reserved = {task for task in tasks if view_job_name(current.root, task) in queued}
        for task in ready & reserved:
            holds[task] = 'already has a job for this build'
        candidates = ready.intersection(tasks) - reserved
        if not candidates:
            continue
        if len(tasks) == 1 or _checks_only(settings, folder, tasks):
            allowed.update(candidates)
            continue
        if reserved:
            reason = 'job reserved for ' + ', '.join(sorted(reserved))
        else:
            building = next((t for t in tasks if _building(current, t, retry=t in ready)), None)
            if building:
                reason = f'check the existing claim for {building}'
            else:
                first = _first_task(current, candidates)
                allowed.add(first)
                candidates.remove(first)
                reason = f'{first} is ready to build them'
        for task in candidates:
            holds[task] = f'waiting for shared {folder} views, {reason}'
    return allowed


def missing_cuda_views(settings, task):
    """Use a GPU for missing views and confirmed private builds only."""
    from experiments.papers import antibody_cache, molecular_cache
    from experiments.papers.representation_cache import folder_name, required_views, view_present

    folder = Path(settings['cache_dir']) / 'rep_cache' / folder_name(task)
    names = [name for name in required_views(task) if name in CUDA_VIEWS]
    rebuilds = ()
    if names and settings.get('shared_cache'):
        survey = molecular_cache if task in molecular_cache.SOURCES else antibody_cache
        try:
            rebuilds = survey.missing_survey_copies(settings, task, folder, names)
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            # An obsolete scheduling record cannot justify a GPU or hold a
            # CPU worker. The loader checks the original inputs separately.
            pass
    return tuple(name for name in names if name in rebuilds or not view_present(folder, name))


def view_build_peers(current, settings, task):
    """Which other tasks could write to this folder during an isolated check?"""
    from experiments.papers.representation_cache import folder_name

    folder = folder_name(task)
    tasks = _view_groups(current)[folder]
    if len(tasks) == 1 or _checks_only(settings, folder, tasks):
        return ()
    peers = tuple(t for t in tasks if t != task)
    if any(_building(current, t) for t in peers):
        raise ValueError(f'A worker is already building the shared {folder} views')
    return peers


def first_cuda_views(current, settings, task):
    """A different prediction task cannot turn a shared retry into a first GPU build."""
    from experiments.papers.representation_cache import first_build_pending, folder_name

    if (not first_build_pending(current.stage_of(current.row(task), 'reps'))
            or order_check_hold(settings, task)):
        return ()
    try:
        missing = missing_cuda_views(settings, task)
    except (OSError, ValueError):
        # The view file check reports a damaged cache. Keep other tasks eligible.
        return ()
    if not missing:
        return ()
    for other in _view_groups(current)[folder_name(task)]:
        if other == task:
            continue
        stage = current.stage_of(current.row(other), 'reps')
        if (stage and stage['units']['reps'].get('attempts')
                and set(missing).intersection(missing_cuda_views(settings, other))):
            return ()
    return missing


def order_check_path(settings, task):
    """Keep a check separate from shared arrays and an earlier scheduling hint."""
    return Path(settings['cache_dir']) / 'rep_cache' / f'.{task}.checking-order'


def qm9_build_record(task):
    """Older jobs see an unfinished order check and leave the corrected build alone."""
    from experiments.papers.qm9_structures import SOURCE_SHA256

    return f'{task} QM9 coordinate stereochemistry {SOURCE_SHA256}\n'.encode('ascii')


def retry_build_record(task):
    """Only jobs with the reviewed molecular conversion may claim the retry."""
    if task == 'herg':
        import json
        from experiments.papers.representation_cache import molecular_input

        inputs = json.dumps(molecular_input('herg', 'molclr'), sort_keys=True)
        return f'herg MolCLR {inputs}\n'.encode('ascii')
    if task in ('qm9', 'qm9_mu', 'qm9_alpha'):
        return qm9_build_record(task)
    raise ValueError(f'Unexpected molecular retry for {task}')


def reaction_check_path(settings):
    return Path(settings['cache_dir']) / 'rep_cache' / '.checking-reactions'


def order_check_hold(settings, task):
    """Check unresolved view inputs before reserving a job or spending an attempt."""
    from experiments.papers import representation_cache as views

    folder = views.folder_name(task)
    if folder in ('qm9', 'herg'):
        try:
            views.molecular_input(folder, 'selformer' if folder == 'qm9' else 'molclr')
        except ValueError as exc:
            return str(exc)
    try:
        marker = order_check_path(settings, task)
        status = marker.lstat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        return f'Cannot read the sample order check for {task}. {exc}'
    else:
        if folder in ('qm9', 'herg'):
            expected = retry_build_record(task)
            try:
                if (not marker.is_symlink() and marker.is_file() and status.st_nlink == 1
                        and status.st_size == len(expected) and marker.read_bytes() == expected):
                    return None
            except OSError as exc:
                return f'Cannot verify the order record for {task}. {exc}'
            return (f'Cannot verify the rebuild request for {task} at {marker}. '
                    'Compare the job code with the code that prepared the rebuild. Keep the saved request.')
        return f'Sample order check unfinished or failed for {task}. Repeat the check with --record.'

    # Apply the same restriction before reserving a job and before claiming work.
    # Already verified reaction views need no mapping or RXNFP calculation.
    if task in ('buchwald_hartwig', 'bh_doyle_plates'):
        from experiments.papers.check_reaction import VIEWS
        marker = reaction_check_path(settings)
        try:
            marker.lstat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            return f'Cannot read the reaction check for {task}. {exc}'
        if any(not (marker.parent / task / f'{view}.npy').is_file() for view in VIEWS):
            return (f'Reaction check unfinished or failed for {task}. '
                    'Repeat papers_first_checks.py with --reaction-only --record.')
    return None


def check_view_files(settings, task, *, checking_order=False):
    """Check the same array headers as the loader before reserving compute.

    A dangling link is a damaged source, not an empty place to write a build.
    Read the original order record before deciding which links may need work.
    """
    from experiments.papers import molecular_cache, representation_cache as views
    if not checking_order:
        why = order_check_hold(settings, task)
        if why:
            raise ValueError(why)
    folder = Path(settings['cache_dir']) / 'rep_cache' / views.folder_name(task)
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError(f'Expected a private representation directory at {folder}')
    if task in molecular_cache.TABLES:
        molecular_cache.source_record(settings, task, allow_absent=True)
    existing, missing, linked = [], [], []
    for name in views.required_views(task):
        if name == views.ENTROPY_VIEW:
            if not views.view_present(folder, name):
                missing.append(name)
            continue
        path = folder / f'{name}.npy'
        if path.is_symlink():
            linked.append(name)
        elif not path.exists():
            missing.append(name)
            continue
        if not path.is_file():
            raise ValueError(f'Missing or invalid view at {path}')
        existing.append(name)
    try:
        if existing:
            views.check_arrays(folder, existing)
        for name in linked:
            views._source(folder / f'{name}.npy')
    except (EOFError, OverflowError, RecursionError) as exc:
        raise ValueError(f'Unreadable representation record for {task}. {exc}') from exc
    return missing, linked


def view_files_ready(settings, task):
    """Apply the same file checks to named and general worker requests."""
    try:
        check_view_files(settings, task)
    except (OSError, ValueError) as exc:
        print(f'{task} | view check required | {exc}', flush=True)
        return False
    return True


def view_reservations(root, *, submitting=False, wait=0):
    """Keep the lock independent of replaced settings and ledger files."""
    return _reservations(Path(root) / 'view_claims.lock', submitting=submitting, wait=wait)


def worker_submissions(root):
    """Serialise named and general submissions without locking the ledger."""
    return _reservations(Path(root) / 'worker_submissions.lock', submitting=True, wait=0)


@contextmanager
def _reservations(path, *, submitting, wait):
    import fcntl

    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b') as stream:
        if os.fstat(fd).st_nlink != 1:
            raise ValueError(f'Expected a private lock at {path}')
        mode = fcntl.LOCK_EX if submitting else fcntl.LOCK_SH
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(stream, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                left = deadline - time.monotonic()
                if left <= 0:
                    yield False
                    return
                time.sleep(min(0.5, left))
        yield True


@contextmanager
def view_claim_window(current, step, *, retry=False):
    """Protect the listing through the claim, including tasks added by extend."""
    from experiments.orchestrate.ledger import LIVE_TTL_S

    if not current.worker_device or step not in (None, 'reps') or os.environ.get('KIRBY_VIEW_REQUEST'):
        yield
        return
    settings = current.settings()
    if settings.get('worker_smoke') or settings.get('paper3_smoke'):
        yield
        return
    # Let general workers check searches immediately. If nothing else fits,
    # allow one more check after the named submission's Slurm calls.
    wait = LIVE_TTL_S if step == 'reps' or not any(settings['open'].values()) else 0
    if retry:
        wait = 2 * LIVE_TTL_S
    with view_reservations(current.root, wait=wait) as acquired:
        current.view_submission_busy = not acquired
        try:
            if not acquired:
                print('Named view submission in progress. Checking other work.', flush=True)
            yield not acquired
        finally:
            current.view_submission_busy = False


def check_view_dependencies(root, settings, task):
    """Run controls outside the shared ledger lock, including possible rebuilds."""
    from experiments.papers import check_numbering, check_reaction

    missing, linked = check_view_files(settings, task)
    # The loader may have to rebuild linked structural and CDR views after
    # comparing them with the survey. Missing ESM-2 residues need numbering too.
    check_numbering.require_for([*missing, *linked])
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
    """Keep searches on CPU. Limit GPUs to eligible views and named CUDA fit checks."""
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
        if ledger.worker_device != 'gpu':
            return True
        from . import model_sweep
        return step == model_sweep.STEP and model_sweep.SMOKE in settings
    if getattr(ledger, 'view_submission_busy', False):
        return False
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
        from experiments.orchestrate.ledger import job_alive, this_job
        from experiments.papers.representation_cache import folder_name

        # One build has a single unit. The first worker may still be
        # checking dependencies before recording the start of the unit.
        claim = row.get('claim')
        if claim and claim['job'] != this_job() and job_alive(claim['job'], claim.get('heartbeat')):
            return False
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
        return row['kind'] == 'dataset' and bool(first_cuda_views(ledger, settings, task))
    return True
