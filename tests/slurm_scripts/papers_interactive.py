"""Run separate checks from concurrent interactive ARC sessions.

Each session takes one available distance experiment. A separate request
checks the existing MoleculeACE calculation before offering a timed retry.
All three use the usual private ledgers and result readers.
"""
import argparse
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.papers import ledger, resources, smoke_retry
from experiments.papers.arc_allocation import interactive_memory_mb, memory_mb
from slurm_scripts import papers_early_checks as early, see_every_kind as checks

DISTANCES = {key: (name, step, key) for name, step, key in early.CASES if key in ('c04', 's01')}
VIEWS = next(job for job in early.CASES if job[-1] == 'reps')


def allocation(source, *, group_check=False, c01_task=None, crop_task=None, beans_check=False):
    """Check the actual allocation even if a previous shell exported Slurm variables."""
    job = os.environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch('[1-9][0-9]*', job):
        raise ValueError('Use an interactive ARC CPU allocation with one job ID')
    early.session(source)
    if resources.allocation(os.environ) != 'cpu':
        raise ValueError('Use an interactive ARC CPU allocation')
    record = subprocess.check_output(['scontrol', 'show', 'job', job, '-o'],
                                     timeout=30, text=True, stderr=subprocess.PIPE)
    if len(record.strip().splitlines()) != 1:
        raise ValueError('Cannot verify one interactive allocation')
    fields = dict(word.split('=', 1) for word in record.split() if '=' in word)
    allocated = fields.get('AllocTRES', '').lower()
    if (fields.get('JobId') != job or fields.get('JobState') != 'RUNNING'
            or fields.get('Partition') != 'interactive'
            or fields.get('NumNodes', '1') != '1' or 'gpu' in allocated):
        raise ValueError(f'Cannot verify a running interactive ARC CPU allocation for job {job}')
    if beans_check:
        if beans_check is not True or group_check or c01_task is not None or crop_task is not None:
            raise ValueError('Use the BEANS allocation only for the 30 archived calls')
        need_cpu, need_gb = 4, 16
    elif crop_task is not None:
        if group_check or c01_task is not None or crop_task != 'ucr_crop':
            raise ValueError('Use the smaller Crop allocation only for the first sequence fit')
        need_cpu, need_gb = 4, 16
    elif c01_task is not None:
        # Only the private CDR L3 check fits these two models one view at a time.
        if group_check or c01_task != 'cdr_flexibility_l3' or c01_task != early.SINGLE_VIEW_EXAMPLE:
            raise ValueError('The smaller C01 allocation is only for the CDR L3 example')
        need_cpu, need_gb = 4, 16
    elif group_check:
        need_cpu, need_gb = 1, 16
    else:
        need_cpu, need_gb = 8, 64
    tres = dict(item.split('=', 1) for item in allocated.split(',') if '=' in item)
    cpus = int(fields.get('NumCPUs', '0'))
    limits = [int(n) for n in (fields.get('CPUs/Task', ''), os.environ.get('SLURM_CPUS_PER_TASK', ''))
              if n.isdigit()]
    if not limits and fields.get('NumTasks') != '1':
        limits.append(1)
    cpus = min(cpus, int(tres.get('cpu', cpus)), *limits)
    memory = memory_mb(fields.get('MinMemoryNode', ''))
    if 'mem' in tres:
        actual = memory_mb(tres['mem'])
        memory = min(memory, actual) if memory else actual
    elif not memory and fields.get('MinMemoryNode', '') in ('', 'N/A', '(null)'):
        memory = interactive_memory_mb(job)
    if cpus < need_cpu or memory < need_gb * 1024:
        raise ValueError(f'ARC allocation {job} | {cpus} CPUs per task | {memory} MB | '
                         f'need {need_cpu} CPU{"s" if need_cpu > 1 else ""} and {need_gb}G')
    left = early.remaining_wall_s()
    if left is None or left <= early.RESERVE + 1:
        raise ValueError('Insufficient time for the calculation and verification')
    print(f'ARC interactive job {job} | {int(left)} seconds left | CPU only | '
          f'{cpus} CPUs per task | {memory} MB', flush=True)
    return memory / 1024


@contextlib.contextmanager
def reservation(source, key, *, wait=False):
    """Share a lock between sessions and code versions. Never remove a busy lock."""
    run = hashlib.sha256(os.fsencode(source)).hexdigest()[:20]
    path = source.parent / f'.papers_{run}_{key}.lock'
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), 'r+b') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f'Expected a separate lock file at {path}')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        if not os.path.samestat(info, path.lstat()):
            raise ValueError(f'Lock changed while checking {key}')
        yield True


def state(root, job):
    current = checks.papers_ledger(root)
    status, detail = checks.paper_status(current, *job)
    work = current.stage_of(current.row(job[0]), job[1])['units'][job[2]]
    return status, detail, current, work


def distance_root(source):
    # Initialise the private plan and the shared views just once. Other
    # sessions can start different experiments as soon as the views pass.
    with reservation(source, 'reps', wait=True):
        root = early.prepare(source)
        status, detail, _, work = state(root, VIEWS)
        if status == 'READY' and not work['attempts']:
            if not early.run_one(root, VIEWS, None):
                raise ValueError(f'Check the saved hERG Ki views in {root}')
        elif status != 'FINISHED':
            raise ValueError(f'hERG Ki views | {status} | {detail}')
        return root


def review_distances(source, root):
    """Verify the matching five folds after the second experiment finishes."""
    with reservation(source, 'report') as reserved:
        if not reserved:
            print('Another session is comparing the two results.')
            return
        for job in DISTANCES.values():
            status, detail, _, _ = state(root, job)
            if status != 'FINISHED':
                print(f'{job[2].upper()} | {status} | {detail}. Keep the saved results.')
                return
        results = early.compare_distances(source, root)
        early._distance_report(results)


def distances(source, only=None, resume=None):
    """Start at most one experiment. A timed retry requires its own reviewed command."""
    root = distance_root(source)
    print(f'Private hERG Ki check | {root}', flush=True)
    for key in (only,) if only else ('c04', 's01'):
        job = DISTANCES[key]
        with reservation(source, key) as reserved:
            if not reserved:
                print(f'{key.upper()} is in use by another session.')
                continue
            status, detail, current, work = state(root, job)
            if resume is not None and status != 'TIMEOUT':
                raise ValueError(f'{key.upper()} changed since review. Found {status}')
            if status == 'TIMEOUT':
                token = smoke_retry.attempt_id(root, current.settings(), *job, work)
                if resume is None:
                    print(f'{key.upper()} | {status} | {detail}')
                    print(f'Review the saved work before retrying. RETRY={key} {token}')
                    continue
                smoke_retry.check(resume, token)
            elif status == 'FINISHED':
                print(f'{key.upper()} | saved result verified. No new calculation.')
                continue
            elif status == 'RUNNING':
                print(f'{key.upper()} | {detail}. No new calculation.')
                continue
            elif status != 'READY' or work['attempts']:
                raise ValueError(f'{key.upper()} | {status} | {detail}. Check the earlier attempt.')
            print(f'Starting {key.upper()} on {early.TASK} in job {os.environ["SLURM_JOB_ID"]}',
                  flush=True)
            if not early.run_one(root, job, None, retry=resume is not None, expected=resume):
                raise ValueError(f'Check the private {key.upper()} attempt before continuing')
            if state(root, job)[0] != 'FINISHED':
                raise ValueError(f'Cannot verify the private {key.upper()} result')
            break
    review_distances(source, root)


def run(source, only=None, *, data=None, check=None, resume=None):
    if source.is_symlink() or not (source / ledger.SETTINGS_NAME).is_file():
        raise ValueError('Expected the production Papers run for the input checks')
    source = source.resolve(strict=True)
    if only not in (*DISTANCES, 'moleculeace', None):
        raise ValueError('Expected c04, s01 or moleculeace')
    if resume is not None and (not only or not re.fullmatch('[a-f0-9]{64}', resume)):
        raise ValueError('Use the exact retry command for one reviewed calculation')
    if only == 'moleculeace':
        if data is None or check is None or data.is_symlink() or check.is_symlink():
            raise ValueError('Supply the existing MoleculeACE check and its input directory')
    elif data is not None or check is not None:
        raise ValueError('Use the MoleculeACE paths only for that comparison')
    allocation(source)
    if only != 'moleculeace':
        distances(source, only, resume)
        return
    with reservation(source, only) as reserved:
        if not reserved:
            print('Another session is checking MoleculeACE. No new calculation.')
            return
        token = early.review_moleculeace(source, data.resolve(strict=True),
                                       check.resolve(strict=True), resume=resume)
        if token:
            print(f'RETRY=moleculeace {token}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--only', choices=(*DISTANCES, 'moleculeace'))
    parser.add_argument('--check', type=Path)
    parser.add_argument('--moleculeace-dir', type=Path)
    parser.add_argument('--resume')
    args = parser.parse_args(argv)
    try:
        run(args.run, args.only, data=args.moleculeace_dir, check=args.check, resume=args.resume)
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'Check the separate experiments | {exc}\n')
    print('No production settings, results, attempts or jobs changed.')


if __name__ == '__main__':
    main()
