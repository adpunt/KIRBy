"""Check the first independent calculations in an ARC interactive allocation.

The source ledger is read only. Each check uses a private ledger with all
searches closed. Reread successful results on a repeat. Never reset attempts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if __package__:
    from . import papers_first_checks, see_every_kind
else:
    import papers_first_checks
    import see_every_kind

from experiments.papers import ledger, moleculeace_check
from experiments.worker import remaining_wall_s


TASK = 'herg_ki'
CASES = ((TASK, 'reps', 'reps'), (TASK, 'paper3', 's01'),
         (TASK, 'paper2', 'c04'), (TASK, 'paper2', 'c01'))
BENCHMARK = (moleculeace_check.NAME, 'paper3', moleculeace_check.UNIT)
RESERVE = 300


def session():
    papers_first_checks._check_session()
    if (not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_CLUSTER_NAME') != 'arc'
            or os.environ.get('SLURM_JOB_PARTITION') != 'interactive'
            or os.environ.get('KW_RUNNER_CMD')):
        raise ValueError('Use an interactive ARC CPU allocation with the normal Papers commands')
    if remaining_wall_s() is None:
        raise ValueError('Cannot confirm the remaining allocation time')


def prepare(source, data=None):
    """The same source and settings can resume a check on a later allocation."""
    settings = ledger.read_settings(source)
    if (source.name == 'run_2026_11_03' or settings.get('worker_smoke')
            or settings.get('paper3_smoke') or settings.get('experiments_search') != 'pruned'):
        raise ValueError('Supply the December or later production run with pruned searches')
    key = [str(source), settings, str(data) if data else TASK]
    token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    label = 'moleculeace' if data else TASK
    root = source.parent / f'check_early_{label}_{token}'
    if root.is_symlink():
        raise ValueError(f'Expected a private check directory at {root}')
    if not root.exists():
        if data:
            moleculeace_check.prepare(source, root, data)
        else:
            ledger.make_worker_smoke(source, root, [TASK], check_papers=['paper2', 'paper3'])
    current = see_every_kind.papers_ledger(root)
    saved = current.settings()
    if data:
        moleculeace_check.check_plan(current, saved)
    elif (saved.get('worker_smoke') is not True or saved.get('paper3_smoke')
          or set(current.state['rows']) != {TASK}
          or {k for k, v in saved['open'].items() if v} != {'paper2', 'paper3'}
          or saved.get('n_outer_folds') != 5):
        raise ValueError(f'Unexpected experiment plan in {root}')
    return root


def run_one(root, job, limit):
    label = ' '.join(job)
    start = time.monotonic()
    left = remaining_wall_s()
    if left is None or left <= limit + RESERVE:
        print(f'WAIT | {label} | need more than {limit + RESERVE} seconds on this allocation')
        return False
    print(f'Checking {label} | {int(left)} seconds left on ARC', flush=True)
    word, info = see_every_kind.check_paper_unit(root, job, limit)
    seconds = time.monotonic() - start
    record = dict(kind=label, word=word, detail=info, seconds=seconds,
                  time=time.ctime(), job=os.environ['SLURM_JOB_ID'])
    with (root / 'early_checks.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(f'{word} | {label} | {seconds:.1f} seconds | {info}', flush=True)
    return word == 'FINISHED'


def run(source, data, limit):
    session()
    ok = True
    try:
        root = prepare(source)
        print(f'Isolated hERG Ki check | {root}', flush=True)
        for job in CASES:
            passed = run_one(root, job, limit)
            ok &= passed
            if not passed and job[1] == 'reps':
                print('The three hERG Ki experiments need the views first.')
                break
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Check hERG Ki | {exc}')
        ok = False
    if data is not None:
        # This comparison has its own 30 inputs and can run if hERG Ki failed.
        try:
            root = prepare(source, data.resolve(strict=True))
            print(f'Isolated MoleculeACE check | {root}', flush=True)
            ok &= run_one(root, BENCHMARK, limit)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check MoleculeACE | {exc}')
            ok = False
    print('No production settings or claims changed. No jobs submitted.')
    return int(not ok)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--moleculeace-dir', type=Path)
    parser.add_argument('--unit-timeout', type=int, default=600, help='seconds per check')
    args = parser.parse_args(argv)
    if args.unit_timeout <= 0:
        parser.error('Use a positive number of seconds')
    try:
        return run(args.run.resolve(strict=True), args.moleculeace_dir, args.unit_timeout)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
