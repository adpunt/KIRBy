"""Check the first independent calculations in an ARC interactive allocation.

The source ledger is read only. Each check uses a private ledger with all
searches closed. Reread successful results on a repeat. Never reset attempts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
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
HERG = tuple(job[2] for job in CASES)
CHECKS = ('augmentation', 'saved-work', 'ginkgo', *HERG, 'moleculeace')
DEFAULT_LIMIT = 600


def session(source=None):
    papers_first_checks._check_session(run=source, memory='64G')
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
    if data:
        # A change in even one target at the same path needs a separate check.
        digests = moleculeace_check.source_hashes(data)
        key.append(digests)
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
        if saved['moleculeace_check'] != digests:
            raise ValueError('MoleculeACE inputs changed while preparing the check')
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


def run_augmentation(root, limit, resume=None):
    """Check the read and rebuild of four example fits, away from both search caches."""
    from experiments.papers import check_augmentation, worker

    left = remaining_wall_s()
    if limit is None:
        if left is None or left <= RESERVE + 1:
            print('WAIT | augmentation | need more than five minutes left on this allocation')
            return False
        limit = int(left) - RESERVE - 1
    if left is None or left <= limit + RESERVE:
        print(f'WAIT | augmentation | need more than {limit + RESERVE} seconds on this allocation')
        return False
    current = check_augmentation.source_run(root)
    logs = root / 'logs'
    if logs.is_symlink() or not logs.is_dir():
        raise ValueError('Expected a private logs directory in the hERG Ki check')
    _, env, _ = worker.command_for(TASK, current.row(TASK), 'search_pruned', 'search_f0',
                                   root, verify_only=True)
    tests = papers_first_checks.TESTS
    env.update(CUDA_VISIBLE_DEVICES='', KIRBY_PAPERS_GPU='0',
               PYTHONPATH=os.pathsep.join(filter(None, (str(tests.parent / 'src'), str(tests),
                                                        env.get('PYTHONPATH')))))
    if resume:
        if (not resume.startswith('check_augmentation_') or Path(resume).name != resume
                or (logs / resume).is_symlink() or not (logs / resume).is_dir()
                or not (logs / resume / 'environment.json').is_file()):
            raise ValueError('Give the name of a previous check_augmentation_ directory in this run')
        directory = logs / resume
        log = directory / f'check_{time.time_ns()}.log'
    else:
        directory = Path(tempfile.mkdtemp(prefix='check_augmentation_', dir=logs))
        log = directory / 'check.log'
    args = ['--run', str(root), '--directory', str(directory)]
    if resume:
        args.append('--resume')
    print(f'Checking capped and uncapped features | up to {limit} seconds | {log}', flush=True)
    start = time.monotonic()
    code = papers_first_checks._run('check_augmentation', limit, args, log, env)
    elapsed = time.monotonic() - start
    with log.open(errors='replace') as stream:
        for line in stream:
            if line.startswith((TASK + ' |', 'Read back |', 'Checked ', 'Fit |', 'Resume |',
                                'Check score |', 'Rebuild features |')):
                print(line.strip())
    if code != 0:
        reason = 'TIMEOUT' if code is None else f'Exit code {code}'
        print(f'{reason} | augmentation | {elapsed:.1f} seconds')
        if code is None:
            print(f'To continue, add --resume-augmentation {directory.name} to the command')
        papers_first_checks._summary('check_augmentation', log, True, crashed=code is not None and code < 0)
        return False
    for model in ('svm', 'dnn'):
        for method in check_augmentation.aug.METHODS:
            folder = directory / f'{model}_{method}'
            result = json.loads((folder / 'check.json').read_text())
            db = Path(result['db']).resolve(strict=True)
            if (result['model'] != model or result['method'] != method
                    or not check_augmentation.checked_choice(result)
                    or result['metric'] != 'rmse' or not db.is_relative_to(folder) or not db.is_file()):
                raise ValueError(f'Check the saved {model} {method} features in {folder}')
    print(f'FINISHED | augmentation | {elapsed:.1f} seconds | example fits only', flush=True)
    return True


def timed_out(source, limit):
    left = remaining_wall_s()
    if left is None or left <= limit + RESERVE:
        print(f'WAIT | saved work | need more than {limit + RESERVE} seconds on this allocation')
        return False
    logs = source / 'logs'
    if logs.is_symlink() or not logs.is_dir():
        raise ValueError('Expected the private Papers log directory')
    folder = Path(tempfile.mkdtemp(prefix='timeout_progress_', dir=logs))
    log = folder / 'check.log'
    print(f'Checking saved work after time limits | {log}', flush=True)
    code = papers_first_checks._run('timeout_progress', limit, ['--run', str(source)], log,
                                    dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    with log.open(errors='replace') as stream:
        for line in stream:
            if line.startswith(('Saved |', 'Check |', 'Changed |')) or 'confirmed timeouts in' in line:
                print(line.strip())
    if code != 0:
        print('TIMEOUT | saved work' if code is None else f'Check saved work | exit {code}')
        papers_first_checks._summary('timeout_progress', log, True, crashed=code is not None and code < 0)
    return code == 0


def ginkgo(source, limit):
    """Read only the failed searches and keep the diagnostic fits out of the ledger."""
    left = remaining_wall_s()
    if left is None or left <= limit + RESERVE:
        print(f'WAIT | Ginkgo AC-SINS | need more than {limit + RESERVE} seconds on this allocation')
        return False
    logs = source / 'logs'
    if logs.is_symlink() or not logs.is_dir():
        raise ValueError('Expected the private Papers log directory')
    folder = Path(tempfile.mkdtemp(prefix='check_ginkgo_', dir=logs))
    log = folder / 'check.log'
    print(f'Checking failed Ginkgo AC-SINS searches | {log}', flush=True)
    tests = papers_first_checks.TESTS
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', KIRBY_PAPERS_GPU='0')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(tests.parent / 'src'), str(tests),
                                                     env.get('PYTHONPATH'))))
    code = papers_first_checks._run('check_ginkgo', limit, ['--run', str(source)], log, env)
    with log.open(errors='replace') as stream:
        for line in stream:
            if line.startswith(('Outer fold ', 'Cannot check ', 'No failed ', '  Inner fold ',
                                '  Check |', '  Representation count ', '  The error ',
                                '  Current selection |', 'Ginkgo AC-SINS |')) or (
                    'views without Spearman' in line or 'previous selection' in line):
                print(line.rstrip(), flush=True)
    if code != 0:
        print('TIMEOUT | Ginkgo AC-SINS' if code is None else f'Check Ginkgo AC-SINS | exit {code}')
        papers_first_checks._summary('check_ginkgo', log, True, crashed=code is not None and code < 0)
        return False
    print('Ginkgo AC-SINS report saved. No failed search was retried or marked complete.')
    return True


def run(source, data, limit, check=None, saved_work=False, only=None, resume=None):
    session(source)
    selected = set(only) if only else set(HERG)
    if not only:
        if check is not None:
            selected.add('augmentation')
        if data is not None:
            selected.add('moleculeace')
        if saved_work:
            selected.add('saved-work')
    if resume and 'augmentation' not in selected:
        raise ValueError('Use --only augmentation with --resume-augmentation')
    if 'augmentation' in selected and check is None:
        raise ValueError('Use --check with the separate hERG Ki run for augmentation')
    if 'moleculeace' in selected and data is None:
        raise ValueError('Use --moleculeace-dir with the 30 checked CSV files')
    def augmentation(seconds):
        try:
            return run_augmentation(check.resolve(strict=True), seconds, resume)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check augmentation | {exc}')
            return False

    ok = True
    augmentation_last = limit is None and 'augmentation' in selected
    if limit is None:
        limit = DEFAULT_LIMIT
    if 'ginkgo' in selected:
        try:
            ok &= ginkgo(source, limit)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check Ginkgo AC-SINS | {exc}')
            ok = False
    if 'augmentation' in selected and not augmentation_last:
        ok &= augmentation(limit)
    if 'saved-work' in selected:
        try:
            ok &= timed_out(source, limit)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check saved work | {exc}')
            ok = False
    if selected.intersection(HERG):
        try:
            root = prepare(source)
            print(f'Isolated hERG Ki check | {root}', flush=True)
            for job in CASES:
                if job[1] != 'reps' and job[2] not in selected:
                    continue
                passed = run_one(root, job, limit)
                ok &= passed
                if not passed and job[1] == 'reps':
                    print('The three hERG Ki experiments need the views first.')
                    break
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check hERG Ki | {exc}')
            ok = False
    if 'moleculeace' in selected:
        # This comparison has its own 30 inputs and can run if hERG Ki failed.
        try:
            root = prepare(source, data.resolve(strict=True))
            print(f'Isolated MoleculeACE check | {root}', flush=True)
            finished = run_one(root, BENCHMARK, limit)
            ok &= finished
            if finished:
                print(f'MOLECULEACE_CHECK={shlex.quote(str(root))}')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check MoleculeACE | {exc}')
            ok = False
    if augmentation_last:
        ok &= augmentation(None)
    print('No production settings or claims changed. No jobs submitted.')
    return int(not ok)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--moleculeace-dir', type=Path)
    parser.add_argument('--check', type=Path, help='separate hERG Ki run with finished pruned fold 0')
    parser.add_argument('--resume-augmentation', metavar='NAME',
                        help='continue an earlier check_augmentation_ directory under --check/logs')
    parser.add_argument('--saved-work', action='store_true', help='check saved work after time limits')
    parser.add_argument('--only', choices=CHECKS, nargs='+',
                        help='run just the selected checks, including the views each experiment needs')
    times = parser.add_mutually_exclusive_group()
    times.add_argument('--unit-timeout', type=int, default=DEFAULT_LIMIT, help='seconds per check')
    times.add_argument('--use-remaining', action='store_true',
                       help='Run augmentation last with the time left, reserving five minutes')
    args = parser.parse_args(argv)
    if args.use_remaining and 'augmentation' not in (args.only or []):
        parser.error('Include augmentation in --only when using --use-remaining')
    if args.unit_timeout <= 0:
        parser.error('Use a positive number of seconds')
    try:
        limit = None if args.use_remaining else args.unit_timeout
        return run(args.run.resolve(strict=True), args.moleculeace_dir, limit, args.check,
                   args.saved_work, args.only, args.resume_augmentation)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
