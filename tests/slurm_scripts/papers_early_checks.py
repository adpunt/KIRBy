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

from experiments.papers import antibody_diagnostic, ledger, moleculeace_check
from experiments.worker import remaining_wall_s


TASK = 'herg_ki'
CASES = ((TASK, 'reps', 'reps'), (TASK, 'paper3', 's01'),
         (TASK, 'paper2', 'c04'), (TASK, 'paper2', 'c01'))
BENCHMARK = (moleculeace_check.NAME, 'paper3', moleculeace_check.UNIT)
RESERVE = 300
HERG = tuple(job[2] for job in CASES)
CHECKS = ('augmentation', 'saved-work', 'ginkgo', 'failed-searches', *HERG, 'moleculeace')
ANTIBODY_REPORT = antibody_diagnostic.SUMMARY
DEFAULT_LIMIT = 600


def session(source=None):
    papers_first_checks._check_session(run=source, memory='64G')
    if (not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_CLUSTER_NAME') != 'arc'
            or os.environ.get('SLURM_JOB_PARTITION') != 'interactive'
            or os.environ.get('KW_RUNNER_CMD')):
        raise ValueError('Use an interactive ARC CPU allocation with the normal Papers commands')
    if remaining_wall_s() is None:
        raise ValueError('Cannot confirm the remaining allocation time')


def _check_root(source, settings, data=None, digests=None):
    """The independent checks run with all searches closed.

    Keep any exact directory created by an earlier version. For new checks,
    neither adding augmentation nor pausing a search changes the inputs.
    """
    from copy import deepcopy
    from experiments.papers import main_augmentation as aug, search_start

    original = _check_path(source, settings, data, digests)
    common = deepcopy(settings)
    tasks, paused = search_start._task_lists(common)
    if paused:
        common[search_start.TASKS] = sorted(tasks + paused)
        del common[search_start.PAUSED]
    if 'pruned' in common.get('searches', {}):
        if aug.fast_uncapped(common):
            del common['searches']['fast'][aug.FIELD]
        if aug.choices(common):
            del common['searches']['pruned'][aug.FIELD]
    if original.is_symlink() or original.exists():
        return original
    return _check_path(source, common, data, digests)


def _check_path(source, settings, data, digests):
    # The production list of separately opened experiments is removed when
    # making the private copy. Opening S01 must not restart C01 or C04.
    key = [str(source), {k: v for k, v in settings.items() if k != 'early_experiments'},
           str(data) if data else TASK]
    if data:
        key.append(digests)
    token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    label = 'moleculeace' if data else TASK
    return source.parent / f'check_early_{label}_{token}'


def prepare(source, data=None, *, existing=False):
    """The same source and settings can resume a check on a later allocation."""
    settings = ledger.read_settings(source)
    if (source.name == 'run_2026_11_03' or settings.get('worker_smoke')
            or settings.get('paper3_smoke') or settings.get('experiments_search') != 'pruned'):
        raise ValueError('Supply the December or later production run with pruned searches')
    digests = moleculeace_check.source_hashes(data) if data else None
    root = _check_root(source, settings, data, digests)
    if existing and not root.is_dir():
        raise ValueError('No earlier separate check matches the requested inputs and settings')
    if root.is_symlink():
        raise ValueError(f'Expected a private check directory at {root}')
    if not existing and not root.exists():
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
        # The input directory is part of this check's name. Record it here so
        # a login report can find the check without loading the benchmark.
        marker = root / 'early_source.json'
        if marker.is_symlink():
            raise ValueError('Expected a private check record')
        inputs = dict(source=str(source), directory=str(data))
        if not marker.exists():
            with marker.open('x') as stream:
                json.dump(inputs, stream)
        elif json.loads(marker.read_text()) != inputs:
            raise ValueError(f'Check the source recorded in {marker}')
    elif (saved.get('worker_smoke') is not True or saved.get('paper3_smoke')
          or set(current.state['rows']) != {TASK}
          or {k for k, v in saved['open'].items() if v} != {'paper2', 'paper3'}
          or saved.get('n_outer_folds') != 5):
        raise ValueError(f'Unexpected experiment plan in {root}')
    return root


def _recorded(root, jobs):
    """Report saved work after a disconnect. Only a separate verification can open production."""
    from experiments.orchestrate import ledger as base
    from experiments.papers import plan, smoke_retry
    current = see_every_kind.papers_ledger(root)
    examples = []
    retry = []
    for job in jobs:
        name, step, key = job
        label = key if name == TASK else 'moleculeace'
        work = current.stage_of(current.row(name), step)['units'][key]
        status = work['status']
        if status == 'ok' and step in plan.RESULT_STEPS:
            result = plan.result_file(root, step, name, key)
            if not result or result.is_symlink() or not result.is_file() or work.get('rc') not in (0, None):
                status = 'check saved result'
            elif job == BENCHMARK:
                try:
                    moleculeace_check.verified_comparison(current)
                except (OSError, LookupError, ValueError, TypeError, AttributeError) as exc:
                    status = f'check saved result | {exc}'
        if status == 'failed' and work.get('rc') == 124:
            try:
                smoke_retry.timeout_log(root, name, step, key, work)
            except (OSError, ValueError):
                status = 'failed, unconfirmed timeout'
            else:
                status = 'timed out'
                if 0 < work['attempts'] < base.MAX_ATTEMPTS_FAILED:
                    retry.append(label)
                else:
                    status += ', no attempts left'
        if status == 'running':
            status = f"marked running on {work.get('job')}"
        examples.append(f'{label} {status}')
    print(f'Private checks recorded | {root.name} | ' + ' | '.join(examples))
    if jobs == (BENCHMARK,) and work['status'] in ('failed', 'running'):
        try:
            print(moleculeace_check.saved_progress(root, current.settings()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check the saved MoleculeACE targets | {exc}')
            return False
    for label in retry:
        print(f'  To retry this check only, use --only {label} --retry-timeout --use-remaining')
    return jobs == (BENCHMARK,) and status == 'ok'


def _review_line(source, log):
    """Offer the same read-only preview during the check and after a disconnect."""
    from experiments.papers import retry_failed_searches
    try:
        if retry_failed_searches._proofs(source, log.parent.name):
            print('Preview the corrected fits before choosing whether to retry them.')
            print(shlex.join(['python3', '-Bu', 'tests/experiments/papers/retry_failed_searches.py',
                              '--run', str(source), '--check', log.parent.name]))
    except (OSError, ValueError):
        # An incomplete check already has its own report and can never approve a retry.
        return


def progress(source, settings, *, state=None):
    """Report the checks for these settings, separately from paper results."""
    source = source.resolve()
    root = _check_root(source, settings)
    if root.exists():
        try:
            if root.is_symlink():
                raise ValueError('Linked check directory')
            _recorded(root, CASES)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f'Check the private hERG Ki report | {exc}')
    matches = []
    for folder in sorted(source.parent.glob('check_early_moleculeace_*')):
        record = folder / 'early_source.json'
        if folder.is_symlink() or record.is_symlink() or not record.is_file():
            continue
        try:
            inputs = json.loads(record.read_text())
            if inputs['source'] != str(source):
                continue
            if (folder / ledger.SETTINGS_NAME).is_symlink():
                raise ValueError('Linked check settings')
            digests = ledger.read_settings(folder)['moleculeace_check']
            if _check_root(source, settings, inputs['directory'], digests) == folder:
                matches.append(folder)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f'Check the private MoleculeACE report | {folder.name} | {exc}')
    for folder in matches:
        try:
            if _recorded(folder, (BENCHMARK,)) and len(matches) == 1:
                print(f'MOLECULEACE_CHECK={shlex.quote(str(folder))}')
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f'Check the private MoleculeACE report | {folder.name} | {exc}')
    if len(matches) > 1:
        print('Multiple MoleculeACE checks exist. Confirm the input files before choosing one.')
    logs = source / 'logs'
    if not logs.is_symlink():
        files = [p for p in logs.glob('check_ginkgo_*/check.log')
                 if not p.parent.is_symlink() and not p.is_symlink() and p.is_file()]
        if files:
            log = max(files, key=lambda p: p.stat().st_mtime_ns)
            with log.open(errors='replace') as stream:
                summary, ok = antibody_diagnostic.read(stream, state=state)
            print('\n'.join(summary))
            if not any(line.startswith(('Earlier check only', 'Antibody searches | incomplete'))
                       for line in summary):
                _review_line(source, log)
            if not ok:
                print(f'Antibody check log | {log}')


def run_one(root, job, limit, *, retry=False):
    label = ' '.join(job)
    start = time.monotonic()
    options = {}
    if retry:
        from experiments.papers import smoke_retry
        current = see_every_kind.papers_ledger(root)
        name, step, key = job
        if not smoke_retry.early_check(*job):
            raise ValueError('Choose one of the first experiment checks')
        if name == TASK and step != 'reps':
            word, info = see_every_kind.paper_status(current, TASK, 'reps', 'reps')
            if word != 'FINISHED':
                raise ValueError(f'Check the hERG Ki views first. {info}')
        work = current.stage_of(current.row(name), step)['units'][key]
        options['expected_retry'] = smoke_retry.attempt_id(root, current.settings(), *job, work)
    left = remaining_wall_s()
    if limit is None and left is not None:
        limit = int(left) - RESERVE - 1
    if left is None or limit <= 0 or left <= limit + RESERVE:
        print(f'WAIT | {label} | not enough time left on this allocation')
        return False
    print(f'Checking {label} | {int(left)} seconds left on ARC', flush=True)
    activity = {}
    word, info = see_every_kind.check_paper_unit(root, job, limit, activity=activity, **options)
    seconds = time.monotonic() - start
    record = dict(kind=label, word=word, detail=info, seconds=seconds,
                  time=time.ctime(), job=os.environ['SLURM_JOB_ID'], **activity)
    with (root / 'early_checks.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    heading = see_every_kind.check_label(word, activity)
    timing = f'{seconds:.1f} seconds'
    if heading != word:
        timing += ' to check the saved record. No worker started'
    print(f'{heading} | {label} | {timing} | {info}', flush=True)
    if word == 'TIMEOUT':
        _recorded(root, (job,))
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
            check_augmentation.progress(root, directory, interrupted=True)
        papers_first_checks._summary('check_augmentation', log, True, crashed=code is not None and code < 0)
        return False
    if not check_augmentation.progress(root, directory):
        print('Check augmentation | the four scores and rebuilt features did not pass verification')
        return False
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


def _failure_summary(stream):
    """Keep one example of each failure per task. All fits remain in the log."""
    seen = set()
    task = outer = inner = ''
    finished = False
    for line in stream:
        line = line.rstrip()
        if line.startswith('Diagnostic fits only.'):
            finished = True
        elif line.startswith('Checking failed searches | '):
            task = line.split(' | ', 1)[1]
            outer = inner = ''
            seen.clear()
        elif line.startswith('Outer fold '):
            outer = line.split(' | ', 1)[0]
            inner = ''
        elif line.startswith('  Inner fold '):
            inner = line.strip().split(' | ', 1)[0]
        elif line.startswith(ANTIBODY_REPORT):
            print(line, flush=True)
        elif line.startswith(('  Check |', 'Cannot check ')) or 'only the earlier selection failed' in line:
            reason = ('input' if line.startswith('Cannot check ') else
                      'earlier' if 'only the earlier selection failed' in line else
                      'prediction' if 'No finite score for' in line else 'fit')
            if reason not in seen:
                seen.add(reason)
                parts = [task] if reason == 'input' else [task, outer, inner]
                print(' | '.join([s for s in parts if s] + [line.strip()]), flush=True)
    return finished


def ginkgo(source, limit, *, all_failed=False):
    """Read only the failed searches and keep the diagnostic fits out of the ledger."""
    label = 'antibody searches' if all_failed else 'Ginkgo AC-SINS'
    left = remaining_wall_s()
    if limit is None:
        if left is None or left <= RESERVE + 1:
            print(f'WAIT | {label} | no time left after the five minutes reserved for closing')
            return False
        limit = int(left) - RESERVE - 1
    if left is None or left <= limit + RESERVE:
        print(f'WAIT | {label} | need more than {limit + RESERVE} seconds on this allocation')
        return False
    logs = source / 'logs'
    if logs.is_symlink() or not logs.is_dir():
        raise ValueError('Expected the private Papers log directory')
    folder = Path(tempfile.mkdtemp(prefix='check_ginkgo_', dir=logs))
    log = folder / 'check.log'
    print(f'Checking failed fits | {label} | {log}', flush=True)
    tests = papers_first_checks.TESTS
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', KIRBY_PAPERS_GPU='0')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(tests.parent / 'src'), str(tests),
                                                     env.get('PYTHONPATH'))))
    args = ['--run', str(source)]
    requested = tuple(antibody_diagnostic.TASKS) if all_failed else ('ginkgo_acsins',)
    if all_failed:
        args += ['--datasets', *requested]
    code = papers_first_checks._run('check_ginkgo', limit, args, log, env)
    with log.open(errors='replace') as stream:
        if all_failed:
            finished = _failure_summary(stream)
        else:
            _ginkgo_detail(stream)
            finished = False
    if code in (0, 1) and finished:
        _review_line(source, log)
    if code != 0:
        print(f'TIMEOUT | {label}' if code is None else f'Check {label} | exit {code}')
        if code is None and all_failed:
            print('For the antibody checks alone, use --only failed-searches --use-remaining')
        if not finished or code != 1:
            papers_first_checks._summary('check_ginkgo', log, True, crashed=code is not None and code < 0)
        return False
    with log.open(errors='replace') as stream:
        summary, valid = antibody_diagnostic.read(stream, required=requested)
    if not valid:
        print(f'Check {label} | no complete successful report | {log}')
        for line in summary:
            if line.startswith('Antibody searches |'):
                print(line)
        return False
    print(f'{label} report saved. No failed search was retried or marked complete.')
    return True


def _ginkgo_detail(stream):
    for line in stream:
        if line.startswith(('Outer fold ', 'Cannot check ', 'No failed ', '  Inner fold ',
                            '  Check |', '  Representation count ', '  The error ',
                            '  Current selection |', 'Ginkgo AC-SINS |')) or (
                'views without Spearman' in line or 'previous selection' in line):
            print(line.rstrip(), flush=True)


def run(source, data, limit, check=None, saved_work=False, only=None, resume=None, retry=False):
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
    if retry:
        choices = {task[2]: task for task in CASES}
        choices['moleculeace'] = BENCHMARK
        if not only or len(only) != 1 or only[0] not in choices or saved_work:
            raise ValueError('Use --retry-timeout with --only and one named experiment or reps')
        job = choices[only[0]]
        root = prepare(source, data.resolve(strict=True) if job == BENCHMARK else None, existing=True)
        passed = run_one(root, job, limit, retry=True)
        if passed and job == BENCHMARK:
            print(f'MOLECULEACE_CHECK={shlex.quote(str(root))}')
        return int(not passed)

    def augmentation(seconds):
        try:
            return run_augmentation(check.resolve(strict=True), seconds, resume)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check augmentation | {exc}')
            return False

    ok = True
    augmentation_last = limit is None and 'augmentation' in selected
    limit_for_failures = limit is None and selected == {'failed-searches'}
    if limit is None:
        limit = DEFAULT_LIMIT
    if selected.intersection({'ginkgo', 'failed-searches'}):
        try:
            seconds = None if limit_for_failures else limit
            ok &= ginkgo(source, seconds, all_failed='failed-searches' in selected)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check failed antibody searches | {exc}')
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
    parser.add_argument('--retry-timeout', action='store_true',
                        help='retry one named experiment or view check after a confirmed time limit')
    parser.add_argument('--saved-work', action='store_true', help='check saved work after time limits')
    parser.add_argument('--only', choices=CHECKS, nargs='+',
                        help='run just the selected checks, including the views each experiment needs')
    times = parser.add_mutually_exclusive_group()
    times.add_argument('--unit-timeout', type=int, default=DEFAULT_LIMIT, help='seconds per check')
    times.add_argument('--use-remaining', action='store_true',
                       help='Use the time left for augmentation, failed searches alone or one retry, reserving five minutes')
    args = parser.parse_args(argv)
    if (args.use_remaining and not args.retry_timeout and 'augmentation' not in (args.only or [])
            and args.only != ['failed-searches']):
        parser.error('Use --only failed-searches alone or include augmentation with --use-remaining')
    if args.unit_timeout <= 0:
        parser.error('Use a positive number of seconds')
    try:
        limit = None if args.use_remaining else args.unit_timeout
        return run(args.run.resolve(strict=True), args.moleculeace_dir, limit, args.check,
                   args.saved_work, args.only, args.resume_augmentation, args.retry_timeout)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
