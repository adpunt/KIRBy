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
from experiments.papers.early_experiments import SINGLE_VIEW_EXAMPLE
from experiments.worker import remaining_wall_s


TASK = 'herg_ki'
CASES = ((TASK, 'reps', 'reps'), (TASK, 'paper3', 's01'),
         (TASK, 'paper2', 'c04'), (TASK, 'paper2', 'c01'))
BENCHMARK = (moleculeace_check.NAME, 'paper3', moleculeace_check.UNIT)
RESERVE = 300
HERG = tuple(job[2] for job in CASES)
ANTIBODY_CHECKS = ('ginkgo', 'ang2', 'failed-searches')
AUGMENTATION_CHECKS = ('augmentation', 'added-features')
CHECKS = (*AUGMENTATION_CHECKS, 'saved-work', *ANTIBODY_CHECKS, *HERG, 'moleculeace')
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


def _check_root(source, settings, data=None, digests=None, *, task=TASK):
    """The independent checks run with all searches closed.

    Keep any exact directory created by an earlier version. For new checks,
    neither adding augmentation nor pausing a search changes the inputs.
    """
    from copy import deepcopy
    from experiments.papers import main_augmentation as aug, search_start

    original = _check_path(source, settings, data, digests, task=task)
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
    folder = original if original.is_symlink() or original.exists() else _check_path(
        source, common, data, digests, task=task)
    if data or task != TASK or folder.is_symlink():
        return folder

    # Results saved before the worker recorded the feature values and folds
    # cannot verify a new run. Preserve those files and their attempt counts.
    check = _check_path(source, common, None, None, record_inputs=True)
    if check.is_symlink() or check.exists():
        return check
    if (folder / 'ledger.json').is_file() and _earlier_results(folder):
        print(f'Kept {folder.name} | earlier results lack the record of feature values and folds')
        return check
    return folder


def _earlier_results(folder):
    """Use a separate check only for a recognised earlier result format."""
    from experiments.papers import plan
    current = see_every_kind.papers_ledger(folder)
    found = False
    for name, step, key in CASES[1:]:
        work = current.stage_of(current.row(name), step)['units'][key]
        if work['status'] == 'pending' and not work.get('attempts'):
            continue
        if work['status'] != 'ok' or work.get('rc') not in (0, None):
            return False
        path = plan.result_file(folder, step, name, key)
        if path.is_symlink() or not path.is_file() or path.resolve() != path:
            return False
        try:
            result = json.loads(path.read_text())
        except ValueError:
            return False
        if isinstance(result, dict) and key == 'c01':
            result = result.get('_meta')
        marker = {'c01': 'result_version', 'c04': 'per_fold', 's01': 'folds'}[key]
        if not isinstance(result, dict) or 'direct_inputs' in result or not result.get(marker):
            return False
        found = True
    return found


def _check_path(source, settings, data, digests, *, record_inputs=False, task=TASK):
    # The production list of separately opened experiments is removed when
    # making the private copy. Opening S01 must not restart C01 or C04.
    key = [str(source), {k: v for k, v in settings.items() if k != 'early_experiments'},
           str(data) if data else task]
    if data:
        key.append(digests)
    elif record_inputs:
        key.append('direct_inputs')
    token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    label = 'moleculeace' if data else task
    return source.parent / f'check_early_{label}_{token}'


def prepare(source, data=None, *, existing=False, read_only=False, task=TASK):
    """The same source and settings can resume a check on a later allocation."""
    settings = ledger.read_settings(source)
    if (source.name == 'run_2026_11_03' or settings.get('worker_smoke')
            or settings.get('paper3_smoke') or settings.get('experiments_search') != 'pruned'):
        raise ValueError('Supply the December or later production run with pruned searches')
    digests = moleculeace_check.source_hashes(data) if data else None
    if task not in (TASK, SINGLE_VIEW_EXAMPLE) or (data and task != TASK):
        raise ValueError('Check the task for the independent experiment')
    papers = ['paper2', 'paper3'] if task == TASK else ['paper2']
    root = _check_root(source, settings, data, digests, task=task)
    if (existing or read_only) and not root.is_dir():
        raise ValueError('No earlier separate check matches the requested inputs and settings')
    if root.is_symlink():
        raise ValueError(f'Expected a private check directory at {root}')
    if not existing and not read_only and not root.exists():
        if data:
            moleculeace_check.prepare(source, root, data)
        else:
            ledger.make_worker_smoke(source, root, [task], check_papers=papers)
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
        if not marker.exists() and not read_only:
            with marker.open('x') as stream:
                json.dump(inputs, stream)
        elif marker.exists() and json.loads(marker.read_text()) != inputs:
            raise ValueError(f'Check the source recorded in {marker}')
    elif (saved.get('worker_smoke') is not True or saved.get('paper3_smoke')
          or set(current.state['rows']) != {task}
          or {k for k, v in saved['open'].items() if v} != set(papers)
          or saved.get('n_outer_folds') != 5):
        raise ValueError(f'Unexpected experiment plan in {root}')
    return root


def compare_distances(source, root):
    """Match the private distance checks to completed original hERG Ki searches."""
    return checked_examples(source, root, ('c04', 's01'))


def checked_examples(source, root, requested, *, task=TASK):
    """Verify the requested independent results, including the features learnt on each fold."""
    from experiments.papers import audit, main_augmentation, plan, training_views

    label_task = 'hERG Ki' if task == TASK else task
    allowed = {key: step for _, step, key in CASES if step != 'reps'}
    if task == SINGLE_VIEW_EXAMPLE:
        allowed = {'c01': 'paper2'}
    if not requested or len(requested) != len(set(requested)) or set(requested) - allowed.keys():
        raise ValueError(f'Check the requested {label_task} experiments')
    checks = [(allowed[key], key) for key in requested]
    paths = [source / ledger.SETTINGS_NAME, root / ledger.SETTINGS_NAME, ledger.PapersLedger(root).path]
    before = [audit._stamp(p) for p in paths]
    if prepare(source, existing=True, task=task) != root:
        raise ValueError(f'Different settings for the {label_task} checks')
    live = ledger.PapersLedger(source)
    live.load()
    settings = live.settings()
    private = see_every_kind.papers_ledger(root)
    searches = live.stage_of(live.row(task), 'search_pruned')['units']
    keys = [main_augmentation.key(fold, 'none') for fold in range(settings['n_outer_folds'])]
    complete = [key for key in keys if searches[key]['status'] == 'ok']
    if task == SINGLE_VIEW_EXAMPLE and len(complete) != 5:
        raise ValueError(f'Check all five original Pruned folds before using the {task} example')
    if any(searches[key].get('rc') not in (None, 0) for key in complete):
        raise ValueError(f'Check the exit codes for completed original {label_task} searches')

    results = {}
    for step, key in checks:
        item = private.stage_of(private.row(task), step)['units'][key]
        if item['status'] != 'ok' or item.get('rc') not in (None, 0):
            raise ValueError(f'Check the private {label_task} {key} result')
        result = plan.result_file(root, step, task, key)
        if result.resolve() != result:
            raise ValueError(f'Expected a private {label_task} {key} result file')
        paths.append(result)
        before.append(audit._stamp(result))
    for step, key in checks:
        result = audit.checked_result(private, task, step, key)
        training_views.check_saved_inputs(live, task, key, result, settings, compare_learned=True)
        results[key] = result
    latest = ledger.PapersLedger(source)
    latest.load()
    units = latest.stage_of(latest.row(task), 'search_pruned')['units']
    if before != [audit._stamp(p) for p in paths] or any(
            units[key] != searches[key] for key in keys):
        raise ValueError(f'The saved {label_task} checks changed during verification')
    label = ' and '.join(key.upper() for key in results)
    detail = 'agree on inputs' if len(results) > 1 else 'inputs checked'
    print(f'{label_task} | {label} {detail} | matched {len(complete)} of {len(keys)} '
          'original Pruned folds | only completed folds checked')
    return results


def _distance_report(results):
    """Print all saved comparisons for the private example without selecting a method."""
    c04 = results['c04']
    for method, record in c04['methods'].items():
        scores = record['similarity']
        print(f"Private C04 | {method} | mean held-out {c04['dataset_metric_name']} | "
              f"without weights {scores['unweighted_dataset_metric']:.6g} | "
              f"with weights {scores['weighted_dataset_metric']:.6g}")
    for name, distances in results['s01']['by_rep'].items():
        for distance, record in distances.items():
            value = record['sac_rho_mean']
            score = 'undefined' if value is None else f'{value:.6g}'
            print(f'Private S01 | {name} | {distance} | mean held-out Spearman {score}')


def _recorded(root, jobs):
    """Report saved work after a disconnect. Only a separate verification can open production."""
    from experiments.orchestrate import ledger as base
    from experiments.papers import plan, smoke_retry
    current = see_every_kind.papers_ledger(root)
    examples = []
    retry = []
    for job in jobs:
        name, step, key = job
        label = 'moleculeace' if job == BENCHMARK else key
        work = current.stage_of(current.row(name), step)['units'][key]
        status = work['status']
        if status == 'ok' and step in plan.RESULT_STEPS:
            result = plan.result_file(root, step, name, key)
            if not result or result.is_symlink() or not result.is_file() or work.get('rc') not in (0, None):
                status = 'check saved result'
            else:
                try:
                    if job == BENCHMARK:
                        moleculeace_check.verified_comparison(current)
                    else:
                        word, detail = see_every_kind.paper_status(current, name, step, key)
                        if word != 'FINISHED':
                            status = f'check saved result | {detail}'
                except (OSError, LookupError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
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


def _review_line(source, log, *, only=None):
    """Offer the same read-only preview during the check and after a disconnect."""
    from experiments.papers import retry_failed_searches
    try:
        proofs = retry_failed_searches._proofs(source, log.parent.name)
        # A preview covers the whole original log. Never suggest it if it
        # would include a task superseded by a more recent check.
        if proofs and (only is None or all(task in only for task, _ in proofs)):
            for task, title in antibody_diagnostic.CHECKS.items():
                folds = sorted(number for name, number in proofs if name == task)
                if folds:
                    which = 'outer fold' if len(folds) == 1 else 'outer folds'
                    print(f'Preview available | {title} | {which} {", ".join(folds)}')
            tests = papers_first_checks.TESTS
            paths = os.pathsep.join((str(tests.parent / 'src'), str(tests)))
            script = papers_first_checks.PAPERS / 'retry_failed_searches.py'
            print('Check the current attempts before choosing whether to retry. Preview only.')
            print(shlex.join(['env', f'PYTHONPATH={paths}', sys.executable, '-Bu', str(script),
                              '--run', str(source), '--check', log.parent.name]))
    except (OSError, ValueError):
        # An incomplete check already has its own report and can never approve a retry.
        return


def _antibody_reports(files, state):
    """A later AC-SINS check does not replace the checks of HIC and AbCoV KD."""
    diag = antibody_diagnostic
    stamps = {path: path.stat().st_mtime_ns for path in files}
    ordered = sorted(files, key=stamps.get, reverse=True)
    latest = ordered[0]
    remaining = set()
    if state is not None and len(ordered) > 1:
        no_failures = diag.attempts({})
        for task in diag.CHECKS:
            steps = state['rows'].get(task, {}).get('stages', ())
            units = next((step['units'] for step in steps if step['name'] == 'search_pruned'), {})
            if diag.attempts(units) != no_failures:
                remaining.add(task)
    # Keep each report's own completion message and attempt identities.
    # A partial, changed or failed check still supersedes older fits for that task.
    other = {}
    for index, path in enumerate(ordered):
        if index + 1 < len(ordered) and stamps[path] == stamps[ordered[index + 1]]:
            print('Check antibody logs with the same modification time. No preview available.')
            for candidate in ordered:
                if stamps[candidate] >= stamps[path]:
                    print(f'Antibody check log | {candidate}')
            return
        if not remaining:
            break
        with path.open(errors='replace') as stream:
            titles = {line[len(diag.BEGIN):].rstrip() for line in stream if line.startswith(diag.BEGIN)}
        selected = {k for k in remaining if diag.CHECKS[k] in titles}
        remaining -= selected
        if path != latest and selected:
            other[path] = selected
        if not remaining or not titles:
            break
    separate = set().union(*other.values())
    yield latest, None, (state if not separate else
                         {'rows': {k: v for k, v in state['rows'].items() if k not in separate}})
    for path, tasks in other.items():
        yield path, tasks, {'rows': {k: state['rows'][k] for k in tasks}}


def _task_lines(stream, tasks):
    """Filter a summary only. Retry verification always reads the unmodified file."""
    diag = antibody_diagnostic
    titles = {diag.CHECKS[k] for k in tasks}
    include = False
    for line in stream:
        if line.startswith(diag.BEGIN):
            include = line[len(diag.BEGIN):].rstrip() in titles
        if include or line.rstrip() == diag.FINISH:
            yield line


def progress(source, settings, *, state=None):
    """Report the checks for these settings, separately from paper results."""
    source = source.resolve()
    try:
        root = _check_root(source, settings)
        if root.is_symlink():
            raise ValueError('Linked check directory')
        if root.exists():
            _recorded(root, CASES)
    except (OSError, LookupError, ValueError, TypeError, AttributeError) as exc:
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
        if not files:
            return
        for log, tasks, checked_state in _antibody_reports(files, state):
            with log.open(errors='replace') as stream:
                lines = _task_lines(stream, tasks) if tasks else stream
                summary, ok = antibody_diagnostic.read(lines, state=checked_state)
            if tasks:
                names = ', '.join(antibody_diagnostic.CHECKS[k] for k in sorted(tasks))
                print(f'Separate check | {names} | {log.parent.name}')
            print('\n'.join(summary))
            if not any(line.startswith('Earlier check only') for line in summary):
                _review_line(source, log, only=tasks)
            if not ok:
                print(f'Antibody check log | {log}')


def review_moleculeace(source, data, check, *, resume=None):
    """Inspect one existing private attempt. Only an unchanged preview permits a retry."""
    from experiments.cliffs import pair_checkpoints
    from experiments.papers import plan, smoke_retry

    root = prepare(source, data, read_only=True)
    if root != check:
        raise ValueError(f'Check the original MoleculeACE directory. Found {root}')
    current = see_every_kind.papers_ledger(root)
    name, step, key = BENCHMARK
    row = current.row(name)
    work = current.stage_of(row, step)['units'][key]
    if row.get('claim') or work['status'] == 'running':
        raise ValueError('Check the active MoleculeACE attempt before requesting another')
    if work['status'] == 'ok':
        moleculeace_check.verified_comparison(current)
        print(f'Verified all 30 targets. No retry needed. MOLECULEACE_CHECK={root}')
        return None
    output = plan.result_file(root, step, name, key)
    if output.exists() or output.is_symlink():
        raise ValueError(f'Check the existing MoleculeACE result before retrying. {output}')
    settings = current.settings()
    print(f'Private MoleculeACE check | {root.name} | attempt {work["attempts"]} | {work["status"]}')

    def progress_files():
        hashes = {}
        for suffix in ('.partial.jsonl', '.folds.jsonl'):
            path = Path(str(output) + suffix)
            if path.is_symlink() or (path.exists() and
                    (not path.is_file() or path.stat().st_nlink != 1)):
                raise ValueError(f'Expected private MoleculeACE progress at {path}')
            if path.exists():
                hashes[suffix] = pair_checkpoints._file(path)
        return hashes

    files = progress_files()
    print(moleculeace_check.saved_progress(root, settings), flush=True)
    attempt = smoke_retry.attempt_id(root, settings, name, step, key, work)
    if files != progress_files():
        raise ValueError('MoleculeACE progress changed during the preview')
    identity = pair_checkpoints.digest([str(Path(__file__).resolve()), attempt, files])
    if resume is None:
        print('Preview only. No attempt started and no production change.')
        return identity
    smoke_retry.check(resume, identity)
    session(source)
    if not run_one(root, BENCHMARK, None, retry=True, expected=attempt):
        raise ValueError('Check the separate MoleculeACE attempt before continuing')
    moleculeace_check.verified_comparison(see_every_kind.papers_ledger(root))
    print(f'MOLECULEACE_CHECK={root}')
    return None


def run_one(root, job, limit, *, retry=False, expected=None):
    label = ' '.join(job)
    start = time.monotonic()
    options = {}
    if retry:
        from experiments.papers import smoke_retry
        current = see_every_kind.papers_ledger(root)
        name, step, key = job
        if not smoke_retry.early_check(*job):
            raise ValueError('Choose one of the first experiment checks')
        if name in (TASK, SINGLE_VIEW_EXAMPLE) and step != 'reps':
            word, info = see_every_kind.paper_status(current, name, 'reps', 'reps')
            if word != 'FINISHED':
                raise ValueError(f'Check the {name} views first. {info}')
        work = current.stage_of(current.row(name), step)['units'][key]
        options['expected_retry'] = smoke_retry.attempt_id(root, current.settings(), *job, work)
        if expected is not None:
            smoke_retry.check(expected, options['expected_retry'])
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
    if word == 'TIMEOUT' and job[0] != SINGLE_VIEW_EXAMPLE:
        _recorded(root, (job,))
    return word == 'FINISHED'


def run_augmentation(root, limit, resume=None, *, added=False):
    """Check the read and rebuild of example fits, away from both search caches."""
    from experiments.papers import check_augmentation, worker

    prefix = check_augmentation.ADDED_PREFIX if added else check_augmentation.STANDARD_PREFIX
    label = 'added-features' if added else 'augmentation'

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
    if added and not resume:
        # Reserve this pair once, even if the command is pasted in two sessions.
        directory = check_augmentation.added_directory(root)
        try:
            directory.mkdir()
        except FileExistsError:
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError(f'Expected a private directory at {directory}')
            if not (directory / 'comparison.json').is_file():
                print(f'Check the earlier attempt in {directory}. No new fit started.')
                if (directory / 'environment.json').is_file():
                    print(f'If interrupted, use --only {label} --resume-augmentation {directory.name}')
                return False
            resume = directory.name
    if resume:
        if (not resume.startswith(prefix) or Path(resume).name != resume
                or (logs / resume).is_symlink() or not (logs / resume).is_dir()
                or not (logs / resume / 'environment.json').is_file()):
            raise ValueError(f'Give the name of a previous {prefix} directory in this run')
        directory = logs / resume
        if added and (directory / 'comparison.json').is_file():
            if not check_augmentation.progress(root, directory):
                return False
            print(f'FINISHED | {label} | saved examples verified again. No new fit.')
            return True
        log = directory / f'check_{time.time_ns()}.log'
    else:
        if not added:
            directory = Path(tempfile.mkdtemp(prefix=prefix, dir=logs))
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
        print(f'{reason} | {label} | {elapsed:.1f} seconds')
        if code is None:
            check_augmentation.progress(root, directory, interrupted=True)
        papers_first_checks._summary('check_augmentation', log, True, crashed=code is not None and code < 0)
        return False
    if not check_augmentation.progress(root, directory):
        print(f'Check {label} | the scores and rebuilt features did not pass verification')
        return False
    print(f'FINISHED | {label} | {elapsed:.1f} seconds | example fits only', flush=True)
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
    """Show each incomplete outer fold and one example of each fit error per task."""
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
        elif line.startswith('  Allocation check |'):
            print(' | '.join([task, outer, line.strip()]), flush=True)
        elif line.startswith('Cannot check '):
            print(' | '.join([task, line]), flush=True)
        elif line.startswith(ANTIBODY_REPORT):
            print(line, flush=True)
        elif line.startswith('  Check |') or 'only the earlier selection failed' in line:
            reason = ('earlier' if 'only the earlier selection failed' in line else
                      'prediction' if 'No finite score for' in line else 'fit')
            if reason not in seen:
                seen.add(reason)
                parts = [task, outer, inner]
                print(' | '.join([s for s in parts if s] + [line.strip()]), flush=True)
    return finished


def ginkgo(source, limit, *, all_failed=False, ang2=False):
    """Read only the failed searches and keep the diagnostic fits out of the ledger."""
    if all_failed:
        requested = tuple(antibody_diagnostic.CHECKS)
        choice, label = 'failed-searches', 'antibody searches'
    elif ang2:
        requested = (antibody_diagnostic.ANG2,)
        choice, label = 'ang2', antibody_diagnostic.CHECKS[antibody_diagnostic.ANG2]
    else:
        requested = ('ginkgo_acsins',)
        choice, label = 'ginkgo', 'Ginkgo AC-SINS'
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
    if all_failed or ang2:
        args += ['--datasets', *requested]
    code = papers_first_checks._run('check_ginkgo', limit, args, log, env)
    with log.open(errors='replace') as stream:
        if all_failed or ang2:
            finished = _failure_summary(stream)
        else:
            finished = _ginkgo_detail(stream)
    if code in (0, 1) and finished:
        _review_line(source, log)
    if code != 0:
        print(f'TIMEOUT | {label}' if code is None else f'Check {label} | exit {code}')
        if code is None:
            print(f'For this check alone, use --only {choice} --use-remaining')
        if not finished or code != 1:
            papers_first_checks._summary('check_ginkgo', log, True, crashed=code is not None and code < 0)
        return False
    with log.open(errors='replace') as stream:
        summary, valid = antibody_diagnostic.read(stream, required=requested)
    if not valid:
        print(f'Check {label} | no complete successful report | {log}')
        for line in summary:
            if line.startswith(('Antibody searches |', 'Observed |')):
                print(line)
        return False
    print(f'{label} report saved. No failed search was retried or marked complete.')
    return True


def _ginkgo_detail(stream):
    finished = False
    for line in stream:
        if line.rstrip() == antibody_diagnostic.FINISH:
            finished = True
        if line.startswith(('Outer fold ', 'Cannot check ', 'No failed ', '  Inner fold ',
                            '  Allocation check |', '  Check |', '  Representation count ', '  The error ',
                            antibody_diagnostic.ALTERNATIVE, antibody_diagnostic.REFUSED,
                            '  Current selection |', 'Ginkgo AC-SINS |')) or (
                'views without Spearman' in line or 'previous selection' in line):
            print(line.rstrip(), flush=True)
    return finished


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
    examples = selected.intersection(AUGMENTATION_CHECKS)
    if len(examples) > 1:
        raise ValueError('Choose --only augmentation or --only added-features for separate checks')
    if resume and not examples:
        raise ValueError('Choose an augmentation check with --resume-augmentation')
    if examples and check is None:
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
            if 'added-features' in examples:
                return run_augmentation(check.resolve(strict=True), seconds, resume, added=True)
            return run_augmentation(check.resolve(strict=True), seconds, resume)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check augmentation | {exc}')
            return False

    ok = True
    augmentation_last = limit is None and bool(examples)
    antibody = selected.intersection(ANTIBODY_CHECKS)
    if 'ang2' in antibody and len(antibody) > 1:
        raise ValueError('Choose one antibody check or use --only failed-searches for all four tasks')
    limit_for_failures = limit is None and len(selected) == 1 and bool(antibody)
    if limit is None:
        limit = DEFAULT_LIMIT
    if antibody:
        try:
            seconds = None if limit_for_failures else limit
            ok &= ginkgo(source, seconds, all_failed='failed-searches' in selected,
                          ang2='ang2' in selected)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Check failed antibody searches | {exc}')
            ok = False
    if examples and not augmentation_last:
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
            if ok and selected == {'s01', 'c04'}:
                _distance_report(compare_distances(source, root))
        except (OSError, ValueError, LookupError, TypeError, RuntimeError) as exc:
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
                        help='continue a check_augmentation_ or check_added_features_ directory under --check/logs')
    parser.add_argument('--retry-timeout', action='store_true',
                        help='retry one named experiment or view check after a confirmed time limit')
    parser.add_argument('--saved-work', action='store_true', help='check saved work after time limits')
    parser.add_argument('--only', choices=CHECKS, nargs='+',
                        help='run just the selected checks, including the views each experiment needs')
    times = parser.add_mutually_exclusive_group()
    times.add_argument('--unit-timeout', type=int, default=DEFAULT_LIMIT, help='seconds per check')
    times.add_argument('--use-remaining', action='store_true',
                       help='Use the time left for augmentation, one antibody check or one retry, reserving five minutes')
    args = parser.parse_args(argv)
    if (args.use_remaining and not args.retry_timeout and set(args.only or ()).isdisjoint(AUGMENTATION_CHECKS)
            and not (args.only and len(args.only) == 1 and args.only[0] in ANTIBODY_CHECKS)):
        parser.error('Use one antibody check, augmentation or added-features with --use-remaining')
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
