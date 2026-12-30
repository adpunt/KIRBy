"""Show the work available now and the effect of the two approved searches.

Read one production run and, optionally, the isolated hERG Ki check. No
changes to settings, results or Slurm jobs. Only --track saves progress.
"""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import shlex
import subprocess
import sys
import time

TESTS = Path(__file__).resolve().parents[1]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from experiments.papers import (audit, early_experiments, enable_augmentation,
                                 job_progress, job_status, ledger, main_augmentation, paper_start,
                                 plan, search_start, worker_queue)
from slurm_scripts import queue_ledgers as queue


def _preview(current, settings, retries, additions=None, *, moleculeace=None):
    """Evaluate the same timeouts on a private copy of the saved work."""
    class ReadOnly(audit.Snapshot):
        def settings(self, reload=True):
            return self._settings

        def unit_runnable(self, unit):
            return id(unit) in retry_ids or super().unit_runnable(unit)

        def moleculeace_inputs(self):
            if moleculeace is not None:
                return moleculeace
            return super().moleculeace_inputs()

    reader = ReadOnly(current.root)
    reader._settings = settings
    reader.state = deepcopy(current.state) if additions else current.state
    if additions:
        enable_augmentation.add_units(reader, additions)
    retry_ids = {id(reader.stage_of(reader.row(task), step)['units'][key])
                 for task, step, key in retries if step != plan.LEGACY_FULL_STEP}
    return reader


def _name(title, key):
    if title == 'search_pruned':
        method = key.partition('__')[2] or 'original'
        return f'Pruned, {method}'
    return {
        'reps': 'Build views', 'full_check': 'Full comparison',
        'reduced_check': 'Reduced comparison', 'paper2': 'Paper 2', 'paper3': 'Paper 3',
        'search_fast': 'Fast searches', 'paper3_noise_rest': 'Later noise results',
        'pretraining_searches': 'Pretraining searches', 'pretraining': 'Pretraining',
        'search_reps_excluded': 'Searches with views left out', 'model_sweep': 'Initial model sweep',
    }.get(title, title)


def _failure_message(unit):
    """Use the failed attempt in the ledger even if a later job has reused its log."""
    error = unit.get('error')
    lines = []
    if isinstance(error, str):
        for line in error.splitlines():
            line = ' '.join(''.join(c if c.isprintable() else ' ' for c in line).split())
            if line and not line.startswith(('Traceback (', 'File "')):
                lines.append(line)
    for line in reversed(lines):
        if 'FAILED [' in line:
            return line
    if lines:
        return lines[-1]
    rc = unit.get('rc')
    return f'Exit code {rc}, no error saved' if rc is not None else 'No error saved'


def _counts(current, checked, ready, *, summary=False):
    from experiments.papers import recover_search_summary as recovery

    progress = {}
    failed = {}
    for task, row in current.state['rows'].items():
        for step in row['stages']:
            for key, unit in step['units'].items():
                totals = progress.setdefault(_name(step['name'], key), Counter())
                totals[unit['status']] += 1
                totals['planned'] += 1
                if unit['status'] == 'failed':
                    failed.setdefault((task, step['name']), []).append(key)
    for _, step, _, key, _, status, *_ in checked:
        if status == 'active':
            progress[_name(step, key)]['active'] += 1
    ready_units = set()
    for _, step, key in ready:
        progress[_name(step['name'], key)]['ready'] += 1
        ready_units.add(id(step['units'][key]))
    print('Work | recorded complete | confirmed active | failed | ready for ARC')
    for name, c in progress.items():
        print(f"{name} | {c['ok']}/{c['planned']} | {c['active']} | {c['failed']} | {c['ready']}")
    for task in current.settings(reload=False).get(search_start.PAUSED, ()):
        print(f'Paused | {task} | pruned, fast, full and reduced searches')
    limit = ledger.L_mod.MAX_ATTEMPTS_FAILED
    for (task, step), keys in failed.items():
        units = current.stage_of(current.row(task), step)['units']
        details = []
        messages = {}
        states = Counter()
        for key in keys:
            unit = units[key]
            if step == recovery.STEP and recovery.winner_failure(current.root, task, key, unit):
                print(f'Check | {task} {key} | error saving the winning settings. '
                      'Use --original-folds to verify the scores before any retry.')
            elif not summary:
                messages.setdefault(_failure_message(unit), []).append(key)
            attempts = unit.get('attempts')
            if type(attempts) is not int or attempts < 1:
                states['check attempt count'] += 1
                details.append(f'{key} (check attempt count)')
                continue
            state = ('no automatic retry' if attempts >= limit else
                     'eligible for retry' if id(unit) in ready_units else 'retry waiting')
            if 'reviewed_antibody_retry' in unit:
                state = ('reviewed retry ready' if id(unit) in ready_units else 'reviewed retry held')
            states[state] += 1
            count = f'{attempts} of {limit}' if attempts <= limit else str(attempts)
            details.append(f'{key} ({count} attempts, {state})')
        if summary:
            details = [f'{description} {n}' for description, n in states.items()]
        print(f'Failed | {task} | {step} | {", ".join(details)}')
        for message, names in messages.items():
            if len(message) > 240:
                message = message[:150] + ' ... ' + message[-85:]
            print(f'  Saved error | {", ".join(names)} | {message}')


def _warnings(live, checked, jobs, *, track=False, details=False, summary=False, read_at=None):
    if track or details or summary:
        active = {id(unit) for _, _, _, _, unit, status, *_ in checked if status == 'active'}
        job_progress.report(live.root, live.state, jobs, record=track, details=details,
                            active_ids=active, brief=summary, read_at=read_at)
        return
    allocations = {(job['cluster'], job['id']): job for job in jobs}
    now = int(time.time())
    warnings = {}
    for cluster, step, task, key, unit, status, *_ in checked:
        if status != 'active':
            continue
        stage = live.stage_of(live.row(task), step)
        flags, info = job_progress._unit(live.root, task, stage, key, unit, allocations, now, False,
                                         read_at=read_at)
        for label in flags:
            warnings.setdefault(label, []).append(info[1].split(' job ')[-1].split()[0])
    for label, ids in warnings.items():
        print(f'{label} | {len(ids)} running calculations | jobs {", ".join(ids)}')


def _coverage(current, ready, waiting, title):
    times = [[], []]
    for row, step, key in ready:
        times[worker_queue.large_unit(row)].append(current.required_wall(row, step['name'], key))
    left = [len(worker_queue.unmatched(required, jobs)) for required, jobs in zip(times, waiting)]
    print(f'{title} | {len(ready)} ready | waiting ARC jobs {sum(map(len, waiting))} | '
          f'{sum(left)} beyond waiting jobs | {sum(t.count(0) for t in times)} without measured times')
    if times[1] or waiting[1]:
        print(f'  Uncovered | {left[0]} at 64G | {left[1]} needing at least {worker_queue.large_gb()}G')
    return sum(left)


def _early_plan(current, retries, experiments):
    """Preview the named experiments without closing anything already open."""
    cfg = current.settings(False)
    issues = []
    added = []
    for paper, keys in experiments.items():
        if cfg['open'].get(paper):
            continue
        present = [key for key in keys if any(
            key in step['units'] for row in current.state['rows'].values()
            for step in row['stages'] if step['name'] == paper)]
        if present:
            try:
                earlier = early_experiments.chosen(cfg, paper)
                cfg = paper_start.proposal(current, paper, only=present)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(f'Paper {paper[-1]} | cannot preview the first experiments | {exc}')
                continue
            added.extend(key.upper() for key in present if key not in earlier)
            current = _preview(current, cfg, retries)
    return current, issues, added


def _first(current, jobs, retries, waiting, prefix, *, combined=False, paused=None):
    """Recheck priorities for each possibility using the same waiting jobs."""
    distances, problems, added = _early_plan(current, retries, {'paper2': ('c04',), 'paper3': ('s01',)})
    current, issues, _ = _early_plan(current, retries, early_experiments.AVAILABLE)
    cfg = current.settings(False)
    if problems:
        print('Distance comparison preview unavailable | ' + ' | '.join(problems))
    elif added and (issues or distances.settings(False) != cfg):
        # Opening even one experiment can change which other work has priority.
        work = list(queue.papers_candidates(distances, distances.settings(False), jobs))
        searches = 'with capped and uncapped Pruned' if combined else 'with current searches'
        title = f"Adding only {' and '.join(added)} {searches}"
        _coverage(distances, work, waiting, prefix + title)
    eligible = list(queue.papers_candidates(current, cfg, jobs))
    if not combined:
        counts = Counter(key for _, step, key in eligible
                         if key in early_experiments.AVAILABLE.get(step['name'], ()))
        print('First experiments after ARC checks | ' +
              ' | '.join(f'{key} {counts[key]}' for keys in early_experiments.AVAILABLE.values()
                         for key in keys))
        from experiments.papers import moleculeace_check
        if moleculeace_check.NAME in current.state['rows'] and not counts[moleculeace_check.UNIT]:
            directory = current.root / 'comparisons' / 'moleculeace_benchmark'
            try:
                moleculeace_check.checked_sources(directory, cfg.get('moleculeace_check'))
            except (ValueError, OSError) as exc:
                print(f'MoleculeACE | {exc}')
    if issues:
        for issue in issues:
            print(issue)
        print('Coverage for the combined plan is unavailable.' if combined
              else 'Coverage after opening the first experiments is incomplete.')
    else:
        title = 'Including those experiments' if combined else 'First experiments with current searches'
        _coverage(current, eligible, waiting, prefix + title)
        if paused:
            # A pause can also release lower-priority work. Recount with the same experiments.
            held_cfg = search_start.change_tasks(current, cfg, paused)
            held = _preview(current, held_cfg, retries)
            available = list(queue.papers_candidates(held, held_cfg, jobs))
            _coverage(held, available, waiting,
                      prefix + title + ' with searches paused for ' + ', '.join(paused))
    return list(dict.fromkeys([*problems, *issues]))


def _augment(current, label, fast_uncapped=False):
    proposed, tasks, additions, token = enable_augmentation._proposal(
        current, main_augmentation.METHODS, fast_uncapped=fast_uncapped)
    changes = bool(additions) or current.settings(False) != proposed
    n = sum(map(len, additions.values()))
    print(f'{label} | prediction tasks {len(tasks)} | {n} more capped and uncapped searches in total'
          + (f' | preview {token}' if changes else ' | both already planned'))
    if main_augmentation.fast_uncapped(proposed):
        print(f'{label} | Fast uses uncapped where available and original elsewhere. '
              'One search per outer fold.')
    return proposed, additions, token if changes else None


def _failed_originals(current, ready):
    """Name only runnable augmented searches whose own original fold failed."""
    affected = {}
    settings = current.settings(False)
    for row, step, key in ready:
        if step['name'] != 'search_pruned':
            continue
        task = row['dataset']
        fold, method = main_augmentation.parse(settings, task, step['name'], key)
        if method == 'none':
            continue
        original = step['units'][main_augmentation.key(fold, 'none')]
        if original['status'] == 'failed':
            affected.setdefault(task, {}).setdefault(method, []).append(fold)
    if affected:
        count = sum(len(folds) for task in affected.values() for folds in task.values())
        print(f'Check | {count} ready ' + ('search uses a fold' if count == 1 else 'searches use folds')
              + ' where the original search failed.')
        for task, methods in sorted(affected.items()):
            detail = ' | '.join(f'{name} ' + ('fold ' if len(folds) == 1 else 'folds ')
                                + ', '.join(map(str, sorted(folds)))
                                for name, folds in sorted(methods.items()))
            print(f'  {task} | {detail}')
    return sorted(affected)


def _pause_preview(current, ready, jobs, retries, waiting, prefix):
    """Recalculate the queue because pauses can release other work."""
    names = _failed_originals(current, ready)
    if not names:
        return
    try:
        settings = search_start.change_tasks(current, current.settings(False), names)
    except ValueError as exc:
        print(f'Cannot preview a pause | {exc}')
        return
    paused = _preview(current, settings, retries)
    remaining = list(queue.papers_candidates(paused, settings, jobs))
    _coverage(paused, remaining, waiting, prefix + 'If new searches for these tasks pause')
    print('No pause applied. Preview a pause on all folds of the named tasks with')
    print('python3 -Bu tests/experiments/papers/search_start.py --run '
          + shlex.join([str(current.root), '--pause-task', *names]))
    return names


def _apply_line(worker_repo, root, settings, token):
    """Keep the production command and reviewed settings together."""
    script = Path(worker_repo).resolve() / 'tests/experiments/papers/enable_augmentation.py'
    command = ['python3', '-Bu', str(script), '--run', str(root),
               '--methods', *main_augmentation.choices(settings)]
    if main_augmentation.fast_uncapped(settings):
        command.append('--fast-uncapped')
    code = shlex.quote(str(script.parents[3]))
    return f'cd {code} && PYTHONPATH="$PWD/src:$PWD/tests" ' + shlex.join([*command, '--apply', token])


def _worker_paths():
    from slurm_scripts.papers_install import worker_paths
    return worker_paths()


def _git(directory, *args):
    return subprocess.run(['git', '-C', str(directory), '--no-pager', *args],
                          capture_output=True, text=True, timeout=10, check=True).stdout.strip()


def _worker_code(worker_repo, run=None):
    """Waiting general jobs read their original checkout only when they start."""
    paths = _worker_paths()
    try:
        here = TESTS.parent
        preview = _git(here, 'rev-parse', '--verify', 'HEAD')
        actual = _git(worker_repo, 'rev-parse', '--verify', 'HEAD')
        print(f'Code | report {preview[:8]} | waiting jobs from {worker_repo} at {actual[:8]}')
        changes = _git(worker_repo, 'diff', '--no-ext-diff', '--name-only', preview, '--', *paths)
        local = _git(here, 'diff', '--no-ext-diff', '--name-only', 'HEAD', '--', *paths)
        from slurm_scripts import papers_install
        # Only the exact installed checkout can attest to a preserved module.
        # A different reporting checkout still needs a separate review.
        extras = set()
        for repo in dict.fromkeys((here.resolve(), Path(worker_repo).resolve())):
            extra = _git(repo, 'ls-files', '--others', '-z', '--', *paths)
            extras.update(papers_install.reviewed_extra_files(repo, extra.split('\0')))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f'Check | Could not compare the report with the checkout used by waiting jobs. {exc}')
        return False
    different = set(changes.splitlines() + local.splitlines()) | extras
    if (different and run is not None and preview == actual
            and Path(worker_repo).resolve() == here.resolve()):
        if different <= papers_install.PRETRAINING | {papers_install.QUEUE_PLAN} | extras:
            try:
                count = papers_install.verify(here.resolve(), Path(run).resolve(), actual)
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            else:
                if count == len(different):
                    print(f'Code matches the installation report with {count} preserved local files.')
                    return True
    if different:
        print(f'Check | {len(different)} files differ from the reviewed code. '
              f'Check {", ".join(sorted(different)[:3])}.')
        return False
    print('The Papers job files checked match. Jobs already running can use earlier code.')
    return True


def check_workers(root, repo, checked, jobs):
    """A running job can take another calculation after finishing its current one."""
    if Path(repo).resolve() != TESTS.parent.resolve():
        raise ValueError('Run the check from the checkout used by the Papers workers')
    if not _worker_code(repo, root) or not _active_code(root, repo, checked, jobs):
        raise ValueError('Check the installed code and active jobs before opening work')
    if any(entry[5] == 'unconfirmed' for entry in checked):
        raise ValueError('Confirm the outstanding Papers jobs before opening work')


def _active_code(root, worker_repo, checked, jobs, *, summary=False):
    """A general job can take another calculation after it finishes the current one."""
    from experiments.papers import cache_history

    root = Path(root).resolve()
    prefix = worker_queue.prefix(root)
    live = {f"{j['cluster']}:{j['id']}": ('', f"{j['cluster']}:{j['id']}") for j in jobs
            if j['name'].startswith(prefix) and j['state'] not in ('PD', 'CF')
            and j['cluster'] in ('arc', 'htc') and j['id'].isdigit()}
    for cluster, number in cache_history.array_workers(root, jobs):
        token = f'{cluster}:{number}'
        live[token] = '', token
    for cluster, _, task, _, unit, status, *_ in checked:
        if status == 'active':
            job = unit.get('job') or ''
            match = cache_history._JOB.fullmatch(job)
            if match and cluster == match[1]:
                live[f'{cluster}:{match[2]}'] = task, job
    if not live:
        return True
    known, grouped = {}, {}
    logs = Path(worker_repo) / 'logs' / 'papers_workers'
    for identifier, (task, job) in sorted(live.items()):
        version = cache_history._revision(logs, root, task, job, known)
        grouped.setdefault(version, []).append(identifier)
    review = False
    for version, identifiers in sorted(grouped.items()):
        state = 'check launch log'
        if version != 'unknown':
            try:
                changes = _git(TESTS.parent, 'diff', '--no-ext-diff', '--name-only',
                               version + '^{commit}', 'HEAD', '--', *_worker_paths())
                state = 'job files differ' if changes else 'job files match'
            except (OSError, subprocess.SubprocessError):
                state = 'cannot compare revisions'
        line = f'Active jobs | launch {version} | {len(identifiers)} | {state}'
        if state != 'job files match':
            review = True
            if not summary:
                line += ' | ' + ', '.join(identifiers)
        print(line)
    if review:
        print('Check active jobs before opening fast, full, reduced or the whole of either paper. '
              'A job can take another calculation under its earlier rules.')
    return not review


def report(root, check=None, worker_repo=None, *, fast_uncapped=False, scores=False,
           track=False, details=False, summary=False, original_folds=False):
    current = queue.papers_available(root, view_snapshot=True)
    cfg = current.settings()
    jobs = queue.my_jobs(strict=True)
    checked = list(job_status._checked_claims(current.state))
    retries = set(job_status.timeout_retries(current.state, checked=checked))
    live = _preview(current, cfg, retries)
    waiting = worker_queue.pending(root, jobs), worker_queue.pending(root, jobs, large=True)
    build_holds = {}
    ready = list(queue.papers_candidates(live, cfg, jobs, build_holds))
    print(f'Papers run {current.root}')
    from experiments.papers import full_winners
    print(full_winners.prediction_source(cfg))
    prefix = ''
    if worker_repo is not None and not _worker_code(worker_repo, current.root):
        print('Queue estimates assume the checked code is installed before waiting jobs start. '
              'Check the production checkout before adding jobs.')
        prefix = 'Estimate after updating the code | '
    if worker_repo is not None:
        _active_code(current.root, worker_repo, checked, jobs, summary=summary or original_folds)
    if original_folds:
        from experiments.papers import original_folds as originals
        invalid = originals.report(live, checked, ready, details=details)
        _coverage(live, ready, waiting, prefix + 'All currently open work')
        _finish(current, live, cfg, invalid)
        return
    print(main_augmentation.progress(live.state, cfg))
    if summary:
        _coverage(live, ready, waiting, prefix + 'Now')
    _counts(live, checked, ready, summary=summary)
    # Read progress before checking the saved scores. That check alone can
    # take longer than the interval used to warn about a missing job update.
    _warnings(live, checked, jobs, track=track, details=details, summary=summary,
              read_at=getattr(current, 'read_at', None))
    worker_queue.pending_rebuilds(live, ready, build_holds)
    job_status.retry_history(live.state, checked, details=details)
    from experiments.papers import paper_results, search_report
    invalid = scores and search_report.completed_pruned(live, show_scores=not summary)
    for line in paper_results.gaps(current.state, cfg):
        print(line)
    if not summary:
        _coverage(live, ready, waiting, prefix + 'Now')
        paused = _pause_preview(live, ready, jobs, retries, waiting, prefix)
    print(worker_queue.ready_breakdown(ready))
    ready_ids = {id(step['units'][key]) for _, step, key in ready}
    timeouts = Counter()
    for cluster, step, task, key, unit, status, reason, _, _ in checked:
        if status != 'active':
            job = (unit.get('job') or '?').split(':')[:2]
            retry = (task, step, key) in retries
            if summary and status == 'timeout':
                if not retry:
                    timeouts['check attempts'] += 1
                elif id(unit) in ready_ids:
                    timeouts['ready again'] += 1
                else:
                    timeouts['waiting on other requirements'] += 1
                continue
            note = 'check saved work'
            if retry:
                note = ('retry included in ready work' if id(unit) in ready_ids
                        else 'attempts left, waiting for other requirements')
            elif status == 'timeout':
                note = 'check attempts before retrying'
            print(f'Check {" ".join(job)} | {task} {step} {key} | {reason} | {note}')
    if timeouts:
        print(f'Timed out | {sum(timeouts.values())} still marked running | '
              + ' | '.join(f'{label} {timeouts[label]}' for label in
                           ('ready again', 'waiting on other requirements', 'check attempts')
                           if timeouts[label]))
    problems = []
    if not summary:
        for job in jobs:
            if job['partition'] == 'interactive':
                print(f"Interactive | {job['cluster']} {job['id']} {job['state']} | {job.get('left')} left"
                      f" | {job['mem_mb']} MiB")
        # The independent experiments can start before any augmented hybrid wins.
        problems = _first(live, jobs, retries, waiting, prefix, paused=paused)
    independent_ok = not problems
    checked_examples = None
    if not summary or check is not None:
        from slurm_scripts import papers_early_checks
        try:
            papers_early_checks.progress(current.root, cfg, state=current.state)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Private check history unavailable | {exc}')
    if check is not None:
        try:
            isolated = ledger.PapersLedger(check)
            isolated.load()
            if isolated.settings().get('worker_smoke') is not True:
                raise ValueError('Expected a separate search check for --check')
            if not summary:
                _augment(isolated, 'Isolated check', fast_uncapped)
            from experiments.papers.check_augmentation import progress
            checked_examples = progress(isolated.root)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            problems.append(f'Isolated check | {exc}')
            print(problems[-1])
    if summary:
        _finish(current, live, cfg, invalid)
        if problems:
            raise ValueError('Check the isolated run above.')
        return
    token = None
    try:
        settings, additions, token = _augment(current, 'Production', fast_uncapped)
        if additions:
            future = _preview(current, settings, retries, additions)
            print('After adding augmentation | ' + main_augmentation.progress(future.state, settings))
            after = list(queue.papers_candidates(future, settings, jobs))
            _coverage(future, after, waiting, prefix + 'With both searches')
            paused = _pause_preview(future, after, jobs, retries, waiting, prefix)
            if independent_ok:
                problems.extend(_first(future, jobs, retries, waiting, prefix, combined=True,
                                       paused=paused))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        problems.append(f'Production search preview | {exc}')
        print(problems[-1])
    _finish(current, live, cfg, invalid)
    if problems:
        raise ValueError('Check the incomplete previews above before changing the plan.')
    if token and checked_examples is False:
        print('The four hERG Ki examples still need verification. '
              'The first experiments can proceed after their own checks.')
        return
    if token:
        print(f'PRODUCTION_PREVIEW={token}')
    if token and worker_repo is not None and not prefix:
        print('After reviewing the ARC checks and this preview, add the searches with')
        print(_apply_line(worker_repo, current.root, settings, token))


def _check_worker_update(root):
    """Recheck jobs after the score audit. A running job can still import more code."""
    current = ledger.PapersLedger(root)
    state = current.load()
    waiting_for = set()
    for cluster, step, task, key, unit, status, *_ in job_status._checked_claims(state):
        if status in ('timeout', 'other final'):
            continue
        job = unit.get('job') or 'unknown job'
        waiting_for.add(f'{job} {task} {step} {key} ({status})')
    from experiments.papers import cache_history
    prefix = worker_queue.prefix(current.root)
    jobs = queue.my_jobs(strict=True)
    for cluster, number in cache_history.array_workers(current.root, jobs):
        waiting_for.add(f'{cluster}:{number} (array worker)')
    for job in jobs:
        if job['name'].startswith(prefix) and job['state'] != 'PD':
            waiting_for.add(f"{job['cluster']}:{job['id']} ({job['state']})")
    if waiting_for:
        raise ValueError('Leave the checkout unchanged while Papers jobs are active or unconfirmed. '
                         'Check ' + ', '.join(sorted(waiting_for)))
    print('Installation check | No active or unconfirmed Papers jobs for this run.')


_report_changes = job_progress.report_changes


def _finish(current, live, cfg, invalid):
    if current.settings() != cfg:
        raise ValueError('Settings changed. Repeat the report.')
    _report_changes(live.state, current.load(),
                    'Work changed during this report. The counts describe the initial snapshot.')
    print('Preview only. No settings, results or jobs changed.')
    if invalid:
        raise ValueError('Check the invalid search results above before changing the plan.')


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--run', required=True, type=Path)
    args.add_argument('--check', type=Path)
    args.add_argument('--worker-repo', type=Path, help='checkout used when the queued ARC jobs start')
    args.add_argument('--fast-uncapped', action='store_true',
                      help='include fast with uncapped augmentation in each preview')
    args.add_argument('--scores', action='store_true',
                      help='verify each completed pruned search and show inner scores by model')
    args.add_argument('--track', action='store_true',
                      help='save progress under logs/progress and compare with earlier checks')
    args.add_argument('--details', action='store_true',
                      help='show every active calculation and the saved details of earlier attempts')
    args.add_argument('--original-folds', action='store_true',
                      help='verify and account for every original pruned fold once, including '
                           'saved results awaiting correction. Add --details for task and fold names.')
    args.add_argument('--before-install', action='store_true',
                      help='repeat the job checks after verification before updating worker files')
    args.add_argument('--summary', action='store_true',
                      help='current work and job warnings only, without proposed changes. '
                           'With --scores, verify completed searches and show totals and errors.')
    a = args.parse_args(argv)
    if a.original_folds and (a.track or a.check or a.scores or a.fast_uncapped or a.summary):
        args.error('Use --original-folds with --run, optional --worker-repo and --details only.')
    if a.before_install and not (a.original_folds and a.worker_repo):
        args.error('Use --before-install with --original-folds and --worker-repo.')
    if a.summary and (a.details or a.fast_uncapped):
        args.error('Use --summary for current work. Omit it for --details or --fast-uncapped previews.')
    try:
        report(a.run, a.check, a.worker_repo, fast_uncapped=a.fast_uncapped, scores=a.scores,
               track=a.track, details=a.details, summary=a.summary, original_folds=a.original_folds)
        if a.before_install:
            _check_worker_update(a.run)
    except (ValueError, OSError, TypeError, KeyError, ImportError, AttributeError) as exc:
        args.error(str(exc))


if __name__ == '__main__':
    main()
