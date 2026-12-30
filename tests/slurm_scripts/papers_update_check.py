"""Preview a Papers worker update and reviewed antibody retries on one saved run.

Read Slurm and existing files only. Never change the live ledger, publish a
blueprint, release a retry, submit work, or replace the running worker.
"""
import argparse
from collections import Counter
from copy import copy, deepcopy
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.papers import (antibody_diagnostic as diagnostic, audit,
                                job_status, main_augmentation, original_folds,
                                retry_failed_searches as retry, search_report, worker_queue)
from slurm_scripts import papers_tonight as tonight, queue_ledgers as queue


def _proposals(current, checks):
    return retry.proposals(current, checks)


def _after(current, settings, timeouts, selected):
    """Only the copy receives the marks a reviewed retry would have in the ledger."""
    scratch = copy(current)
    scratch.state = deepcopy(current.state)
    proposed = tonight._preview(scratch, settings, timeouts)
    for (task, key), (_, proof) in selected.items():
        step = proposed.stage_of(proposed.row(task), retry.STEP)
        unit = step['units'][key]
        unit[diagnostic.REVIEW] = proof
        if step['status'] == 'done_with_failures':
            step.update(status='running', ended=None)
    return proposed


def _other_results(current, settings):
    """Original Pruned scores are checked by the per-fold report, once per fold."""
    saved = Counter()
    for task, record in current.state['rows'].items():
        for step in record['stages']:
            name = step['name']
            for key, work in step['units'].items():
                if work['status'] != 'ok':
                    continue
                if name == retry.STEP and main_augmentation.parse(settings, task, name, key)[1] == 'none':
                    continue
                try:
                    if not audit._verify_unit(current, task, name, key):
                        raise ValueError('No result check for this calculation')
                except search_report.ERRORS as exc:
                    raise ValueError(f'Check the saved result for {task} {name} {key}. {exc}') from exc
                saved[name] += 1
    for name, count in sorted(saved.items()):
        evidence = 'passed file and header checks' if name == 'reps' else 'verified'
        print(f'Saved | {name} | {count} {evidence}')
    return saved


def _reviewed_work(current, checks, timeouts, jobs, waiting, settings):
    selected = _proposals(current, checks)
    proposed = _after(current, settings, timeouts, selected)
    available = list(queue.papers_candidates(proposed, settings, jobs))
    eligible = {(item['dataset'], key) for item, step, key in available if step['name'] == retry.STEP}
    for task, title in diagnostic.CHECKS.items():
        keys = sorted(key for candidate, key in selected if candidate == task)
        if keys:
            ready = sum((task, key) in eligible for key in keys)
            print(f'{title} | {len(keys)} matched | {ready} ready after review | '
                  f'outer folds {", ".join(key.removeprefix("search_f") for key in keys)}')
    print(f'Review | distinct failed folds matched {len(selected)} | no retries released')
    if selected:
        tonight._coverage(proposed, available, waiting, 'Estimate after reviewed retries')
    return selected


def _description(ready):
    counts = Counter(tonight._name(step['name'], key) for _, step, key in ready)
    return ' | '.join(f'{label} {count}' for label, count in sorted(counts.items())) or 'none'


def _outlook(current, settings, timeouts, selected, jobs, waiting):
    """Use the same waiting jobs once per alternative. All changes are in memory."""
    from experiments.papers import enable_augmentation

    print('Queue preview | Each estimate includes the reviewed retries. Do not add the estimates together.')
    proposed = _after(current, settings, timeouts, selected)
    print('Ready after review | ' + _description(queue.papers_candidates(proposed, settings, jobs)))
    prefix = 'Estimate after review | '
    tonight._first(proposed, jobs, timeouts, waiting, prefix)
    try:
        future_settings, _, additions, _ = enable_augmentation._proposal(
            proposed, main_augmentation.METHODS)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f'Queue preview | Cannot check the additional Pruned searches | {exc}')
        return
    if not additions:
        print('Queue preview | Both additional Pruned searches are already in the plan.')
        return
    future = tonight._preview(proposed, future_settings, timeouts, additions)
    available = list(queue.papers_candidates(future, future_settings, jobs))
    print('Ready with capped and uncapped Pruned | ' + _description(available))
    tonight._coverage(future, available, waiting, prefix + 'With capped and uncapped Pruned')
    tonight._first(future, jobs, timeouts, waiting, prefix, combined=True)


def report(root, checks, *, outlook=False):
    current = queue.papers_available(root, view_snapshot=True)
    settings = current.settings()
    jobs = queue.my_jobs(strict=True)
    claims = list(job_status._checked_claims(current.state))
    timeouts = set(job_status.timeout_retries(current.state, checked=claims))
    live = tonight._preview(current, settings, timeouts)
    ready = list(queue.papers_candidates(live, settings, jobs))
    waiting = worker_queue.pending(root, jobs), worker_queue.pending(root, jobs, large=True)
    print(f'Checking saved results | {current.root}', flush=True)
    invalid = original_folds.report(live, claims, ready, details=True)
    if invalid:
        raise ValueError(f'Check {invalid} missing or invalid original folds before updating the worker')
    _other_results(live, settings)
    print('Ready with proposed code | ' + _description(ready))
    tonight._coverage(live, ready, waiting, 'Estimate with proposed code')
    selected = _reviewed_work(current, checks, timeouts, jobs, waiting, settings)
    if outlook:
        _outlook(current, settings, timeouts, selected, jobs, waiting)
    # The job may have finished during verification. Its heartbeat alone does
    # not change a diagnosis, but a new attempt or a changed input does.
    current.load()
    if current.settings() != settings or _proposals(current, checks) != selected:
        raise ValueError('The settings or the reviewed attempts changed during verification')
    tonight._report_changes(live.state, current.state,
                            'Work changed during verification. Counts describe the initial snapshot.')
    print('Preview only. No changes to the worker, attempts, settings, results or jobs.', flush=True)
    tonight._check_worker_update(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--check', action='append', required=True,
                        help='A completed check_ginkgo_... folder. Repeat for separate reports.')
    parser.add_argument('--outlook', action='store_true',
                        help='Also count ready work if the first experiments or additional Pruned searches open.')
    args = parser.parse_args(argv)
    try:
        report(args.run, args.check, outlook=args.outlook)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'Check before updating | {exc}\n')


if __name__ == '__main__':
    main()
