"""Open only the named experiments verified on hERG Ki or MoleculeACE.

This command neither submits jobs nor changes the search or the other experiments.
Run it from the checkout used by the waiting workers.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO / 'tests') not in sys.path:
    sys.path.insert(0, str(REPO / 'tests'))

from experiments.papers import (audit, early_experiments, job_status, ledger, moleculeace_check,
                                paper_start, plan, search_start, worker_queue)
from slurm_scripts import (papers_early_checks as checks, papers_install,
                           papers_tonight as report, queue_ledgers as queue)


EXPERIMENTS = {key: step for _, step, key in checks.CASES if step != 'reps'}
PAPERS = {**EXPERIMENTS, moleculeace_check.UNIT: 'paper3'}


def proposal(current, selected, *, moleculeace=None):
    """Validate both plans before changing either. Keep all earlier selections."""
    if (not selected or len(selected) != len(set(selected)) or set(selected) - PAPERS.keys()
            or (moleculeace_check.UNIT in selected) != (moleculeace is not None)):
        raise ValueError('Name each requested experiment once and supply a check only for MoleculeACE')
    previous = current.settings(False)
    if previous.get('experiments_search') != 'pruned':
        raise ValueError('Check the selected search before opening individual experiments')
    proposed = previous
    for paper in early_experiments.AVAILABLE:
        chosen = [key for key in selected if PAPERS[key] == paper]
        if chosen:
            proposed = paper_start.proposal(search_start.preview_reader(current, proposed),
                                            paper, only=chosen)
    unchanged = {k: v for k, v in proposed.items() if k != early_experiments.FIELD}
    if unchanged != {k: v for k, v in previous.items() if k != early_experiments.FIELD}:
        raise ValueError('Only the selected experiments can change')
    return proposed


def workers(current, proposed, selected, inputs=None):
    """Use current job status for both estimates and check every active worker."""
    jobs = queue.my_jobs(strict=True)
    checked = list(job_status._checked_claims(current.state))
    retries = set(job_status.timeout_retries(current.state, checked=checked))
    waiting = (worker_queue.pending(current.root, jobs),
               worker_queue.pending(current.root, jobs, large=True))

    def estimate(label, settings, files=None):
        example = report._preview(current, settings, retries, moleculeace=files)
        ready = list(queue.papers_candidates(example, settings, jobs))
        report._coverage(example, ready, waiting, label)
        return example, {(row['dataset'], key) for row, step, key in ready
                         if key in selected and step['name'] == PAPERS[key]}

    _, before = estimate('Now', current.settings(False))
    example, after = estimate('With selected experiments', proposed, inputs)
    previous = Counter(key for _, key in before)
    updated = Counter(key for _, key in after)
    for key in selected:
        label = 'MoleculeACE' if key == moleculeace_check.UNIT else key.upper()
        print(f'{label} | ready now {previous[key]} | after opening {updated[key]}')
        holds = Counter()
        for row in example.state['rows'].values():
            step = example.stage_of(row, PAPERS[key])
            if not step or key not in step['units'] or (row['dataset'], key) in after:
                continue
            state = step['units'][key]['status']
            if state in ('pending', 'failed'):
                why = example.step_hold(row, step) or example.unit_hold(row, step, key)
                holds[why or f'check the {state} calculation'] += 1
        for reason, count in holds.most_common(3):
            print(f'  {label} | {count} waiting | {reason}')
    report.check_workers(current.root, REPO, checked, jobs)


def _benchmark(current, check):
    """Only a successful private comparison can supply the production CSV files."""
    if check is None:
        return None, None
    result = plan.result_file(check, 'paper3', moleculeace_check.NAME, moleculeace_check.UNIT)
    if result.is_symlink() or not result.is_file():
        raise ValueError('Check the finished private MoleculeACE comparison')
    before = audit._stamp(result)
    inputs = moleculeace_check.checked_inputs(current, check)
    if before != audit._stamp(result):
        raise ValueError('The private MoleculeACE result changed during verification')
    return inputs, before


def _check_c04_distance(example):
    """Compare the earlier experiment with a fresh worker before opening C04."""
    from kirby.similarity import distance_config as distance

    # A waiting job has its own environment. The private result must also
    # match a worker launched without a distance override.
    fresh = distance.canonical(os.environ.get(distance.ENV_VAR, distance.DEFAULT_DISTANCE_METRIC))
    expected = example.get('distance_metric')
    methods = example.get('methods')
    if (not expected or expected != distance.DEFAULT_DISTANCE_METRIC
            or expected != fresh or expected != distance.get_distance_metric()
            or not isinstance(methods, dict) or not methods):
        raise ValueError('Check the hERG Ki C04 distance against the installed worker')
    for method, record in methods.items():
        scores = record.get('similarity') if isinstance(record, dict) else None
        if not isinstance(scores, dict) or scores.get('distance_metric') != expected:
            raise ValueError(f'Check the hERG Ki C04 distance for {method}')
    print(f'C04 | {expected} | {len(methods)} importance methods match the installed distance')


def open_checked(root, selected, *, apply=False, moleculeace=None):
    current = queue.papers_available(root, view_snapshot=True)
    path = current.root / ledger.SETTINGS_NAME
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError('Expected a separate production settings file')
    before = path.read_bytes()
    if current.settings(False) != json.loads(before):
        raise ValueError('The settings changed while checking the plan')
    proposed = proposal(current, selected, moleculeace=moleculeace)
    herg = [key for key in selected if key in EXPERIMENTS]
    if herg:
        private = checks.prepare(current.root, existing=True)
        print(f'Checking the saved hERG Ki examples in {private}')
        examples = checks.checked_examples(current.root, private, herg)
        if 'c04' in herg:
            _check_c04_distance(examples['c04'])
    inputs, stamp = _benchmark(current, moleculeace)
    if inputs:
        print('MoleculeACE | verified all 30 targets | only the input files can be copied')
    workers(current, proposed, selected, inputs)
    if not apply:
        print('Preview only. No settings, results or jobs changed.')
        return
    papers_install.verify(REPO, current.root, papers_install.head(REPO))
    with current.locked(write=False):
        if (path.read_bytes() != before or current.settings() != json.loads(before)
                or proposal(current, selected, moleculeace=moleculeace) != proposed):
            raise ValueError('The plan or settings changed. Check the selection again.')
        if herg and examples != checks.checked_examples(current.root, private, herg):
            raise ValueError('The verified hERG Ki results changed before opening')
        if inputs:
            if _benchmark(current, moleculeace) != (inputs, stamp):
                raise ValueError('The verified MoleculeACE result changed before opening')
            moleculeace_check.copy_inputs(current, *inputs)
        if current.settings(False) == proposed:
            print('The selected experiments were already open. Settings unchanged.')
            return
        paper_start.store_settings(path, proposed, before)
    labels = ['MoleculeACE' if key == moleculeace_check.UNIT else key.upper() for key in selected]
    print('Opened the requested experiments | ' + ', '.join(labels))
    print('All other switches are unchanged. No jobs submitted.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--run', type=Path, required=True, action='append')
    parser.add_argument('--only', required=True, action='append', nargs='+', choices=sorted(PAPERS))
    parser.add_argument('--moleculeace-check', type=Path, action='append')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(argv)
    if len(args.run) != 1 or len(args.only) != 1:
        parser.error('Give --run once and name all requested experiments after one --only.')
    directories = args.moleculeace_check or []
    if len(directories) != int(moleculeace_check.UNIT in args.only[0]):
        parser.error('Give --moleculeace-check once only when selecting ' + moleculeace_check.UNIT)
    try:
        lock = papers_install.protect_worker(REPO) if args.apply else None
        try:
            open_checked(args.run[0], args.only[0], apply=args.apply,
                         moleculeace=directories[0] if directories else None)
        finally:
            if lock is not None:
                lock.close()
    except (OSError, ValueError, LookupError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'Check the independent experiments. {exc}') from exc


if __name__ == '__main__':
    main()
