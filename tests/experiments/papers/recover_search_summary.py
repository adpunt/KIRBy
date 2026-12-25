"""Verify pruned folds rejected solely because their summary was outside the log tail."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.orchestrate import runner
from experiments.papers import (audit, enable_augmentation, full_check, ledger, model_sweep, plan,
                                pruned_winners, representation_cache, search_inputs, worker)


STEP = 'search_pruned'


def _error(task, key):
    return f'ValueError: Missing search summary for {task} {STEP} {key} in the latest attempt'


def pending(root, task, fold, work):
    """Protect a successful process and its saved result while the summary is checked."""
    key = f'search_f{fold}'
    return (work.get('status') == 'failed' and work.get('error') == _error(task, key)
            and type(work.get('rc')) is int and work['rc'] == 0
            and work.get('log') == str(runner.log_path(root, task, STEP, key))
            and pruned_winners._file(root, task, fold).is_file())


def _private(root, path):
    full_check._plain(root, path)
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f'Expected a private file at {path}')
    return audit._stamp(path)[1:]


def _snapshot(current, task):
    """Only metadata under the lock. Any new attempt or changed file cancels the review."""
    root = enable_augmentation._paths(current)
    for path in (current.path, current.lock_path, current.events, current.md):
        if path.is_symlink() or path.exists() and path.stat().st_nlink != 1:
            raise ValueError('Expected private ledger files')
    cfg = current.settings()
    if (current.state.get('kind') != 'papers' or current.state.get('root') != str(root)
            or cfg.get('worker_smoke') or cfg.get('paper3_smoke')
            or Path(cfg['cache_dir']) != root / 'cache' or task not in plan.PAPER2_DATASETS):
        raise ValueError('Use the production Papers run and a registered prediction task')
    row = current.state['rows'].get(task)
    if not row or row.get('dataset') != task or row.get('kind') != 'dataset' or row.get('cut'):
        raise ValueError(f'Check the current task for {task}')
    step = current.stage_of(row, STEP)
    candidates = {}
    for fold in range(5):
        key = f'search_f{fold}'
        work = step['units'][key]
        if work.get('status') != 'failed' or work.get('error') != _error(task, key):
            continue
        log = runner.log_path(root, task, STEP, key)
        if (type(work.get('rc')) is not int or work['rc'] != 0
                or type(work.get('attempts')) is not int or work['attempts'] < 1
                or not work.get('job') or work.get('log') != str(log)
                or type(work.get('seconds')) not in (float, int)
                or not math.isfinite(work['seconds']) or work['seconds'] < 0
                or not work.get('ended') or work.get('summary_recovery') or current.experiment_skipped(key)):
            raise ValueError(f'Check the recorded attempt for {task} {key}')
        db, inputs = search_inputs._paths(cfg, task, 'pruned', fold)
        winners = pruned_winners._file(root, task, fold)
        stamps = [_private(root, path) for path in (log, db, inputs, winners)]
        audit._search_stamp(db)
        candidates[fold] = (dict(work), stamps, audit.pruning_revisions(db, task))
    if not candidates:
        return {}, None
    if (row.get('claim') or any(w.get('status') == 'running' for w in step['units'].values())
            or current.stage_of(row, 'reps')['status'] != 'done'):
        raise ValueError(f'Check the active claim or views for {task}')
    why = model_sweep.decision_hold(current, row, STEP, cfg)
    if why:
        raise ValueError(why)
    data = [str(root), current.state['created'], task, cfg, candidates]
    token = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()[:20]
    return candidates, token


def _verify(current, task, fold, work):
    key = f'search_f{fold}'
    log = Path(work['log'])
    # Recovery needs the actual verifier exception, not just a phrase in the
    # ledger. A library may have written many lines since the successful fit.
    with log.open('rb') as fh:
        fh.seek(max(0, fh.seek(0, 2) - 65536))
        tail = fh.read()
    error = _error(task, key).encode()
    trace = tail.rfind(b'Traceback (most recent call last):')
    if not tail.rstrip().endswith(error) or trace < 0:
        raise ValueError(f'Check the recorded verifier error for {task} {key}')
    original_size = log.stat().st_size - len(tail) + trace
    header = None
    last = None
    with log.open('rb') as fh:
        while line := fh.readline(65536):
            if re.match(rb'^=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d ', line):
                header = line.rstrip()
                last = None
            elif line.startswith(f'{task} fold {fold}: searches stored in '.encode()):
                last = fh.tell() - len(line)
    expected = f'/orchestrate/search_unit.py {task} --fold {fold} --n-folds 5'.encode()
    if not header or not header.endswith(expected) or last is None:
        raise ValueError(f'Check the last search command and summary for {task} {key}')
    distance = original_size - last
    if distance <= 65536:
        raise ValueError(f'The last 65,536 bytes contained this summary. Check {task} {key} separately.')
    worker.verify_search(current.root, task, STEP, key, log)
    source = pruned_winners.load(current.root, current.settings(False), task, fold,
                                 method='none', verify=True)
    metric = 'AUROC' if source['metric'] == 'auc' else source['metric']
    scores = ' | '.join(f"{name} {result['score']:.8g} at "
                        + ', '.join(map(str, result['top_budgets'])) + ' features'
                        for name, result in sorted(source['models'].items()))
    print(f"{task} fold {fold} | verified inner {metric} | {scores} | "
          f"{work['seconds']} seconds | summary {distance} bytes from end before traceback")


def review(root, task, apply=None):
    current = ledger.PapersLedger(Path(root))
    enable_augmentation._paths(current)
    current.load()
    candidates, token = _snapshot(current, task)
    if not candidates:
        print(f'{task} | no original pruned folds with this summary error. No changes.')
        return None
    if apply is not None and token != apply:
        raise ValueError('The reviewed search changed. Repeat the preview.')
    representation_cache.check_complete(current.settings(False)['cache_dir'], task)
    for fold, (work, _, _) in candidates.items():
        _verify(current, task, fold, work)
    if apply is None:
        current.load()
        if _snapshot(current, task)[1] != token:
            raise ValueError('The search changed during verification. Repeat the preview.')
        print(f'Preview only | {len(candidates)} verified folds | --apply {token}')
        print('No changes or submissions.')
        return token
    with current.locked():
        if _snapshot(current, task)[1] != token:
            raise ValueError('The search changed during verification. Repeat the preview.')
        step = current.stage_of(current.row(task), STEP)
        for fold in candidates:
            work = step['units'][f'search_f{fold}']
            work['summary_recovery'] = dict(error=work['error'], preview=token)
            work.update(status='ok', error=None)
        current.close_stage_if_done(task, step)
        current.event(what='recover_pruned_summaries', row=task, folds=list(candidates), preview=token)
    print(f'{task} | recovered {len(candidates)} verified folds. Times, attempts and previous errors retained.')
    print('No searches rerun. No jobs submitted.')
    return token


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--apply', metavar='REVIEWED_PREVIEW')
    args = parser.parse_args(argv)
    try:
        review(args.run, args.dataset, args.apply)
    except (KeyError, IndexError, ValueError, OSError, sqlite3.Error, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
