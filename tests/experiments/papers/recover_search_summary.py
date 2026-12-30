"""Verify a finished original Pruned search after a log or winner report error."""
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
WINNER_ERROR = 'TypeError: pruning_revisions() takes 2 positional arguments but 3 were given'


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


def _snapshot(current, task, *, missing=None, readonly=False):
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
    for fold in (range(5) if missing is None else (missing,)):
        key = f'search_f{fold}'
        work = step['units'][key]
        if missing is None:
            if work.get('status') != 'failed' or work.get('error') != _error(task, key):
                continue
        elif work.get('status') != 'failed':
            raise ValueError(f'{task} {key} is no longer a failed search. No recovery needed here.')
        log = runner.log_path(root, task, STEP, key)
        if (type(work.get('rc')) is not int or work['rc'] != (0 if missing is None else 1)
                or type(work.get('attempts')) is not int or work['attempts'] < 1
                or not work.get('job') or work.get('log') != str(log)
                or type(work.get('seconds')) not in (float, int)
                or not math.isfinite(work['seconds']) or work['seconds'] < 0
                or not work.get('ended') or work.get('summary_recovery') or current.experiment_skipped(key)):
            raise ValueError(f'Check the recorded attempt for {task} {key}')
        db, inputs = search_inputs._paths(cfg, task, 'pruned', fold)
        winners = pruned_winners._file(root, task, fold)
        stamps = [_private(root, path) for path in (log, db, inputs)]
        if missing is None:
            stamps.append(_private(root, winners))
        else:
            full_check._plain(root, winners)
            if winners.exists():
                raise ValueError(f'A winner report already exists at {winners}')
        audit._search_stamp(db)
        candidates[fold] = (dict(work), stamps, audit.pruning_revisions(db, task))
    if not candidates:
        return {}, None
    active = row.get('claim') or any(w.get('status') == 'running' for w in step['units'].values())
    if (active and not readonly) or current.stage_of(row, 'reps')['status'] != 'done':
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
    _show(task, fold, source, work, f'summary {distance} bytes from end before traceback')


def _show(task, fold, source, work, note):
    metric = 'AUROC' if source['metric'] == 'auc' else source['metric']
    scores = ' | '.join(f"{name} {result['score']:.8g} at "
                        + ', '.join(map(str, result['top_budgets'])) + ' features'
                        for name, result in sorted(source['models'].items()))
    print(f"{task} fold {fold} | verified inner {metric} | {scores} | "
          f"{work['seconds']} seconds | {note}")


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


def winner_failure(root, task, key, work):
    """Identify a log to verify. A traceback alone never establishes valid scores."""
    if (not re.fullmatch(r'search_f[0-4]', key) or work.get('status') != 'failed'
            or type(work.get('rc')) is not int or work['rc'] != 1):
        return False
    log = runner.log_path(root, task, STEP, key)
    if work.get('log') != str(log):
        return False
    try:
        _private(Path(root), log)
        if pruned_winners._file(root, task, int(key[-1])).exists():
            return False
        with log.open('rb') as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            tail = stream.read(65536).rstrip()
        return tail.endswith(b'\n' + WINNER_ERROR.encode())
    except (OSError, ValueError):
        return False


def _winner_trace(log, task, fold):
    """Recognise only the crash in save() after this attempt stored every model."""
    from experiments.decided_grid import decided_models

    models = sorted(decided_models(task))
    marker = f'{task} fold {fold}: searches stored in '
    summary = worker._latest_summary(log, marker)
    if (not models or not summary or not summary.endswith(f'; models {models}; failed []')
            or not re.fullmatch(r'\d+s', summary[len(marker):].split(';', 1)[0])):
        raise ValueError(f'Check the last completed search for {task} fold {fold}')
    command = f'/orchestrate/search_unit.py {task} --fold {fold} --n-folds 5'.encode()
    header = stored = trace = save = False
    last = b''
    with log.open('rb') as stream:
        while line := stream.readline(65536):
            line = line.rstrip()
            if not line:
                continue
            last = line
            if re.search(rb'=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d ', line):
                header = line.endswith(command)
                stored = trace = save = False
            elif line.startswith(marker.encode()):
                stored = header and line == summary.encode()
                trace = save = False
            elif line == b'Traceback (most recent call last):':
                trace = stored
                save = False
            elif trace and line.lstrip().startswith(b'File "'):
                save = bool(re.search(rb'/papers/pruned_winners\.py", line \d+, in save$', line))
    if not save or last != WINNER_ERROR.encode():
        raise ValueError(f'Expected the pruning_revisions error while saving {task} fold {fold}')


def missing_winner(root, task, fold, apply=None, *, report_work=None):
    """Check an original fold without a report. Never fit models or replace a winner."""
    if type(fold) is not int or fold not in range(5):
        raise ValueError('Specify an original fold between 0 and 4')
    current = ledger.PapersLedger(Path(root))
    enable_augmentation._paths(current)
    current.load()
    candidates, stamp = _snapshot(current, task, missing=fold, readonly=apply is None)
    work = candidates[fold][0]
    if report_work is not None and (apply is not None or report_work != work):
        raise ValueError('The reported attempt changed. Repeat the report.')
    _winner_trace(Path(work['log']), task, fold)
    cfg = current.settings(False)
    representation_cache.check_complete(cfg['cache_dir'], task)
    details, _ = search_inputs._saved(cfg, task, 'pruned', fold)
    source, raw, db, revision, pruning = pruned_winners._prepare(
        cfg, task, fold, details, method='none', verify=True)
    token = hashlib.sha256(stamp.encode() + raw).hexdigest()[:20]
    if apply is not None and token != apply:
        raise ValueError('The reviewed search changed. Repeat the preview.')
    if apply is None:
        current.load()
        if _snapshot(current, task, missing=fold, readonly=True)[1] != stamp:
            raise ValueError('The search changed during verification. Repeat the preview.')
        _show(task, fold, source, work, 'winner report missing')
        if report_work is not None:
            return token
        print(f'Preview only | --missing-winner {fold} --apply {token}')
        print('Wait for other searches on this task to finish before applying. No changes or submissions.')
        return token

    with current.locked():
        if _snapshot(current, task, missing=fold)[1] != stamp:
            raise ValueError('The search changed during verification. Repeat the preview.')
        path = pruned_winners._file(current.root, task, fold)
        pruned_winners._publish(path, task, 'none', raw, db, revision, pruning, exclusive=True)
        # The expensive score verification above was done outside the ledger lock.
        # Check the exact bytes, the database revision and the inputs once more.
        if path.read_bytes() != raw:
            raise ValueError(f'Winner report changed during recovery for {task} fold {fold}')
        pruned_winners.bound_inputs(current.root, cfg, task, fold, method='none')
        step = current.stage_of(current.row(task), STEP)
        restored = step['units'][f'search_f{fold}']
        restored['summary_recovery'] = dict(error=work.get('error'), cause=WINNER_ERROR, preview=token)
        restored.update(status='ok', error=None)
        current.close_stage_if_done(task, step)
        current.event(what='recover_pruned_winner', row=task, fold=fold, preview=token)
    _show(task, fold, source, work, 'winner restored from saved scores')
    print('Kept the previous error, attempt count and time. No searches rerun or jobs submitted.')
    return token


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--missing-winner', type=int, metavar='FOLD',
                        help='Check a missing original Pruned report after the pruning_revisions error.')
    parser.add_argument('--apply', metavar='REVIEWED_PREVIEW')
    args = parser.parse_args(argv)
    try:
        if args.missing_winner is None:
            review(args.run, args.dataset, args.apply)
        else:
            missing_winner(args.run, args.dataset, args.missing_winner, args.apply)
    except (KeyError, IndexError, ValueError, OSError, sqlite3.Error, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
