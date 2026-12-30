"""Compare a pruned model's best budget with the same unpruned search on one fold."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import ledger, plan as P, pruned_winners, full_budget


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _unit(task, unit):
    match = P.FULL_CHECK_UNIT_RE.fullmatch(unit)
    if (task not in P.PAPER2_DATASETS or not match or not 0 <= int(match[2]) < 5
            or str(int(match[2])) != match[2]):
        raise ValueError(f'Unknown Papers comparison {task} {unit}')
    return match[1], int(match[2])


def _request(root, settings, task, unit, *, verify=False):
    model, fold = _unit(task, unit)
    pruned_winners.bound_inputs(root, settings, task, fold)
    source = pruned_winners.load(root, settings, task, fold, verify=verify)
    if not source.get('input_record'):
        raise ValueError(f'{task} fold {fold} has no pruned search input record')
    selected = source['models'].get(model)
    if not selected or not selected.get('top_budgets'):
        raise ValueError(f'{task} fold {fold} has no pruned top budget for {model}')
    budget = min(selected['top_budgets'])
    if selected['budgets'][str(budget)]['score'] != selected['score']:
        raise ValueError(f'{task} fold {fold} has inconsistent pruned scores')
    digest = hashlib.sha256(_json([source['source_sha256'], source['input_record'],
                                  model, budget]).encode()).hexdigest()
    root = Path(root).resolve()
    cache = (root / 'cache_full_check' / task / f'f{fold}'
             / f'{model}_{budget}_{digest}')
    _plain(root, cache)
    _plain(root, P.result_file(root, P.FULL_CHECK_STEP, task, unit))
    ledger.check_cache(cache, None)
    full_budget._database(cache, task, settings['n_outer_folds'], fold)
    return model, fold, budget, source, cache


def _plain(root, path):
    """The run may be accessed through a mount alias. Its outputs must stay inside it."""
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if part == '..' or current.is_symlink():
            raise ValueError(f'Linked comparison path {current}')
        if current != path and current.exists() and not current.is_dir():
            raise ValueError(f'Expected a directory at {current}')


def _checked(report, db):
    """Bind the verified fields to the database revision without reading scores under lock."""
    # The device number can vary by compute node on the shared volume.
    revision = full_budget.audit._stamp(db)[1:]
    checksum = hashlib.sha256(_json([revision, report]).encode()).hexdigest()
    return dict(report, report_sha256=checksum)


def existing(root, settings, task, unit):
    """Read a report only if it still matches the pruned inputs and full database."""
    model, fold, budget, source, cache = _request(root, settings, task, unit)
    path = P.result_file(Path(root).resolve(), P.FULL_CHECK_STEP, task, unit)
    if path.exists():
        if (not path.is_file() or path.stat().st_nlink != 1
                or path.stat().st_size > 2 * pruned_winners.MAX_BYTES):
            raise ValueError(f'Invalid comparison file at {path}')
        report = json.loads(path.read_text())
        db = full_budget.source_path(cache, task, settings['n_outer_folds'], fold)
        identity = dict(prediction_task=task, unit=unit, fold=fold, model=model, budget=budget,
                        source=source, result_status='ok', db=str(db))
        if (not isinstance(report, dict) or not db.is_file()
                or any(report.get(k) != v for k, v in identity.items())):
            raise ValueError(f'Stale or incomplete comparison at {path}')
        # Earlier outputs are still checked against both stores by scan_disk,
        # outside the claim lock. Never spend an attempt on a stale report.
        if 'report_sha256' not in report:
            raise ValueError(f'Existing comparison needs verification. Run the worker '
                             f'without --no-sync and check {path} if still held.')
        checksum = report.pop('report_sha256')
        if checksum != _checked(report, db)['report_sha256']:
            raise ValueError(f'Stale or incomplete comparison at {path}')
        return dict(report, report_sha256=checksum)
    return None


def hold(root, settings, task, unit):
    """Check a comparison without opening the score database or creating files."""
    try:
        existing(root, settings, task, unit)
    except (OSError, KeyError, ValueError, TypeError, RecursionError, sqlite3.Error) as exc:
        return f'Cannot compare {task} {unit}. {exc}'
    return None


def _env(settings, cache):
    env = ledger.settings_env(settings, None)
    env.update(KIRBY_CACHE_DIR=str(cache), KIRBY_SEARCH_SPACE='full',
               KIRBY_SEARCH_PRUNING='none', KIRBY_TUNE='0', KIRBY_SEARCH_AUG='none',
               KIRBY_RESULT_DB='1', KIRBY_REDUCED_SEARCH='', KIRBY_STANDARD_PRUNED='',
               KIRBY_SEARCH_BUDGETS='', KIRBY_SEARCH_REPS_EXCLUDE='',
               KIRBY_SEARCH_REVERSE='', KIRBY_FULL_CHECK_CACHE=str(cache))
    return env


def environment(root, settings, task, unit):
    return _env(settings, _request(root, settings, task, unit)[-1])


def _prepare(settings, cache, *, representation_root=None):
    """Use the same representations and shared inputs as the pruned search."""
    shared = settings.get('shared_cache')
    ledger.check_cache(cache, shared)
    cache.mkdir(parents=True, exist_ok=True)
    reps = Path(representation_root or ledger.search_cache(settings, 'pruned')).absolute() / 'rep_cache'
    link = cache / 'rep_cache'
    if link.is_symlink():
        if not reps.is_dir() or link.resolve() != reps.resolve():
            raise ValueError(f'Unexpected representation link at {link}')
    elif reps.is_dir() and not link.exists():
        link.symlink_to(reps, target_is_directory=True)
    ledger.prepare_cache(cache, shared)


def _report(unit, model, fold, budget, source, full, timestamp):
    selected = source['models'][model]
    pruned = selected['budgets'][str(budget)]
    delta = full['score'] - pruned['score']
    return dict(result_status='ok', timestamp=timestamp,
                prediction_task=source['task'], unit=unit, fold=fold, model=model,
                budget=budget, top_budgets=selected['top_budgets'], metric=source['metric'],
                lower_is_better=source['lower_is_better'], pruned_score=pruned['score'],
                full_score=full['score'], pruned_winners=pruned['winners'],
                full_winners=full['winners'],
                overlap=any(w in full['winners'] for w in pruned['winners']),
                full_minus_pruned=delta, full_gain=-delta if source['lower_is_better'] else delta,
                configurations=full['configurations'], seconds=full['seconds'], db=full['db'],
                scores_sha256=full['scores_sha256'], source=source,
                **({'undefined_spearman': full['undefined_spearman']} if 'undefined_spearman' in full else {}))


def validate(root, settings, task, unit, data):
    """Rebuild every comparison from the two stores. Elapsed search time is recorded only."""
    try:
        model, fold, budget, source, cache = _request(root, settings, task, unit, verify=True)
        if not isinstance(data, dict) or data.get('source') != source:
            raise ValueError('Missing or changed pruned source')
        seconds = data.get('seconds')
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid search time in seconds')
        timestamp = datetime.fromisoformat(data['timestamp']).isoformat(timespec='seconds')
        full = full_budget.inspect_store(task, fold, model, budget, source, cache)
        expected = _report(unit, model, fold, budget, source, dict(full, seconds=seconds), timestamp)
        if 'report_sha256' in data:
            expected = _checked(expected, Path(full['db']))
        if _json(data) != _json(expected):
            raise ValueError('Comparison disagrees with the stored scores or configurations')
    except (KeyError, TypeError, OSError, OverflowError, sqlite3.Error) as exc:
        raise ValueError(f'Cannot verify {task} {unit}. {exc}') from exc


def _ready(root, settings, task, unit):
    _, fold = _unit(task, unit)
    current = ledger.PapersLedger(root)
    state = current.load()
    row = state['rows'].get(task)
    if (state.get('kind') != 'papers' or not row or row.get('dataset') != task
            or settings['open'].get(P.FULL_CHECK_STEP) is not True
            or task in settings.get('future_work', [])):
        raise ValueError(f'Comparison closed for {task}')
    if current.settings(False) != settings:
        raise ValueError(f'Settings changed before checking {task} fold {fold}')
    reason = current.comparison_wait(row, unit)
    if reason:
        raise ValueError(f'{task} fold {fold} has no completed standard pruned search. {reason}')
    planned = current.stage_of(row, P.FULL_CHECK_STEP)
    if not planned or unit not in planned['units']:
        raise ValueError(f'Missing comparison unit {unit}')


def _save(root, path, result):
    _plain(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as tmp:
        try:
            tmp.write(_json(result) + '\n')
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--unit', required=True)
    args = parser.parse_args(argv)
    root, task, unit = args.run.resolve(), args.dataset, args.unit
    settings = ledger.read_settings(root)
    _ready(root, settings, task, unit)
    model, fold, budget, source, cache = _request(root, settings, task, unit, verify=True)
    if os.environ.get('KIRBY_FULL_CHECK_CACHE', str(cache)) != str(cache):
        raise ValueError('Pruned source changed since the worker prepared the comparison')
    path = P.result_file(root, P.FULL_CHECK_STEP, task, unit)
    if path.exists():
        validate(root, settings, task, unit, json.loads(path.read_text()))
        print(f'Verified existing comparison {path}')
        return 0

    os.environ.update(_env(settings, cache))
    os.environ['KIRBY_PAPERS_RUN'] = str(root)
    full_budget._check(task, fold, model, budget, source, settings['n_outer_folds'])
    _prepare(settings, cache)
    result = full_budget.run_one(task, fold, model, budget, source)
    report = _report(unit, model, fold, budget, source, result, ledger.now())
    report = _checked(report, Path(result['db']))
    settings = ledger.read_settings(root)
    _ready(root, settings, task, unit)
    validate(root, settings, task, unit, report)
    _save(root, path, report)
    print(f"{task} fold {fold}, {model}, {budget} features, {source['metric']}. "
          f"Pruned {report['pruned_score']}, full {report['full_score']}. "
          f"{report['seconds']:.3f} seconds.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
