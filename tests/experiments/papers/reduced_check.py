"""Run the dataset's reduced search on the original training samples at every budget."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import full_budget, full_check, ledger, plan, pruned_winners
from experiments.reduction_record import reduced_record, saved_record


def request(current, task, unit, *, launching=False, verify_only=True, cached=False):
    settings = current.settings(False)
    row = current.row(task)
    step = current.stage_of(row, plan.REDUCED_STEP)
    if (task not in plan.PAPER2_DATASETS or row['kind'] != 'dataset' or not step
            or unit not in step['units'] or unit not in plan.comparison_units(plan.REDUCED_STEP, task, 5)
            or settings.get('paper3_smoke') or settings['n_outer_folds'] != 5
            or settings['aug_conditions'] != ['none']):
        raise ValueError(f'Invalid reduced comparison for {task} {unit}')
    if launching:
        reason = current.hold_reason(row, step)
        if reason:
            raise ValueError(reason)
    req = ledger.reduction_request(settings, row, comparison=True)
    reason = current.reduction_hold(req)
    if reason:
        raise ValueError(reason)
    model, number = plan.REDUCED_UNIT_RE.fullmatch(unit).groups()
    fold = int(number)
    record = (saved_record(task, req) if cached else
              reduced_record(task, req, verify_only=verify_only))
    source = pruned_winners.load(current.root, settings, task, fold, verify=not cached)
    budget = min(source['models'][model]['top_budgets'])
    full_budget._check(task, fold, model, budget, source, 5)
    grid = dict(source['input_record']['general'], models=[model], **record['lists'])
    digest = hashlib.sha256(full_check._json([source['source_sha256'], source['input_record'],
                                              record['id'], grid]).encode()).hexdigest()
    root = current.root.resolve()
    cache = root / 'cache_reduced_check' / task / unit / digest
    full_check._plain(root, cache)
    full_check._plain(root, plan.result_file(root, plan.REDUCED_STEP, task, unit))
    ledger.check_cache(cache, settings.get('shared_cache'))
    full_budget._database(cache, task, 5, fold)
    return model, fold, source, record['id'], grid, cache


def hold(current, task, unit):
    """Refuse stale results before spending a worker attempt. Never scan scores here."""
    try:
        root = current.root.resolve()
        path = plan.result_file(root, plan.REDUCED_STEP, task, unit)
        full_check._plain(root, path)
        full_check._plain(root, root / 'cache_reduced_check' / task / unit)
        if not path.exists():
            return None
        if (not path.is_file() or path.stat().st_nlink != 1
                or path.stat().st_size > 2 * pruned_winners.MAX_BYTES):
            raise ValueError(f'Invalid reduced comparison file at {path}')
        model, fold, source, record_id, grid, cache = request(current, task, unit, cached=True)
        db = full_budget._database(cache, task, 5, fold)
        data = json.loads(path.read_text())
        expected = dict(prediction_task=task, unit=unit, model=model, fold=fold,
                        source_sha256=source['source_sha256'], grid=grid, db=str(db),
                        reduced_search_id=record_id, result_status='ok')
        checksum = data.pop('report_sha256', None)
        if (any(data.get(k) != v for k, v in expected.items())
                or checksum != full_check._checked(data, db)['report_sha256']):
            raise ValueError(f'Stale or incomplete reduced comparison at {path}')
    except (KeyError, AttributeError, TypeError, OSError, ValueError, RecursionError) as exc:
        return f'Cannot compare {task} {unit}. {exc}'
    return None


def environment(current, task, unit, *, verify_only):
    cache = request(current, task, unit, launching=True, verify_only=verify_only)[-1]
    return full_check._env(current.settings(False), cache)


def report(task, unit, args, result, timestamp):
    model, fold, source, record_id, grid, cache = args
    pruned = source['models'][model]
    direction = -1 if source['lower_is_better'] else 1
    loss = direction * (pruned['score'] - result['score'])
    return dict(result, prediction_task=task, unit=unit, model=model, fold=fold,
                result_status='ok', timestamp=timestamp, reduced_search_id=record_id,
                source_sha256=source['source_sha256'], grid=grid, metric=source['metric'],
                lower_is_better=source['lower_is_better'], pruned_score=pruned['score'],
                pruned_top_budgets=pruned['top_budgets'], loss_against_pruned=loss)


def validate(current, task, unit, data):
    args = request(current, task, unit)
    model, fold, source, _, grid, cache = args
    seconds = data.get('seconds')
    if (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0
            or type(data.get('resumed')) is not bool or not isinstance(data.get('timestamp'), str)):
        raise ValueError('Invalid reduced comparison timing')
    timestamp = datetime.fromisoformat(data['timestamp']).isoformat(timespec='seconds')
    path = full_budget._database(cache, task, 5, fold)
    result = full_budget._read(path, task, model, source, grid)
    result.update(seconds=seconds, resumed=data['resumed'])
    expected = report(task, unit, args, result, timestamp)
    if full_check._json(full_check._checked(expected, path)) != full_check._json(data):
        raise ValueError('Reduced comparison disagrees with the clean inputs or stored scores')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--unit', required=True)
    options = parser.parse_args(argv)
    root, task, unit = options.run.resolve(), options.dataset, options.unit
    current = ledger.PapersLedger(root)
    current.load()
    args = request(current, task, unit, launching=True)
    model, fold, source, _, grid, cache = args
    if os.environ.get('KIRBY_FULL_CHECK_CACHE') != str(cache):
        raise ValueError('Reduced comparison changed since dispatch')
    path = plan.result_file(root, plan.REDUCED_STEP, task, unit)
    if path.exists():
        validate(current, task, unit, json.loads(path.read_text()))
        return 0
    settings = current.settings(False)
    os.environ.update(full_check._env(settings, cache))
    full_check._prepare(settings, cache)
    result = full_budget.run_grid(task, fold, model, source, grid)
    data = full_check._checked(report(task, unit, args, result, ledger.now()), Path(result['db']))
    current = ledger.PapersLedger(root)
    current.load()
    validate(current, task, unit, data)
    full_check._save(root, path, data)
    print(f"{task} fold {fold}, {model}, {data['metric']}. Pruned {data['pruned_score']}, "
          f"reduced {data['score']}, loss {data['loss_against_pruned']}.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
