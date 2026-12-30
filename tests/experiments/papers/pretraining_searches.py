"""Compare pruned, full and reduced searches on one pretraining task and outer fold."""
import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import reduction_record
from experiments.papers import full_budget, full_check, ledger, plan, pruned_winners, search_inputs


def _location(root, task, unit):
    output = plan.result_file(root, plan.PRETRAINING_COMPARISON, task, unit)
    base = root / 'cache_pretraining_searches' / task / unit
    full_check._plain(root, output)
    full_check._plain(root, base)
    return base, output, int(plan.SEARCH_UNIT_RE.fullmatch(unit)[1])


def environment(root, settings, task, unit):
    base, _, _ = _location(Path(root).resolve(), task, unit)
    reason = ledger.excluded_search_hold(settings)
    if (reason or settings.get('open', {}).get(plan.PRETRAINING_COMPARISON) is not True
            or settings.get('paper3_smoke')):
        raise ValueError(reason or 'Pretraining comparisons are closed')
    if settings.get('worker_smoke') and Path(settings['cache_dir']).resolve() != Path(root).resolve() / 'cache':
        raise ValueError('Use the isolated worker cache')
    env = full_check._env(settings, base / 'pruned')
    env.update(KIRBY_SEARCH_PRUNING='calibrated',
               KIRBY_SEARCH_REPS_EXCLUDE=','.join(plan.REPS_EXCLUDED_REPS))
    return env


def _inputs(settings, task, fold, inputs, path):
    cfg = dict(settings['searches'][plan.REPS_EXCLUDED_SEARCH], pruning='calibrated')
    if ledger.excluded_search_hold(settings):
        raise ValueError('Pretraining exclusions or folds changed')
    search_inputs._validate(inputs, {'searches': {'pruned': cfg}}, task, 'pruned', fold, path)


def _bind_inputs(root, settings, base, task, fold, inputs, folds):
    """Compare the pretraining folds before publishing this fold or resuming a fit."""
    path = base / 'inputs.json'
    _inputs(settings, task, fold, inputs, path)
    splits = search_inputs.outer_split_hashes(task, folds, settings['n_outer_folds'])
    search_inputs.check_outer_fold(task, 'pretraining', fold, inputs, splits)
    db = full_budget._database(base / 'pruned', task, len(folds), fold)
    # Two jobs can arrive at their first fold together. Keep fitting and
    # hashing outside the lock, and check only the small saved records here.
    with ledger.PapersLedger(root).locked(write=False):
        for other in range(len(folds)):
            prior = base.parent / plan.SEARCH_UNIT.format(fold=other) / 'inputs.json'
            full_check._plain(root, prior)
            if not prior.exists():
                continue
            if not prior.is_file() or prior.stat().st_size > 2 ** 20:
                raise ValueError(f'Check pretraining inputs at {prior}')
            saved = json.loads(prior.read_text())
            if other == fold:
                if saved != inputs:
                    raise ValueError('Pretraining search inputs changed before restart')
                continue
            _inputs(settings, task, other, saved, prior)
            search_inputs.check_outer_fold(task, 'pretraining', other, saved, splits)
            for key in ('labels_sha256', 'groups_sha256', 'view_order', 'views_sha256'):
                if saved[key] != inputs[key]:
                    raise ValueError(f'{task} pretraining folds {fold} and {other} differ in {key}')
        if not path.exists():
            if search_inputs._unrecorded_work(db):
                raise ValueError('Missing pretraining search inputs before restart')
            full_check._save(root, path, inputs)


def _prune(root, settings, base, task, fold):
    from experiments._shared import search_on_fold
    from kirby.registry import require

    cache = base / 'pruned'
    full_check._prepare(settings, cache, representation_root=settings['cache_dir'])
    data, folds, inputs = full_budget.folds_and_inputs(task, fold, 5)
    _bind_inputs(root, settings, base, task, fold, inputs, folds)
    train = folds[fold][0]
    result = search_on_fold(
        data['reps'], data['labels'], data['groups'], train_idx=train, fold_i=fold,
        n_outer_folds=5, dataset_name=task, task_type=require(task).task_type,
        metric=inputs['metric'], seed=42, verbose=True, condition_suffix=inputs['condition'],
        tier='general', objective='predictive', require_complete_search=True,
        input_kind='vector', label_horizon=0)
    if (result.failures or set(result) != {'none'} or result['none'] is None
            or result['none'].config_failures):
        raise ValueError(f'Incomplete pruned pretraining search for {task} fold {fold}')


def _grids(source, reduction):
    for model, result in source['models'].items():
        grid = dict(source['input_record']['general'], models=[model])
        yield model, 'full', dict(grid, budgets=[min(result['top_budgets'])])
        yield model, 'reduced', dict(grid, **reduction['lists'])


def _comparison_source(settings, base, task, fold):
    """Check the pruned score inputs before a new fit or an interrupted comparison report."""
    cache = base / 'pruned'
    path = base / 'inputs.json'
    full_check._plain(base, path)
    inputs = json.loads(path.read_text())
    _inputs(settings, task, fold, inputs, path)
    db = full_budget._database(cache, task, 5, fold)
    source = pruned_winners.record_from_path(
        db, task, fold, 5, inputs['widths'], inner_folds=inputs['inner_folds'], verify=True)
    if any(source[k] != inputs[k] for k in ('widths', 'labels_hash', 'groups_hash')):
        raise ValueError('Pruned scores disagree with the training molecules')
    source['input_record'] = inputs
    reduction = reduction_record.pretraining_fold_record(cache, task, fold)
    return source, reduction


def _report(settings, base, task, fold, *, fit):
    source, reduction = _comparison_source(settings, base, task, fold)
    report = dict(prediction_task=task, fold=fold, result_status='ok', pruned=source,
                  reduction=reduction, full={}, reduced={})
    for model, kind, grid in _grids(source, reduction):
        dest = base / kind / model / reduction['id']
        full_check._plain(base, dest)
        if fit:
            full_check._prepare(settings, dest, representation_root=settings['cache_dir'])
            os.environ.update(KIRBY_CACHE_DIR=str(dest), KIRBY_SEARCH_PRUNING='none')
            full_budget.run_grid(task, fold, model, source, grid)
        result = full_budget._read(full_budget._database(dest, task, 5, fold),
                                   task, model, source, grid)
        report[kind][model] = dict(result, grid=grid)
    return report


def validate(root, settings, task, unit, data):
    base, _, fold = _location(Path(root).resolve(), task, unit)
    expected = _report(settings, base, task, fold, fit=False)
    if full_check._json(data) != full_check._json(expected):
        raise ValueError('Pretraining comparison differs from the saved fold searches')


def selected(root, settings, task, fold):
    """Verify the fold before returning its DNN score, settings and search directory."""
    from experiments.papers import pretraining_artifacts

    kind = plan.blueprint_search(settings)
    if kind not in plan.BLUEPRINT_SEARCHES:
        raise ValueError('Expected a pretraining comparison')
    unit = plan.SEARCH_UNIT.format(fold=fold)
    base, output, _ = _location(Path(root).resolve(), task, unit)
    report = json.loads(output.read_text())
    validate(root, settings, task, unit, report)
    inputs = report['pruned']['input_record']
    if kind == 'pruned':
        cache = base / kind
        grid = inputs['general']
        scores = report[kind]['models']['dnn']
    else:
        scores = report[kind]['dnn']
        cache = Path(scores['db']).parent.parent
        grid = scores['grid']
        inputs = dict(inputs, pruning=None)
    winners = ([(grid['budgets'][0], scores['winners'])] if kind == 'full' else
               [(b, scores['budgets'][str(b)]['winners']) for b in scores['top_budgets']])
    choices = {(scores['score'], budget, w['allocation_method'], w['importance_method'],
                w['internal_evaluator'], w['rep_count']) for budget, group in winners for w in group}
    if not choices:
        raise ValueError('Missing winning DNN configuration')
    digest = pretraining_artifacts.fingerprint(dict(search=kind, comparison=report))
    return cache, grid, inputs, choices, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--unit', required=True)
    args = parser.parse_args()
    root, task, unit = args.run.resolve(), args.dataset, args.unit
    settings = ledger.read_settings(root)
    env = environment(root, settings, task, unit)
    if any(os.environ.get(k) != v for k, v in env.items() if v):
        raise ValueError('Pretraining search environment differs from dispatch')
    base, output, fold = _location(root, task, unit)
    if output.exists():
        validate(root, settings, task, unit, json.loads(output.read_text()))
        return
    _prune(root, settings, base, task, fold)
    report = _report(settings, base, task, fold, fit=True)
    validate(root, ledger.read_settings(root), task, unit, report)
    full_check._save(root, output, report)


if __name__ == '__main__':
    main()
