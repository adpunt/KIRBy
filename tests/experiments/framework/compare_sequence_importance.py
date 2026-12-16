"""Compare importance methods in separate hybrid searches outside the ledger.

On the server, list the candidate methods with --list per_series or
--list per_time_step. Use --settings FILE --output FOLDER per prediction task.
FILE must supply all of the following JSON fields.

* dataset, input_kind and loader_kwargs identify the task and loader arguments.
* views, methods, models, internal_evaluators, budgets, allocation_methods and
  rep_counts are lists. Use the fast tier models and the exact method names.
* n_outer_folds, n_folds (inner folds), seed, epochs, tune and adaptive_pruning
  specify the search. Explicit null for epochs requests the model table.

Each method gets the same folds. Read the scores and seconds in FOLDER.
An incomplete comparison returns a nonzero exit code.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
FIELDS = {'dataset', 'input_kind', 'views', 'methods', 'models', 'internal_evaluators',
          'budgets', 'allocation_methods', 'rep_counts', 'n_outer_folds', 'n_folds',
          'seed', 'epochs', 'tune', 'adaptive_pruning', 'loader_kwargs'}


def check(settings, datasets, candidates):
    if set(settings) != FIELDS:
        raise ValueError(f'Check missing or unexpected settings: {sorted(set(settings) ^ FIELDS)}')
    if settings['dataset'] not in datasets:
        raise ValueError('Choose a registered prediction task of the stated input kind')
    for key in ('views', 'methods', 'models', 'internal_evaluators', 'budgets',
                'allocation_methods', 'rep_counts'):
        values = settings[key]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f'{key} needs a nonempty list of distinct values')
    unknown = set(settings['methods']).difference(candidates)
    if unknown:
        raise ValueError(f'Unknown importance methods for the input kind: {sorted(unknown)}')
    for k in ('n_outer_folds', 'n_folds'):
        if type(settings[k]) is not int or settings[k] < 2:
            raise ValueError(f'Check {k}')
    if any(type(b) is not int or b <= 0 for b in settings['budgets']):
        raise ValueError('Budgets must be positive feature counts')
    if any(v is not None and (type(v) is not int or v <= 0) for v in settings['rep_counts']):
        raise ValueError('View counts must be positive or null')
    if type(settings['seed']) is not int or not isinstance(settings['loader_kwargs'], dict):
        raise ValueError('Supply an integer seed and an object of loader settings')
    if type(settings['tune']) is not bool or type(settings['adaptive_pruning']) is not bool:
        raise ValueError('Supply true or false for tune and adaptive_pruning')
    epochs = settings['epochs']
    if epochs is not None and (type(epochs) is not int or epochs <= 0):
        raise ValueError('Epochs must be a positive integer or null for the model table')


def check_rebuild(settings, apply_blueprint):
    """Refuse a search if its held-out rebuild cannot use the same settings."""
    from inspect import signature
    methods = settings['methods']
    networks = {name.split('@', 1)[1] for name in methods if '@' in name}
    reasons = []
    if settings['epochs'] is None and networks - {'fcn_placeholder', 'lstm_placeholder'}:
        reasons.append('the separate importance networks require explicit epochs')
    if networks and settings['epochs'] is not None and 'epochs' not in signature(apply_blueprint).parameters:
        reasons.append('apply_blueprint cannot pass epochs to the importance network')
    # create_hybrid takes the horizon for the walk-forward split, then omits
    # the horizon in both calls to compute_feature_importance. A separate
    # LSTM fit calls early_stopping_split and requires the horizon again.
    if 'lstm_placeholder' in networks:
        reasons.append('the LSTM importance fit during the rebuild receives no label horizon')
    # Each loader returns raw labels. Nested CV must apply the training rule
    # separately inside each fold, leaving held-out labels unchanged.
    if settings['dataset'].startswith(('qlib_csi300_alpha158', 'master_last_day_')):
        reasons.append('nested CV does not yet call the training-label transform for this task')
    if reasons:
        raise ValueError('Cannot score every requested method. ' + '. '.join(reasons))


def scores(result, settings, method, metric):
    """Require all requested models, folds and budgets in the task's own metric."""
    if result.metric_name != metric or result.n_outer_folds != settings['n_outer_folds']:
        raise ValueError('Wrong metric or outer fold count')
    records = []
    for model in settings['models']:
        summary = result.by_model[model]
        for budget in settings['budgets']:
            block = result.by_model_budget[model][budget]
            for fold in range(settings['n_outer_folds']):
                bp = block['blueprints_per_fold'][fold]
                hybrid = block['fold_scores'][fold]
                single = summary['best_single_fold_scores'][fold]
                width = block['n_features_per_fold'][fold]
                single_name = summary['best_single_reps_per_fold'][fold]
                if (bp is None or bp.importance_method != method or bp.budget != budget
                        or bp.input_kind != settings['input_kind'] or bp.tabular_transformation
                        or bp.allocation_method not in settings['allocation_methods']
                        or single_name not in settings['views']
                        or not width or any(v is None or not math.isfinite(v)
                                            for v in (hybrid, single))):
                    raise ValueError(f'Incomplete comparison for {model}, {budget} features, fold {fold}')
                records.append(dict(model=model, fold=fold, budget=budget,
                                    features=int(width), hybrid=float(hybrid),
                                    best_single_view=single_name,
                                    best_single_score=float(single),
                                    allocation_method=bp.allocation_method,
                                    internal_evaluator=bp.internal_evaluator))
    return records


def complete(record, settings):
    expected = {(model, budget, fold) for model in settings['models']
                for budget in settings['budgets'] for fold in range(settings['n_outer_folds'])}
    entries = record.get('scores', [])
    return (record.get('status') == 'ok' and len(entries) == len(expected)
            and {(s['model'], s['budget'], s['fold']) for s in entries} == expected
            and all(math.isfinite(s['hybrid']) and math.isfinite(s['best_single_score'])
                    and s['best_single_view'] in settings['views']
                    and s['allocation_method'] in settings['allocation_methods']
                    and s['features'] > 0 for s in entries))


def compare(settings, data, metric, task_type, evaluate, output, input_hash):
    if data['input_kind'] != settings['input_kind'] or data['dataset_name'] != settings['dataset']:
        raise ValueError('The loader returned a different task or kind of input')
    if data.get('tabular_transformation') or data.get('groups') is None:
        raise ValueError('Expected sequence views and groups for every sample')
    views = {name: data['reps'][name] for name in settings['views']}
    search = {k: settings[k] for k in ('models', 'internal_evaluators', 'budgets',
              'allocation_methods', 'rep_counts', 'n_outer_folds', 'n_folds',
              'seed', 'epochs', 'input_kind', 'tune', 'adaptive_pruning')}
    if settings['input_kind'] == 'per_time_step':
        search['label_horizon'] = data['label_horizon']
        if search['label_horizon'] is None:
            raise ValueError('Missing label horizon for walk-forward folds')
    identity = dict(content=input_hash(views, data['labels'], data['groups']),
                    label_horizon=search.get('label_horizon'), task_type=task_type,
                    metric=metric)
    failures = []
    for method in settings['methods']:
        unit = dict(settings, methods=[method])
        key = hashlib.sha256(json.dumps([unit, identity], sort_keys=True).encode()).hexdigest()
        path = output / (key + '.json')
        if path.exists():
            old = json.loads(path.read_text())
            if old['settings'] != unit or old['metric'] != metric or old['inputs'] != identity:
                raise ValueError(f'Conflicting result at {path}')
            if complete(old, unit):
                print(f'Already scored {method} in {path}', flush=True)
                continue
        record = dict(settings=unit, metric=metric, inputs=identity)
        start = time.monotonic()
        try:
            result = evaluate(base_reps=views, labels=data['labels'], groups=data['groups'],
                              dataset_name=settings['dataset'], task_type=task_type, metric=metric,
                              importance_methods=[method], speed='fast', tier='general', cache=True,
                              tabular_transformation=False, augmentation_strategy='none',
                              cache_dir=str(output / 'searches' / key), **search)
            record['scores'] = scores(result, settings, method, metric)
            record.update(status='ok', lower_is_better=bool(result.lower_is_better))
        except Exception as exc:
            record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            failures.append(method)
        record['seconds'] = time.monotonic() - start
        tmp = path.with_suffix(f'.{os.getpid()}.part')
        tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + '\n')
        os.replace(tmp, path)
        print(f"{method} {record['status']} in {record['seconds']:.1f} seconds, {path}", flush=True)
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list', choices=('per_series', 'per_time_step'))
    mode.add_argument('--settings', type=Path)
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests'), str(ROOT / 'tests/experiments')]
    from kirby.find_best_hybrid import nested_cv_evaluate, ts_importance_methods_for, _fold_input_hash
    if a.list:
        print(*ts_importance_methods_for(a.list), sep='\n')
        return 0
    if not a.output:
        ap.error('--settings requires --output')
    from experiments import dataset_policy as policy
    from experiments._shared import load_data, _resolve_search_metric
    settings = json.loads(a.settings.read_text())
    kind = settings['input_kind']
    datasets = {'per_series': policy.PER_SERIES_DATASET_NAMES,
                'per_time_step': policy.PER_TIME_STEP_DATASET_NAMES}[kind]
    check(settings, datasets, ts_importance_methods_for(kind))
    from kirby.find_best_hybrid import apply_blueprint
    check_rebuild(settings, apply_blueprint)
    from kirby.models.ts_defaults import default_models_for, default_internal_evaluators_for
    for key, names in [('models', default_models_for(kind, 'fast')),
                       ('internal_evaluators', default_internal_evaluators_for(kind, 'fast'))]:
        unknown = set(settings[key]).difference(names)
        if unknown:
            ap.error(f'{sorted(unknown)} unavailable in the {kind} fast tier for {key}')
    ds = settings['dataset']
    data = load_data(ds, loader_kwargs=settings['loader_kwargs'])
    metric, task = _resolve_search_metric(data['labels'], task_type=data['task_type'],
                                          dataset_name=ds, domain=data.get('domain'))
    a.output.mkdir(parents=True, exist_ok=True)
    return int(bool(compare(settings, data, metric, task, nested_cv_evaluate, a.output,
                            _fold_input_hash)))


if __name__ == '__main__':
    raise SystemExit(main())
