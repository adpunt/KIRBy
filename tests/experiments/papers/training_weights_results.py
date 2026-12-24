"""Verify C19 training weights, feature counts and held-out scores."""
import json
import math
import os

from experiments.papers import selected_features


VARIABLE = 'KIRBY_C19_MULTICLASS_AGREEMENT'


def request(settings, task):
    from experiments.dataset_policy import MULTICLASS_DATASETS
    if task not in MULTICLASS_DATASETS:
        return None
    by_task = (settings.get('paper2') or {}).get('c19_multiclass', {})
    choice = by_task.get(task) if isinstance(by_task, dict) else None
    if not choice:
        raise ValueError(f'waiting for the C19 sample weights for multiclass labels on {task}')
    if (not isinstance(choice, dict) or set(choice) != {'agreement', 'minimum'}
            or choice['agreement'] != 'same_label_fraction'
            or type(choice['minimum']) not in (int, float)
            or not 0 <= choice['minimum'] < 1):
        raise ValueError(f'Check C19 multiclass agreement and minimum weight for {task}')
    return dict(choice, neighbours=10)


def job_request(task):
    raw = os.environ.get(VARIABLE)
    return request({'paper2': {'c19_multiclass': json.loads(raw) if raw is not None else {}}}, task)


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c19 {where}')


def _positive(n):
    return type(n) is int and n > 0


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _median(fit):
    value = fit.get('importance_median')
    return _finite(value) and value >= 0


def undefined_pruning(condition, fit):
    """Only the empty strict selection can lack an importance-pruned fit."""
    from experiments.complexity.c19_importance_weighted_training import PRUNING_UNDEFINED

    return (condition == 'importance_pruned' and isinstance(fit, dict)
            and set(fit) == {'heldout', 'importance_median', 'n_above_median',
                             'n_features_fitted', 'undefined_reason'}
            and fit['undefined_reason'] == PRUNING_UNDEFINED and fit['heldout'] is None
            and type(fit['n_features_fitted']) is type(fit['n_above_median']) is int
            and fit['n_features_fitted'] == fit['n_above_median'] == 0 and _median(fit))


def _conditions(row, model, conditions, train, method, where):
    from experiments.complexity.c19_importance_weighted_training import MODELS_WITHOUT_SAMPLE_WEIGHT

    built = row['n_features_built']
    # Match _shared.cap_dimensions. Every condition starts from the same training matrix.
    cap = max(1, train - 1) if built > train else None
    width = cap or built
    _require('error' not in row and _positive(built) and _finite(row['train_row_score'])
             and row['scaling'] == dict(n_features_in=built, pca_capped_to=cap, importance_method=method)
             and set(row['conditions']) == set(conditions), f'{where} training features or conditions')
    for name in conditions:
        fit = row['conditions'][name]
        if name in ('sample_weighted', 'combined') and model in MODELS_WITHOUT_SAMPLE_WEIGHT:
            _require(fit == dict(heldout=None, not_run=MODELS_WITHOUT_SAMPLE_WEIGHT[model],
                                 sample_weight_rejected=True), f'{where} {name} GP restriction')
            continue
        if undefined_pruning(name, fit):
            continue
        _require(not any(k in fit for k in ('error', 'not_run', 'sample_weight_rejected', 'undefined_reason'))
                 and _finite(fit['heldout']) and _positive(fit['n_features_fitted']), f'{where} {name} fit')
        if name == 'importance_pruned':
            _require(_median(fit) and _positive(fit['n_above_median'])
                     and fit['n_features_fitted'] == fit['n_above_median'] <= width // 2,
                     f'{where} above-median feature count')
        else:
            _require(fit['n_features_fitted'] == width, f'{where} {name} width')


def _slots(fold, model, grid, widths, conditions, budget, where):
    from experiments.complexity import c19_importance_weighted_training as c19
    from kirby.find_best_hybrid import _matched_evaluator_name

    block = fold['models'][model]
    slots = block['slots']
    hybrids = [slots[name] for name in c19.HYBRID_SLOTS if name in slots]
    bases = [slots[name] for name in c19.BASE_SLOTS if name in slots]
    _require('error' not in block and hybrids and bases
             and set(slots) == set(c19.HYBRID_SLOTS[:len(hybrids)] + c19.BASE_SLOTS[:len(bases)])
             and len({r['rep'] for r in bases}) == len(bases)
             and len({r['label'] for r in hybrids}) == len(hybrids), f'{where} views and hybrids')
    short = c19._shortfall(1, budget, papers=True) if len(hybrids) == 1 else None
    _require(fold.get('hybrid_shortfall', {}).get(model) == short, f'{where} hybrid shortfall')
    base_short = fold.get('base_shortfall', {}).get(model)
    _require((len(bases) == 2 and base_short is None)
             or (len(bases) == len(widths) == 1 and bool(base_short)), f'{where} view shortfall')
    evaluators = {_matched_evaluator_name(model) if e == 'match' else e
                  for e in grid['internal_evaluators']}
    counts = {n if n is not None and n < len(widths) else None for n in grid['rep_counts']}
    for name, row in zip(c19.HYBRID_SLOTS, hybrids):
        selected_features.check_counts(
            row, widths, row['aug_condition'], row['budget'], row['n_features_built'],
            where=f'c19 {where} {name}')
        _require(row['kind'] == 'hybrid' and row['label'] and row['aug_condition'] in selected_features.conditions()
                 and row['budget'] in grid['budgets'] and (budget is None or row['budget'] == budget)
                 and row['allocation_method'] in grid['allocation_methods']
                 and row['importance_method'] in grid['importance_methods']
                 and row['internal_evaluator'] in evaluators and row['rep_count'] in counts,
                 f'{where} {name} hybrid settings or width')
        _conditions(row, model, conditions, fold['n_train'], row['importance_method'], f'{where} {name}')
    for name, row in zip(c19.BASE_SLOTS, bases):
        _require(row['kind'] == 'base' and row['n_features_built'] == widths[row['rep']]
                 and row['importance_method_rule'] == 'rank-1 hybrid of this model and fold',
                 f'{where} {name} view')
        _conditions(row, model, conditions, fold['n_train'], hybrids[0]['importance_method'], f'{where} {name}')


def validate(data, ds, count, *, settings=None):
    """Require every applicable condition on every outer fold."""
    from experiments import dataset_policy
    from experiments.complexity import c19_importance_weighted_training as c19
    from experiments.papers import additional_search, paper2_views, view_results
    from experiments.papers.search_inputs import expected_grid
    from kirby.registry import require

    try:
        info = require(ds)
        grid, _ = expected_grid(ds, 'full')
        models = [m for m in grid['models'] if m != 'knn']
        fp = data['input_fingerprint']
        additional_search.require_importance(fp, ds)
        if additional_search.mode('paper2', 'c19', ds):
            reduction = data['reduced_search_id']
            _require(isinstance(reduction, str) and reduction and fp['reduced_search_ids'] == {ds: reduction},
                     f'{ds} reduced search')
        budgets = sorted(grid['budgets'])
        budget = c19.DEFAULT_BUDGET if c19.DEFAULT_BUDGET in budgets else None
        expected = request(settings or {}, ds)
        _require(data.get('multiclass_agreement') == expected, f'{ds} sample weight rule')
        conditions = ['unweighted', 'feature_weighted', 'sample_weighted', 'combined', 'importance_pruned']
        folds = data['per_fold']
        _require(not data.get('error') and not data.get('skipped') and data.get('result_status', 'ok') == 'ok'
                 and data.get('has_computed_results', True) is True
                 and data['dataset'] == data.get('prediction_task', ds) == ds
                 and data['result_identity'] == c19.C19_RESULT_IDENTITY
                 and data['selection_scope'] == 'fold_train_rows' and data['task_type'] == info.task_type
                 and data['metric'] == data['metric_name'] == info.metric
                 and data['lower_is_better'] is info.lower_is_better
                 and models and data['models'] == models and data['models_without_factory'] == {}
                 and data['budget'] == c19.DEFAULT_BUDGET and data['budget_selected_at'] == budget
                 and data['decided_budgets'] == budgets and data['conditions'] == conditions
                 and data['conditions_dropped'] == [] and _positive(count)
                 and len(folds) == fp['n_splits'] == data['n_outer_folds'] == data['n_outer_folds_built'] == count,
                 f'{ds} models, conditions or folds')
        dims = data['_rep_dims']
        widths = dims['per_rep']
        _require(widths and sorted(widths) == data['representations'] == view_results._views(ds)
                 and not data['representations_outside_pruned_list'] and all(map(_positive, widths.values()))
                 and len(widths) == dims['n_reps'] and sum(widths.values()) == dims['total_dim']
                 and sorted([r, w] for r, w in widths.items()) == fp['reps'], f'{ds} view widths')
        total = view_results._check_folds(data, [fold['n_val'] for fold in folds])
        for i, fold in enumerate(folds):
            where = f'{ds} fold {i}'
            _require(type(fold['fold']) is int and fold['fold'] == i and not fold.get('error')
                     and not fold.get('model_errors') and not fold.get('search_failures')
                     and fold['selection_scope'] == 'fold_train_rows' and set(fold['models']) == set(models)
                     and _positive(fold['n_train']) and fold['n_train'] + fold['n_val'] == total,
                     f'{where} training samples or models')
            current = paper2_views.widths(fold, widths)
            for model in models:
                _slots(fold, model, grid, current, conditions, budget, f'{where} {model}')

        # The writer uses NaN for missing second hybrids, unsupported GP fits and empty selections.
        expected = c19._summarise(folds, models, conditions, info.lower_is_better, count)
        _require(json.dumps(data['per_space'], sort_keys=True) == json.dumps(expected, sort_keys=True),
                 f'{ds} fold scores or widths')
        wins = dict.fromkeys(conditions, 0)
        for block in expected.values():
            for result in block.values():
                wins[result['best_condition']] += 1
        _require(data['summary'] == dict(condition_wins=wins, most_winning_condition=max(wins, key=wins.get)),
                 f'{ds} winning conditions')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete c19 result for {ds} ({exc})') from exc
