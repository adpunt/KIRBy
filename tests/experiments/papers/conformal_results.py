"""Verify the C08 fits, held-out intervals or sets, and summaries for Papers."""
import json
import math
import os

from experiments.papers import selected_features


VARIABLE = 'KIRBY_C08_MISMATCHED_MODELS'


def request(settings, task, models=None):
    """Each original model has its own explicit list of other models to fit."""
    if models is None:
        from experiments.papers.plan import _registered_models
        models = [m for m in _registered_models(task) if m != 'knn']
    by_task = (settings.get('paper2') or {}).get('c08_mismatched_models', {})
    if not isinstance(by_task, dict):
        raise ValueError('Expected C08 mismatched models by prediction task')
    if len(models) <= 2:
        if task in by_task:
            raise ValueError(f'{task} has at most one other C08 model')
        return None
    pairs = by_task.get(task)
    if pairs is None:
        raise ValueError(f'waiting for the C08 mismatched models for {task}')
    if not isinstance(pairs, dict) or set(pairs) != set(models):
        raise ValueError(f'Expected C08 mismatched models for every model on {task}')
    for model, others in pairs.items():
        if (not isinstance(others, list) or not others
                or any(target not in models or target == model for target in others)
                or len(set(others)) != len(others)):
            raise ValueError(f'Check C08 mismatched models for {task} {model}')
    return pairs


def requested_by_job(task, models):
    raw = os.environ.get(VARIABLE)
    return request({'paper2': {'c08_mismatched_models': json.loads(raw) if raw is not None else {}}},
                   task, models)


def mismatches(target):
    # The original two-model results record one target as a string.
    if isinstance(target, list):
        return {f'mismatched__{model}': model for model in target}
    return {'mismatched': target}


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c08 {where}')


def _positive(n):
    return type(n) is int and n > 0


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _nan(x):
    return type(x) is float and math.isnan(x)


def _heldout(h, fold, model, info, where):
    from experiments import dataset_policy
    from experiments.complexity import c08_calibration as c08

    n, cal = fold['n_val'], h['n_cal']
    picp, q, ratio = h['picp'], h['conformal_q'], h['sharpness_ratio']
    classification = info.task_type == 'classification'
    _require('error' not in h and h['n_val'] == n and _positive(cal) and cal < fold['n_train']
             and h['conformal_level_clamped'] is (math.ceil((cal + 1) * .9) > cal)
             and _finite(picp) and 0 <= picp <= 1 and picp == round(picp * n) / n
             and _finite(q) and q >= 0 and h['cal_error'] == abs(picp - .9),
             f'{where} calibration')
    if classification:
        classes, size = h['n_classes'], h['avg_set_size']
        _require('mpiw' not in h and 'target_range' not in h and q <= 1
                 and _positive(classes) and classes <= fold['n_train'] - cal
                 and classes <= dataset_policy.MULTICLASS_DATASETS.get(info.name, 2)
                 and _finite(size) and 0 <= size <= classes and size == round(size * n) / n
                 and _finite(ratio) and ratio == size / classes, f'{where} prediction set')
        scale = classes
    else:
        scale, width = h['target_range'], h['mpiw']
        _require('avg_set_size' not in h and 'n_classes' not in h
                 and _finite(scale) and scale >= 0 and _finite(width) and width >= 0
                 and (_finite(ratio) and ratio == width / scale if scale else _nan(ratio)),
                 f'{where} interval')
    score, corr = h['val_score'], h['ue_corr']
    undefined = {'spearman': c08.CONSTANT_RANKS, 'auc': c08.ONE_CLASS}
    _require((_finite(score) and 'val_score_undefined' not in h)
             or (_nan(score) and info.metric in undefined
                 and h['val_score_undefined'] == undefined[info.metric]), f'{where} held-out score')
    # A single error rank can occur with perfect predictions. Regressors
    # without individual tree predictions supply no uncertainty vector.
    reasons = {c08.TOO_FEW} if n < 3 else {c08.CONSTANT_RANKS}
    if not classification and n >= 3 and model != 'rf':
        reasons.add(c08.NO_TREES)
    _require((n >= 3 and _finite(corr) and -1 <= corr <= 1 and 'ue_corr_undefined' not in h)
             or (_nan(corr) and h['ue_corr_undefined'] in reasons), f'{where} uncertainty correlation')
    return cal, scale


def _fit(fit, fold, model, info, condition, budget, widths, where, method='none'):
    built = fit['n_features_built']
    train = fit['train_row_score']
    missing = f'the per-fold search did not use these settings at {budget} features'
    _require('error' not in fit and 'skipped_reason' not in fit and _positive(built)
             and fit['budget_asked'] == budget
             and ((_finite(train) and 'train_row_score_note' not in fit)
                  or (train is None and condition not in ('single', 'optimal')
                      and fit['train_row_score_note'] == missing)), f'{where} fit')
    if budget is not None:
        _require(fit['fitted_model'] == model, f'{where} model')
        selected_features.check_counts(fit, widths, method, budget, built, where=f'c08 {where}')
    return _heldout(fit['heldout'], fold, model, info, where)


def _slots(data, fold, model, grid, info, widths, where):
    from experiments.complexity import c08_calibration as c08
    from kirby.find_best_hybrid import _matched_evaluator_name

    block = fold['models'][model]
    bases, hybrids = block['base'], block['hybrids']
    base_short = fold.get('base_shortfall', {}).get(model)
    short = ("the search on this fold's training samples gave 1 hybrid(s) with distinct features"
             if len(hybrids) == 1 else None)
    _require('error' not in block and 1 <= len(hybrids) <= 2
             and len({r['label'] for r in hybrids}) == len(hybrids)
             and fold.get('hybrid_shortfall', {}).get(model) == short
             and len({r['rep'] for r in bases}) == len(bases)
             and ((len(bases) == 2 and base_short is None)
                  or (len(bases) == len(widths) == 1 and bool(base_short))), f'{where} selected slots')
    splits = set()
    for i, row in enumerate(bases, 1):
        name = f'{where} base{i}'
        fit = row['conditions']['single']
        _require('error' not in row and row['slot'] == f'base{i}' and set(row['conditions']) == {'single'}
                 and fit['n_features_built'] == widths[row['rep']], f'{name} view')
        splits.add(_fit(fit, fold, model, info, 'single', None, widths, name))
    evaluators = {_matched_evaluator_name(model) if e == 'match' else e
                  for e in grid['internal_evaluators']}
    counts = {n if n is not None and n < len(widths) else None for n in grid['rep_counts']}
    for i, row in enumerate(hybrids, 1):
        name = f'{where} hybrid{i}'
        fits = row['conditions']
        targets = mismatches(data['mismatched_fitted_model'].get(model))
        expected = (set(c08.ALL_CONDITIONS) - {'mismatched'}) | set(targets)
        _require('error' not in row and row['slot'] == f'hybrid{i}' and set(fits) == expected
                 and set(c08.HYBRID_FIELDS) <= row.keys() and row['label'] and row['aug_condition'] in selected_features.conditions()
                 and row['budget'] in grid['budgets'] and row['rep_count'] in counts
                 and row['allocation_method'] in grid['allocation_methods']
                 and row['importance_method'] in grid['importance_methods']
                 and row['internal_evaluator'] in evaluators, f'{name} recipe or conditions')
        total = data['total_dim']
        under, reason = c08._underfit_for(row['budget'], total, data['budget_list'])
        budgets = {'optimal': row['budget'], 'underfit': under, 'overfit': total,
                   **dict.fromkeys(targets, total)}
        for condition, budget in budgets.items():
            fit = fits[condition]
            target = targets.get(condition, model)
            if target is None or budget is None:
                why = reason if budget is None else data['mismatched_not_run_reason'][model]
                _require(fit == dict(heldout=None, skipped_reason=why), f'{name} {condition} skip')
                continue
            splits.add(_fit(fit, fold, target, info, condition, budget, widths,
                             f'{name} {condition}', row['aug_condition']))
            if condition in targets:
                _require(fit['features_by_rep'] == fits['overfit']['features_by_rep'],
                         f'{name} {condition} features')
    return splits


def validate(data, ds, count, *, settings=None):
    """Check the actual fits before a saved C08 result can satisfy a Papers unit."""
    from experiments import dataset_policy  # noqa: F401  Register prediction tasks.
    from experiments.complexity import c08_calibration as c08
    from experiments.papers import additional_search, view_results
    from experiments.papers.search_inputs import expected_grid
    from kirby.registry import require

    try:
        info = require(ds)
        grid, _ = expected_grid(ds, 'full')
        models = [m for m in grid['models'] if m != 'knn']
        fp = data['input_fingerprint']
        additional_search.require_importance(fp, ds)
        if additional_search.mode('paper2', 'c08', ds):
            reduction = data['reduced_search_id']
            _require(isinstance(reduction, str) and reduction and fp['reduced_search_ids'] == {ds: reduction},
                     f'{ds} reduced search')
        folds = data['per_fold']
        _require(not data.get('error') and not data.get('skipped') and data.get('result_status', 'ok') == 'ok'
                 and data.get('has_computed_results', True) is True
                 and data['dataset'] == data.get('prediction_task', ds) == ds
                 and data['result_identity'] == c08.C08_RESULT_IDENTITY
                 and data['selection_scope'] == 'fold_train_rows' and data['task_type'] == info.task_type
                 and data['metric_name'] == info.metric and data['lower_is_better'] is info.lower_is_better
                 and models and data['models'] == models and data['models_without_factory'] == {}
                 and data['budget_list'] == sorted(grid['budgets'])
                 and data['conditions_requested'] == list(c08.ALL_CONDITIONS)
                 and _positive(count) and _positive(fp['n_samples'])
                 and len(folds) == fp['n_splits'] == data['n_outer_folds'] == data['n_outer_folds_built'] == count,
                 f'{ds} models, conditions or folds')
        chosen = request(settings or {}, ds, models)
        other = data['mismatched_fitted_model']
        expected = chosen if chosen is not None else {
            m: next(o for o in models if o != m) for m in models if len(models) == 2}
        skipped = {m: f'not run: {ds} has one decided model ({m}), so there is no other model to fit'
                   for m in models if len(models) == 1}
        rule = c08.EXPLICIT_MISMATCHED_RULE if chosen is not None else c08.MISMATCHED_RULE
        _require(data['mismatched_rule'] == rule and data['mismatched_not_run_reason'] == skipped
                 and other == expected, f'{ds} mismatch')
        dims = data['_rep_dims']
        widths = dims['per_rep']
        _require(widths and sorted(widths) == data['representations'] == view_results._views(ds)
                 and all(map(_positive, widths.values())) and len(widths) == dims['n_reps']
                 and sum(widths.values()) == dims['total_dim'] == data['total_dim']
                 and sorted([r, w] for r, w in widths.items()) == fp['reps'], f'{ds} view widths')
        total = view_results._check_folds(data, [fold['n_val'] for fold in folds])
        for i, fold in enumerate(folds):
            where = f'{ds} fold {i}'
            _require(type(fold['fold']) is int and fold['fold'] == i and not fold.get('error')
                     and not fold.get('model_errors') and not fold.get('search_failures')
                     and fold['selection_scope'] == 'fold_train_rows' and set(fold['models']) == set(models)
                     and _positive(fold['n_train']) and fold['n_train'] + fold['n_val'] == total,
                     f'{where} training samples or models')
            from experiments.papers import paper2_views
            current = paper2_views.widths(fold, widths)
            splits = set()
            for model in models:
                splits.update(_slots(data, fold, model, grid, info, current, f'{where} {model}'))
            _require(len(splits) == 1, f'{where} calibration split or held-out scale')
        expected = c08._summarise(folds)
        _require(json.dumps(data['summary'], sort_keys=True) == json.dumps(expected, sort_keys=True),
                 f'{ds} summary of held-out scores')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete c08 result for {ds} ({exc})') from exc
