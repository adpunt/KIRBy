"""Score one importance method on a held-out fold of f44.

Supply raw views, training labels after the dataset's training rule and raw
test labels. The caller checks the internal and outer training folds kept the
same feature indices before passing the importance scores. Share singles
only across methods on this fold of this run.
"""
from importlib import import_module

import numpy as np

from kirby import hybrid
from kirby.models.ts_defaults import ts_model_input_kind

fbh = import_module('kirby.find_best_hybrid')


def _finite(value, what):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (float, int, np.integer, np.floating))
            or not np.isfinite(value)):
        raise ValueError(f'Missing or invalid {what}')
    return float(value)


def _winner(row, model, budget, method, settings, metric, lower, task_type, folds):
    bp = row['blueprint']
    if isinstance(bp, dict):
        bp = fbh.Blueprint.from_dict(bp)
    counts = {n if n is not None and n < len(settings['views']) else None
              for n in settings['rep_counts']}
    if (row['model'] != model or bp.budget != budget or bp.importance_method != method
            or bp.allocation_method not in settings['allocation_methods']
            or bp.internal_evaluator not in settings['internal_evaluators']
            or bp.input_kind != settings['input_kind'] or bp.tabular_transformation
            or bp.metric != metric or bp.lower_is_better != lower or bp.task_type != task_type
            or bp.objective != 'predictive' or bp.seed != settings['seed'] or bp.n_folds != folds
            or bp.rep_count not in counts or set(bp.reps) != set(settings['views'])
            or bp.augmentation_strategy != 'none' or bp.forced_augmentations or bp.kept_augmentations
            or any(row[k] != getattr(bp, k) for k in (
                'budget', 'allocation_method', 'internal_evaluator', 'importance_method'))):
        raise ValueError(f'Unexpected blueprint for {model}, {budget} features and {method}')
    if ts_model_input_kind(bp.internal_evaluator) != bp.input_kind:
        raise ValueError(f'Unexpected internal evaluator {bp.internal_evaluator}')
    _finite(row['score_mean'], 'inner score')
    if (np.shape(row['fold_scores']) != (folds,) or not np.isfinite(row['fold_scores']).all()
            or row.get('n_folds_asked') not in (None, folds)
            or row.get('n_folds_scored') != folds):
        raise ValueError('Incomplete inner scores')
    return bp


def _build(bp, train, test, labels, groups, importance, model, metric_fn,
           dataset, label_horizon, model_settings):
    views, _ = fbh.restrict_to_rep_count(
        {k: train[k] for k in bp.reps}, bp, context='f44')
    family = hybrid.NAMED_ALLOCATIONS.get(bp.allocation_method, (bp.allocation_method,))[0]
    if family not in ('performance_weighted', 'fixed'):
        raise ValueError(f'{bp.allocation_method} cannot reuse every supplied importance score')
    estimator = fbh.get_model(model, bp.task_type, n_samples=len(labels), **model_settings)
    if estimator is None:
        raise ValueError(f'Unavailable model {model}')
    allocation_metric = metric_fn
    period_scores = []
    if family == 'performance_weighted' and fbh._metric_reads_period(metric_fn):
        _, val = hybrid.internal_holdout_split(
            len(labels), labels, groups, input_kind=bp.input_kind,
            label_horizon=label_horizon, dataset_name=dataset)

        def allocation_metric(y, pred):
            # _score_rep_for_budget catches metric errors and substitutes R².
            # Require a completed daily IC calculation for every view below.
            with fbh._period_rows(groups, val):
                value = _finite(metric_fn(y, pred), 'daily IC for allocation')
            period_scores.append(value)
            return value

    # Same blueprint as apply_blueprint, with the internal training scores supplied.
    previous = hybrid.ts_evaluator_settings()
    try:
        hybrid.set_ts_evaluator_settings(model_settings)
        x, info = hybrid.create_hybrid(
            base_reps=views, labels=labels, groups=groups, model=estimator,
            precomputed_importance={k: importance[k] for k in views},
            allocation_method=bp.allocation_method, budget=bp.budget, step_size=bp.step_size,
            importance_method=bp.importance_method, internal_evaluator=bp.internal_evaluator,
            augmentations=None, augmentation_strategy=bp.augmentation_strategy,
            aug_per_source_budget=bp.aug_per_source_budget,
            forced_augmentations=bp.forced_augmentations,
            augmentation_margin=bp.augmentation_margin, augmentation_fraction=bp.augmentation_fraction,
            candidate_ranking=bp.candidate_ranking, augmentation_threshold=bp.augmentation_threshold,
            augmentation_budget=bp.augmentation_budget, aug_max_candidates=bp.aug_max_candidates,
            metric_fn=allocation_metric, lower_is_better=bp.lower_is_better, objective=bp.objective,
            is_clf=bp.task_type == 'classification', input_kind=bp.input_kind,
            label_horizon=label_horizon, dataset_name=dataset)
    finally:
        hybrid.set_ts_evaluator_settings(previous)
    if family == 'performance_weighted':
        if allocation_metric is not metric_fn and len(period_scores) != len(views):
            raise ValueError('Missing daily IC for allocation')
        scores = info.get('allocation_baseline_scores', {})
        if set(scores) != set(views) or not all(np.isfinite(s) for s in scores.values()):
            raise ValueError('Incomplete allocation scores')
    held = hybrid.apply_feature_selection({k: test[k] for k in views}, info)
    if not 0 < x.shape[-1] <= bp.budget or x.shape[1:] != held.shape[1:]:
        raise ValueError('Inconsistent feature counts after selection')
    return x, held


def score(inner, method, importance, train_views, train_labels, train_groups,
          test_views, test_labels, test_groups, *, settings, metric, task_type,
          label_horizon, singles):
    """Return one paired score per requested model and budget."""
    dataset, kind = settings['dataset'], settings['input_kind']
    models, views = settings['models'], set(settings['views'])
    metric_fn, lower = fbh._resolve_metric(metric)
    if settings['tune'] and any(not fbh._HP_SEARCH_SPACES.get(m) for m in models):
        raise ValueError('No tuning grid for a requested model')
    if (inner.dataset_name != dataset or inner.input_kind != kind or inner.tabular_transformation
            or inner.metric_name != metric or inner.lower_is_better != lower
            or inner.tune != settings['tune'] or inner.config_failures
            or method not in settings['methods'] or set(inner.baselines) != views
            or set(inner.best_by_model_budget) != set(models) or set(importance) != views
            or not set(singles).issubset(models)):
        raise ValueError('Incomplete or inconsistent inner search')
    for raw, y, groups in ((train_views, train_labels, train_groups),
                           (test_views, test_labels, test_groups)):
        if (set(raw) != views or not len(y) or np.shape(groups) != (len(y),)
                or np.shape(y) != (len(y),) or not np.isfinite(y).all()
                or any(len(v.shape) != 3 or v.shape[0] != len(y) for v in raw.values())):
            raise ValueError('Inconsistent views, labels or groups')
    if np.intersect1d(train_groups, test_groups).size or len(np.unique(train_groups)) < 2:
        raise ValueError('Expected separate training and test groups and a grouped internal split')
    model_settings = dict(epochs=settings['epochs'])
    if kind == 'per_time_step':
        if label_horizon is None:
            raise ValueError('Missing label horizon')
        model_settings['label_horizon'] = label_horizon
    preps, _ = fbh.fit_fold_preprocessing(
        train_views, prep_factory=fbh.grid_preprocessing_factory(dataset), dataset_name=dataset)
    if set(preps) != views:
        raise ValueError('Missing fold preprocessing')
    results = []
    for model in models:
        winners = inner.best_by_model_budget[model]
        if ts_model_input_kind(model) != kind or set(winners) != set(settings['budgets']):
            raise ValueError(f'Check model and budgets for {model}')
        train = fbh.transform_fold_views(train_views, preps, model_name=model)
        test = fbh.transform_fold_views(test_views, preps, model_name=model)
        baseline = {}
        folds = settings['n_folds']
        for name, by_model in inner.baselines.items():
            if (not train[name].shape[-1] or np.shape(importance[name]) != (train[name].shape[-1],)
                    or not np.isfinite(importance[name]).all()
                    or train[name].shape[1:] != test[name].shape[1:]):
                raise ValueError(f'Inconsistent importance scores or dimensions for {name}')
            baseline[name] = _finite(by_model[model], f'inner baseline for {name}')
            values = inner.baseline_fold_scores[name][model]
            if np.shape(values) != (folds,) or not np.isfinite(values).all():
                raise ValueError(f'Incomplete baseline for {name}')
        pick = (min if lower else max)(baseline, key=baseline.get)
        blueprints = [_winner(winners[b], model, b, method, settings, metric, lower, task_type, folds)
                      for b in settings['budgets']]

        def evaluate(x, held):
            value, _ = fbh._outer_fit_score(
                x, train_labels, held, test_labels, model, task_type, metric_fn,
                seed=settings['seed'], train_groups=train_groups, test_groups=test_groups,
                dataset_name=dataset, model_settings=model_settings,
                tuned_model=inner.tuned_models.get(model), tune_per_fold=inner.tune,
                tune_n_iter=inner.tune_n_iter)
            return _finite(value, f'held-out score for {model}')

        if model not in singles:
            singles[model] = dict(view=pick, score=evaluate(train[pick], test[pick]))
        if singles[model]['view'] != pick:
            raise ValueError(f'Best single view changed for {model}')
        single = _finite(singles[model]['score'], f'saved single score for {model}')
        for bp in blueprints:
            x, held = _build(bp, train, test, train_labels, train_groups, importance,
                             model, metric_fn, dataset, label_horizon, model_settings)
            results.append(dict(model=model, budget=int(bp.budget), hybrid=evaluate(x, held),
                                best_single_view=pick, best_single_score=single,
                                features=int(x.shape[-1]), allocation_method=bp.allocation_method,
                                internal_evaluator=bp.internal_evaluator))
    return results
