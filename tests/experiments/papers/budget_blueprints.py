"""Preserve the first C33 hybrid per model and verify a rebuild on the same fold."""
import hashlib
import json
import os
import re

from experiments.papers import search_inputs


def _hash(value):
    from experiments._shared import convert_numpy

    return hashlib.sha256(json.dumps(convert_numpy(value), allow_nan=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def inputs(task, fold, seed, train, test, views, y, groups, task_type, metric):
    """Identify the training inputs in order, without the held-out labels."""
    from kirby import _ranking

    digest = search_inputs.digest
    inner = None if groups is None else search_inputs._inner_splits(y, groups, task_type, seed)
    return _hash([task, task_type, metric, _ranking.identity(metric), fold, seed,
                  digest(train), digest(test), digest(y), inner, None if groups is None else digest(groups),
                  [(name, digest(x)) for name, x in views.items()]])


def _features(signature, train, test):
    return _hash([signature, search_inputs.digest(train), search_inputs.digest(test)])


def _identity(source, model, winner, saved):
    return _hash([source, model, winner['label'], winner['training_rows_score'],
                  winner['n_features_built'], winner['features_by_rep'],
                  saved['blueprint'], saved['features_sha256'], saved['tuned']])


def record(source, model, winner, blueprint, signature, train, test, tuned):
    from experiments._shared import convert_numpy

    saved = dict(blueprint=convert_numpy(blueprint.to_dict()), tuned=bool(tuned),
                 features_sha256=_features(signature, train, test))
    saved['sha256'] = _identity(source, model, winner, saved)
    return saved


def check(fold, model, winner, views):
    """The first hybrid can differ from another tied hybrid at the same budget."""
    from kirby.find_best_hybrid import Blueprint

    saved = winner['rebuild']
    raw = saved['blueprint']
    bp = Blueprint.from_dict(raw)
    if (_hash(bp.to_dict()) != _hash(raw)
            or type(saved['tuned']) is not bool
            or not all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)
                       for value in (fold['training_inputs_sha256'], saved['features_sha256']))
            or saved['sha256'] != _identity(fold['training_inputs_sha256'], model, winner, saved)
            or bp.objective != 'predictive' or bp.augmentation_strategy != 'none'
            or sorted(bp.reps) != sorted(views)
            or bp.metric != fold['metric'] or bp.lower_is_better is not fold['lower_is_better']
            or any(getattr(bp, k) != winner[k] for k in
                   ('budget', 'allocation_method', 'importance_method', 'step_size',
                    'internal_evaluator', 'rep_count'))):
        raise ValueError(f"Different c33 blueprint for {model} fold {fold['fold']}")
    return bp


def rebuild(data, task, source, *, fold, model, n_outer_folds, seed):
    """Return the checked blueprint and the exact matrices for this C33 model only.

    This check never adds a budget to a search or chooses which search to use.
    Predictions with changed training labels need their own selection.
    """
    import numpy as np
    from experiments import _shared
    from experiments.papers import budget_results, paper2, paper2_views
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, get_model, _resolve_metric, nested_cv_outer_folds

    if not os.environ.get('KIRBY_PAPERS_RUN'):
        raise ValueError('Expected a Papers run for a c33 rebuild')
    if type(fold) is not int or type(seed) is not int or type(n_outer_folds) is not int:
        raise ValueError('Invalid c33 fold, fold count or seed')
    folds = paper2.comparison_folds(task, 'c33', n_outer_folds)
    if fold not in folds or n_outer_folds != data['n_outer_folds']:
        raise ValueError(f'No matching c33 comparison for {task} fold {fold}')
    budget_results.validate(data, task, folds)
    selection = data['per_fold'][folds.index(fold)]
    if 'training_inputs_sha256' not in selection or model not in selection['models']:
        raise ValueError(f'No saved c33 blueprint for {task} fold {fold} {model}')
    winner = selection['models'][model]['hybrids'][0]
    bp = check(selection, model, winner, data['pool']['reps'])
    if winner['rebuild']['tuned']:
        raise ValueError('The saved c33 blueprint does not specify the fitted tuning settings')
    if (seed != bp.seed or bp.n_folds != DEFAULT_N_FOLDS or bp.task_type != source['task_type']
            or bp.input_kind != 'vector' or bp.tabular_transformation or bp.forced_augmentations
            or list(source['reps']) != list(bp.reps)):
        raise ValueError('Different c33 splits, prediction task or views')
    labels = np.asarray(source['labels'])
    groups = source['groups']
    reps = paper2_views.prepare(source)
    train, test = nested_cv_outer_folds(reps, labels, groups, n_outer_folds, seed, bp.task_type)[fold]
    views = paper2_views.fit(reps, train)
    paper2_views.check_saved(selection, views)
    x = {k: np.asarray(v)[train] for k, v in views.items()}
    y = labels[train]
    g = None if groups is None else np.asarray(groups)[train]
    expected = inputs(task, fold, seed, train, test, x, y, g, bp.task_type, bp.metric)
    if expected != selection['training_inputs_sha256']:
        raise ValueError('Different c33 training samples, labels, groups or views')
    estimator = get_model(model, bp.task_type, n_samples=len(train))
    metric, lower = _resolve_metric(bp.metric)
    if estimator is None or lower != bp.lower_is_better:
        raise ValueError('Different c33 model or metric')
    x_test = {k: np.asarray(v)[test] for k, v in views.items()}
    fitted, held, details = _shared.build_fold_hybrid(
        x, x_test, y, bp, groups=g, precomputed_alloc_scores=bp.rep_scores,
        **_shared.fold_hybrid_scoring_kwargs(bp, model=estimator, metric_fn=metric, lower_is_better=lower))
    signature = _shared.hybrid_feature_signature(details)
    width = winner['n_features_built']
    if (fitted.shape != (len(train), width) or held.shape != (len(test), width)
            or _features(signature, fitted, held) != winner['rebuild']['features_sha256']):
        raise ValueError('Different features from the first c33 hybrid')
    return bp, fitted, held
