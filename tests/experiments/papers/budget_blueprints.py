"""Preserve the selected C33 hybrids and verify each rebuild on the same training fold."""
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
    parts = [source, model, winner['label'], winner['training_rows_score'],
             winner['n_features_built'], winner['features_by_rep'],
             saved['blueprint'], saved['features_sha256'], saved['tuned']]
    if 'inner_scores' in winner:
        parts.extend([winner['slot'], winner['inner_scores']])
    return _hash(parts)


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


def _prepare(data, task, source, fold, n_outer_folds, seed, settings):
    """Prepare the training and held-out features once for all the selected models."""
    import numpy as np
    from experiments.papers import budget_results, budget_schedule, paper2_views
    from kirby.find_best_hybrid import nested_cv_outer_folds

    if not os.environ.get('KIRBY_PAPERS_RUN'):
        raise ValueError('Expected a Papers run for a c33 rebuild')
    if type(fold) is not int or type(seed) is not int or type(n_outer_folds) is not int:
        raise ValueError('Invalid c33 fold, fold count or seed')
    folds = budget_schedule.comparison_folds(settings or {}, task, n_outer_folds)
    if fold not in folds or n_outer_folds != data['n_outer_folds']:
        raise ValueError(f'No matching c33 comparison for {task} fold {fold}')
    budget_results.validate(data, task, folds)
    selection = data['per_fold'][folds.index(fold)]
    if 'training_inputs_sha256' not in selection:
        raise ValueError(f'No saved c33 blueprint for {task} fold {fold}')
    labels = np.asarray(source['labels'])
    groups = source['groups']
    reps = paper2_views.prepare(source)
    train, test = nested_cv_outer_folds(reps, labels, groups, n_outer_folds, seed, source['task_type'])[fold]
    views = paper2_views.fit(reps, train)
    paper2_views.check_saved(selection, views)
    x = {k: np.asarray(v)[train] for k, v in views.items()}
    y = labels[train]
    g = None if groups is None else np.asarray(groups)[train]
    expected = inputs(task, fold, seed, train, test, x, y, g, source['task_type'], selection['metric'])
    if expected != selection['training_inputs_sha256']:
        raise ValueError('Different c33 training samples, labels, groups or views')
    x_test = {k: np.asarray(v)[test] for k, v in views.items()}
    return selection, x, x_test, y, g


def _blueprint(data, task, source, selection, seed, model, rank):
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS

    fold = selection['fold']
    if model not in selection['models']:
        raise ValueError(f'No saved c33 blueprint for {task} fold {fold} {model}')
    choices = selection['models'][model]['hybrids']
    if type(rank) is not int or not 1 <= rank <= len(choices) or 'rebuild' not in choices[rank - 1]:
        raise ValueError(f'No saved c33 hybrid {rank} for {task} fold {fold} {model}')
    winner = choices[rank - 1]
    bp = check(selection, model, winner, data['pool']['reps'])
    if winner['rebuild']['tuned']:
        raise ValueError('The saved c33 blueprint does not specify the fitted tuning settings')
    if (seed != bp.seed or bp.n_folds != DEFAULT_N_FOLDS or bp.task_type != source['task_type']
            or bp.input_kind != 'vector' or bp.tabular_transformation or bp.forced_augmentations
            or list(source['reps']) != list(bp.reps)):
        raise ValueError('Different c33 splits, prediction task or views')
    return winner, bp


def _build(model, rank, winner, bp, x, x_test, y, g):
    from experiments import _shared
    from kirby.find_best_hybrid import get_model, _resolve_metric

    estimator = get_model(model, bp.task_type, n_samples=len(y))
    metric, lower = _resolve_metric(bp.metric)
    if estimator is None or lower != bp.lower_is_better:
        raise ValueError('Different c33 model or metric')
    fitted, held, details = _shared.build_fold_hybrid(
        x, x_test, y, bp, groups=g, precomputed_alloc_scores=bp.rep_scores,
        **_shared.fold_hybrid_scoring_kwargs(bp, model=estimator, metric_fn=metric, lower_is_better=lower))
    signature = _shared.hybrid_feature_signature(details)
    width = winner['n_features_built']
    n_test = len(next(iter(x_test.values())))
    if (fitted.shape != (len(y), width) or held.shape != (n_test, width)
            or _features(signature, fitted, held) != winner['rebuild']['features_sha256']):
        raise ValueError(f'Different features from the selected c33 hybrid {rank}')
    return bp, fitted, held


def rebuild(data, task, source, *, fold, model, n_outer_folds, seed, rank=1, settings=None):
    """Return the checked blueprint and the exact matrices for the requested hybrid."""
    selection, *arrays = _prepare(data, task, source, fold, n_outer_folds, seed, settings)
    winner, bp = _blueprint(data, task, source, selection, seed, model, rank)
    return _build(model, rank, winner, bp, *arrays)


def verified(data, task, source, *, fold, n_outer_folds, seed, settings=None):
    """Recheck each fold's inputs. Remember only which exact rebuilds passed in this process."""
    from experiments import _shared

    selection, x, held, y, g = _prepare(data, task, source, fold, n_outer_folds, seed, settings)
    # The training signature deliberately omits held-out features. Include
    # their values here because both matrices must match a previous rebuild.
    test = _hash([(name, search_inputs.digest(a)) for name, a in held.items()])
    for model, selected in selection['models'].items():
        for rank, entry in enumerate(selected['hybrids'], 1):
            winner, bp = _blueprint(data, task, source, selection, seed, model, rank)
            key = ('c33-rebuild', os.environ['KIRBY_PAPERS_RUN'], task, fold, model, rank,
                   winner['rebuild']['sha256'], test)
            if key not in _shared._FOLD_SEARCH_MEMO:
                _build(model, rank, winner, bp, x, held, y, g)
                _shared._FOLD_SEARCH_MEMO[key] = True
            yield model, entry, bp
