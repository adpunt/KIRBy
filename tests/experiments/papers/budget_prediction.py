"""Use the selected C33 hybrids with the corresponding original Pruned search.

The comparison runs separately. Its inner scores can enter a prediction only
after checking the exact training fold, settings and rebuilt features.
"""
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from experiments.papers import budget_schedule, budget_training

FIELD = 'c33_winners_sha256'
VARIABLE = 'KIRBY_PAPERS_C33_WINNERS'


def _file(settings, task):
    from experiments.papers import plan
    return plan.result_file(Path(settings['cache_dir']).parent, 'paper2', task, 'c33')


def hold(current, task):
    """Check the file before dispatch. Checking every source score belongs outside the lock."""
    path = _file(current.settings(False), task)
    if not path.is_file() or not path.stat().st_size:
        return f'waiting for the saved C33 comparison on {task}'
    return None


def worker(task):
    value = os.environ.get(VARIABLE)
    if not value or not os.environ.get('KIRBY_PAPERS_RUN'):
        return {}
    request = json.loads(value)
    if (not isinstance(request, list) or len(request) != 2
            or not isinstance(request[0], str) or task is not None and task != request[0]
            or not isinstance(request[1], str) or not re.fullmatch('[0-9a-f]{64}', request[1])):
        raise ValueError(f'Expected the saved C33 comparison for {task}')
    return {FIELD: request[1]}


def check_source(settings, task, data):
    """Recreate each list from just that fold and the agreed Pruned conditions."""
    from experiments import reduction_record as records
    from experiments.papers import ledger

    choice = budget_schedule.decisions(settings).get(task)
    if choice is None:
        if budget_training.FIELD in data:
            raise ValueError(f'{task}: unexpected C33 comparison for prediction')
        return
    if (budget_training.FIELD not in data or data.get('prediction_task') != task
            or data.get('skipped') or data.get('result_status') not in (None, 'ok')):
        raise ValueError(f'{task}: C33 has no verified training settings for prediction')
    request = ledger.reduction_request(settings, dict(dataset=task))
    source = records.reduced_record(task, request, verify_only=True)
    if data.get('reduced_search_id') != source['id']:
        raise ValueError(f'{task}: different Pruned inputs for C33')
    grid = records.standard_grid(task)
    if any(grid[k] != data['search_grid'].get(k) for k in budget_training.AXES):
        raise ValueError(f'{task}: different grid for C33')
    sources = budget_training._individual(task, request, len(choice['folds']))
    expected = [budget_training._one(grid, task, fold, item)
                for fold, item in zip(choice['folds'], sources)]
    if data[budget_training.FIELD] != expected:
        raise ValueError(f'{task}: different C33 settings for one or more training folds')


def _read(settings, task):
    from experiments.papers import paper2

    choice = budget_schedule.decisions(settings).get(task)
    if choice is None or choice['folds'] != list(range(settings['n_outer_folds'])):
        raise ValueError(f'{task}: C33 does not cover all prediction folds')
    path = _file(settings, task)
    raw = path.read_bytes()
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError(f'{task}: expected a C33 result')
    paper2.validate(result, task, 'c33', settings)
    check_source(settings, task, result)
    if path.read_bytes() != raw:
        raise ValueError(f'{task}: C33 changed during verification')
    return result, sha256(raw).hexdigest()


def identity(settings, task):
    """Separate predictions and checkpoints using different C33 selections."""
    return _read(settings, task)[1]


def attach(search, settings, task, data, fold, n, seed, inner_folds):
    """Return a private copy. Leave the Pruned cache and fixed-budget lookups alone."""
    import numpy as np
    from experiments.papers import budget_blueprints

    request = worker(task)
    if not request:
        return search
    comparison, digest = _read(settings, task)
    if request != {FIELD: digest}:
        raise ValueError(f'{task}: C33 changed since the prediction was requested')
    if (search.dataset_name != task or search.metric_name != comparison['metric_name']
            or search.lower_is_better is not comparison['lower_is_better']
            or set(search.best_by_model_budget) != set(comparison['models'])):
        raise ValueError(f'{task}: different models or metric for C33 and Pruned')
    candidates = []
    for model, entry, bp in budget_blueprints.verified(
            comparison, task, data, fold=fold, n_outer_folds=n, seed=seed, settings=settings):
        scores = entry['inner_scores']
        if len(scores) != inner_folds:
            raise ValueError(f'{task}: different inner folds for C33 and Pruned')
        # Held-out scores have no place in a training selection.
        details = {k: entry[k] for k in ('budget', 'importance_method', 'allocation_method',
                                         'step_size', 'rep_count', 'internal_evaluator')}
        candidates.append(dict(details, blueprint=bp, model=model, tune=False, rep_subset='all',
                               score_mean=entry['training_rows_score'], score_std=float(np.std(scores)),
                               fold_scores=scores, n_folds_asked=bp.n_folds, n_folds_scored=len(scores),
                               n_features=entry['n_features_built']))
    if sha256(_file(settings, task).read_bytes()).hexdigest() != digest:
        raise ValueError(f'{task}: C33 changed during the rebuild')
    combined = copy(search)
    combined.c33_candidates = tuple(candidates)
    # C24 reads the winner by model directly. Never replace the saved
    # Pruned choices for a prescribed budget or alter the shared search.
    from experiments._shared import get_best_for_downstream

    combined.best_by_model = {m: get_best_for_downstream(combined, m) for m in comparison['models']}
    return combined
