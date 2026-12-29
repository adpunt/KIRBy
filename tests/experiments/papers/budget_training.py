"""Use the matching Pruned training fold for each C33 search when explicitly requested."""
import hashlib
import json
import math
import os

from experiments.reduced_search import FIELDS, apply_lists


FIELD = 'c33_training_folds'
AXES = tuple(key + 's' for key in FIELDS)


def _digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def _individual(task, request, count):
    """Read the Pruned scores for each training fold separately. Publish no Reduced lists."""
    from experiments import reduction_record as records

    if (request.get('smoke') or request.get('use_full_winners')
            or request.get('datasets') != [task] or request.get('n') != 5
            or request.get('folds') != list(range(5)) or not 0 < count <= 5):
        raise ValueError(f'{task}: expected the five original outer folds for C33')
    paths, revision, grid = records._inputs(task, request)
    width = 1 + len(request.get('augmentation', {}).get(task, ()))
    if len(paths) != request['n'] * width:
        raise ValueError(f'{task}: incomplete Pruned scores for C33')
    result = []
    for i in range(count):
        subset = slice(i * width, (i + 1) * width)
        current = records._prepare(task, paths[subset], revision[subset], grid, verify_only=True)
        if (len(current['folds']) != 1 or current['dataset'] != task
                or current['folds'][0]['source'] != paths[subset][0].name
                or current['lists'].keys() != set(AXES)):
            raise ValueError(f'{task} fold {i}: expected one verified Pruned search for C33')
        result.append(current)
    if records._revision(paths) != revision:
        raise ValueError(f'{task}: Pruned scores changed during C33 preparation')
    return result


def _one(grid, task, fold, source):
    """Keep all C33 budgets and downstream models. Restrict only the four method lists."""
    chosen = {key: list(grid[key]) for key in AXES}
    apply_lists(chosen, task, source['lists'])
    record = dict(task=task, fold=fold, pruned=source['id'], settings=chosen)
    record['cache_namespace'] = 'c33_training_' + _digest(record)[:24]
    return record


def outer_folds(task, layout):
    """Expand the training sample counts only for a saved, named five-fold comparison."""
    from experiments._shared import first_outer_folds
    from experiments.papers import budget_schedule, ledger

    request = json.loads(os.environ.get('KIRBY_REDUCED_SEARCH') or '{}')
    if FIELD not in request:
        return first_outer_folds(layout, 'c33', task)
    # A worker request alone cannot extend a plan or use a different task's folds.
    run = os.environ.get('KIRBY_PAPERS_RUN')
    if not run:
        raise ValueError(f'{task}: missing Papers run for C33')
    selection = budget_schedule.decisions(ledger.read_settings(run)).get(task)
    if not selection:
        raise ValueError(f'{task}: no C33 comparison selected for prediction')
    folds = selection['folds']
    named = request[FIELD]
    if (named != dict(task=task, folds=folds) or len(layout) != 5
            or any(type(i) is not int for i in named['folds'])
            or os.environ.get('KIRBY_FIRST_FOLDS') not in (None, '', str(len(folds)))):
        raise ValueError(f'{task}: check the requested C33 folds against the saved plan')
    return [layout[i] for i in folds]


def prepare(grid, task, count, request):
    """Prepare C33 when the worker requested separate settings for each training fold."""
    from experiments import reduction_record as records

    if (not os.environ.get('KIRBY_PAPERS_RUN')
            or request.get(FIELD) != dict(task=task, folds=list(range(count)))):
        raise ValueError(f'{task}: C33 training folds differ from the request')
    reference = records.reduced_record(task, request, verify_only=True)
    if request.get('records') != {task: reference['id']}:
        raise ValueError(f'{task}: expected verified Pruned inputs for C33')
    sources = _individual(task, request, count)
    entries = [_one(grid, task, i, saved) for i, saved in enumerate(sources)]
    if records.reduced_record(task, request, verify_only=True)['id'] != reference['id']:
        raise ValueError(f'{task}: Pruned scores changed during C33 preparation')
    grid['inner_settings_by_fold'] = [
        dict(item['settings'], cache_namespace=item['cache_namespace']) for item in entries]
    return {'reduced_search_id': reference['id'], FIELD: entries}


def validate(data, task, folds):
    """Reject mixed or reordered training settings and any shared search cache."""
    from kirby.find_best_hybrid import _inner_settings_by_fold, nested_cv_cache_namespace

    entries = data[FIELD]
    if (not isinstance(entries, list) or len(entries) != len(folds)
            or data['n_outer_folds'] != 5 or folds != list(range(len(entries)))):
        raise ValueError(f'{task}: incomplete C33 training settings')
    for fold, item, result in zip(folds, entries, data['per_fold']):
        if (not isinstance(item, dict) or type(result['fold']) is not int
                or not isinstance(item['pruned'], str) or len(item['pruned']) != 16
                or any(c not in '0123456789abcdef' for c in item['pruned'])
                or type(item['fold']) is not int or item['settings'].keys() != set(AXES)):
            raise ValueError(f'{task}: invalid C33 training record')
        source = dict(id=item['pruned'], lists=item['settings'])
        expected = _one(data['search_grid'], task, fold, source)
        namespace = nested_cv_cache_namespace(fold, data['n_outer_folds'], 42)
        if (expected != item or result['cache_namespace'] != namespace + '__' + expected['cache_namespace']
                or 'training_inputs_sha256' not in result):
            raise ValueError(f'{task} fold {fold}: different C33 training settings')
        _inner_settings_by_fold([dict(item['settings'], cache_namespace=item['cache_namespace'])],
                                data['search_grid'], 1)

        for model, selected in result['models'].items():
            _check_choices(result, model, selected['hybrids'], item['settings'], data['pool']['reps'])


def _check_choices(result, model, hybrids, allowed, views):
    import numpy as np
    from experiments.papers import budget_blueprints
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, _matched_evaluator_name

    previous = None
    lower = result['lower_is_better']
    for entry in hybrids:
        scores = entry['inner_scores']
        score = entry['training_rows_score']
        bp = budget_blueprints.check(result, model, entry, views)
        if (entry['rebuild']['tuned'] or bp.seed != 42 or bp.n_folds != DEFAULT_N_FOLDS
                or any(entry[key] not in allowed[key + 's'] and not (
                    key == 'internal_evaluator' and entry[key] == _matched_evaluator_name(model)
                    and 'match' in allowed['internal_evaluators']) for key in FIELDS)
                or not isinstance(scores, list) or not 2 <= len(scores) <= bp.n_folds
                or any(type(s) not in (int, float) or not math.isfinite(s) for s in scores)
                or bp.metric == 'auc' and any(not 0 <= s <= 1 for s in scores)
                or score != float(np.mean(scores))
                or previous is not None and (score < previous if lower else score > previous)):
            raise ValueError(f"Different C33 training scores or settings for {model} fold {result['fold']}")
        previous = score
