"""Conditions of the same main pruned search, independently resumable on ARC.

The original search_f{fold} and all its files retain their original meaning.
A donor condition has its own pruning votes, database and winner record. Only
the comparison of verified conditions can release a fold to either paper.
"""
import os
from pathlib import Path
import re

METHODS = ('capped', 'uncapped')
FIELD = 'augmentation'
VARIABLE = 'KIRBY_PAPERS_PRUNED_METHOD'
UNIT_RE = re.compile(r'search_f([0-9]+)(?:__(capped|uncapped))?')


def choices(settings):
    """The absence of a choice keeps earlier searches readable without adding work."""
    config = settings['searches']['pruned']
    if FIELD not in config:
        return ()
    values = config[FIELD]
    if (not isinstance(values, list) or not values or any(v not in METHODS for v in values)
            or len(values) != len(set(values))):
        raise ValueError('Expected distinct methods in searches.pruned.augmentation')
    return tuple(values)


def fast_uncapped(settings):
    """An older run stays original unless the comparison was explicitly requested."""
    fast = settings.get('searches', {}).get('fast', {})
    if FIELD not in fast:
        return False
    if fast[FIELD] != ['uncapped'] or 'uncapped' not in choices(settings):
        raise ValueError('Use only uncapped for fast and include uncapped in the pruned search')
    return True


def fast_method(settings, task):
    return 'uncapped' if fast_uncapped(settings) and donors(task) else 'none'


def donors(task):
    from experiments.papers.augmentation import views_for

    names = tuple(views_for(task).get('augmentation') or ())
    if len(set(names)) != len(names):
        raise ValueError(f'Repeated augmentation donor for {task}')
    return names


def methods(settings, task):
    selected = choices(settings)
    return ('none', *selected) if selected and donors(task) else ('none',)


def key(fold, method):
    if method not in ('none', *METHODS):
        raise ValueError('Unknown pruned search method')
    return f'search_f{fold}' + ('' if method == 'none' else '__' + method)


def keys(settings, task, folds):
    return [key(i, m) for i in folds for m in methods(settings, task)]


def progress(state, settings):
    """Count a fold once, after every required main search has recorded success."""
    folds = range(1 if settings.get('paper3_smoke') else settings['n_outer_folds'])
    tasks = complete = done_folds = searches = done_searches = 0
    incomplete = []
    for name, entry in state['rows'].items():
        if entry['kind'] != 'dataset':
            continue
        step = next((s for s in entry['stages'] if s['name'] == 'search_pruned'), None)
        if not step:
            continue
        units = step['units']
        tasks += 1
        required = methods(settings, name)
        before = done_folds
        for i in folds:
            successes = sum(units.get(key(i, m), {}).get('status') == 'ok' for m in required)
            searches += len(required)
            done_searches += successes
            done_folds += successes == len(required)
        if set(units) != set(keys(settings, name, folds)):
            incomplete.append(name)
        elif done_folds - before == len(folds):
            complete += 1
    if not tasks:
        return ''
    summary = (f'Main searches recorded complete | prediction tasks {complete}/{tasks} | '
               f'outer folds {done_folds}/{tasks * len(folds)} | searches {done_searches}/{searches}')
    if incomplete:
        summary += ' | Check planned searches for ' + ', '.join(incomplete)
    return summary


def parse(settings, task, step, unit):
    match = UNIT_RE.fullmatch(unit)
    if not match:
        raise ValueError(f'Invalid search fold {unit}')
    fold, method = int(match[1]), match[2] or 'none'
    if (fold >= settings['n_outer_folds'] or unit != key(fold, method)
            or method != 'none' and (step != 'search_pruned' or method not in methods(settings, task))):
        raise ValueError(f'Invalid search fold or augmentation condition {unit} for {task} {step}')
    if step == 'search_fast':
        method = fast_method(settings, task)
    return fold, method


def cache(settings, search, method):
    from experiments.papers import ledger

    if search == 'fast' and method == 'uncapped' and fast_uncapped(settings):
        # One fast search per fold. Input records prevent mixing earlier results.
        return Path(ledger.search_cache(settings, search))
    if method != 'none' and (search != 'pruned' or method not in choices(settings)):
        raise ValueError('Unexpected augmentation in this search')
    return Path(ledger.search_cache(settings, search + ('' if method == 'none' else '_' + method)))


def prepare(settings, method):
    from experiments.papers import ledger

    location = cache(settings, 'pruned', method)
    if method == 'none':
        raise ValueError('Only additional conditions need a new cache')
    ledger.check_cache(location, settings.get('shared_cache'))
    ledger._search_reps(settings, 'pruned_' + method, create=True)
    ledger.prepare_cache(location, settings.get('shared_cache'))
    return location


def grid_for(grid, method):
    """One search per condition. Keep all budgets, models and other settings."""
    if method == 'none':
        return grid
    if grid['aug_conditions'] not in (['none'], ['none', method], [method]):
        raise ValueError('Unexpected augmentation settings in the search grid')
    return dict(grid, aug_conditions=[method])


def check_donors(task, augmentations, n):
    order = donors(task)
    if not order or set(augmentations or {}) != set(order):
        raise ValueError(f'Missing or unexpected augmentation donors for {task}')
    for name, x in augmentations.items():
        if len(getattr(x, 'shape', ())) != 2 or x.shape[0] != n or x.shape[1] <= 0:
            raise ValueError(f'Invalid augmentation donor {name} for {task}')


def inputs(task, method, augmentations, n):
    from experiments.papers.search_inputs import digest

    if method == 'none':
        return {}
    if method not in METHODS:
        raise ValueError(f'Unexpected augmentation method for {task}')
    check_donors(task, augmentations, n)
    widths, values = {}, {}
    for name, x in augmentations.items():
        widths[name], values[name] = int(x.shape[1]), digest(x)
    return {'augmentation': dict(method=method, order=list(augmentations), widths=widths,
                                 values_sha256=values, require_complete_fits=True)}


def check_inputs(details, task, method):
    if method == 'none':
        if 'augmentation' in details:
            raise ValueError('Unexpected augmentation inputs for the original search')
        return
    info = details.get('augmentation')
    names = set(donors(task))
    if (not isinstance(info, dict) or not names or method not in METHODS
            or set(info) != {'method', 'order', 'widths', 'values_sha256', 'require_complete_fits'}
            or info['require_complete_fits'] is not True
            or info['method'] != method or not isinstance(info['order'], list)
            or len(info['order']) != len(names) or set(info['order']) != names
            or any(not isinstance(info[k], dict) or set(info[k]) != names
                   for k in ('widths', 'values_sha256'))
            or any(type(v) is not int or v <= 0 for v in info['widths'].values())
            or any(not isinstance(s, str) or not re.fullmatch('[0-9a-f]{64}', s)
                   for s in info['values_sha256'].values())):
        raise ValueError(f'Missing or different {method} donor inputs for {task}')


def constants(task, method):
    from experiments.papers import full_search_audit
    values = full_search_audit._constants(task)
    if method != 'none':
        values.update(aug_strategy=method, aug_names=repr(tuple(sorted(donors(task)))))
    return values


def original_inputs(details):
    """The exact fields an unaugmented search of the same samples must have."""
    common = dict(details)
    common.pop('augmentation', None)
    for k in ('general', 'distance'):
        common[k] = dict(common[k], aug_conditions=['none'])
    return common


def combine(sources):
    """Rank stored means, without rounding, preserving all winning budgets and ties."""
    import hashlib
    import json

    original = sources['none']
    if len(sources) == 1:
        return original
    choose = min if original['lower_is_better'] else max
    donors_by_method = {}
    for method, source in sources.items():
        saved = source['input_record']
        if (original_inputs(saved) != original['input_record']
                or any(original[k] != source[k] for k in (
                    'fold', 'task', 'metric', 'lower_is_better', 'n_outer_folds'))
                or set(original['models']) != set(source['models'])):
            raise ValueError(f'{method} and original pruned searches used different inputs')
        if method != 'none':
            check_inputs(saved, original['task'], method)
            donors_by_method[method] = {k: v for k, v in saved['augmentation'].items() if k != 'method'}
    if any(v != next(iter(donors_by_method.values())) for v in donors_by_method.values()):
        raise ValueError('The pruned searches used different augmentation donors')
    models = {}
    for model, first in original['models'].items():
        budgets = {}
        for b in first['budgets']:
            compared = {method: source['models'][model]['budgets'][b]
                        for method, source in sources.items()}
            score = choose(x['score'] for x in compared.values())
            winners = [dict(w, aug_condition=method) for method, result in compared.items()
                       if result['score'] == score for w in result['winners']]
            budgets[b] = dict(score=score, winners=winners,
                              by_condition={k: v['score'] for k, v in compared.items()})
        best = choose(v['score'] for v in budgets.values())
        models[model] = dict(score=best, budgets=budgets,
                             top_budgets=sorted(int(b) for b, v in budgets.items() if v['score'] == best))
    identity = [(k, v['source_sha256'], v['input_record']) for k, v in sources.items()]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    combined = dict(original, models=models, source_sha256=digest,
                    conditions={m: s['input_record'] for m, s in sources.items()})
    undefined = {m: s['undefined_spearman'][m] for m, s in sources.items() if 'undefined_spearman' in s}
    if undefined:
        combined['undefined_spearman'] = undefined
    return combined


def run(root, settings, inputs_record, data, train, started):
    """Use the complete candidates for this method before any pruning.

    Each objective uses its own training scores. A winner is chosen across
    conditions only after the other jobs for this fold have also completed.
    """
    import time
    import numpy as np
    from experiments._shared import search_on_fold
    from experiments.papers import full_search_audit, pruned_winners
    from kirby.registry import require

    task = inputs_record['task']
    method = inputs_record['augmentation']['method']
    fast = inputs_record['space'] == 'fast'
    if fast:
        if (method != 'uncapped' or method != fast_method(settings, task)
                or inputs_record['pruning'] is not None or inputs_record['excluded']
                or os.environ.get('KIRBY_STANDARD_PRUNED')):
            raise ValueError('Expected the unpruned fast search with uncapped augmentation')
    elif (method not in methods(settings, task) or method == 'none'
            or inputs_record['space'] != 'full' or inputs_record['pruning'] != 'calibrated'
            or inputs_record['excluded'] or not os.environ.get('KIRBY_STANDARD_PRUNED')):
        raise ValueError('Augmentation requires the matching main pruned search')
    spec = require(task)
    labels, groups = np.asarray(data['labels']), np.asarray(data['groups'])
    fold = inputs_record['fold']
    searches = full_search_audit._searches(task, grids=(inputs_record['general'], inputs_record['distance']))
    for (_, objective), (title, _, grid) in searches.items():
        tier = 'general_distance' if title == 'distance' else 'general'
        print(f'{task} fold {fold} | {title} | {method} | {len(grid["budgets"])} budgets', flush=True)
        results = search_on_fold(
            data['reps'], labels, groups, train_idx=np.asarray(train), fold_i=fold,
            n_outer_folds=inputs_record['n_outer_folds'], dataset_name=task,
            augmentations=data['augmentations'], only_augmentation=method,
            task_type=spec.task_type, metric=spec.metric, tier=tier, seed=inputs_record['seed'],
            objective=objective, verbose=True, condition_suffix=inputs_record['condition'],
            input_kind='vector', label_horizon=0, require_complete_search=True)
        if set(results) != {method} or results[method] is None or getattr(results, 'failures', ()):
            raise ValueError(f'{task} fold {fold} has an incomplete {method} {title} search')
    if not fast:
        pruned_winners.save(root, settings, task, fold, inputs_record, method=method)
    models = sorted(inputs_record['general']['models'])
    print(f'{task} fold {fold}: searches stored in {time.time() - started:.0f}s; '
          f'{method}; models {models}; failed []')
