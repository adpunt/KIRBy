"""Match a proposed hybrid search to its reviewed single-view fits.

Only an adapter with a working search implementation can supply search_fits.
It must read the settings actually used by the model and view builders, check
that both models accept the combined input and describe the corresponding
single-view fits. The ledger never chooses settings from the scores.
"""
import hashlib

from experiments.papers import augmentation, model_sweep as sweep, plan, sweep_pairs


def _names(values, field):
    if (not isinstance(values, (tuple, list))
            or not all(isinstance(x, str) and x.strip() for x in values)
            or len(values) != len(set(values))):
        raise ValueError(f'Check the registered {field}')
    return list(values)


def _settings(spec):
    # Compare the complete configuration, including any view transformation.
    # The review ID also covers fold numbers, time limits and measured scores.
    return sweep._json({k: v for k, v in spec.items()
                        if k not in ('task', 'fit_limit_seconds', 'fold')})


def proposal(task, step, records, settings, *, root=None):
    """Read a proposed selection. Leave both the plan and the original fits unchanged."""
    if settings.get('worker_smoke') or settings.get('paper3_smoke') or sweep.SMOKE in settings:
        raise ValueError('An isolated fit cannot supply a model selection')
    review = sweep.review_id(task, step, records)
    if not review:
        raise ValueError(f'Check the current scores and times with sweep-report {task}')
    from . import sweep_inventory as inventory

    record = None
    if task in inventory.TASKS and task in inventory.required(settings):
        if root is None:
            raise ValueError(f'Check the independent list of initial fits in the run for {task}')
        fits = {item['unit']: item['spec'] for item in records}
        record = inventory.reviewed_task(root, settings, task, fits, selection=True)
    models = _names(plan._registered_models(task), 'models')
    if len(models) != 2:
        raise ValueError(f'Expected two different registered models for {task}')
    registered = augmentation.views_for(task)
    views = _names(registered.get('general'), 'views')
    donors = _names(registered.get('augmentation', []), 'augmentation donors')
    if not 1 <= len(views) <= 10 or set(views).intersection(donors):
        raise ValueError(f'Check the selected views and separate augmentation donors for {task}')
    resolve = getattr(sweep._adapter(task), 'search_fits', None)
    if not callable(resolve):
        raise ValueError(f'No verified link from the search settings to the tested fits for {task}')

    from experiments import dataset_policy  # noqa: F401  register prediction tasks
    from kirby.registry import require
    target = require(task)
    measured = {}
    for item in records:
        spec = item['spec']
        # An extra fit still names its starting view. Its score cannot
        # establish the performance of the starting view or donor alone.
        if not spec['comparison'].get('source_only') and not sweep_pairs.augmented(spec):
            measured.setdefault(_settings(spec), []).append(item['unit'])
    selected, tested = set(), set()
    for spec in resolve(task, tuple(models), tuple(views), tuple(donors)):
        if (not isinstance(spec, dict) or spec.get('task', task) != task
                or spec.get('model') not in models or spec.get('view') not in views + donors
                or spec.get('comparison', {}).get('source_only') or sweep_pairs.augmented(spec)):
            raise ValueError(f'Unexpected model, view or source comparison for {task}')
        if spec.get('metric') != target.metric or spec.get('lower_is_better') is not target.lower_is_better:
            raise ValueError(f'Check the metric and direction used for {task}')
        pair = spec['model'], spec['view']
        matches = measured.get(_settings(spec))
        if not matches:
            raise ValueError(f'No verified fit with the search settings for {task} {pair[0]} {pair[1]}')
        selected.update(matches)
        tested.add(pair)
    if ({name for name, view in tested if view in views} != set(models)
            or {view for _, view in tested} != set(views + donors)):
        raise ValueError(f'Check both tested models, all selected views and augmentation donors for {task}')
    choice = dict(models=models, views=views, donors=donors, fit_keys=sorted(selected), review_id=review)
    if record is not None:
        inventory.check_selected_pairs(task, record, fits, selected, models, views + donors)
        choice['inventory_sha256'] = inventory._digest(record)
    choice['selection_id'] = _identifier(task, choice)
    return choice


def _identifier(task, proposed):
    # A new score or time needs review. Identical choices after that review
    # can still use the earlier search for these exact fits.
    selected = {key: proposed[key] for key in ('models', 'views', 'donors', 'fit_keys')}
    return hashlib.sha256(sweep._json([task, selected]).encode()).hexdigest()


def search_identity(settings, task, order, augmentation, excluded):
    """Match loaded inputs and keep earlier scores separate after a new selection."""
    options = sweep._configured(settings)
    if task not in options or settings.get('worker_smoke') or settings.get('paper3_smoke'):
        return {}
    selected = options[task].get('selection')
    if not isinstance(selected, dict) or not {'views', 'donors', 'fit_keys', 'models', 'review_id'} <= selected.keys():
        raise ValueError(f'Missing the reviewed initial fits for {task}')
    choice = dict(selected)
    identifier = choice.pop('selection_id', None)
    if identifier != _identifier(task, choice):
        raise ValueError(f'Changed initial model selection for {task}')
    # The worker checks the pair before it starts. A different process
    # can read the saved search after the registered models have changed.
    registered = _names(plan._registered_models(task), 'models')
    if len(registered) != 2 or registered != choice['models']:
        raise ValueError(f'The search models for {task} differ from the reviewed pair')
    if list(order) != [name for name in choice['views'] if name not in excluded]:
        raise ValueError(f'The search views for {task} differ from the reviewed list')
    if augmentation is not None and augmentation['order'] != choice['donors']:
        raise ValueError(f'The augmentation donors for {task} differ from the reviewed list')
    return {'sweep_selection': identifier}
