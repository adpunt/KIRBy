"""Open verified experiments individually while the rest of the paper is closed.

Jobs launched with older code continue to see the closed paper. In particular,
they cannot use a winner chosen before all approved searches have finished.
"""
from copy import deepcopy

AVAILABLE = {'paper2': ('c01', 'c04'), 'paper3': ('s01', 'opig_moleculeace_cliff_check')}
FIELD = 'early_experiments'
SINGLE_VIEWS = 'c01_tasks'
SINGLE_VIEW_EXAMPLE = 'cdr_flexibility_l3'


def single_view_models(settings, *, checking=None):
    """Keep each task's complete list of models while DNN early stopping is open."""
    choices = settings.get(FIELD, {})
    if SINGLE_VIEWS not in choices:
        return {}
    from experiments.decided_grid import decided_models
    from experiments.papers import plan

    selected = choices[SINGLE_VIEWS]
    if (not isinstance(selected, dict) or not selected
            or settings.get('worker_smoke') or settings.get('paper3_smoke')
            or settings.get('open', {}).get('paper2') is not False
            or settings.get('experiments_search') != 'pruned'
            or type(settings.get('n_outer_folds')) is not int or settings['n_outer_folds'] != 5
            or not isinstance(choices.get('paper2', []), list)
            or 'c01' in choices.get('paper2', ())):
        raise ValueError('Check the separate C01 prediction tasks')
    for task, models in selected.items():
        if checking is not None and task != checking:
            continue
        if (task not in plan.PAPER2_DATASETS or not isinstance(models, list)
                or not models or 'dnn' in models or models != list(decided_models(task))):
            raise ValueError(f'Check all selected models for C01 on {task}')
    return selected


def chosen(settings, paper, *, task=None):
    if paper not in AVAILABLE:
        return ()
    choices = settings.get(FIELD, {})
    if not isinstance(choices, dict) or set(choices).difference(AVAILABLE, (SINGLE_VIEWS,)):
        raise ValueError('Check the list of experiments opened separately')
    scope = single_view_models(settings, checking=task) if paper == 'paper2' else {}
    separate = ('c01',) if scope and (task is None or task in scope) else ()
    if paper not in choices:
        return separate
    selected = choices[paper]
    if (not isinstance(selected, list) or not selected
            or any(key not in AVAILABLE[paper] for key in selected)
            or len(selected) != len(set(selected))
            or settings.get('worker_smoke') or settings.get('paper3_smoke')
            or settings.get('open', {}).get(paper) is not False):
        raise ValueError(f'Check which experiments can start separately in {paper}')
    return (*selected, *separate)


def update(settings, paper, only, expected):
    """Add checked names without closing any already available experiment."""
    chosen(settings, paper)
    previous = settings.get(FIELD, {}).get(paper, ())
    proposed = deepcopy(settings)
    if only is None:
        proposed['open'][paper] = True
        if FIELD in proposed:
            proposed[FIELD].pop(paper, None)
            if paper == 'paper2':
                proposed[FIELD].pop(SINGLE_VIEWS, None)
            if not proposed[FIELD]:
                proposed.pop(FIELD)
        return proposed
    if settings['open'].get(paper) is not False:
        raise ValueError(f'{paper} is already open. No work was closed.')
    if not only or len(set(only)) != len(only) or set(only).difference(AVAILABLE[paper]):
        raise ValueError(f'Choose one or more of {", ".join(AVAILABLE[paper])}')
    planned = {key for row in expected.values() for step in row['stages']
               if step['name'] == paper for key in step['units']}
    if set(only).difference(planned):
        raise ValueError(f'Unplanned experiment for {paper}')
    if paper == 'paper2' and 'c01' in only:
        proposed.get(FIELD, {}).pop(SINGLE_VIEWS, None)
    proposed.setdefault(FIELD, {})[paper] = list(dict.fromkeys([*previous, *only]))
    chosen(proposed, paper)
    return proposed


def before_dnn_choice(current):
    """Offer every planned C01 task whose complete model list does not need a DNN."""
    from experiments.decided_grid import decided_models
    from experiments.papers import paper_start

    original = current.settings(False)
    if original.get('experiments_search') != 'pruned':
        raise ValueError('Expected the Pruned searches in the current plan')
    existing = original.get(FIELD, {})
    if 'c01' in existing.get('paper2', ()):
        raise ValueError('All C01 tasks are already open. No work was closed.')
    # First check exactly the same plan, caches and prerequisites as a normal C01 request.
    paper_start.proposal(current, 'paper2', only=['c01'])
    selected = {}
    for name, item in current.state['rows'].items():
        if item['kind'] != 'dataset':
            continue
        step = current.stage_of(item, 'paper2')
        if step is None or 'c01' not in step['units']:
            raise ValueError(f'Check the missing C01 comparison on {name}')
        models = list(decided_models(name))
        if 'dnn' not in models:
            selected[name] = models
    if not selected or SINGLE_VIEW_EXAMPLE not in selected:
        raise ValueError('Check the C01 example and the selected prediction models')
    if SINGLE_VIEWS in existing and existing[SINGLE_VIEWS] != selected:
        raise ValueError('The tasks or models changed since the first C01 selection')
    proposed = deepcopy(original)
    proposed.setdefault(FIELD, {})[SINGLE_VIEWS] = selected
    chosen(proposed, 'paper2')
    return proposed


def unplanned_cliffs(current, settings, expected):
    """Recognise only the complete earlier plan while Paper 3 is closed.

    A partial extension, a missing earlier experiment or a selection of cliff
    experiments must go through the usual checks. No work is added here.
    """
    if (settings.get('open', {}).get('paper3') is not False
            or settings.get('worker_smoke') or settings.get('paper3_smoke')
            or settings.get('paper3', {}).get('cliff_experiments') is not None):
        return {}
    previous = {'cliff_sets', 'definition_agreement', 'error_by_cliff_status', 'cliff_aware_cleanup'}
    later = {'coefficient_overlap', 'substitution_effects', 'prediction_intervals'}
    missing = {}
    for name, planned in expected.items():
        step = current.stage_of(planned, 'paper3')
        if not step or not later.intersection(step['units']):
            continue
        earlier = current.state['rows'].get(name)
        actual = earlier and current.stage_of(earlier, 'paper3')
        if (not actual or planned.get('kind') != 'dataset'
                or not previous.issubset(step['units'])
                or actual['units'].keys() != step['units'].keys() - later
                or actual.get('after') != step.get('after')):
            return {}
        missing[name] = later.intersection(step['units'])
    return missing
