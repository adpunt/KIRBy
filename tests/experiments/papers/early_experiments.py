"""Open verified experiments individually while the rest of the paper is closed.

Jobs launched with older code continue to see the closed paper. In particular,
they cannot use a winner chosen before all approved searches have finished.
"""
from copy import deepcopy

AVAILABLE = {'paper2': ('c01', 'c04'), 'paper3': ('s01', 'opig_moleculeace_cliff_check')}
FIELD = 'early_experiments'


def chosen(settings, paper):
    if paper not in AVAILABLE:
        return ()
    choices = settings.get(FIELD, {})
    if not isinstance(choices, dict) or set(choices).difference(AVAILABLE):
        raise ValueError('Check the list of experiments opened separately')
    if paper not in choices:
        return ()
    selected = choices[paper]
    if (not isinstance(selected, list) or not selected
            or any(key not in AVAILABLE[paper] for key in selected)
            or len(selected) != len(set(selected))
            or settings.get('worker_smoke') or settings.get('paper3_smoke')
            or settings.get('open', {}).get(paper) is not False):
        raise ValueError(f'Check which experiments can start separately in {paper}')
    return tuple(selected)


def update(settings, paper, only, expected):
    """Add checked names without closing any already available experiment."""
    previous = chosen(settings, paper)
    proposed = deepcopy(settings)
    if only is None:
        proposed['open'][paper] = True
        if previous:
            proposed[FIELD].pop(paper)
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
    proposed.setdefault(FIELD, {})[paper] = list(dict.fromkeys([*previous, *only]))
    chosen(proposed, paper)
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
