"""Check the similarity settings a Papers worker will pass to one experiment."""
import math


def _task_value(options, task, key):
    value = options.get(key)
    return value.get(task) if isinstance(value, dict) else value


def environment(options, task, unit):
    """Only export the choices this experiment consumes."""
    keys = {
        's05': (('s05_selection', 'KIRBY_S05_SELECTION'), ('s05_options', 'KIRBY_S05_OPTIONS')),
        's10': (('importance_exponent', 'KIRBY_IMPORTANCE_EXPONENT'),
                ('weight_convention', 'KIRBY_S10_WEIGHT_CONVENTION')),
    }
    env = {}
    for key, var in keys.get(unit, ()):
        if key == 's05_options' and env.get('KIRBY_S05_SELECTION') != 'equal':
            continue
        value = _task_value(options, task, key)
        if value is not None:
            env[var] = ','.join(value) if isinstance(value, list) else str(value)
    return env


def verify(settings, task, unit, recorded):
    """Check the worker's actual choices on a completed run or a summary input."""
    options = settings.get('paper3', {})
    problems = issues(options, task, unit)
    if problems:
        raise ValueError(problems[0])
    expected = environment(options, task, unit)
    expected['KIRBY_PAPER3_SMOKE'] = '1' if settings.get('paper3_smoke') else None
    for field, value in expected.items():
        if not isinstance(recorded, dict) or field not in recorded or recorded[field] != value:
            raise ValueError(f'{task} {unit} has missing or changed settings for {field}')


def _s05(options, task):
    selection = _task_value(options, task, 's05_selection')
    if selection is None:
        return ['paper3.s05_selection is unset']
    if selection == 'training':
        return []
    if selection != 'equal':
        return ['paper3.s05_selection must be training or equal']

    choices = _task_value(options, task, 's05_options')
    if choices is None or choices == [] or choices == '':
        return ['paper3.s05_options is unset']
    # The worker joins a list with commas. S05 splits and strips each name.
    if isinstance(choices, list) and all(isinstance(name, str) for name in choices):
        choices = ','.join(choices)
    names = [name.strip() for name in choices.split(',')] if isinstance(choices, str) else []
    if len(names) != 2 or not all(names) or names[0] == names[1]:
        return ['paper3.s05_options must name two different hybrids']

    # _selected_comparison ignores unknown names and can finish with no comparison.
    available = {'distance_hybrid', 'similarity_hybrid'}
    if any(name.startswith('general_') for name in names):
        from experiments.papers import plan

        try:
            models = plan._registered_models(task)
        except ValueError as exc:
            return [f'Cannot check paper3.s05_options for {task}. {exc}']
        available.update(f'general_{model}_{rank}' for model in models if model != 'knn'
                         for rank in (1, 2))
    unknown = [name for name in names if name not in available]
    if unknown:
        return [f"paper3.s05_options names unavailable hybrids for {task} ({', '.join(unknown)})"]
    return []


def _s10(options, task):
    problems = []
    exponent = _task_value(options, task, 'importance_exponent')
    if exponent is None:
        problems.append('paper3.importance_exponent is unset')
    else:
        # The worker exports the value as text. The runner checks float(text).
        try:
            number = float(str(exponent))
        except (ValueError, OverflowError):
            number = math.nan
        if not math.isfinite(number) or number < 0:
            problems.append('paper3.importance_exponent must be a finite nonnegative number')
    convention = _task_value(options, task, 'weight_convention')
    if convention is None:
        problems.append('paper3.weight_convention is unset')
    elif convention not in ('mean1', 'sum1', 'raw'):
        problems.append('paper3.weight_convention must be mean1, sum1 or raw')
    return problems


def issues(options, task, unit):
    """List all problems for this unit in the same order as the ledger holds."""
    if unit not in ('s05', 's10', 'hybrid_metric_scores', 'hybrid_metric_recovery'):
        return []
    if not isinstance(options, dict):
        return ['Expected paper3 settings for the similarity experiments']
    if unit == 's05':
        return _s05(options, task)
    if unit == 's10':
        return _s10(options, task)

    # The comparison takes one count for all tasks. Its reduced searches draw
    # their own folds using metric_folds, independently of the main fold count.
    problems = []
    for key in ('metric_folds', 'metric_repetitions'):
        value = options.get(key)
        if value is None:
            problems.append(f'paper3.{key} is unset')
        elif type(value) is not int or value < 1:
            problems.append(f'paper3.{key} must be a positive integer for the whole comparison')
    return problems
