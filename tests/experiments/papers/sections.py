"""Group existing work once, without moving results or changing unit names."""
from collections import Counter

from experiments.papers import plan as P

PAPER2_STEPS = ('search_fast', P.REDUCED_STEP, 'paper2')
SECTIONS = (
    ('New datasets and initial model sweeps', (P.model_sweep.STEP,)),
    ('Initial searches', ('reps', 'search_pruned', P.FULL_CHECK_STEP)),
    ('Paper 2 experiments', PAPER2_STEPS),
    ('Paper 3 experiments', ('paper3', P.NOISE_REST_STEP)),
    ('Pretraining experiments', (P.PRETRAINING_COMPARISON, f'search_{P.REPS_EXCLUDED_SEARCH}', P.PRETRAINING_STEP)),
)


def report(state):
    """Report recorded outcomes only. The worker separately verifies prerequisites."""
    counts = {}
    for row in state['rows'].values():
        for step in row['stages']:
            name = step['name']
            if name == 'reps' and P.model_sweep.PREFIX + row['dataset'] in state['rows']:
                name = 'initial views'
            counts.setdefault(name, Counter()).update(u['status'] for u in step['units'].values())
    for number, (title, names) in enumerate(SECTIONS):
        yield f'{number}. {title}'
        if number == 0 and 'initial views' in counts:
            names = ('initial views', *names)
        for name in names:
            c = counts.get(name, Counter())
            if not c:
                yield f'  {name} | no units planned'
                continue
            extra = ', '.join(f'{n} {k}' for k, n in sorted(c.items()) if k != 'ok')
            yield f"  {name} | {c['ok']}/{sum(c.values())} recorded complete" + (
                f' | {extra}' if extra else '')
    for name in sorted(counts.keys() - {'initial views'} - {k for _, names in SECTIONS for k in names}):
        label = 'November, inspection only' if name == P.LEGACY_FULL_STEP else 'Unassigned'
        yield f'{label} | {name} | {sum(counts[name].values())} units'


def sweep_hold(current, task, settings):
    """Only a sweep for this prediction task can hold its initial searches."""
    sweep = P.model_sweep
    entry = current.state['rows'].get(sweep.PREFIX + task)
    if not entry and task not in settings.get(sweep.STEP, {}):
        return None
    try:
        fits = sweep.units(task, settings)
    except ValueError as exc:
        return str(exc)
    step = current.stage_of(entry, sweep.STEP) if entry else None
    if not fits or not step or set(step['units']) != set(fits):
        return f'Check the initial model sweep for {task} with extend --all --dry-run'
    if any(u['status'] != 'ok' for u in step['units'].values()):
        return f'Waiting for the initial model sweep for {task}'
    return None
