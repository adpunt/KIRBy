"""Match each experiment to the conditions its main pruned folds compared."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os

from experiments.papers import main_augmentation as aug

FIELD = 'main_search_augmentation'
VARIABLE = 'KIRBY_PAPERS_MAIN_AUGMENTATION'
PREFIX = 'augmentation_info/'
# Only experiments reading the main search. C21 uses its original hybrid.
PAPER2 = frozenset(('c02', 'c08', 'c09', 'c11', 'c16', 'c17', 'c18', 'c19',
                    'c22', 'c24', 's03', 'opig_shared_vectors_census'))
PAPER3 = frozenset(('s02', 's05', 's08', 's09', 's10'))
_CHECK = ContextVar('paper_validation', default=None)


def _selected(settings, task, step, key):
    from experiments.papers import plan
    if not ((step == 'paper2' and (key in PAPER2 or plan.META_UNIT_RE.fullmatch(key)))
            or (step == 'paper3' and key in PAPER3)):
        return ()
    if 'searches' not in settings:
        # A comparison checking its own earlier result has the worker request.
        return _worker(task)[1]
    if settings.get('experiments_search') != 'pruned':
        return ()
    return aug.methods(settings, task)[1:]


def expected(settings, task, step, key):
    extras = _selected(settings, task, step, key)
    return {FIELD: list(extras)} if extras else {}


def configure(env, settings, task, step, key):
    env.pop(VARIABLE, None)
    extras = _selected(settings, task, step, key)
    if extras:
        env[VARIABLE] = json.dumps([task, extras])


def _worker(task=None):
    if not os.environ.get('KIRBY_PAPERS_RUN') or not os.environ.get(VARIABLE):
        return task, ()
    name, methods = json.loads(os.environ[VARIABLE])
    if not isinstance(name, str) or task is not None and task != name:
        raise ValueError(f'Expected the main search for {task}')
    return name, aug.choices({'searches': {'pruned': {aug.FIELD: methods}}})


def identity():
    methods = _worker()[1]
    return {FIELD: list(methods)} if methods else {}


@contextmanager
def checking(settings, task, step, key, record):
    """Validate saved results against their run, even outside a worker."""
    extra = _selected(settings, task, step, key)
    found = record.get(FIELD) if isinstance(record, dict) else None
    if found != (list(extra) if extra else None):
        raise ValueError(f'{task} {key} used different main search conditions')
    token = _CHECK.set((task, extra))
    try:
        yield
    finally:
        _CHECK.reset(token)


def conditions(task=None):
    name, methods = _CHECK.get() or _worker(task)
    if task is not None and name != task:
        raise ValueError(f'Expected the main search for {task}')
    return ('none', *methods)


def label(original, method):
    """Two otherwise identical search settings may have different added features."""
    return original if method == 'none' else f'{original}/{method}'


def feature_counts(info):
    """Use the same view names as hybrid_feature_signature, including donors."""
    from experiments._shared import hybrid_feature_signature

    return {name: len(indices) for name, indices in hybrid_feature_signature(info)}


def add_widths(result, condition, arrays):
    if condition != 'none':
        if not arrays:
            raise ValueError('An augmented hybrid needs its training features')
        result['augmentation_widths'] = {k: int(v.shape[1]) for k, v in arrays.items()}


def known_widths(row, widths, condition):
    if condition not in conditions():
        raise ValueError('Unexpected hybrid augmentation condition')
    if condition == 'none':
        if 'augmentation_widths' in row:
            raise ValueError('Unexpected augmentation features on the original hybrid')
        return widths
    name, _ = _CHECK.get() or _worker()
    added = row.get('augmentation_widths')
    if (not isinstance(added, dict) or set(added) != set(aug.donors(name))
            or any(type(n) is not int or n <= 0 for n in added.values())):
        raise ValueError(f'Incomplete augmentation views for {name}')
    return {**widths, **{PREFIX + k: n for k, n in added.items()}}


def check_counts(row, widths, condition, budget, built, *, where='hybrid'):
    """Uncapped can exceed the requested budget only by the added features."""
    try:
        available = known_widths(row, widths, condition)
    except ValueError as exc:
        raise ValueError(f'{where} | {exc}') from exc
    counts = row['features_by_rep']
    if (not isinstance(counts, dict) or type(built) is not int or built <= 0
            or any(k not in available or type(n) is not int or not 0 <= n <= available[k]
                   for k, n in counts.items())
            or sum(counts.values()) != built
            or sum(n for k, n in counts.items() if k in widths) > budget
            or condition != 'uncapped' and built > budget):
        raise ValueError(f'{where} | inconsistent feature counts or budget')
    return available
