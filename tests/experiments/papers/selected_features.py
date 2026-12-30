"""Match each experiment to the conditions its main pruned folds compared."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os

from experiments.papers import budget_prediction, budget_schedule, full_winners, main_augmentation as aug

FIELD = 'main_search_augmentation'
VARIABLE = 'KIRBY_PAPERS_MAIN_AUGMENTATION'
FULL_VARIABLE = 'KIRBY_PAPERS_FULL_WINNERS'
PREFIX = 'augmentation_info/'
# Only experiments reading the main search. C21 uses its original hybrid.
PAPER2 = frozenset(('c02', 'c08', 'c09', 'c11', 'c16', 'c17', 'c18', 'c19',
                    'c22', 'c24', 's03', 'opig_shared_vectors_census'))
PAPER3 = frozenset(('s02', 's05', 's08', 's09', 's10'))
_CHECK = ContextVar('paper_validation', default=None)


def uses_main(step, key):
    from experiments.papers import plan
    return bool((step == 'paper2' and (key in PAPER2 or plan.META_UNIT_RE.fullmatch(key)))
                or (step == 'paper3' and key in PAPER3))


def uses_noise(step, key):
    """These experiments search again with the labels used to fit the model."""
    from experiments.papers import plan
    return (step in ('paper3', plan.NOISE_REST_STEP)
            and (key.partition('__')[0] in plan.PAPER3_FULL_GRID_NOISE
                 or key.startswith(('n44_cutoff_sweep__', 'n44_variant_cleanups__'))))


def _selected(settings, task, step, key):
    from experiments.papers import plan

    # The cliff comparisons also share saved predictions and cliff definitions.
    # Their binary and count searches still request original_only explicitly.
    cliffs = step == 'paper3' and key in plan.CLIFF_EXPERIMENTS
    if not (uses_main(step, key) or uses_noise(step, key) or cliffs):
        return ()
    if 'searches' not in settings:
        # A comparison checking its own earlier result has the worker request.
        return _worker(task)[1]
    return tuple(requested_augmentation(settings, task) or ())


def requested_augmentation(settings, task):
    """The extra methods saved with each result, absent for original-only searches."""
    if settings.get('experiments_search') != 'pruned':
        return None
    return list(aug.methods(settings, task)[1:]) or None


def expected(settings, task, step, key):
    extras = _selected(settings, task, step, key)
    result = {FIELD: list(extras)} if extras else {}
    if uses_main(step, key):
        if 'searches' not in settings:
            result.update(_worker_full(task))
            result.update(budget_prediction.worker(task))
        elif task in budget_schedule.decisions(settings):
            result[budget_prediction.FIELD] = budget_prediction.identity(settings, task)
        elif full_winners.enabled(settings):
            result[full_winners.FIELD] = full_winners.identity(settings, task)
    return result


def configure(env, settings, task, step, key):
    env.pop(VARIABLE, None)
    env.pop(FULL_VARIABLE, None)
    env.pop(budget_prediction.VARIABLE, None)
    fields = expected(settings, task, step, key)
    if FIELD in fields:
        env[VARIABLE] = json.dumps([task, fields[FIELD]])
    if full_winners.FIELD in fields:
        env[FULL_VARIABLE] = json.dumps([task, fields[full_winners.FIELD]])
    if budget_prediction.FIELD in fields:
        env[budget_prediction.VARIABLE] = json.dumps([task, fields[budget_prediction.FIELD]])


def _worker(task=None):
    if not os.environ.get('KIRBY_PAPERS_RUN') or not os.environ.get(VARIABLE):
        return task, ()
    name, methods = json.loads(os.environ[VARIABLE])
    if not isinstance(name, str) or task is not None and task != name:
        raise ValueError(f'Expected the main search for {task}')
    return name, aug.choices({'searches': {'pruned': {aug.FIELD: methods}}})


def _worker_full(task):
    if not os.environ.get('KIRBY_PAPERS_RUN') or not os.environ.get(FULL_VARIABLE):
        return {}
    name, digest = json.loads(os.environ[FULL_VARIABLE])
    if (task is not None and name != task) or not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f'Expected the full search for {task}')
    return {full_winners.FIELD: digest}


def identity():
    task, methods = _worker()
    info = {FIELD: list(methods)} if methods else {}
    return dict(info, **_worker_full(task), **budget_prediction.worker(task))


@contextmanager
def checking(settings, task, step, key, record):
    """Validate saved results against their run, even outside a worker."""
    fields = expected(settings, task, step, key)
    extra = tuple(fields.get(FIELD, ()))
    current = record if isinstance(record, dict) else {}
    if current.get(budget_prediction.FIELD) != fields.get(budget_prediction.FIELD):
        raise ValueError(f'{task} {key} used different C33 scores')
    if current.get(full_winners.FIELD) != fields.get(full_winners.FIELD):
        raise ValueError(f'{task} {key} used different full search scores')
    if current.get(FIELD) != fields.get(FIELD):
        raise ValueError(f'{task} {key} used different main search conditions')
    from experiments.papers import budget_selection
    token = _CHECK.set((task, extra))
    try:
        with budget_selection.checking(settings, task, fields):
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


def contributing(signature):
    """Earlier saved selections can include a view that lost its last feature."""
    return tuple((name, tuple(indices)) for name, indices in signature if len(indices))


def hybrid_order(score, lower, entry):
    """Match fold_standard_selection when a full score ties a different budget."""
    full = entry.get('full_search', False)
    if type(full) is not bool:
        raise ValueError('Expected a boolean for the full search indicator')
    return (score if lower else -score, not full, entry['label'])


def feature_counts(info):
    """Use the same view names as hybrid_feature_signature, including donors."""
    from experiments._shared import hybrid_feature_signature

    return {name: len(indices) for name, indices in hybrid_feature_signature(info)}


def signature_id(signature):
    return sha256(json.dumps(signature, separators=(',', ':')).encode()).hexdigest()


def checked_rebuild(entry, info, width, where, *, evidence=None):
    """Match the selected features to those supplied for the final prediction."""
    from experiments._shared import hybrid_feature_signature

    if not os.environ.get('KIRBY_PAPERS_RUN'):
        return feature_counts(info)
    fitted = hybrid_feature_signature(info)
    selected = entry.get('feature_signature')
    if not fitted or sum(len(indices) for _, indices in fitted) != width:
        raise ValueError(f'{where} built a different number of features')
    if selected is not None and contributing(selected) != fitted:
        raise ValueError(f'{where} built different features from the training selection')
    if evidence is not None:
        if not selected:
            raise ValueError(f'{where} is missing the features selected in training')
        evidence.update(feature_signature=fitted, selection_sha256=signature_id(contributing(selected)))
    return {name: len(indices) for name, indices in fitted}


def check_signature(row, available, where):
    """Verify the feature identities in a checkpoint or a completed prediction."""
    signature, counts = row.get('feature_signature'), row.get('features_by_rep')
    if (not isinstance(signature, (tuple, list)) or not signature or not isinstance(counts, dict)
            or not all(isinstance(name, str) and type(count) is int for name, count in counts.items())
            or not all(isinstance(pair, (tuple, list)) and len(pair) == 2 for pair in signature)
            or [name for name, _ in signature] != sorted(counts)):
        raise ValueError(f'{where} has different features from the training selection')
    for name, indices in signature:
        if (name not in available or not isinstance(indices, (tuple, list)) or len(indices) != counts[name]
                or not indices or not all(type(i) is int and 0 <= i < available[name] for i in indices)
                or list(indices) != sorted(set(indices))):
            raise ValueError(f'{where} has invalid feature indices for {name}')
    if row.get('selection_sha256') != signature_id(signature):
        raise ValueError(f'{where} has different features from the training selection')
    return contributing(signature)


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
