"""Keep reads of the main pruned folds separate from additional hybrid searches."""
from contextlib import contextmanager
import json
import os


EXTRA = 'KIRBY_PAPERS_EXTRA_SEARCH'
REDUCED = 'KIRBY_REDUCED_SEARCH'
IMPORTANCE_ENV = 'KIRBY_PAPERS_IMPORTANCE_TASK'
IMPORTANCE_FIELD = 'feature_importance_task'
AUROC_ENV = 'KIRBY_PAPERS_AUROC'


def importance_identity(task, *, features=True):
    """Record classification feature importance and the source of binary AUROC scores."""
    from experiments.papers import plan

    if task in plan.PAPER2_DATASETS and plan.dataset_info(task)[1] == 'classification':
        from kirby import _ranking
        from kirby.registry import require
        result = {IMPORTANCE_FIELD: 'classification'} if features else {}
        result.update(_ranking.identity(require(task).metric))
        return result
    return {}


def uses_importance(step, unit):
    # The original search and the nested c23 evaluator already pass is_clf.
    # c01 is single-view prediction. s01 uses no fitted importance.
    from experiments.papers import plan

    if step == 'paper2':
        return unit not in ('c01', 'c23')
    return step in ('paper3', plan.NOISE_REST_STEP) and unit != 's01'


def worker_importance():
    """Bind worker checkpoints to exactly the checks used by this comparison."""
    if not os.environ.get('KIRBY_PAPERS_RUN'):
        return {}
    value = os.environ.get(IMPORTANCE_ENV)
    if value and value != 'classification':
        raise ValueError('Unexpected Papers feature importance task')
    from experiments.papers import selected_features
    result = selected_features.identity()
    if value:
        result[IMPORTANCE_FIELD] = value
    if os.environ.get(AUROC_ENV):
        from kirby import _ranking
        if os.environ[AUROC_ENV] != _ranking.VERSION:
            raise ValueError('Unexpected Papers AUROC predictions')
        result[_ranking.FIELD] = _ranking.VERSION
    return result


def configure_identity(env, task, step, unit):
    """Single-view and nested comparisons can use AUROC without rebuilding importance."""
    env.pop(IMPORTANCE_ENV, None)
    env.pop(AUROC_ENV, None)
    features = uses_importance(step, unit)
    if features or step == 'paper2':
        from kirby import _ranking
        expected = importance_identity(task, features=features)
        if IMPORTANCE_FIELD in expected:
            env[IMPORTANCE_ENV] = expected[IMPORTANCE_FIELD]
        if _ranking.FIELD in expected:
            env[AUROC_ENV] = expected[_ranking.FIELD]


def require_importance(record, task, *, features=True):
    for field, value in importance_identity(task, features=features).items():
        if not isinstance(record, dict) or record.get(field) != value:
            if field != IMPORTANCE_FIELD:
                raise ValueError(f'{task} is missing verified AUROC predictions')
            raise ValueError(f'{task} is missing verified classification feature importance')


def mode(step, unit, task):
    """Only a new search uses the learned settings in an experiment with both kinds."""
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import paper2, plan

    if step == 'paper2':
        from experiments.papers import transfer
        if transfer.is_transfer(unit) or unit in ('c23', 'c33', paper2.SCAFFOLD, paper2.REMEDY, paper2.CGR):
            return REDUCED
        if unit in ('c06', 'c24') or plan.META_UNIT_RE.fullmatch(unit):
            return EXTRA
        if task in MOLECULE_MEAN_SEARCH_DATASETS and unit in (
                'c02', 'c08', 'c09', 'c11', 'c16', 'c17', 'c18', 'c19', 'c22',
                's03', paper2.CENSUS):
            return REDUCED
    if step in ('paper3', plan.NOISE_REST_STEP):
        if (unit.split('__', 1)[0] in plan.PAPER3_FULL_GRID_NOISE
                or unit.startswith('n44_') or unit in plan.CLIFF_EXPERIMENTS
                or unit in plan.METRIC_UNITS):
            return REDUCED
        if task in MOLECULE_MEAN_SEARCH_DATASETS and unit in ('s02', 's05', 's08', 's10'):
            return REDUCED
        # s09 reads s08's comparison. Pass the same verified ID through
        # without starting another search or changing the clean search.
        if unit in ('s08', 's09'):
            return EXTRA
    return None


def selected_conditions(task, request, augmentations, n_samples):
    """Match the main choices when a different training split or budget requires a new fit."""
    from experiments.papers import main_augmentation, selected_features

    # Noise experiments and comparisons with their own feature choices can also
    # read the lists learned from all three searches. Keep their own choices.
    if not os.environ.get('KIRBY_PAPERS_RUN') or not os.environ.get(selected_features.VARIABLE):
        return None
    conditions = selected_features.conditions(task)
    if (len(conditions) < 2
            or request.get('augmentation', {}).get(task) != list(conditions[1:])):
        raise ValueError(f'{task}: augmentation differs between the main and reduced searches')
    main_augmentation.check_donors(task, augmentations, n_samples)
    return conditions


def record_id(task):
    raw = os.environ.get(EXTRA) or os.environ.get(REDUCED)
    if not raw:
        return None
    request = json.loads(raw)
    value = request.get('records', {}).get(task)
    if not isinstance(value, str) or not value:
        raise ValueError(f'{task} has no verified reduced search')
    return value


def metadata(task):
    value = record_id(task)
    result = worker_importance()
    if value is not None:
        result['reduced_search_id'] = value
    return result


def prepared_capacity(task, grid, namespace, outer):
    """c06 reduces the grid before replacing 'match' with the family name.

    The setting name (e.g. SVM:C=1) is not an evaluator. Reducing a second
    time would compare that setting name with 'svm'. Only accept the exact
    database name from _capacity_grid for this outer fold and verified task.
    """
    return (bool(os.environ.get(EXTRA))
            and grid.get('tier') == 'c06_variant'
            and set(grid) == {'tier', 'models', 'budgets', 'importance_methods',
                              'allocation_methods', 'internal_evaluators', 'rep_counts', 'speed'}
            and namespace == f'{outer}__reduced_{record_id(task)}_c06')


def dispatched_ids():
    """Capture exactly the task identities prepared by the Papers worker."""
    if not os.environ.get('KIRBY_PAPERS_RUN'):
        return None
    active = {os.environ.get(key) for key in (EXTRA, REDUCED) if os.environ.get(key)}
    if not active:
        return None
    if len(active) != 1:
        raise ValueError('Conflicting reduced search settings')
    request = json.loads(active.pop())
    tasks = request.get('datasets')
    ids = request.get('records')
    if (not isinstance(tasks, list) or not tasks or not isinstance(ids, dict)
            or set(tasks) != set(ids) or len(tasks) != len(ids)
            or any(not isinstance(v, str) or not v for v in ids.values())):
        raise ValueError('Expected the verified reduced searches for every requested prediction task')
    return {task: ids[task] for task in sorted(ids)}


@contextmanager
def reduced():
    """The worker runs one experiment in a separate process. Restore settings on error."""
    raw = os.environ.get(EXTRA)
    if not raw:
        yield
        return
    if os.environ.get(REDUCED) and os.environ[REDUCED] != raw:
        raise ValueError('Conflicting reduced search settings')
    changes = {REDUCED: raw, 'KIRBY_SEARCH_PRUNING': 'none', 'KIRBY_TUNE': '0'}
    previous = {key: os.environ.get(key) for key in changes}
    try:
        os.environ.update(changes)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
