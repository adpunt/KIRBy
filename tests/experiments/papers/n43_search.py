"""Check N43's extra DNN search against this task's verified Reduced lists."""
import sqlite3

from experiments.papers import early_experiments, plan


def is_n43(step, key):
    return step in ('paper3', plan.NOISE_REST_STEP) and key.startswith('n43__')


def report_tuning(current):
    """Count outstanding comparisons that choose model settings during training."""
    counts = {'paper3': 0, plan.NOISE_REST_STEP: 0}
    tasks = set()
    for task, entry in current.state['rows'].items():
        for step in entry['stages']:
            if step['name'] not in counts:
                continue
            n = sum(is_n43(step['name'], key) and work['status'] in ('pending', 'failed')
                    for key, work in step['units'].items())
            if n and plan.dataset_info(task)[1] == 'regression':
                counts[step['name']] += n
                tasks.add(task)
    if tasks:
        noun = 'task' if len(tasks) == 1 else 'tasks'
        print(f"Review before opening N43 | {len(tasks)} regression {noun} | "
              f"{counts['paper3']} on fold 0 | "
              f"{counts[plan.NOISE_REST_STEP]} for folds 1–4")
        print('  Two comparisons can tune model settings on the original and damaged training labels '
              'even when the worker disables tuning. Check both against the fixed model settings.')


def _needs_dnn(task):
    from experiments.decided_grid import decided_models
    return 'dnn' not in decided_models(task, 'general')


def required(task, step, key):
    return is_n43(step, key) and _needs_dnn(task)


def check(task, record):
    """Use N09's Fast restrictions, then apply the same lists as search_on_fold."""
    from experiments.decided_grid import fast_model_grid
    from experiments.reduced_search import apply_lists

    if record['dataset'] != task:
        raise ValueError(f'Different prediction task for the N43 DNN search on {task}')
    grid, _ = fast_model_grid(record['grid'], 'dnn', 'general')
    apply_lists(grid, task, record['lists'])
    return grid


def prepare(current, row):
    """Read scores outside the ledger lock. Never publish lists from a preview."""
    from experiments.papers.ledger import reduction_request
    from experiments.reduction_record import reduced_record

    task = row['dataset']
    if row['kind'] != 'dataset' or task not in plan.PAPER3_DATASETS:
        return
    current.n43_checks.pop(task, None)
    settings = current.settings(False)
    if (not settings['open'].get('paper3') or early_experiments.chosen(settings, 'paper3')
            or settings.get('experiments_search') != 'pruned'):
        return
    if not any(is_n43(step['name'], key) for step in row['stages']
               if step['name'] in ('paper3', plan.NOISE_REST_STEP)
               for key, work in step['units'].items() if work['status'] not in ('ok', 'skipped')):
        return
    try:
        if not _needs_dnn(task):
            return
        request = reduction_request(settings, row, paper3=True)
        why = current.reduction_hold(request)
        if why:
            return
        record = reduced_record(task, request, verify_only=True)
        check(task, record)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error,
            OverflowError, RecursionError) as exc:
        reason = f'Check the extra N43 DNN search on {task}. {exc}'
        current.n43_checks[task] = (None, reason)
        return reason
    current.n43_checks[task] = (record['id'], None)
