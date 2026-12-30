"""Plan an existing C33 comparison with Pruned for explicitly named prediction tasks."""
from copy import deepcopy

FIELD = 'c33_before_prediction'


def decisions(settings):
    """Earlier settings never opt a task in. Each entry describes the requested C33 comparison."""
    if FIELD not in settings:
        return {}
    from experiments.papers import paper2, plan

    def coverage(task):
        if task in plan.PAPER2_DATASETS:
            return paper2.comparison_folds(task, 'c33', settings['n_outer_folds'])

    return checked(settings, coverage)


def checked(settings, coverage):
    # The read-only master list supplies its own fold counts without loading workers.
    choices = settings[FIELD]
    if (not isinstance(choices, dict) or not choices or settings.get('worker_smoke')
            or settings.get('paper3_smoke') or settings.get('use_full_winners')
            or settings.get('experiments_search') != 'pruned'
            or type(settings.get('n_outer_folds')) is not int or settings['n_outer_folds'] != 5):
        raise ValueError('Expected named C33 tasks with the five Pruned folds')
    for task, entry in choices.items():
        folds = coverage(task)
        if not folds or not isinstance(entry, dict):
            raise ValueError(f'Check the prediction task for C33. Got {task}')
        # The current C33 experiment builds original predictive hybrids. Any
        # different request needs its own checked implementation and evidence.
        expected = dict(folds=folds, settings_from='training_fold', c33_augmentation=['none'])
        if 'planned_folds' in entry and folds == [0, 1, 2]:
            expected.update(planned_folds=folds, folds=list(range(5)))
        if (entry != expected or any(type(i) is not int for i in entry['folds'])
                or any(type(i) is not int for i in entry.get('planned_folds', []))):
            raise ValueError(f'Check the planned folds, Reduced settings and C33 augmentation for {task}')
    return choices


def comparison_folds(settings, task, count):
    """Use only the named comparison for this task, otherwise its usual C33 folds."""
    from experiments.papers import paper2

    entry = decisions(settings).get(task)
    if entry is None:
        return paper2.comparison_folds(task, 'c33', count)
    if count != settings['n_outer_folds']:
        raise ValueError(f'{task}: C33 requires the original five-fold split')
    return list(entry['folds'])


def labels(choices):
    return tuple(f'c33 on {task} (folds {", ".join(map(str, entry["folds"]))})'
                 for task, entry in sorted(choices.items()))


def individual(settings, paper):
    """Name the settings exceptions. Readiness also depends on each task's inputs."""
    from experiments.papers import early_experiments

    active = early_experiments.chosen(settings, paper)
    if paper == 'paper2' and settings.get('open', {}).get(paper) is False:
        scoped = early_experiments.single_view_models(settings)
        if scoped:
            active = tuple(f'c01 on {len(scoped)} tasks without a DNN' if key == 'c01' else key
                           for key in active)
        return (*active, *labels(decisions(settings)))
    return active


def allowed(settings, paper, task):
    """Only a named task can offer C33 while the rest of Paper 2 remains closed."""
    from experiments.papers import early_experiments

    active = early_experiments.chosen(settings, paper, task=task)
    if (paper == 'paper2' and settings.get('open', {}).get(paper) is False
            and task in decisions(settings)):
        return (*active, 'c33')
    return active


def restricted(settings, paper):
    """Also guard direct worker requests when this task has no open experiment."""
    from experiments.papers import early_experiments
    return (settings.get('open', {}).get(paper) is not True
            and (FIELD in settings or (paper == 'paper2'
                 and early_experiments.SINGLE_VIEWS in settings.get(early_experiments.FIELD, {}))))


def proposal(current, *, choices):
    """Return a private preview without changing the ledger or opening a paper."""
    from experiments.papers import ledger, main_augmentation

    settings = deepcopy(current.settings(False))
    if (settings.get('open', {}).get('paper2') is not False
            or settings.get('open', {}).get('paper3') is not False
            or settings.get('open', {}).get('search_pruned') is not True
            or ledger.search_settings_hold(settings, 'pruned')
            or not isinstance(choices, dict) or not choices):
        raise ValueError('Expected open Pruned searches, closed papers and explicitly named tasks')
    previous = decisions(settings)
    if any(task in previous and previous[task] != choice for task, choice in choices.items()):
        raise ValueError('Keep existing choices for C33')
    settings[FIELD] = deepcopy({**previous, **choices})
    decisions(settings)
    for task in choices.keys() - previous.keys():
        row = current.state['rows'].get(task)
        if not row or row.get('kind') != 'dataset' or row['dataset'] != task:
            raise ValueError(f'{task}: missing prediction task for C33')
        pruned = current.stage_of(row, 'search_pruned')
        expected = main_augmentation.keys(settings, task, range(settings['n_outer_folds']))
        if not pruned or set(pruned['units']) != set(expected):
            raise ValueError(f'{task}: check planned Pruned searches before C33')
        paper = current.stage_of(row, 'paper2')
        if not paper or 'c33' not in paper['units']:
            raise ValueError(f'{task}: C33 is absent from the saved plan')
        for step in row['stages']:
            for key, work in step['units'].items():
                if ((step['name'] == 'paper2' and key == 'c33') or needs_winner(step['name'], key)):
                    if work.get('status') != 'pending' or work.get('attempts') != 0:
                        raise ValueError(f'{task}: keep earlier attempts and results for {key}')
    return settings


def needs_winner(step, key):
    from experiments.papers import selected_features

    return selected_features.uses_main(step, key)


def hold(current, row, step, key):
    """Check the C33 dependency in both papers. Independent comparisons can proceed."""
    settings = current.settings(False)
    task = row['dataset']
    if FIELD not in settings or not needs_winner(step, key):
        return None
    entry = decisions(settings).get(task)
    if entry is None:
        return None
    paper = current.stage_of(row, 'paper2')
    if not paper or paper['units'].get('c33', {}).get('status') != 'ok':
        return f'waiting for {task} C33 on the same training folds'
    missing = sorted(set(range(settings['n_outer_folds'])) - set(entry['folds']))
    if missing:
        return f'{task} C33 has no comparison on folds {missing}. Check prediction coverage.'
    from experiments.papers import budget_prediction
    return budget_prediction.hold(current, task)


def configure(request, settings, task, step, key):
    if step == 'paper2' and key == 'c33':
        from experiments.papers import budget_training

        selection = decisions(settings).get(task)
        if selection:
            request[budget_training.FIELD] = dict(task=task, folds=list(selection['folds']))
    return request
