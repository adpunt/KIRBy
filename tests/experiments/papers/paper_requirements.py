"""Display missing work and per-experiment requirements without opening either paper."""
from collections import Counter, defaultdict
from copy import copy, deepcopy

from experiments.papers import (audit, early_experiments, ledger, n43_search,
                                paper_results, plan)

MISSING = {
    'c03': 'Choose groups of prediction tasks and a minimum size. C03 uses their C02 scores.',
    'opig_blueprint_transfer': 'Check shared samples and views before choosing transfer directions.',
    'opig_cgr_comparison': 'Check the B10 predictions and choose the reaction views.',
    'opig_modnet_feature_scores': 'Wait for Matbench registration, published folds and C02.',
}
_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError)


def _rows(entries):
    found = defaultdict(set)
    for name, step, key in entries:
        found[paper_results._group(step, key)].add((name, step, key))
    return found


def _cliff_outline(key):
    """The three later outline comparisons remain visible under an earlier worker."""
    if key not in ('coefficient_overlap', 'substitution_effects', 'prediction_intervals'):
        return set()
    expected = set()
    for task in plan.PAPER3_DATASETS:
        domain, task_type, _ = plan.dataset_info(task)
        if domain == 'molecular' and (key == 'coefficient_overlap' or task_type == 'regression'):
            expected.add((task, 'paper3', key))
    return expected


def _additional(current, row, step, key):
    reason = current.unit_hold_reason(row, step, key, clean_checked=True)
    if reason:
        return reason
    if row['kind'] == 'dataset':
        views = current.stage_of(row, 'reps')
        if not views or views['status'] != 'done':
            return 'waiting for views'
    cfg = current.settings(False)
    if not ledger.can_start_before_augmented_search(cfg, row, step['name'], key):
        if not cfg.get('experiments_search'):
            return 'no search selected for the papers'
        if not current.searches_ready(row, step['name']):
            return 'waiting for required search folds'
    return None


def _short(reason, task):
    for field in ('paper2.c21_admission', 'paper2.c21_comparison'):
        reason = reason.replace(f'{field}.{task}', field)
    if reason.startswith('step ') and reason.endswith(' is not open in RUN_SETTINGS.json'):
        return 'step closed'
    if reason.startswith('Cannot transfer blueprints. Unverified representation cache at '):
        return 'Cannot transfer blueprints. Check the order of the saved views'
    if reason.startswith('Check the B10 reaction comparison for '):
        reason = reason.partition('. ')[2] or reason
    return reason.removesuffix(' on ' + task).removesuffix(' for ' + task)


def _describe(current, requirements, entries, *, detail):
    """Check the saved switches first, then look beyond a closed step for earlier requirements."""
    statuses, stopped, inputs = Counter(), Counter(), Counter()
    steps = {}
    for name, label, key in sorted(entries):
        row = current.row(name)
        step = current.stage_of(row, label)
        unit = step['units'][key]
        status = unit['status']
        if status not in ('pending', 'failed', 'ok', 'running', 'skipped'):
            raise ValueError(f'Unexpected status for {name} {label} {key}')
        statuses[status] += 1
        first = extra = None
        if status in ('pending', 'failed'):
            try:
                if not current.unit_runnable(unit):
                    first = 'no automatic retry'
                else:
                    if name not in steps:
                        steps[name] = current.step_hold(row, step)
                    first = steps[name] or current.unit_hold(row, step, key)
                if first:
                    # Preserve the actual reason above. A closed paper can also
                    # need settings or a result from an earlier experiment.
                    extra = _additional(requirements, row, step, key)
            except _ERRORS as exc:
                if first:
                    extra = f'Check inputs. {exc}'
                else:
                    first = f'Check {label}. {exc}'
            if extra == first:
                extra = None
            if first:
                stopped[_short(first, name)] += 1
            if extra:
                inputs[_short(extra, name)] += 1
        if detail:
            messages = [status]
            if status in ('pending', 'failed'):
                messages.append(first or 'no ledger hold found')
            if extra:
                messages.append(extra)
            print(f'  {name} {key} | ' + ' | '.join(messages))
    waiting = statuses['pending'] + statuses['failed']
    held = sum(stopped.values())
    evidence = f"{statuses['ok']} complete, {statuses['running']} running, {waiting} waiting"
    if statuses['skipped']:
        evidence += f", {statuses['skipped']} skipped"
    if statuses['failed']:
        evidence += f" (waiting includes {statuses['failed']} failed)"
    if waiting:
        evidence += f' | {held} held'
    if detail:
        print(f'  {evidence}')
        return
    # Do not hide a rare invalid condition behind a common wait for views or folds.
    if inputs:
        common = {'waiting for views', 'waiting for required search folds', 'waiting for fold 0',
                  'no search selected for the papers'}
        reasons = sorted(inputs.items(), key=lambda item: (item[0] in common, -item[1], item[0]))
        evidence += ' | ' + ' · '.join(f'{why} ({count})' for why, count in reasons)
    elif stopped:
        evidence += ' | ' + ' · '.join(f'{why} ({count})' for why, count in stopped.most_common())
    print(f' | {evidence}')


def report(current, paper, requested):
    settings = current.settings(False)
    if (settings.get('worker_smoke') or settings.get('paper3_smoke')
            or settings.get('moleculeace_check') or plan.model_sweep.SMOKE in settings):
        raise ValueError('Use audit for an isolated check')
    titles = paper_results.PAPER2 if paper == 2 else paper_results.PAPER3
    if requested and requested not in titles and not (paper == 3 and requested in paper_results.OPTIONAL):
        raise ValueError(f'Unknown Paper {paper} result {requested}. See paper-results {paper}.')
    tasks = plan.PAPER2_DATASETS if paper == 2 else plan.PAPER3_DATASETS
    steps = [f'paper{paper}']
    if paper == 3:
        steps.append(plan.NOISE_REST_STEP)
    expected = paper_results._expected(settings, paper, sorted(tasks))
    planned = _rows(paper_results._entries(expected, set(steps), settings))
    present = _rows(paper_results._entries(current.state['rows'].items(), set(steps)))
    requirements = audit.Snapshot(current.root)
    requirements.state = current.state
    requirements._settings = deepcopy(settings)
    from experiments.papers import budget_schedule
    only = budget_schedule.individual(settings, steps[0])
    requirements._settings.pop(early_experiments.FIELD, None)
    if paper == 3 and requested in ('', 'n43'):
        # Check the extra search against saved scores even when only S01 can run.
        # Keep the actual switches for the first hold and do not modify the caller's checks.
        requirements._settings['open']['paper3'] = True
        for row in current.state['rows'].values():
            n43_search.prepare(requirements, row)
        if settings['open'].get('paper3'):
            current = copy(current)
            current.n43_checks = requirements.n43_checks

    print(f'Paper {paper} | current plan and first unmet requirements')
    access = ('only ' + ', '.join(only) if only else
              'open' if settings['open'].get(steps[0]) is True else 'closed')
    print(f'Paper {paper} access · {access}. Waiting includes failed calculations. Held is a subset.')
    print('Recorded counts only. No Slurm, available time, memory or completed result checks.')
    if paper == 3 and requested in ('', 'n43'):
        n43_search.report_tuning(current)
    if not requested:
        print('First missing inputs by calculation are shown even when the paper is closed.')
    problems = False
    for step in steps:
        group = dict(paper_results.NOISE if step == plan.NOISE_REST_STEP else titles)
        if paper == 3:
            for key, title in paper_results.OPTIONAL.items():
                if (step, key) in planned or (step, key) in present or key == requested:
                    group[key] = title
        if requested and requested not in group:
            continue
        if step == plan.NOISE_REST_STEP:
            print('Noise folds 1 to 4 after review of fold 0')
        for key in ([requested] if requested else group):
            want, have = planned[step, key], present[step, key]
            outline = _cliff_outline(key) if step == 'paper3' else set()
            if outline - want:
                problems = True
                selected = (settings.get('paper3') or {}).get('cliff_experiments')
                why = ('outside the saved selection' if selected is not None and key not in selected
                       else 'absent from this worker’s plan')
                print(f'{key} | {len(have & outline)}/{len(outline)} planned in the saved run '
                      f'for the outline | {len(outline - want)} {why}')
                if requested:
                    for task, _, _ in sorted(outline - want):
                        status = 'recorded' if (task, step, key) in have else 'missing'
                        print(f'  {task} {key} | {status} | {why}')
                if not want:
                    if have - outline:
                        print(f'  {len(have - outline)} outside the outline')
                    continue
            if not want:
                problems = True
                print(f'{key} | unplanned | ' + MISSING.get(key, 'Check the task list and settings.'))
            else:
                count = f'{len(have & want)}/{len(want)} planned'
                if requested:
                    print(f'{key} | {group[key]} | {count}')
                else:
                    print(f'{key} | {count}', end='' if have & want else '\n')
                if have & want:
                    _describe(current, requirements, have & want, detail=bool(requested))
            for problem, missing in [('missing', want - have), ('outside current plan', have - want)]:
                if missing:
                    problems = True
                    first = min(missing)
                    print(f'  {len(missing)} {problem} | first {first[0]} {first[2]}')
    if not requested:
        for label, key in sorted(set(present) | set(planned)):
            if key not in (paper_results.NOISE if label == plan.NOISE_REST_STEP else titles) and not (
                    paper == 3 and key in paper_results.OPTIONAL):
                print(f'Check unrecognised result {label} {key}')
                problems = True
        print('Add a result name after --needs for each task and all reported requirements.')
    return problems
