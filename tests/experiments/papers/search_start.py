"""Preview the Papers searches, or open the named steps after their checks."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

TESTS = Path(__file__).resolve().parents[2]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from experiments.papers import main_augmentation as aug, plan


TASKS = 'open_search_tasks'
PAUSED = 'paused_search_tasks'
INITIAL = ('search_pruned', plan.FULL_CHECK_STEP)
STANDARD = (*INITIAL, 'search_fast', plan.REDUCED_STEP)
DOMAINS = ('molecular', 'antibody', 'nucleotide', 'reaction')

# These views have a choice of training samples that affects scores.
# Do not interpret a cached matrix as a choice of training samples.
OPEN_VIEWS = {}


def pending(task):
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM

    general = DATASET_REPS[REP_LIST_FROM.get(task, task)]['general']
    if not general:
        raise ValueError(f'Missing general views for {task}')
    reasons = [description for name, description in OPEN_VIEWS.items() if name in general]
    model = plan.model_hold(task)
    if model:
        reasons.append(model)
    return ', '.join(reasons)


def eligible(rows, *, new_run=False):
    return sorted(task for task, row in rows.items()
                  if row['kind'] == 'dataset' and task in plan.PAPER2_DATASETS
                  and not (new_run and task in plan.model_sweep.ADAPTERS)
                  and not pending(task))


def _task_lists(settings):
    tasks, paused = settings.get(TASKS, []), settings.get(PAUSED, [])
    for key, names in ((TASKS, tasks), (PAUSED, paused)):
        if (not isinstance(names, list)
                or any(type(t) is not str or t not in plan.PAPER2_DATASETS for t in names)
                or len(names) != len(set(names))):
            raise ValueError(f'Check {key} in RUN_SETTINGS.json')
    if set(tasks).intersection(paused) or (paused and TASKS not in settings):
        raise ValueError(f'Check {TASKS} and {PAUSED} in RUN_SETTINGS.json')
    return tasks, paused


def hold(settings, task, step):
    """The task list only affects the standard searches and comparisons."""
    if (step not in STANDARD or settings.get('worker_smoke') or settings.get('paper3_smoke')
            or (TASKS not in settings and PAUSED not in settings)):
        return None
    try:
        tasks, paused = _task_lists(settings)
    except ValueError as exc:
        return str(exc)
    if task in paused:
        return f'{task} searches paused in RUN_SETTINGS.json'
    why = pending(task)
    if why:
        return f'{task} is waiting for {why}'
    if task not in tasks:
        return f'{task} is waiting for the search preview'
    return None


def predates_reduced_comparisons(current, settings):
    """Both the switch and every comparison must be absent from an earlier plan."""
    return (isinstance(settings.get('open'), dict) and plan.REDUCED_STEP not in settings['open']
            and not any(current.stage_of(row, plan.REDUCED_STEP)
                        for row in current.state['rows'].values()))


def missing_settings(current, settings, steps):
    """Keep an existing plan usable before it adds reduced comparisons."""
    from experiments.papers import ledger

    missing = set(ledger.fill_missing_settings(deepcopy(settings)))
    if plan.REDUCED_STEP not in steps and predates_reduced_comparisons(current, settings):
        missing.discard(f'open.{plan.REDUCED_STEP}')
    return missing


def _proposal(current, settings, steps, domains=None, *, use_full_winners=False):
    from experiments.papers import ledger

    state = current.state
    root = current.root.resolve()
    if (root.name == 'run_2026_11_03' or state.get('kind') != 'papers'
            or Path(state['root']).resolve() != root
            or settings.get('worker_smoke') or settings.get('paper3_smoke')):
        raise ValueError('Use the new production Papers run')
    if not steps or set(steps).difference(STANDARD):
        raise ValueError('Select a standard Papers search or comparison')
    if (settings.get('n_outer_folds') != 5 or settings.get('aug_conditions') != ['none']
            or missing_settings(current, settings, steps)):
        raise ValueError('Review the plan with extend --all --dry-run')
    why = ledger.search_settings_hold(settings, 'pruned')
    if why:
        raise ValueError(why)
    if 'search_fast' in steps:
        why = ledger.search_settings_hold(settings, 'fast')
        if why:
            raise ValueError(why)
    ledger.check_extension_caches(settings)
    rows = state['rows']
    tasks = [k for k, r in rows.items() if r['kind'] == 'dataset']
    if not tasks or set(tasks).difference(plan.PAPER2_DATASETS):
        raise ValueError('Expected registered Papers prediction tasks')
    for task in tasks:
        row = rows[task]
        if task != row['dataset'] or current.stage_of(row, plan.LEGACY_FULL_STEP):
            raise ValueError(f'Check {task}. Earlier search records stay in their original run.')
        planned = plan.build_row(task, settings=settings)
        for step in dict.fromkeys(('reps', *INITIAL, *steps)):
            expected = current.stage_of(planned, step)
            actual = current.stage_of(row, step)
            if (not actual or actual['units'].keys() != expected['units'].keys()
                    or actual.get('after') != expected.get('after')):
                raise ValueError(f'Check {task} {step} with extend --all --dry-run')
    proposal = deepcopy(settings)
    old, paused = _task_lists(settings)
    if set(paused).difference(tasks):
        raise ValueError(f'Check {PAUSED} against the prediction tasks in this run')
    released = [t for t in eligible(rows) if t not in paused]
    if set(old).difference(released):
        raise ValueError(f'Check existing {TASKS}. No task will be removed.')
    if TASKS not in settings and any(settings['open'].get(k) for k in STANDARD):
        raise ValueError('Check the already open searches before changing the list of prediction tasks')
    # Preserve existing admissions. A changed or incomplete sweep still holds
    # the affected task at claim time, including previously admitted tasks.
    proposal[TASKS] = [task for task in released
                       if task in old or not plan.model_sweep.selection_hold(current, task, settings)]
    if domains is None and 'search_pruned' not in steps:
        # Opening a comparison alone cannot admit further pruned searches.
        proposal[TASKS] = sorted(old)
    if domains is not None:
        # init records a provisional list even while all searches are closed.
        # Once a search is open the list is shared. Only add to an active list.
        if set(steps) != {'search_pruned'}:
            raise ValueError('Use --domains with --steps search_pruned')
        if not domains or set(domains).difference(DOMAINS):
            raise ValueError('Select registered prediction task domains')
        selected = {t for t in proposal[TASKS] if plan.dataset_info(t)[0] in domains}
        if not selected:
            raise ValueError('No prediction tasks with the required choices in the requested domains')
        if any(settings['open'].get(k) for k in STANDARD if k != 'search_pruned'):
            raise ValueError('Other open searches share the task list. Review the complete search preview.')
        if settings['open'].get('search_pruned'):
            selected.update(old)
        else:
            for task in set(tasks).difference(selected):
                work = current.stage_of(rows[task], 'search_pruned')['units']
                if any(u['status'] != 'pending' or u['attempts'] for u in work.values()):
                    raise ValueError(f'Check existing pruned searches on {task} before changing the task list')
        proposal[TASKS] = sorted(selected)
    proposal['open'].update(dict.fromkeys(steps, True))
    if proposal['open']['search_pruned'] is not True:
        raise ValueError('Open the standard pruned search first')
    # Reduced-search verification reads this field before either paper opens.
    # A source change must never release a previously blocked paper.
    if settings.get('experiments_search') is None:
        if any(settings['open'].get(step) is not False for step in ('paper2', 'paper3')):
            raise ValueError('Check the open paper steps before setting experiments_search')
        proposal['experiments_search'] = 'pruned'
    if proposal['experiments_search'] != 'pruned':
        raise ValueError('Check the existing experiments_search selection. The standard source is pruned.')
    from experiments.papers import full_winners
    if use_full_winners and not full_winners.enabled(proposal):
        if plan.FULL_CHECK_STEP not in steps:
            raise ValueError('Use --use-full-winners with --steps full_check')
        for task, row in rows.items():
            for stage in row['stages']:
                step = stage['name']
                if step not in plan.EXPERIMENT_STEPS:
                    continue
                for key, unit in stage['units'].items():
                    if (unit['status'] != 'pending' or unit['attempts']) and not (
                            ledger.can_start_before_augmented_search(settings, row, step, key)):
                        raise ValueError(f'{task} {key} already started using the earlier search. '
                                         'Keep those results separate.')
        proposal[full_winners.SETTING] = True
    return proposal


def preview_reader(current, proposed):
    """Keep every scheduling check on the same proposed settings."""
    from experiments.papers import audit

    class Preview(audit.Snapshot):
        def settings(self, reload=True):
            return self._settings

    reader = Preview(current.root)
    reader.state = current.state
    reader._settings = proposed
    return reader


def _full_size(current, settings):
    """Count the general configurations at one selected budget per model and fold."""
    from experiments.papers import full_search_audit, saved_search, search_inputs

    total = 0
    for task, row in current.state['rows'].items():
        if row['kind'] != 'dataset' or task not in settings[TASKS]:
            continue
        grid, _ = search_inputs.expected_grid(task, 'full')
        names = full_search_audit._representations(task)
        multiplier = settings['n_outer_folds'] * len(aug.methods(settings, task))
        # Every budget uses the same list of configurations.
        one = dict(grid, budgets=[grid['budgets'][0]])
        for model in grid['models']:
            total += multiplier * sum(1 for _ in saved_search._order(one, names, model))
    return total


def _report(current, proposed):
    from experiments.papers import audit

    reader = preview_reader(current, proposed)
    waiting = defaultdict(list)
    counts = {step: Counter() for step in STANDARD
              if step in INITIAL or proposed['open'].get(step) is True}
    by_domain = defaultdict(Counter)
    folds = Counter()
    ready = []
    for task, row in reader.state['rows'].items():
        if row['kind'] != 'dataset':
            continue
        domain = plan.dataset_info(task)[0]
        folds[domain] += proposed['n_outer_folds']
        choice = plan.model_sweep.selection_hold(reader, task, proposed) or pending(task)
        paused = task in proposed.get(PAUSED, [])
        deferred = not choice and task not in proposed[TASKS]
        if paused:
            waiting['searches paused'].append(task)
        elif choice:
            waiting[choice.removeprefix(f'{task} is waiting for ')].append(task)
        elif deferred:
            waiting['waiting for a separate search preview'].append(task)
        for step in counts:
            group = reader.stage_of(row, step)
            if group is None:
                raise ValueError(f'Check {task} {step} with extend --all --dry-run')
            why = reader.step_hold(row, group)
            units = set() if why else set(reader.runnable_units(row, group))
            for key, unit in group['units'].items():
                status = unit['status']
                if status == 'pending':
                    if paused:
                        status = 'paused'
                    elif deferred:
                        status = 'waiting for a separate search preview'
                    elif choice:
                        status = 'waiting for settings'
                    elif key in units:
                        status = 'eligible'
                    elif why == 'waiting for representations':
                        status = 'waiting for views'
                    else:
                        status = 'held'
                counts[step][status] += 1
                if step == 'search_pruned':
                    by_domain[domain][status] += 1
            if units:
                ready.append(f'{task} {step} {len(units)} units')
    from experiments.papers import full_winners
    if full_winners.enabled(proposed):
        print('Both papers | full prediction scores at the budget selected by pruning '
              'for each model and fold')
        print('Pruned scores | other budgets, kNN, similarity and the lists for reduced searches')
    else:
        print('Search source for both papers and reduced-search verification | ' + proposed['experiments_search'])
    if proposed['open'].get(plan.FULL_CHECK_STEP):
        print(f'Full | one budget per model and fold, selected by pruning | '
              f'{_full_size(current, proposed):,} general configurations planned')
    ready_tasks = sorted(set(proposed[TASKS]).difference(t for group in waiting.values() for t in group))
    print(f"{audit._count(len(ready_tasks), 'prediction task')} with the required choices | " +
          ', '.join(ready_tasks))
    for why, tasks in sorted(waiting.items()):
        print(f"{why} | {audit._count(len(tasks), 'prediction task')} | " + ', '.join(sorted(tasks)))
    for domain, tally in sorted(by_domain.items()):
        searches = sum(tally.values())
        label = ('pruned folds' if searches == folds[domain]
                 else f'pruned searches across {folds[domain]} folds')
        print(f'{domain} | {searches} {label} | ' +
              ' | '.join(f'{v} {k}' for k, v in tally.items()))
    for step, tally in counts.items():
        switch = 'open' if proposed['open'][step] is True else 'closed'
        print(f'{step} would be {switch} | {sum(tally.values())} units | ' +
              ' | '.join(f'{v} {k}' for k, v in tally.items()))
    print('Eligible before Slurm, wall and memory checks | ' + (', '.join(ready) or 'none'))


def _isolated_full(current, settings, steps, domains, *, report):
    """Continue an isolated pruned check without repeating or copying a fit."""
    from experiments.papers import audit, pruned_winners
    from slurm_scripts import papers_smoke

    root = current.root
    if (tuple(steps) != (plan.FULL_CHECK_STEP,) or domains is not None
            or root.resolve().name == 'run_2026_11_03'
            or settings.get('worker_smoke') is not True or settings.get('paper3_smoke')
            or settings['open'].get('search_pruned') is not True
            or any(flag for name, flag in settings['open'].items() if name not in INITIAL)
            or len(current.state['rows']) != 1):
        raise ValueError('Expected one isolated pruned check and --steps full_check')
    task, row = next(iter(current.state['rows'].items()))
    if (task not in plan.PAPER2_DATASETS or row['kind'] != 'dataset' or row['dataset'] != task
            or row.get('claim') is not None or current.stage_of(row, plan.LEGACY_FULL_STEP)
            or any(u['status'] == 'running' for s in row['stages'] for u in s['units'].values())):
        raise ValueError('Expected an isolated prediction task with no active job')
    full = current.stage_of(row, plan.FULL_CHECK_STEP)
    main = current.stage_of(row, 'search_pruned')
    keys = plan.full_check_units(task, 5)
    if (not keys or not full or set(full['units']) != set(keys) or not main
            or set(main['units']) != set(aug.keys(settings, task, range(5)))):
        raise ValueError('Check the isolated pruned folds and comparison models')
    view = papers_smoke._isolated(root, task, plan.FULL_CHECK_STEP, keys[0])
    if view.settings(False) != settings or view.state != current.state:
        raise ValueError('The isolated run changed. Repeat the preview.')
    audit._verify_views(current, task)
    papers_smoke.require_views(view, task)
    proposed = deepcopy(settings)
    proposed['open'][plan.FULL_CHECK_STEP] = True
    reader = preview_reader(current, proposed)
    why = reader.step_hold(row, full)
    if why:
        raise ValueError(why)
    ready = reader.runnable_units(row, full)
    if not ready:
        raise ValueError('No full comparison has a completed, matching pruned fold')
    sources = {}
    for key in ready:
        model, number = plan.FULL_CHECK_UNIT_RE.fullmatch(key).groups()
        fold = int(number)
        if fold not in sources:
            for condition in aug.keys(settings, task, [fold]):
                audit.verify_search_scores(settings, task, 'search_pruned', condition)
            pruned_winners.bound_inputs(root, settings, task, fold)
            sources[fold] = pruned_winners.load(root, settings, task, fold, verify=True)
        if report:
            result = sources[fold]['models'][model]
            print(f"Isolated check | {task} | {key} | {min(result['top_budgets'])} features "
                  f"| pruned {sources[fold]['metric']} {result['score']}")
    return proposed


def _change_task(current, settings, task, *, resume, report):
    """Exclude a paused task from the list used by earlier jobs as well."""
    root = current.root.resolve()
    state = current.state
    if (root.name == 'run_2026_11_03' or state.get('kind') != 'papers'
            or Path(state['root']).resolve() != root or settings.get('worker_smoke')
            or settings.get('paper3_smoke') or settings['open'].get('search_pruned') is not True
            or TASKS not in settings):
        raise ValueError('Use the production run with the main pruned searches open')
    tasks, paused = _task_lists(settings)
    registered = {name for name, row in state['rows'].items()
                  if row['kind'] == 'dataset' and name == row['dataset']}
    if set(tasks + paused + [task]).difference(registered) or task not in tasks + paused:
        raise ValueError(f'{task} has no previously opened searches in this run')
    row = current.row(task)
    if not current.stage_of(row, 'search_pruned') or current.stage_of(row, plan.LEGACY_FULL_STEP):
        raise ValueError(f'Check the recorded searches for {task}')
    proposal = deepcopy(settings)
    if resume and task in paused:
        why = pending(task) or plan.model_sweep.selection_hold(current, task, settings)
        if why:
            raise ValueError(why)
        proposal[TASKS] = sorted([*tasks, task])
        proposal[PAUSED].remove(task)
        if not proposal[PAUSED]:
            del proposal[PAUSED]
    if not resume and task in tasks:
        proposal[TASKS].remove(task)
        proposal[PAUSED] = sorted([*paused, task])
    if report:
        action = 'Resume' if resume else 'Pause'
        print(f'{action} | {task} | pruned, fast, full and reduced searches')
        for step in row['stages']:
            if step['name'] in STANDARD:
                tally = Counter(u['status'] for u in step['units'].values())
                print(step['name'] + ' | ' + ' | '.join(f'{n} {s}' for s, n in sorted(tally.items())))
        print('Only new starts are affected. Running jobs, attempts and saved scores are preserved.')
        if proposal == settings:
            print('Already in the requested state.')
    return proposal


def change_tasks(current, settings, names, *, resume=False, report=False):
    """Prepare one settings change for all named tasks, or none if a name is invalid."""
    if isinstance(names, str):
        names = [names]
    if (not isinstance(names, (list, tuple)) or not names
            or any(type(t) is not str or not t for t in names) or len(set(names)) != len(names)):
        raise ValueError('Name each prediction task once')
    for name in names:
        settings = _change_task(current, settings, name, resume=resume, report=report)
    return settings


def start(root, steps=(), *, apply=False, domains=None, isolated=False, use_full_winners=False,
          pause_task=None, resume_task=None):
    from experiments.papers import audit, ledger

    current = audit.Snapshot(root)
    path = current.root / ledger.SETTINGS_NAME
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise ValueError('Use a separate settings file for the new run')
    before = path.read_bytes()
    current.load()

    change_task = pause_task is not None or resume_task is not None
    if change_task and (steps or domains or isolated or use_full_winners
                        or (pause_task is not None and resume_task is not None)):
        raise ValueError('Pause or resume tasks separately from opening searches')
    names = pause_task if pause_task is not None else resume_task

    def proposed(*, report=False):
        if change_task:
            return change_tasks(current, json.loads(before), names, resume=resume_task is not None,
                                report=report)
        if isolated:
            if use_full_winners:
                raise ValueError('The isolated comparison does not open paper experiments')
            return _isolated_full(current, json.loads(before), steps, domains, report=report)
        return _proposal(current, json.loads(before), steps, domains, use_full_winners=use_full_winners)

    proposal = proposed(report=True)
    if not isolated and not change_task:
        _report(current, proposal)
    if not apply:
        print('Preview only. No file changed and no job submitted.')
        return
    if not isolated and not change_task and not proposal[TASKS]:
        raise ValueError('No prediction tasks have all required choices')
    with current.locked(write=False):
        if (path.is_symlink() or path.stat().st_nlink != 1 or path.read_bytes() != before
                or proposed() != proposal):
            raise ValueError('The plan or settings changed. Review the preview again.')
        if json.loads(before) != proposal:
            with NamedTemporaryFile('w', dir=current.root, delete=False) as stream:
                try:
                    json.dump(proposal, stream, indent=1, allow_nan=False)
                    stream.write('\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                    stream.close()
                    os.chmod(stream.name, path.stat().st_mode & 0o777)
                    os.replace(stream.name, path)
                finally:
                    Path(stream.name).unlink(missing_ok=True)
    if change_task:
        label = 'Searches paused' if pause_task is not None else 'Pause lifted'
        print(label + ' | ' + (names if isinstance(names, str) else ', '.join(names)))
    else:
        print(('Open in the isolated check only | ' if isolated else 'Open for eligible prediction tasks | ')
              + ', '.join(steps))
    print('No jobs submitted. Other switches and priorities are unchanged.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--steps', nargs='+', choices=STANDARD)
    action.add_argument('--pause-task', nargs='+', metavar='TASK',
                        help='Keep new searches for the named tasks on hold')
    action.add_argument('--resume-task', nargs='+', metavar='TASK',
                        help='Lift pauses without resetting attempts')
    parser.add_argument('--isolated', action='store_true',
                        help='continue an isolated pruned search with --steps full_check')
    parser.add_argument('--domains', nargs='+', choices=DOMAINS,
                        help='Open pruned searches for these domains and keep already open tasks')
    parser.add_argument('--use-full-winners', action='store_true',
                        help='use the full prediction search at each model’s selected budget for both papers')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args(argv)
    change_task = args.pause_task is not None or args.resume_task is not None
    if args.apply and not args.steps and not change_task:
        parser.error('Name the steps that passed their server checks with --steps')
    try:
        steps = () if change_task else (args.steps or (('search_pruned',) if args.domains else INITIAL))
        start(args.run.resolve(), steps, apply=args.apply, domains=args.domains, isolated=args.isolated,
              use_full_winners=args.use_full_winners, pause_task=args.pause_task, resume_task=args.resume_task)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, TimeoutError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
