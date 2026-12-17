"""Read the inputs and saved DNN search before spending a pretraining attempt."""
from collections import Counter
from functools import lru_cache
import json
import sqlite3

from experiments.papers import plan, pretraining_files

STEP = 'search_' + plan.REPS_EXCLUDED_SEARCH
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, SyntaxError,
          OverflowError, sqlite3.Error)


@lru_cache(maxsize=128)
def _inspect(path, task, fold, search_settings, revision, marker, input_revision):
    """Only small summaries survive between objectives. Never load a pickled blueprint."""
    from experiments.papers import audit

    try:
        settings = json.loads(search_settings)
        choices, names = audit.complete_general(settings, task, STEP, plan.SEARCH_UNIT.format(fold=fold))
        if 'dnn' not in choices:
            raise ValueError('Missing DNN blueprint')
        if audit._search_stamp(path) != revision or audit._stamp(marker) != input_revision:
            raise ValueError('Search changed during verification')
        return None, choices['dnn'], names
    except ERRORS as exc:
        return str(exc), None, None


def inspect_fold(settings, task, fold):
    from experiments.papers import audit, ledger, search_inputs
    from experiments.reduction_record import source_path

    why = ledger.excluded_search_hold(settings)
    if why:
        raise ValueError(why)
    if task not in plan.PRETRAINING_DATASETS or fold not in range(5):
        raise ValueError('Unknown pretraining prediction task or fold')
    cache = ledger.search_cache(settings, plan.REPS_EXCLUDED_SEARCH)
    path = source_path(cache, task, 5, fold)
    if any(p.is_symlink() for p in (path, path.parent, path.parent.parent)):
        raise ValueError(f'Linked search database at {path}')
    saved = json.dumps({k: settings[k] for k in ('cache_dir', 'n_outer_folds', 'aug_conditions',
                                                'searches')}, sort_keys=True)
    _, marker = search_inputs._paths(settings, task, plan.REPS_EXCLUDED_SEARCH, fold)
    why, choices, names = _inspect(path, task, fold, saved, audit._search_stamp(path),
                                  marker, audit._stamp(marker))
    if why is not None:
        raise ValueError(why)
    return choices, names


def hold(current, row, objective, fold, *, result=None):
    """Check a specific outer fold separately from the step's five-fold dependency."""
    settings = current.settings(False)
    why = pretraining_files.hold(settings.get('pretraining') or {}, objective)
    if why:
        return why
    task = row['dataset']
    if not current.searches_ready(row, plan.PRETRAINING_STEP):
        return f'Waiting for all 5 {STEP} folds on {task}'
    try:
        choices, names = inspect_fold(settings, task, fold)
        if result is not None:
            choice = tuple(result[k] for k in ('blueprint_score_mean', 'blueprint_budget',
                                               'blueprint_allocation', 'blueprint_importance'))
            if (choice not in choices or set(result['blueprint_reps']) != names
                    or result['aug_condition'] != 'none'):
                raise ValueError('Stored features or DNN score differ from the current search')
    except ERRORS as exc:
        return f'Pretraining held for {task} fold {fold} in {STEP}. {exc}'
    return None


def verify_result(current, task, objective, fold, data):
    why = hold(current, current.row(task), objective, fold, result=data)
    if why:
        raise ValueError(why)


def prepare(current, *, dataset=None):
    """Read files outside the ledger lock once per saved revision."""
    settings = current.settings()
    opened = settings.get('open')
    if not isinstance(opened, dict) or opened.get(plan.PRETRAINING_STEP) is not True:
        return
    if current.front_of_queue_left():
        return
    inputs = {}
    for task in plan.PRETRAINING_DATASETS:
        if dataset and dataset != task:
            continue
        row = current.state['rows'].get(task)
        if not row or not current.searches_ready(row, plan.PRETRAINING_STEP):
            continue
        step = current.stage_of(row, plan.PRETRAINING_STEP)
        if not step or step['status'] in ('done', 'empty', 'done_with_failures'):
            continue
        checked = set()
        for key, unit in step['units'].items():
            m = plan.PRETRAINING_UNIT_RE.fullmatch(key)
            if not m or not current.unit_runnable(unit) or m[2] in checked:
                continue
            if m[1] not in inputs:
                inputs[m[1]] = pretraining_files.hold(settings.get('pretraining') or {}, m[1])
            if inputs[m[1]]:
                continue
            checked.add(m[2])
            try:
                inspect_fold(settings, task, int(m[2]))
            except ERRORS:
                # The ledger reports the same cached reason for the affected units.
                continue


def _missing(pt):
    from experiments.papers import pretraining_inputs
    for name, fields in pretraining_inputs.defaults().items():
        value = pt.get(name)
        if isinstance(fields, dict):
            for field in fields:
                if not isinstance(value, dict) or not value.get(field):
                    yield f'{name}.{field}'
        elif value is None:
            yield name


def report(root):
    """Report saved units, dependencies and input checks even when both steps are closed."""
    from experiments.papers import audit, ledger, pretraining_inputs

    current = audit.Snapshot(root)
    current.load()
    if current.state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    st = current.settings()
    rows = current.state['rows']
    tasks = [ds for ds in plan.PRETRAINING_DATASETS if ds in rows]
    totals = {STEP: Counter(), plan.PRETRAINING_STEP: Counter()}
    verified = Counter()
    problems = []
    if not tasks:
        problems.append('No pretraining prediction tasks in the run')
    if not st.get('worker_smoke') and set(tasks) != set(plan.PRETRAINING_DATASETS):
        problems.append('Missing prediction tasks | ' +
                        ', '.join(sorted(set(plan.PRETRAINING_DATASETS) - set(tasks))))
    why = ledger.excluded_search_hold(st)
    if why:
        problems.append(why)
    for ds, row in rows.items():
        if row['kind'] != 'dataset':
            continue
        expected = {STEP: {plan.SEARCH_UNIT.format(fold=i) for i in range(5)},
                    plan.PRETRAINING_STEP: set(plan.pretraining_units(ds, 5))}
        for name, keys in expected.items():
            if ds not in tasks:
                keys.clear()
            units = (current.stage_of(row, name) or {}).get('units', {})
            if units.keys() != keys:
                problems.append(f'{ds} {name} | {len(keys - units.keys())} missing units | '
                                f'{len(units.keys() - keys)} unexpected units')
            for key, unit in units.items():
                totals[name][unit['status']] += 1
                if key in keys and unit['status'] == 'ok':
                    try:
                        audit._verify_unit(current, ds, name, key)
                        verified[name] += 1
                    except ERRORS as exc:
                        problems.append(f'{ds} {name} {key} | {exc}')
    print(f'Run {root} | {len(tasks)} pretraining prediction tasks')
    for name, counts in totals.items():
        value = (st.get('open') or {}).get(name)
        gate = 'open' if value is True else 'closed' if value is False else 'missing or invalid gate'
        if type(value) is not bool:
            problems.append(f'Check open.{name}')
        print(f'{name} | {gate} | {sum(counts.values())} units | '
              + ' | '.join(f'{counts[k]} {k}' for k in audit.STATUSES)
              + f" | {verified[name]} verified out of {counts['ok']} completed units")
    pt = st.get('pretraining') or {}
    missing = list(_missing(pt))
    if missing:
        print('Missing pretraining settings | ' + ', '.join(missing))
    if pt.get('standardize_features') is not None and pt['standardize_features'] is not True:
        problems.append('pretraining.standardize_features must be true')
    for code in pretraining_inputs.CORPORA:
        if f'molecule_lists.{code}' in missing:
            continue
        try:
            count = pretraining_files.list_size(pt, code)
            print(f'{code} | {count:,} molecules after exclusions | '
                  f'{count * 2000 * 4 / 1e9:.2f} GB per matrix at 2,000 features')
        except ERRORS as exc:
            problems.append(f'{code} | {exc}')
    inputs = 0
    for objective in plan.PRETRAINING_OBJECTIVES:
        reason = pretraining_files.hold(pt, objective)
        print(f'{objective} | {reason or "input checks passed"}')
        inputs += int(reason is None)
    for msg in problems:
        print(msg)
    print('Read only. The report cannot open a step or approve search reuse.')
    if problems or missing or inputs < len(plan.PRETRAINING_OBJECTIVES):
        return 1
    return int(any(c['failed'] or c['skipped'] for c in totals.values()))
