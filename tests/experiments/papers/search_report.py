"""Read verified pruned scores and same-fold comparisons without claiming work."""
from collections import Counter
import sqlite3

from experiments.papers import audit, ledger, plan as P, pruned_winners

ERRORS = (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError, sqlite3.Error)


def _time(seconds):
    return 'time unavailable' if seconds is None else f'{seconds:g} seconds'


def _scores(model, selected, metric):
    budgets = selected['budgets']
    print(f'  {model} | pruned {metric} by feature budget')
    for key in sorted(budgets, key=int):
        result = budgets[key]
        count = len(result['winners'])
        tied = f' | {count} tied blueprints' if count > 1 else ''
        print(f"    {key} features | {result['score']} {metric}{tied}")
    top = selected['top_budgets']
    label = 'Exact tie at' if len(top) > 1 else 'Best at'
    print(f"    {label} {', '.join(map(str, top))} features | selected {min(top)} features")


def _comparison(data):
    metric = data['metric']
    shared = 'yes' if data['overlap'] else 'no'
    gain = data['full_gain'] or 0.0
    count = len(data['full_winners'])
    noun = 'blueprint' if count == 1 else 'blueprints'
    print(f"    {data['budget']} features | pruned {data['pruned_score']} {metric} "
          f"| full {data['full_score']} {metric} | full gain {gain:+} {metric}")
    print(f"    Shared winning blueprint {shared} | {count} winning {noun} in the full search "
          f"| {data['configurations']} configurations | full search {_time(data['seconds'])}")


def _task(current, name, detailed):
    row = current.row(name)
    if row['kind'] != 'dataset' or row['dataset'] != name:
        raise ValueError(f'Invalid prediction task {name}')

    def units(step):
        return (current.stage_of(row, step) or {}).get('units', {})

    def counts(work):
        return Counter(u['status'] for u in work.values())

    pruned, checks = units('search_pruned'), units(P.FULL_CHECK_STEP)
    old = counts(units(P.LEGACY_FULL_STEP))
    errors, warnings = [], []
    sources = {}
    comparisons = {}
    for key, unit in pruned.items():
        if unit['status'] != 'ok':
            continue
        try:
            match = P.SEARCH_UNIT_RE.fullmatch(key)
            if not match or key != P.SEARCH_UNIT.format(fold=int(match[1])):
                raise ValueError('Invalid pruned fold')
            fold = int(match[1])
            pruned_winners.bound_inputs(current.root, current.settings(False), name, fold)
            sources[fold] = pruned_winners.load(current.root, current.settings(False),
                                                 name, fold, verify=True)
        except ERRORS as exc:
            errors.append(f'{key} | {exc}')
    for key, unit in checks.items():
        if unit['status'] != 'ok':
            continue
        try:
            match = P.FULL_CHECK_UNIT_RE.fullmatch(key)
            if not match or int(match[2]) not in sources:
                raise ValueError('Missing verified pruned fold')
            fold, model = int(match[2]), match[1]
            path = P.result_file(current.root, P.FULL_CHECK_STEP, name, key)
            if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
                raise ValueError(f'Linked comparison file {path}')
            stamp = audit._stamp(path)
            data = current.read_result(path, name, P.FULL_CHECK_STEP, key)
            if stamp != audit._stamp(path) or data['source'] != sources[fold]:
                raise ValueError('Comparison or pruned scores changed during verification')
            comparisons[fold, model] = data
            if data['full_gain'] < 0:
                warnings.append(f"fold {fold} | {model} | full score worse by "
                                f"{-data['full_gain']} {data['metric']}")
            if data['overlap'] and data['full_gain'] != 0:
                warnings.append(f'fold {fold} | {model} | shared winning blueprint has different scores')
        except ERRORS as exc:
            errors.append(f'{key} | {exc}')
    active = counts(pruned) + counts(checks)
    print(f"{name} | verified pruned folds {len(sources)}/{len(pruned)} "
          f"| verified comparisons {len(comparisons)}/{len(checks)} "
          f"| {active['pending']} pending, {active['running']} running, "
          f"{active['failed']} failed, {active['skipped']} skipped, {len(errors)} invalid "
          f"| historical search_full {old['ok']} ok of {sum(old.values())} units")
    for message in errors:
        print(f'  Invalid evidence | {message}')
    for message in warnings:
        print(f'  Warning | {message}')
    if detailed:
        for fold, source in sorted(sources.items()):
            work = pruned[P.SEARCH_UNIT.format(fold=fold)]
            direction = 'lower' if source['lower_is_better'] else 'higher'
            print(f"Fold {fold} | inner {source['metric']}, {direction} is better "
                  f"| pruned unit across all models and budgets {_time(work.get('seconds'))}")
            for model, selected in sorted(source['models'].items()):
                _scores(model, selected, source['metric'])
                if (fold, model) in comparisons:
                    _comparison(comparisons[fold, model])
                else:
                    key = P.FULL_CHECK_UNIT.format(model=model, fold=fold)
                    status = checks.get(key, {}).get('status', 'not planned')
                    print('    Comparison', 'invalid' if status == 'ok' else status)
    return bool(errors)


def run(root, task=None):
    try:
        current = ledger.PapersLedger(root)
        state = current.load()
        current.settings()
        if state.get('kind') != 'papers':
            raise ValueError('Expected a Papers ledger')
        names = [name for name in P.PAPER2_DATASETS if name in state['rows']]
        if not names or task is not None and task not in names:
            raise ValueError('Expected a registered prediction task in this run')
        print('Only verified scores are shown. Positive full gain means lower error or higher score.')
        invalid = False
        for name in (names if task is None else [task]):
            invalid |= _task(current, name, task is not None)
        return int(invalid)
    except ERRORS as exc:
        print(f'Cannot read search results. {exc}')
        return 1
