"""Read verified pruned scores and same-fold comparisons without claiming work."""
from collections import Counter
from pathlib import Path
import sqlite3

from experiments.papers import audit, ledger, plan as P, pruned_winners

ERRORS = (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError, sqlite3.Error)


def _time(seconds):
    return 'time unavailable' if seconds is None else f'{seconds:g} seconds'


def _method_name(method):
    return 'original' if method == 'none' else method


def _undefined_general(source):
    for method, counts in source.get('undefined_spearman', {}).items():
        label = _method_name(method)
        print(f"  General | {label} | Undefined Spearman | {counts['pruning']} during pruning "
              f"| {counts['all']} after all inner folds | excluded from ranking")


def _undefined_comparison(result):
    n = result.get('undefined_spearman', 0)
    return f' | {n} undefined Spearman excluded from ranking' if n else ''


def _verified_method(current, settings, name, key):
    from experiments.papers import main_augmentation as aug

    fold, method = aug.parse(settings, name, 'search_pruned', key)
    audit.verify_search_scores(settings, name, 'search_pruned', key)
    pruned_winners.bound_inputs(current.root, settings, name, fold, method=method)
    source = pruned_winners.load(current.root, settings, name, fold, method=method, verify=True)
    return fold, method, source


def _print_method(name, fold, method, source, unit):
    direction = 'lower' if source['lower_is_better'] else 'higher'
    metric = 'AUROC' if source['metric'] == 'auc' else source['metric']
    scores = []
    for model, result in source['models'].items():
        budgets = ', '.join(map(str, result['top_budgets']))
        scores.append(f"{model} {result['score']:.8g} at {budgets} features")
    print(f'{name} | fold {fold} | {_method_name(method)} | {metric}, {direction} is better | '
          + ' | '.join(scores) + f" | {_time(unit.get('seconds'))}")
    _undefined_general(source)


def completed_pruned(current, *, show_scores=True):
    """Check each recorded search independently, even while the other methods are running."""
    from experiments.papers import main_augmentation as aug

    settings = current.settings(False)
    recorded = verified = folds = errors = 0
    planned, confirmed = Counter(), Counter()
    if show_scores:
        print('General pruned searches | inner validation scores | requested feature budgets')
        print('Time covers all models in the recorded attempt. Earlier attempts are excluded.')
    for name, row in current.state['rows'].items():
        if row['kind'] != 'dataset':
            continue
        step = current.stage_of(row, 'search_pruned') or {}
        required = aug.methods(settings, name)
        checked = {}
        for key, unit in step.get('units', {}).items():
            match = aug.UNIT_RE.fullmatch(key)
            if match:
                planned[match[2] or 'none'] += 1
            if unit['status'] != 'ok':
                continue
            recorded += 1
            try:
                fold, method, source = _verified_method(current, settings, name, key)
                checked.setdefault(fold, {})[method] = (source, unit)
            except ERRORS as exc:
                print(f'Invalid pruned search | {name} {key} | {exc}')
                errors += 1
        for fold, checks in sorted(checked.items()):
            if set(checks) == set(required):
                try:
                    aug.combine({m: checks[m][0] for m in required})
                except ERRORS as exc:
                    print(f'Incompatible pruned searches | {name} fold {fold} | {exc}')
                    errors += 1
                    continue
                folds += 1
            for method in required:
                if method not in checks:
                    continue
                source, unit = checks[method]
                verified += 1
                confirmed[method] += 1
                if show_scores:
                    _print_method(name, fold, method, source, unit)
    noun = 'search' if recorded == 1 else 'searches'
    fold_noun = 'fold' if folds == 1 else 'folds'
    print(f'Verified {verified} of {recorded} recorded pruned {noun} | '
          f'{folds} outer {fold_noun} with every requested method verified')
    if any(planned[m] for m in aug.METHODS):
        for method in ('none', *aug.METHODS):
            if planned[method]:
                noun = 'search' if planned[method] == 1 else 'searches'
                print(f'Pruned {_method_name(method)} | {confirmed[method]} of '
                      f'{planned[method]} planned {noun} verified')
    return errors


def _unfinished_folds(current, name, pruned, methods, errors):
    """Verify individual results without letting an unfinished fold enter comparisons."""
    from experiments.papers import main_augmentation as aug

    settings = current.settings(False)
    for fold in range(settings['n_outer_folds']):
        keys = [aug.key(fold, m) for m in methods]
        done = [key for key in keys if pruned.get(key, {}).get('status') == 'ok']
        if len(done) == len(keys):
            continue  # The combined check already read every method.
        for key in done:
            try:
                _, method, source = _verified_method(current, settings, name, key)
            except ERRORS as exc:
                errors.append(f'{key} | {exc}')
            else:
                yield fold, method, source, pruned[key]


def _scores(model, selected, metric):
    budgets = selected['budgets']
    print(f'  {model} | pruned {metric} by feature budget')
    for key in sorted(budgets, key=int):
        result = budgets[key]
        count = len(result['winners'])
        tied = f' | {count} tied blueprints' if count > 1 else ''
        compared = result.get('by_condition')
        methods = ''
        if compared:
            winners = list(dict.fromkeys(w['aug_condition'] for w in result['winners']))
            methods = ' | ' + ' | '.join(f'{name} {v}' for name, v in compared.items())
            methods += ' | best ' + ', '.join(winners)
        print(f"    {key} features | {result['score']} {metric}{methods}{tied}")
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
          f"| {data['configurations']} configurations | full search {_time(data['seconds'])}{_undefined_comparison(data)}")


def _fast(settings, name, key, source):
    from experiments.papers import full_budget, main_augmentation as aug, search_inputs
    fold = source['fold']
    method = aug.fast_method(settings, name)
    audit.verify_search_scores(settings, name, 'search_fast', key)
    saved, _ = search_inputs._saved(settings, name, 'fast', fold, method)
    general, distance = search_inputs.expected_grid(name, 'fast')
    reference = source['input_record'] if method == 'none' else source['conditions'][method]
    expected = dict(reference, space='fast', pruning=None,
                    general=aug.grid_for(general, method), distance=aug.grid_for(distance, method))
    if saved != expected:
        raise ValueError('Fast and pruned searches used different inputs')
    cache = ledger.search_cache(settings, 'fast')
    path = full_budget._database(cache, name, settings['n_outer_folds'], fold)
    return {model: full_budget._read(path, name, model, source, general, general_model_only=True,
                                     fast_method=method, by_condition=True)
            for model in general['models']}


def _conditions(data, source):
    """Recover the condition scores without changing the saved comparison or its identity."""
    from experiments.papers import full_budget
    if 'conditions' not in source:
        if 'full_score' in data:
            return {str(data['budget']): {'none': data['full_score']}}
        return {b: {'none': entry['score']} for b, entry in data['budgets'].items()}
    task, model = data['prediction_task'], data['model']
    grid = data.get('grid')
    if grid is None:
        grid = full_budget._check(task, data['fold'], model, data['budget'], source, 5)
    path = full_budget._database(Path(data['db']).parent.parent, task, 5, data['fold'])
    verified = full_budget._read(path, task, model, source, grid, by_condition=True)
    if verified['scores_sha256'] != data['scores_sha256'] or str(path) != data['db']:
        raise ValueError('Comparison scores changed during the report')
    return verified['by_condition']


def _matched(selected, full, fast, reduced):
    """Compare the same model, fold, metric, budget and method in every search."""
    b = str(full['budget'])
    scores = selected['budgets'][b]
    pruned = scores.get('by_condition', {'none': scores['score']})
    methods = full['by_condition'][b]
    if set(pruned) != set(methods):
        raise ValueError('Pruned and full need matching augmentation conditions')
    sign = 1 if full['lower_is_better'] else -1
    for method, best in methods.items():
        for mode, values in (('pruned', pruned),
                             ('fast', fast['by_condition'][b] if fast else {}),
                             ('reduced', reduced['by_condition'][b] if reduced else {})):
            if method not in values:
                continue
            score = values[method]
            yield dict(mode=mode, condition=method, budget=full['budget'], metric=full['metric'],
                       score=score, full=best, loss=sign * (score - best))


def _print_matched(selected, full, fast, reduced):
    for match in _matched(selected, full, fast, reduced):
        condition = 'original' if match['condition'] == 'none' else match['condition']
        print(f"    Budget {match['budget']} | {condition} | inner {match['metric']} "
              f"| full {match['full']} | {match['mode']} {match['score']} "
              f"| loss against full at this budget {match['loss']:+} {match['metric']}")


def _task(current, name, detailed, *, matched=False, summary=False):
    row = current.row(name)
    if row['kind'] != 'dataset' or row['dataset'] != name:
        raise ValueError(f'Invalid prediction task {name}')

    def units(step):
        return (current.stage_of(row, step) or {}).get('units', {})

    def counts(work):
        return Counter(u['status'] for u in work.values())

    def verified(label, results, work):
        if not work:
            return f'{label} not planned'
        return f'verified {label} {len(results)}/{len(work)}'

    pruned, checks = units('search_pruned'), units(P.FULL_CHECK_STEP)
    old = counts(units(P.LEGACY_FULL_STEP))
    errors, warnings = [], []
    sources = {}
    comparisons = {}
    from experiments.papers import main_augmentation as aug
    settings = current.settings(False)
    methods = aug.methods(settings, name)
    for key, unit in pruned.items():
        if unit['status'] != 'ok':
            continue
        try:
            fold, method = aug.parse(settings, name, 'search_pruned', key)
            if method != 'none':
                continue
            if not all(pruned.get(aug.key(fold, m), {}).get('status') == 'ok' for m in methods):
                continue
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
            if detailed:
                data = dict(data, by_condition=_conditions(data, sources[fold]))
            comparisons[fold, model] = data
            if data['full_gain'] < 0:
                warnings.append(f"fold {fold} | {model} | full score worse by "
                                f"{-data['full_gain']} {data['metric']}")
            if data['overlap'] and data['full_gain'] != 0:
                warnings.append(f'fold {fold} | {model} | shared winning blueprint has different scores')
        except ERRORS as exc:
            errors.append(f'{key} | {exc}')
    fast, fast_units = {}, units('search_fast')
    for fold, source in sources.items():
        key = P.SEARCH_UNIT.format(fold=fold)
        if fast_units.get(key, {}).get('status') == 'ok':
            try:
                fast[fold] = _fast(current.settings(False), name, key, source)
            except ERRORS as exc:
                errors.append(f'fast {key} | {exc}')
    reduced = {}
    reduced_units = units(P.REDUCED_STEP)
    for key, unit in reduced_units.items():
        if unit['status'] != 'ok':
            continue
        try:
            path = P.result_file(current.root, P.REDUCED_STEP, name, key)
            stamp = audit._stamp(path)
            data = current.read_result(path, name, P.REDUCED_STEP, key)
            fold, model = data['fold'], data['model']
            if (stamp != audit._stamp(path) or len(sources) != 5
                    or data['source_sha256'] != sources[fold]['source_sha256']):
                raise ValueError('Reduced comparison or pruned scores changed during verification')
            if detailed:
                data = dict(data, by_condition=_conditions(data, sources[fold]))
            reduced[fold, model] = data
            if data['loss_against_pruned'] > 0:
                warnings.append(f"fold {fold} | {model} | reduced score worse by "
                                f"{data['loss_against_pruned']} {data['metric']}")
        except ERRORS as exc:
            errors.append(f'{key} | {exc}')
    active = counts(pruned) + counts(checks) + counts(reduced_units) + counts(fast_units)
    n_folds = sum(P.SEARCH_UNIT_RE.fullmatch(k) is not None for k in pruned)
    scope = ''
    if len(methods) > 1:
        scope = ' with every requested method'
        separate = Counter()
        if not matched:
            for fold, method, result, unit in _unfinished_folds(current, name, pruned, methods, errors):
                separate[method] += 1
                if detailed:
                    _print_method(name, fold, method, result, unit)
        for method in methods:
            completed = sum(pruned.get(aug.key(i, method), {}).get('status') == 'ok'
                            for i in range(settings['n_outer_folds']))
            checked = '' if matched else f' | {len(sources) + separate[method]} verified'
            print(f"{name} | pruned {_method_name(method)} | "
                  f"{completed}/{n_folds} folds recorded complete{checked}")
    print(f"{name} | verified pruned folds {len(sources)}/{n_folds}{scope} "
          f"| verified comparisons {len(comparisons)}/{len(checks)} "
          f"| {verified('matching fast folds', fast, fast_units)} "
          f"| {verified('reduced comparisons', reduced, reduced_units)} "
          f"| {active['pending']} pending, {active['running']} running, "
          f"{active['failed']} failed, {active['skipped']} skipped, {len(errors)} invalid "
          f"| historical search_full {old['ok']} ok of {sum(old.values())} units")
    for message in errors:
        print(f'  Invalid evidence | {message}')
    for message in warnings:
        print(f'  Warning | {message}')
    if matched:
        from experiments.papers import matched_searches
        measured = []
        if not comparisons:
            print(f'{name} | waiting for the first verified full comparison')
        for (fold, model), full in sorted(comparisons.items()):
            try:
                first = fast.get(fold, {}).get(model)
                smaller = reduced.get((fold, model))
                pairs = list(_matched(sources[fold]['models'][model], full, first, smaller))
                for line in matched_searches.report(settings, full, first, smaller, pairs,
                                                    comparisons=measured if summary else None):
                    if not summary or line.startswith('Check |'):
                        print(line)
            except ERRORS as exc:
                print(f'  Invalid comparison | {name} fold {fold} {model} | {exc}')
                errors.append(str(exc))
        if summary and comparisons:
            for line in matched_searches.summary(measured, n_folds):
                print(line)
    elif detailed:
        for fold, source in sorted(sources.items()):
            work = pruned[P.SEARCH_UNIT.format(fold=fold)]
            if len(methods) > 1:
                for method in methods:
                    timing = pruned[aug.key(fold, method)].get('seconds')
                    print(f"Fold {fold} | pruned {_method_name(method)} | {_time(timing)}")
            direction = 'lower' if source['lower_is_better'] else 'higher'
            print(f"Fold {fold} | inner {source['metric']}, {direction} is better "
                  + (f"| pruned unit across all models and budgets {_time(work.get('seconds'))}"
                     if len(methods) == 1 else '| all requested conditions'))
            _undefined_general(source)
            for model, selected in sorted(source['models'].items()):
                _scores(model, selected, source['metric'])
                if fold in fast:
                    result = fast[fold][model]
                    method = aug.fast_method(settings, name)
                    label = _method_name(method)
                    timing = fast_units[P.SEARCH_UNIT.format(fold=fold)].get('seconds')
                    print(f"    Fast best {result['score']} {source['metric']} | {label} "
                          f"| {result['configurations']} configurations "
                          f"| entire fast fold {_time(timing)}{_undefined_comparison(result)}")
                if (fold, model) in reduced:
                    result = reduced[fold, model]
                    timing = 'resumed' if result['resumed'] else 'elapsed'
                    print(f"    Reduced best {result['score']} {source['metric']} "
                          f"| loss against pruned {result['loss_against_pruned']:+} "
                          f"| {result['configurations']} configurations "
                          f"| {timing} {_time(result['seconds'])}{_undefined_comparison(result)}")
                if (fold, model) in comparisons:
                    full = comparisons[fold, model]
                    _comparison(full)
                    _print_matched(selected, full, fast.get(fold, {}).get(model),
                                   reduced.get((fold, model)))
                else:
                    key = P.FULL_CHECK_UNIT.format(model=model, fold=fold)
                    status = checks.get(key, {}).get('status', 'not planned')
                    print('    Comparison', 'invalid' if status == 'ok' else status)
    return bool(errors)


def run(root, task=None, *, matched=False, summary=False):
    matched = matched or summary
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
        if matched:
            print('Full checks the budget chosen by pruning for that model and fold. '
                  'It cannot show what full would find at another budget.')
            print('Positive loss favours the reference. Scores are from inner validation.')
            print('Scoring time uses folds timed on both sides and includes early pruning fits. '
                  'It excludes setup, pruning decisions and unsaved work.')
            if not summary:
                print('Feature counts cover the winning inner folds and ties. Older means are labelled.')
        elif task is not None:
            print('Compare inner scores at the budget chosen by pruning. Positive loss favours full.')
            print('Fold times include all models and searches. Comparison times cover one model. '
                  'Do not divide these times to measure speed.')
        invalid = False
        for name in (names if task is None else [task]):
            invalid |= _task(current, name, task is not None or matched, matched=matched,
                             summary=summary)
        return int(invalid)
    except ERRORS as exc:
        print(f'Cannot read search results. {exc}')
        return 1
