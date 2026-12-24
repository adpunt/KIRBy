"""Show changes from extend using a private copy of the saved ledger in memory."""
from collections import Counter
from copy import deepcopy
import json

from experiments.papers import ledger, plan


def _units(state):
    return {(name, step['name'], key): unit
            for name, row in state['rows'].items() for step in row['stages']
            for key, unit in step['units'].items()}


def _counts(keys):
    return Counter(step for _, step, _ in keys)


def _paper3(current):
    """Show settings hidden by the closed gate without assuming any search has finished."""
    rows = current.state['rows']
    tasks = set(plan.PAPER3_DATASETS).intersection(rows)
    if not tasks:
        return

    def units(k, step):
        return (current.stage_of(rows[k], step) or {}).get('units', {})

    main = sum(len(units(k, 'search_pruned')) for k in tasks)
    folds = sum(sum(bool(plan.SEARCH_UNIT_RE.fullmatch(key)) for key in units(k, 'search_pruned'))
                for k in tasks)
    main_label = (f'{main} main pruned folds' if main == folds
                  else f'{main} main pruned searches across {folds} folds')
    checks = set(plan.CHECKPOINT).intersection(tasks)
    review = sum(key in units(k, 'paper3') for k in checks
                 for key in plan._paper3_noise_units(k, plan.PAPER3_FULL_GRID_NOISE))
    selected = current.settings(False).get('experiments_search') or 'unset'
    yield (f'Paper 3 | {len(tasks)} of {len(plan.PAPER3_DATASETS)} prediction tasks | '
           f'{main_label} | experiments_search {selected}')
    yield (f'Fold 0 review | {review} standard noise units planned on '
           f'{len(checks)} of {len(plan.CHECKPOINT)} representative prediction tasks')
    models = [k for k in sorted(tasks) if plan.model_hold(k)]
    if models:
        yield 'Paper 3 model checks required | ' + ', '.join(models)
    from experiments.papers import paper3_settings
    yield from paper3_settings.report(current.settings(False), sorted(tasks))
    reasons = Counter()
    for name, row in rows.items():
        if name not in tasks and row.get('dataset') not in plan.COMPARISONS:
            continue
        step = current.stage_of(row, 'paper3')
        if step is None:
            continue
        for key, unit in step['units'].items():
            if unit['status'] != 'pending' or key.startswith('n44_variant_cleanups__'):
                continue
            try:
                why = current.unit_hold_reason(row, step, key, clean_checked=True)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                why = f'Check Paper 3 settings. {exc}'
            if why:
                reasons[why] += 1
    if reasons:
        yield 'Paper 3 settings before search and dependency checks | first hold per pending unit'
        for why, count in reasons.most_common():
            yield f"  {count} {'unit' if count == 1 else 'units'} | {why}"


def project(current, names=None):
    """Do not save, create cache links, write events, or inspect live jobs."""
    if current.state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    settings = current.settings(False)
    if settings.get('worker_smoke') or settings.get('paper3_smoke'):
        raise ValueError('Use a production run for the extension preview')
    copy = ledger.PapersLedger(current.root)
    copy.state = deepcopy(current.state)
    copy._settings = deepcopy(settings)
    additions = ledger.fill_missing_settings(copy._settings)
    copy.extension_added = copy.extend(names or list(copy.state['rows']), preview=True,
                                       include_sweeps=names is None)
    before, after = _units(current.state), _units(copy.state)
    common = before.keys() & after.keys()
    for name, old in current.state['rows'].items():
        new = copy.row(name)
        if any(old.get(k) != new.get(k) for k in ('claim', 'priority', 'mem')):
            raise ValueError(f'Extension would change a claim, priority or memory for {name}')
    for key in common:
        if before[key] != after[key]:
            raise ValueError(f'Extension would change saved work on {key}')
    for name, step, key in before.keys() - after.keys():
        old = before[name, step, key]
        record = copy.row(name).get('retired', {}).get(step, {}).get(key)
        if old.get('status') == 'running' or record != old:
            raise ValueError(f'Extension would lose saved work on {name} {step} {key}')
    return copy, additions


def preview(root, names=None):
    current = ledger.PapersLedger(root)
    current.load()
    current.settings()
    try:
        future, additions = project(current, names)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        from experiments.papers import paper3_settings
        report = paper3_settings.report(current.settings(False), current.state['rows'])
        if report:
            raise ValueError('\n'.join([*report, f'Cannot preview extension. {exc}'])) from exc
        raise
    before, after = _units(current.state), _units(future.state)
    old, new = _counts(before), _counts(after)
    added = _counts(after.keys() - before.keys())
    retired = _counts(before.keys() - after.keys())
    lines = ['Preview only. No settings, units, logs or caches changed.',
             'Step | saved units | added | retired | planned units']
    for step in dict.fromkeys((*plan.STEPS, *old, *new)):
        lines.append(f'{step} | {old[step]} | {added[step]} | {retired[step]} | {new[step]}')
    searches = Counter(before[k]['status'] for k in before.keys() & after.keys()
                       if k[1] in plan.SEARCH_STEPS)
    lines.append(f"Preserved {searches['ok']} completed search records and "
                 f"{searches['running']} running claims with their attempt counts.")
    work = Counter(before[k]['status'] for k in before.keys() & after.keys())
    lines.append(f"Across all steps, preserved {work['ok']} completed "
                 f"{'unit' if work['ok'] == 1 else 'units'} and {work['running']} running "
                 f"{'claim' if work['running'] == 1 else 'claims'}.")
    if added[plan.REDUCED_STEP] and work['running']:
        lines.append('Before adding reduced_check, check for jobs started with older code. '
                     'Those jobs cannot recognise the closed reduced_check step.')
    lines.append('No saved search was approved for reuse. Check claims with audit --jobs.')
    lines.append('Missing settings to add | ' + (', '.join(additions) or 'none'))
    settings = future.settings(False)
    for step in plan.GATED_STEPS:
        value = settings['open'].get(step)
        gate = 'open' if value is True else 'closed' if value is False else 'invalid'
        lines.append(f'{step} | {gate} after extension')
    lines.extend(_paper3(future))
    pt = settings['pretraining']
    selected = {k: pt.get(k) for k in ('standardize_features', 'further_training',
                                       'molecule_lists', 'losses')}
    lines.append('Pretraining settings after extension | ' + json.dumps(selected, sort_keys=True))
    try:
        source = plan.blueprint_search(settings)
    except ValueError as exc:
        lines.append(str(exc))
    else:
        if source in plan.BLUEPRINT_SEARCHES:
            lines.append(f'Pretraining DNN blueprint | {source} from {plan.PRETRAINING_COMPARISON}')
        else:
            lines.append('Pretraining search cache | ' + ledger.search_cache(settings, plan.REPS_EXCLUDED_SEARCH))
    return '\n'.join(lines)
