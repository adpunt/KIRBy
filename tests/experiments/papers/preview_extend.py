"""Show changes from extend using a private copy of the saved ledger in memory."""
from collections import Counter
from copy import deepcopy

from experiments.papers import ledger, plan


def _units(state):
    return {(name, step['name'], key): unit
            for name, row in state['rows'].items() for step in row['stages']
            for key, unit in step['units'].items()}


def _counts(keys):
    return Counter(step for _, step, _ in keys)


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
    future, additions = project(current, names)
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
    lines.append('No saved search was approved for reuse. Check claims with audit --jobs.')
    lines.append('Missing settings to add | ' + (', '.join(additions) or 'none'))
    return '\n'.join(lines)
