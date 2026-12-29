"""Compare the Papers master list with two saved JSON files, without importing workers."""
from collections import Counter
from datetime import datetime, timezone
import json

from .master_check import expected


CONDITIONAL = ('c03', 'opig_blueprint_transfer', 'opig_cgr_comparison', 'opig_modnet_feature_scores')
METHODS = ('capped', 'uncapped')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Repeated name {key} in the saved files')
        result[key] = value
    return result


def _read(path):
    record = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(record, dict):
        raise ValueError(f'Expected a saved object in {path}')
    return record


def _stamp(root):
    return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in ((root / name).stat() for name in ('RUN_SETTINGS.json', 'ledger.json'))]


def _saved(state, tasks):
    for task, row in state['rows'].items():
        if task in tasks and (row['kind'] != 'dataset' or row['dataset'] != task):
            raise ValueError(f'Different task for {task}')
        steps = set()
        for step in row['stages']:
            name = step['name']
            if name in steps or not isinstance(step['units'], dict):
                raise ValueError(f'Check repeated or incomplete {name} for {task}')
            steps.add(name)
            for key, unit in step['units'].items():
                if unit['status'] not in ('ok', 'pending', 'running', 'failed', 'skipped'):
                    raise ValueError(f'Check the status for {task} {name} {key}')
                yield task, name, key


def reference(tasks):
    yield from expected(tasks)
    for task, item in tasks.items():
        if item['donors']:
            for fold in range(5):
                for method in METHODS:
                    yield task, 'search_pruned', f'search_f{fold}__{method}'


def _group(entry):
    _, step, key = entry
    if step == 'search_pruned':
        return 'Pruned ' + (key.partition('__')[2] or 'original')
    if step in ('paper2', 'paper3', 'paper3_noise_rest'):
        return step + ' ' + ('meta' if key.startswith('meta_f') else key.partition('__')[0])
    return step


def _changes(title, entries, details):
    if not entries:
        return
    counts = Counter(map(_group, entries))
    yield title + ' | ' + ', '.join(f'{k} {n}' for k, n in sorted(counts.items()))
    if details:
        for task, step, key in sorted(entries):
            yield f'  {task} | {step} | {key}'


def compare(tasks, state, settings, *, details=False):
    """Differences are for review. This reference includes unselected work."""
    if (state.get('kind') != 'papers' or 'model_sweep_smoke' in settings
            or any(settings.get(k) for k in ('paper3_smoke', 'worker_smoke', 'moleculeace_check'))):
        raise ValueError('Use the main Papers run, separate from isolated checks')
    if settings.get('n_outer_folds') != 5:
        raise ValueError('The reference uses five outer folds')
    requested = set(reference(tasks))
    recorded = set(_saved(state, tasks))
    common = requested & recorded
    missing = requested - recorded
    additional = recorded - requested
    yield (f'Master list | {len(common):,} of {len(requested):,} names match | '
           f'{len(missing):,} absent | {len(additional):,} outside the reference')
    yield from _changes('Missing from saved plan', missing, details)
    yield from _changes('Additional saved work', additional, details)
    for task, _, key in sorted(common):
        if task in tasks:
            continue
        row = state['rows'][task]
        matches = {t for t, item in tasks.items() if key in item['comparisons']}
        names = row.get('datasets')
        if (row['dataset'] != key or row['kind'] != task.partition(':')[0]
                or len(names) != len(matches) or set(names) != matches):
            raise ValueError(f'Different prediction tasks for {key}')
    # These four have no entries until the settings name tasks or groups.
    separate = Counter(key.partition('__')[0] for _, step, key in recorded if step == 'paper2')
    yield 'Separate Paper 2 counts | ' + ' | '.join(f'{key} {separate[key]}' for key in CONDITIONAL)
    source = settings.get('experiments_search') or 'unset'
    pruned = settings['searches']['pruned']
    methods = pruned.get('augmentation', [])
    if (not isinstance(methods, list) or any(m not in METHODS for m in methods)
            or len(methods) != len(set(methods)) or 'augmentation' in pruned and not methods):
        raise ValueError('Check searches.pruned.augmentation')
    selected = ', '.join(['original', *methods])
    yield (f'Saved choices | experiments_search {source} | Pruned {selected} | '
           f'Full winners {bool(settings.get("use_full_winners"))}')
    opened = settings['open']
    if not isinstance(opened, dict) or any(type(v) is not bool for v in opened.values()):
        raise ValueError('Check the saved switches')
    early = settings.get('early_experiments', {})
    if not isinstance(early, dict) or any(not isinstance(names, list) for names in early.values()):
        raise ValueError('Check the separately opened experiments')
    enabled = ', '.join(sorted(k for k, yes in opened.items() if yes)) or 'none'
    entries = [f'{paper} {key}' for paper in sorted(early) for key in early[paper]]
    if 'c33_before_prediction' in settings:
        from . import budget_schedule

        def coverage(task):
            if task in tasks and (task, 'paper2', 'c33') in recorded:
                return list(range(int(tasks[task]['c33_folds'])))

        labels = budget_schedule.labels(budget_schedule.checked(settings, coverage))
        if opened.get('paper2') is False:
            entries.extend(f'paper2 {label}' for label in labels)
        elif opened.get('paper2') is True:
            yield 'Before prediction | ' + ' | '.join(labels)
        else:
            raise ValueError('Check the Paper 2 switch for C33')
    individually = ', '.join(entries) or 'none'
    yield f'Open switches | {enabled} | individually {individually}'
    selected_entries = {entry for entry in requested if entry[1] == 'search_pruned'
                        and entry[2].partition('__')[2] in ('', *methods)}
    saved_entries = {entry for entry in recorded if entry[1] == 'search_pruned' and entry[0] in tasks}
    if selected_entries != saved_entries:
        yield (f'Check Pruned settings | {len(selected_entries - saved_entries)} selected but absent | '
               f'{len(saved_entries - selected_entries)} saved but outside the selection')
    yield ('Names only. The reference includes comparisons still under review. '
           'No results, eligibility or jobs checked.')


def report(root, tasks, *, details=False):
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    before = _stamp(root)
    state = _read(root / 'ledger.json')
    settings = _read(root / 'RUN_SETTINGS.json')
    lines = list(compare(tasks, state, settings, details=details))
    if _stamp(root) != before:
        raise ValueError('The ledger or settings changed while reading the plan. Repeat the comparison.')
    print(f'Saved plan | {now} | {root}')
    print(*lines, sep='\n')
