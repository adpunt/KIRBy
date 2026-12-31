"""Read the shared initial-fit switch, the saved plan and any reviewed fit lists."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from . import audit, model_sweep as sweep, sweep_inventory, sweep_pairs, sweep_resources


def _unique(fields):
    data = {}
    for key, value in fields:
        if key in data:
            raise ValueError(f'Repeated JSON field {key}')
        data[key] = value
    return data


def _expected(files):
    """Use the task, unit and spec from the independent inventory or sweep-report."""
    expected = {}
    for path in files:
        with Path(path).open(encoding='utf-8') as stream:
            count = 0
            for number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line, object_pairs_hook=_unique)
                    name, key = record['task'], record['unit']
                    if (not isinstance(name, str) or not name or not isinstance(key, str)
                            or not isinstance(record['spec'], dict)):
                        raise ValueError('Expected a task, fit key and full specification')
                    if (name, key) in expected:
                        raise ValueError(f'Duplicate fit {name} {key}')
                    expected[name, key] = sweep._json(record['spec'])
                    count += 1
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f'Check {path} line {number}. {exc}') from exc
        if not count:
            raise ValueError(f'Empty fit list {path}')
    return expected


class _OpenSweep(audit.Snapshot):
    """Keep the temporary switch in memory, even when a worker would reload it."""

    def settings(self, reload=True):
        return self._settings


def _load(root):
    current = audit.Snapshot(root)
    current.load()
    settings = current.settings()
    if (current.state.get('kind') != 'papers' or settings.get('worker_smoke')
            or settings.get('paper3_smoke') or sweep.SMOKE in settings):
        raise ValueError('Check the shared switch on a production plan')
    return current


def _affected(current):
    rows = current.state['rows']
    tasks = set(sweep.tasks(current.settings(False)))
    names = {name for name, row in rows.items()
             if name.startswith(sweep.PREFIX) or row.get('kind') == sweep.STEP}
    return {name: rows.get(name) for name in names | tasks}


def _fit_status(unit, record, device, eligible, claimed):
    state = unit['status']
    saved = record['status']
    if state == 'ok' and saved == 'ok':
        return 'verified'
    if state == 'running':
        return 'check job'
    if saved != 'missing' or state == 'ok':
        return 'check saved result'
    if state == 'skipped':
        return 'skipped'
    if state == 'failed' and unit.get('fit_limit_reached'):
        return 'fit limit reached'
    if claimed:
        return 'check claim'
    if device in (sweep_resources.WAIT_T, sweep_resources.WAIT_KIND):
        return device
    if device not in ('cpu', 'gpu'):
        return 'check device'
    if device == 'gpu':
        return 'CUDA pending'
    if record['unit'] in eligible:
        return 'CPU retry' if unit.get('attempts') else 'CPU first fit'
    return 'held'


def preview(root, *, expected=(), details=False, inventory=None):
    """Check every task together. Never issue a Slurm request or a ledger write."""
    current = _load(root)
    settings = current.settings(False)
    planned = _affected(current)
    requested = _expected(expected)
    enabled = settings.get('open', {}).get(sweep.STEP)
    if type(enabled) is not bool:
        raise ValueError('Missing or invalid open.model_sweep setting. Check the extension preview.')
    opened = _OpenSweep(current.root)
    opened.state = current.state
    opened._settings = deepcopy(settings)
    opened._settings['open'][sweep.STEP] = True
    tasks = set(sweep.tasks(settings))
    names = {sweep.PREFIX + task for task in tasks}
    old = {name for name, row in planned.items() if row and
           (name.startswith(sweep.PREFIX) or row.get('kind') == sweep.STEP)}
    if names != old:
        raise ValueError(f'Sweep tasks differ. Missing from plan {sorted(names - old)}. '
                         f'Missing from settings {sorted(old - names)}. Check extend --all --dry-run.')
    status = 'open' if enabled else 'closed'
    noun = 'task' if len(tasks) == 1 else 'tasks'
    print(f'Initial model fits | shared switch {status} | {len(tasks)} prediction {noun}')
    print('If open, before memory and wall checks. A claim needs a separate job check.')
    total = Counter()
    problems = []
    reviewed = {}
    if inventory is not None or sweep_inventory.PIN in settings:
        coverage, incompatible = {}, {}
        reviewed = sweep_inventory.check(current, settings, candidate=inventory, coverage=coverage,
                                         incompatible=incompatible)
        for task in sorted(reviewed):
            if task in incompatible:
                print(f'{task} | incompatible additions {len(incompatible[task])} | standalone fits required')
                if details:
                    for case, view, model, name, reason in incompatible[task]:
                        print(f'{task} | {model} | {name} | model and split {case} | '
                              f'addition {view} | {reason}')
            if task in coverage:
                deferred, available, waiting = coverage[task]
                print(f'{task} | additions waiting for a starting view {len(deferred)} | '
                      f'compatible standalone fits outside this request {len(available)}')
                if waiting:
                    print(f'{task} | waiting for the common research views from validation')
                if details:
                    for case, view in deferred:
                        print(f'{task} | starting view needed | model and split {case} | addition {view}')
                    for case, view in available:
                        print(f'{task} | available later | model and split {case} | view {view}')
        if inventory is not None:
            print('The supplied list is for comparison only. Current holds still apply.')
    elif sweep_inventory.required(settings):
        print('Release held. The shared sweep needs the independently reviewed views and additions.')
    for task in sorted(tasks):
        name = sweep.PREFIX + task
        row = current.row(name)
        step = current.stage_of(row, sweep.STEP)
        if (row.get('kind') != sweep.STEP or row.get('dataset') != task
                or not step or len(row['stages']) != 1):
            raise ValueError(f'Check the planned sweep for {task}')
        records = sweep.comparison(root, task, settings)
        fits = {item['unit']: item['spec'] for item in records}
        units = step['units']
        if not fits or fits.keys() != units.keys():
            raise ValueError(f'{task} fit keys differ. Missing from plan {len(fits.keys() - units.keys())}. '
                             f'Outside the settings {len(units.keys() - fits.keys())}. '
                             'Preserve existing fits. Check extend --all --dry-run.')
        links = sweep_pairs.pairs(fits)
        if task in reviewed:
            alone, narrow = reviewed[task]
            noun = 'addition' if narrow == 1 else 'additions'
            summary = f'{narrow} separate whole {noun}'
            if task == 'ucr_crop':
                summary += f' | {len(links) - narrow} conditional additions'
            elif narrow != len(links):
                noun = 'addition' if len(links) == 1 else 'additions'
                summary = f'{len(links)} paired {noun} including {narrow} for narrow views'
            print(f'{task} | independent list matched | {alone} standalone fits | '
                  f'{summary} | planned fits only')
        if (task in sweep.lsst_step2_sweep.ADAPTERS
                and any(s.get('split') == 'validation' for s in fits.values())):
            from experiments.lsst import initial

            # Standalone validation can precede the choice of starting views.
            # Keep the outstanding comparisons visible even before any score.
            try:
                initial.require_pairs(task, settings[sweep.STEP][task], validation_fits=fits)
            except ValueError as exc:
                print(f'{task} | model selection held | {exc}')
        starting = set(links.values())
        devices = sweep_resources.requirements(fits, task=task, isolated=sweep.SMOKE in settings)
        reason = opened.step_hold(row, step)
        eligible = set() if reason else set(opened.runnable_units(row, step))
        per_task = Counter()
        extra = changed = 0
        sources = 0
        for record in records:
            key, spec = record['unit'], record['spec']
            source = bool(spec['comparison'].get('source_only'))
            sources += int(source)
            action = _fit_status(units[key], record, devices[key], eligible, row.get('claim'))
            per_task[action] += 1
            if expected:
                found = requested.pop((task, key), None)
                if found is None:
                    extra += 1
                elif found != sweep._json(spec):
                    changed += 1
            if details:
                if key in links:
                    kind = sweep_pairs.description(spec) + ' | starting fit ' + links[key]
                elif key in starting:
                    kind = 'starting fit'
                else:
                    kind = 'source comparison' if source else 'initial fit'
                split = spec['split'] + (f" fold {spec['fold']}" if 'fold' in spec else '')
                print(f"{task} | {kind} | {spec['model']} | {spec['view']} | {split} | "
                      f"{spec['metric']} | {devices[key]} | {action} | {key}")
        if extra or changed:
            problems.append(f'{task} outside supplied lists {extra}, different settings {changed}')
        if per_task['check saved result'] or per_task['check device']:
            problems.append(f'{task} check saved results and devices with sweep-report')
        total.update(per_task)
        groups = ' | '.join(f'{label} {value}' for label, value in sorted(per_task.items()))
        print(f'{task} | {len(fits)} fits including {sources} source comparisons | {groups}')
        if links:
            print(f'  Augmentation comparisons {len(links)} | starting fits {len(starting)}')
        if reason and per_task['held']:
            print(f'  {task} | {reason}')
    if requested:
        problems.append(f'{len(requested)} supplied fits missing from the plan')
    latest = _load(root)
    if latest.settings(False) != settings or _affected(latest) != planned:
        raise ValueError('Sweep, settings or source tasks changed during the check. Repeat the preview.')
    if problems:
        raise ValueError('Check before opening the shared switch. ' + '. '.join(problems))
    if expected:
        print(f'{sum(total.values())} planned fit keys and settings match the supplied lists.')
    elif tasks - reviewed.keys():
        print('No independent fit list supplied for ' + ', '.join(sorted(tasks - reviewed.keys())) + '.')
    print(f"CPU fits if open {total['CPU first fit'] + total['CPU retry']} | "
          f"CUDA pending {total['CUDA pending']} | verified {total['verified']}")
    print('Preview only. No settings, claims or jobs changed.')
