"""Initial model comparisons for explicitly approved prediction tasks.

Only repository code can register an adapter. Its units(options) validates
the complete task settings and returns one JSON object per expected fit.
Each object includes every setting affecting this fit. Bump VERSION if the
implementation changes the measurement. command(py, task, spec, output)
must call the adapter's fixed SCRIPT and write the result to output, using
output.stem as the unit key. Nothing here selects models for a paper.
"""
import hashlib
import json
import math
from pathlib import Path
import re

STEP = 'model_sweep'
PREFIX = 'sweep:'
SMOKE = 'model_sweep_smoke'
SCHEMA = 'papers_model_sweep_v1'
ADAPTERS = {}
_EXPERIMENTS = Path(__file__).resolve().parents[1]
_FRAMEWORK = re.compile(r'f[ _-]*4[14]|framework|compare_sequence_importance', re.I)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _adapter(task):
    if (not isinstance(task, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', task)
            or task not in ADAPTERS):
        raise ValueError(f'No registered initial model sweep for {task}')
    return ADAPTERS[task]


def _script(task, adapter):
    """Reject framework experiments before a fit can take a queue slot."""
    script = Path(adapter.SCRIPT).resolve()
    if (not script.is_relative_to(_EXPERIMENTS) or script.suffix != '.py'
            or not script.is_file() or _FRAMEWORK.search(str(script.relative_to(_EXPERIMENTS)))):
        raise ValueError(f'Invalid initial model sweep script for {task}')
    return script


def _configured(settings):
    block = settings.get(STEP, {})
    if not isinstance(block, dict):
        raise ValueError('Expected model_sweep settings by prediction task')
    return block


def tasks(settings):
    names = _configured(settings)
    for task in names:
        _adapter(task)
    return sorted(names)


def _smoke_fit(settings, task, fits):
    """Use the approved fit unchanged, with a key production cannot accept."""
    marker = settings.get(SMOKE)
    enabled = settings.get('open')
    if (not isinstance(marker, dict) or marker.keys() != {'task', 'unit'}
            or marker['task'] != task or not isinstance(marker['unit'], str)
            or marker['unit'] not in fits or set(_configured(settings)) != {task}
            or 'selection' in settings[STEP][task]
            or settings.get('worker_smoke') is not True or settings.get('paper3_smoke', False) is not False
            or settings.get('experiments_search') is not None or not isinstance(enabled, dict)
            or enabled.get(STEP) is not True or any(v is not False for k, v in enabled.items() if k != STEP)):
        raise ValueError('Expected one isolated initial model fit with all other steps closed')
    source = marker['unit']
    key = 'fit__' + hashlib.sha256(_json([SMOKE, task, source]).encode()).hexdigest()
    return {key: fits[source]}


def check_smoke(current, settings):
    """Verify that even an explicitly named worker can only run this one fit."""
    configured = tasks(settings)
    if SMOKE not in settings or len(configured) != 1:
        raise ValueError('Use sweep-smoke for one isolated initial model fit')
    task, = configured
    name = PREFIX + task
    key, = units(task, settings)
    rows = current.state['rows']
    row = rows.get(name, {})
    step = current.stage_of(row, STEP) if row else None
    if (rows.keys() != {name} or row.get('dataset') != task or row.get('kind') != STEP
            or not step or len(row['stages']) != 1 or step['units'].keys() != {key}):
        raise ValueError('Expected only the selected fit in the isolated sweep ledger')
    return name, key


def units(task, settings):
    block = _configured(settings)
    if task not in block:
        return {}
    adapter = _adapter(task)
    _script(task, adapter)
    options = block[task]
    if not isinstance(options, dict) or not options.keys() - {'selection'}:
        raise ValueError(f'Missing initial model sweep settings for {task}')
    # Recording the decision must not change the identities of the reviewed fits.
    options = {k: v for k, v in options.items() if k != 'selection'}
    out = {}
    try:
        for spec in adapter.units(json.loads(_json(options))):
            if not isinstance(spec, dict):
                raise ValueError('Expected settings for one fit')
            for field in ('model', 'view', 'metric', 'source', 'split', 'preprocessing'):
                value = spec.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f'Missing {field} for {task}')
            for field in ('configuration', 'comparison'):
                if not isinstance(spec.get(field), dict) or not spec[field]:
                    raise ValueError(f'Missing {field} for {task}')
            limit = spec.get('fit_limit_seconds')
            if not _number(limit) or limit <= 0 or type(spec.get('lower_is_better')) is not bool:
                raise ValueError(f'Missing fit time limit or metric direction for {task}')
            if 'fold' in spec and (type(spec['fold']) is not int or spec['fold'] < 0):
                raise ValueError(f'Invalid fold for {task}')
            if spec.get('task', task) != task or _FRAMEWORK.search(spec['source']):
                raise ValueError(f'Wrong prediction task or source for {task}')
            identity = _json([SCHEMA, task, adapter.VERSION, spec])
            key = 'fit__' + hashlib.sha256(identity.encode()).hexdigest()
            if key in out:
                raise ValueError(f'Duplicate fit for {task}')
            out[key] = json.loads(_json(spec))
    except (TypeError, KeyError) as exc:
        raise ValueError(f'Invalid initial model sweep settings for {task}: {exc}') from exc
    if not out:
        raise ValueError(f'No fits specified for {task}')
    if SMOKE in settings:
        return _smoke_fit(settings, task, out)
    return out


def _expected(task, key, settings):
    spec = units(task, settings).get(key)
    if spec is None:
        raise ValueError(f'No matching initial model sweep settings for {task} {key}')
    return spec


def hold(settings, task, key):
    try:
        _expected(task, key, settings)
    except ValueError as exc:
        return str(exc)
    return None


def result_file(root, task, key):
    _adapter(task)
    if not re.fullmatch(r'fit__[0-9a-f]{64}', key):
        raise ValueError('Invalid initial model sweep unit')
    path = Path(root) / STEP / task / (key + '.json')
    if any(p.is_symlink() for p in (path, path.parent, path.parent.parent)):
        raise ValueError('Initial model sweep results cannot link to another run')
    return path


def command(py, root, task, key, settings, env):
    spec = _expected(task, key, settings)
    adapter = _adapter(task)
    output = result_file(root, task, key)
    script = _script(task, adapter)
    argv = adapter.command(py, task, spec, output)
    if (not isinstance(argv, list) or not all(isinstance(a, str) for a in argv)
            or (argv[:2] != [py, str(script)] and argv[:3] != [py, '-u', str(script)])):
        raise ValueError(f'Expected the registered initial model sweep script for {task}')
    return argv, env, output.parent


def _check(data, task, key, spec):
    expected = dict(result_schema=SCHEMA, result_status='ok', task=task, unit=key, spec=spec)
    if (not isinstance(data, dict) or set(data) != set(expected) | {'heldout_score', 'seconds'}
            or _json({k: data[k] for k in expected}) != _json(expected)
            or not _number(data['heldout_score']) or not _number(data['seconds'])
            or data['seconds'] < 0):
        raise ValueError(f'Incomplete or mismatched initial model sweep result for {task} {key}')


def validate(data, task, key, settings):
    _check(data, task, key, _expected(task, key, settings))


def comparison(root, task, settings):
    """One record per requested fit. Keep missing and invalid measurements visible."""
    records = []
    for key, spec in units(task, settings).items():
        item = dict(task=task, unit=key, spec=spec, status='missing',
                    heldout_score=None, seconds=None, error=None)
        try:
            data = json.loads(result_file(root, task, key).read_text())
            _check(data, task, key, spec)
            item.update(status='ok', heldout_score=data['heldout_score'], seconds=data['seconds'])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, OverflowError, RecursionError) as exc:
            item.update(status='invalid', error=str(exc))
        records.append(item)
    return records


def review_id(task, step, records):
    """Identify the exact measurements shown to Adelaide for a single task."""
    if (not records or not step or step.get('name') != STEP
            or set(step['units']) != {item['unit'] for item in records}
            or any(item['task'] != task or item['status'] != 'ok'
                   or step['units'][item['unit']]['status'] != 'ok' for item in records)):
        return None
    # Each fit key already identifies the task, adapter version and all fit settings.
    scores = sorted((item['unit'], item['heldout_score'], item['seconds']) for item in records)
    return hashlib.sha256(_json([SCHEMA, task, scores]).encode()).hexdigest()


def selection_hold(current, task, settings):
    """A completed sweep alone cannot release a previously registered model list."""
    from experiments.papers import plan, sweep_selection

    if settings.get('worker_smoke') or settings.get('paper3_smoke'):
        return None
    row = current.state['rows'].get(PREFIX + task)
    try:
        configured = _configured(settings)
        if row is None and task not in configured and task not in ADAPTERS:
            return None
        if (not row or row.get('kind') != STEP or row.get('dataset') != task
                or task not in configured):
            return f'Check the initial model sweep for {task} with extend --all --dry-run'
        step = current.stage_of(row, STEP)
        fits = units(task, settings)
        if not step or not fits or step['units'].keys() != fits.keys():
            return f'Check the initial model sweep for {task} with extend --all --dry-run'
        if any(item['status'] != 'ok' for item in step['units'].values()):
            return f'Waiting for the initial model sweep for {task}'
        choice = configured[task].get('selection')
        if choice is None:
            return f'Waiting for Adelaide to select 2 models after sweep-report {task}'
        if not isinstance(choice, dict) or not {'models', 'review_id'} <= choice.keys():
            return f'Check the initial model selection for {task}'
        models = choice['models']
        tested = {spec['model'] for spec in fits.values()}
        if (not isinstance(models, list) or len(models) != 2
                or not all(isinstance(m, str) and m in tested for m in models)
                or models[0] == models[1]):
            return f'Expected 2 different tested models for {task}'
        if tuple(models) != tuple(plan._registered_models(task)):
            return f'The selected models for {task} differ from decided_grid.json'
        records = comparison(current.root, task, settings)
        expected = review_id(task, step, records)
        if not expected or choice['review_id'] != expected:
            return f'Check the current scores and times with sweep-report {task}'
        if _json(choice) != _json(sweep_selection.proposal(task, step, records, settings)):
            return f'Check the selected views and model settings with sweep-report {task} --selection'
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError,
            ImportError, RuntimeError) as exc:
        return f'Check the initial model sweep for {task}. {exc}'
    return None


def contributing_tasks(row, step):
    if step in ('reps', STEP):
        return ()
    return (row['dataset'],) if row['kind'] == 'dataset' else row.get('datasets', ())


def decision_hold(current, row, step, settings):
    for task in contributing_tasks(row, step):
        why = selection_hold(current, task, settings)
        if why:
            return why
    return None


def check_dispatch(root, row, step, settings):
    """Recheck the actual selection and files after a worker has claimed a unit."""
    from experiments.papers.ledger import PapersLedger

    if settings.get('worker_smoke') or settings.get('paper3_smoke'):
        return
    tasks = contributing_tasks(row, step)
    configured = _configured(settings)
    if not any(task in configured or task in ADAPTERS for task in tasks):
        return
    current = PapersLedger(root)
    current.load()
    why = decision_hold(current, row, step, settings)
    if why:
        raise ValueError(why)
