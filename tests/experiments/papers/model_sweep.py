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
SCHEMA = 'papers_model_sweep_v1'
ADAPTERS = {}
_EXPERIMENTS = Path(__file__).resolve().parents[1]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _adapter(task):
    if (not isinstance(task, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', task)
            or task not in ADAPTERS):
        raise ValueError(f'No registered initial model sweep for {task}')
    return ADAPTERS[task]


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


def units(task, settings):
    block = _configured(settings)
    if task not in block:
        return {}
    adapter = _adapter(task)
    options = block[task]
    if not isinstance(options, dict) or not options:
        raise ValueError(f'Missing initial model sweep settings for {task}')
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
            if spec.get('task', task) != task or 'f41' in spec['source'].lower():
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
    script = Path(adapter.SCRIPT).resolve()
    if (not script.is_relative_to(_EXPERIMENTS) or script.suffix != '.py'
            or not script.is_file() or 'f41' in script.name.lower()):
        raise ValueError(f'Invalid initial model sweep script for {task}')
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
        except (OSError, ValueError) as exc:
            item.update(status='invalid', error=str(exc))
        records.append(item)
    return records
