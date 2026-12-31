"""Synthetic initial sweeps. No subprocesses, data or model fits."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import model_sweep as sweep


class Synthetic:
    VERSION = 'test'
    SCRIPT = Path(sweep.__file__).resolve()

    @staticmethod
    def units(options):
        return options['fits']

    @classmethod
    def command(cls, py, task, spec, output):
        return [py, '-u', str(cls.SCRIPT), task, json.dumps(spec), str(output)]


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setattr(sweep, 'ADAPTERS', {'example': Synthetic})
    spec = dict(model='synthetic', configuration={'value': 1}, view='made_up',
                split='grouped', preprocessing='none', source='fixture', metric='error',
                lower_is_better=True, fit_limit_seconds=10, comparison={'published_score': .5, 'input_kind': 'per_series'})
    return {sweep.STEP: {'example': {'fits': [dict(spec, fold=k) for k in range(2)]}}}


def result(key, spec):
    return dict(result_schema=sweep.SCHEMA, result_status='ok', task='example',
                unit=key, spec=spec, heldout_score=.3, seconds=3.5)


def test_no_tasks_or_implicit_execution():
    assert "lsst" in sweep.ADAPTERS
    assert sweep.units("lsst", {}) == {}
    assert sweep.tasks({}) == []
    assert sweep.units('unknown', {}) == {}
    assert sweep.hold({}, 'unknown', 'search_f0')
    with pytest.raises(ValueError):
        sweep.tasks({'model_sweep': {'unknown': {'script': 'anything.py'}}})


@pytest.mark.parametrize('source', ['F41', 'f44_importance_methods', 'F 44',
                                    'framework/defaults', 'compare_sequence_importance.py'])
def test_framework_cannot_supply_initial_fit_scores(settings, source):
    settings[sweep.STEP]['example']['fits'][0]['source'] = source
    with pytest.raises(ValueError, match='source'):
        sweep.units('example', settings)


@pytest.mark.parametrize('source', ['f41.py', 'F44_job.py', 'framework/measure.py'])
def test_framework_script_is_rejected_before_claim(settings, monkeypatch, tmp_path, source):
    monkeypatch.setattr(sweep, '_EXPERIMENTS', tmp_path)
    path = tmp_path / source
    path.parent.mkdir(exist_ok=True)
    path.write_text('raise RuntimeError')
    monkeypatch.setattr(Synthetic, 'SCRIPT', path)
    with pytest.raises(ValueError, match='script'):
        sweep.units('example', settings)
    assert 'script' in sweep.hold(settings, 'example', 'fit')


def test_identity_and_command(settings, tmp_path):
    original = deepcopy(settings)
    fits = sweep.units('example', settings)
    assert len(fits) == 2
    assert fits == sweep.units('example', json.loads(json.dumps(settings, sort_keys=True)))
    key = next(iter(fits))
    assert sweep.hold(settings, 'example', key) is None
    argv, env, folder = sweep.command('python', tmp_path, 'example', key, settings, {})
    assert argv[2] == str(Synthetic.SCRIPT)
    assert Path(argv[-1]) == sweep.result_file(tmp_path, 'example', key)
    assert not folder.exists() and env == {} and settings == original
    settings['model_sweep']['example']['fits'][0]['view'] = 'changed'
    assert sweep.hold(settings, 'example', key)
    with pytest.raises(ValueError):
        sweep.command('python', tmp_path, 'example', key, settings, {})
    with pytest.raises(ValueError):
        sweep.validate(result(key, fits[key]), 'example', key, settings)


def test_hold_does_not_plan_other_tasks(settings):
    key = next(iter(sweep.units('example', settings)))
    settings[sweep.STEP]['unapproved'] = {}
    assert not sweep.hold(settings, 'example', key)
    assert sweep.hold(settings, 'unapproved', key)
    with pytest.raises(ValueError):
        sweep.tasks(settings)


@pytest.mark.parametrize('change', [
    {'configuration': {}}, {'comparison': None}, {'fold': -1}, {'model': ''},
    {'task': 'another'}, {'fit_limit_seconds': False}, {'fit_limit_seconds': 0},
    {'lower_is_better': 1}, {'source': 'f41'}, {'metric': None}, {'split': ''},
    {'preprocessing': ''}, {'view': None}, {'fold': 1},
])
def test_incomplete_or_duplicate_fit(settings, change):
    settings[sweep.STEP]['example']['fits'][0].update(change)
    with pytest.raises(ValueError):
        sweep.units('example', settings)


@pytest.mark.parametrize('change', [
    {'result_status': 'failed'}, {'result_schema': 'f41'}, {'debug': True},
    {'task': 'other'}, {'unit': 'old'}, {'seconds': -1}, {'seconds': None},
    {'heldout_score': float('nan')}, {'heldout_score': True}, {'spec': {}},
])
def test_reject_other_measurements(settings, change):
    key, spec = next(iter(sweep.units('example', settings).items()))
    data = result(key, spec)
    sweep.validate(data, 'example', key, settings)
    with pytest.raises(ValueError):
        sweep.validate(dict(data, **change), 'example', key, settings)


def test_comparison_keeps_missing_and_invalid_results(settings, tmp_path):
    (first, spec), (second, _) = sweep.units('example', settings).items()
    path = sweep.result_file(tmp_path, 'example', first)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(result(first, spec)))
    records = sweep.comparison(tmp_path, 'example', settings)
    assert [r['status'] for r in records] == ['ok', 'missing']
    assert records[0]['heldout_score'] == .3 and records[0]['seconds'] == 3.5
    other = sweep.result_file(tmp_path, 'example', second)
    other.write_text(path.read_text())
    invalid = sweep.comparison(tmp_path, 'example', settings)[1]
    assert invalid['status'] == 'invalid' and invalid['heldout_score'] is None
    assert other.read_text() == path.read_text()


def test_reject_unregistered_executable_and_unsafe_paths(settings, tmp_path, monkeypatch):
    key = next(iter(sweep.units('example', settings)))
    monkeypatch.setattr(Synthetic, 'command', staticmethod(lambda *args: ['python', '-c', 'pass']))
    with pytest.raises(ValueError):
        sweep.command('python', tmp_path, 'example', key, settings, {})
    with pytest.raises(ValueError):
        sweep.result_file(tmp_path, 'example', '../other')
    path = sweep.result_file(tmp_path, 'example', key)
    path.parent.mkdir(parents=True)
    path.symlink_to(tmp_path / 'other.json')
    with pytest.raises(ValueError):
        sweep.result_file(tmp_path, 'example', key)
