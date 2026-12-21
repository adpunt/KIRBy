"""Exercise one isolated model check through the real ledger, worker and output audit."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import audit, ledger, model_sweep as sweep, plan, worker
from slurm_scripts import papers_smoke, queue_ledgers, see_every_kind
from test_papers_model_sweep import Synthetic, settings


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def source(settings, tmp_path, monkeypatch):
    script = tmp_path / 'synthetic.py'
    script.write_text("""
import json, sys
from pathlib import Path
task, spec, output = sys.argv[1:]
path = Path(output)
result = dict(task=task, spec=json.loads(spec), unit=path.stem, result_status='ok',
              result_schema='papers_model_sweep_v1', heldout_score=.4, seconds=1.25)
path.write_text(json.dumps(result))
""")
    monkeypatch.setattr(sweep, '_EXPERIMENTS', tmp_path)
    monkeypatch.setattr(Synthetic, 'SCRIPT', script)
    root = tmp_path / 'source'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    ledger.CURRENT_PAPERS_FILE.write_text(str(root))
    monkeypatch.setattr(worker.L_mod, 'refresh_live_jobs', lambda **kw: False)
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: None)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm call'))
    for key in ('KW_RUNNER_CMD', 'KIRBY_PAPERS_GPU', 'KIRBY_VIEW_REQUEST', 'SLURM_JOB_ID'):
        monkeypatch.delenv(key, raising=False)
    options = ledger.default_settings(root / 'cache', None)
    options.update(settings)
    options[sweep.STEP]['example'].update(mem='small', priority=109)
    options['open'].update(paper2=True, search_pruned=True, model_sweep=False)
    model = ledger.PapersLedger(root)
    rows = dict(plan.sweep_rows(options))
    model.init(rows, options, pointer=False)
    keys = list(sweep.units('example', options))
    assert len(keys) == 2
    return root, tmp_path / 'smoke', keys


def make(source):
    root, target, keys = source
    fresh = ledger.make_sweep_smoke(root, target, 'example', keys[1])
    name, key = sweep.check_smoke(fresh, fresh.settings())
    return fresh, name, key


def test_exact_fit_command_check_and_saved_score(source, capsys):
    root, target, keys = source
    before = snapshot(root)
    fresh, name, key = make(source)
    task = fresh.row(name)
    assert task['priority'] == 109 and name == 'sweep:example'
    assert key not in keys
    normal = sweep.units('example', ledger.read_settings(root))
    assert sweep.units('example', fresh.settings()) == {key: normal[keys[1]]}
    assert not fresh.settings()['experiments_search']
    assert [k for k, v in fresh.settings()['open'].items() if v] == [sweep.STEP]
    assert list(fresh.state['rows']) == [name]
    assert set(fresh.stage_of(task, sweep.STEP)['units']) == {key}
    job = (name, sweep.STEP, key)
    args = SimpleNamespace(what=sweep.STEP, dataset=name, unit=key)
    assert see_every_kind.paper_groups(fresh, args) == [[[job]]]
    assert see_every_kind.paper_status(fresh, *job)[0] == 'READY'
    assert papers_smoke.preflight(target, *job, 180, 64) == 180
    assert audit.run(target, verify=True) == 0
    output = capsys.readouterr().out
    assert 'debug output only' in output and 'Fold 0' not in output
    with pytest.raises(ValueError, match='live Papers run'):
        queue_ledgers.papers_available(target)
    worker.main(['--run', str(target), '--dataset', name, '--stage', sweep.STEP, '--unit', key,
                 '--max-units', '1', '--no-sync', '--unit-timeout', '180'])
    fresh.load()
    assert see_every_kind.paper_status(fresh, *job)[0] == 'FINISHED'
    assert audit.run(target, verify=True) == 0
    capsys.readouterr()
    ledger.main(['--run', str(target), 'sweep-report', 'example'])
    item = json.loads(capsys.readouterr().out)
    assert item['heldout_score'] == .4 and item['review_id'] is None
    assert snapshot(root) == before and ledger.CURRENT_PAPERS_FILE.read_text() == str(root)
    assert not any(r['status'] == 'ok' for r in sweep.comparison(root, 'example', ledger.read_settings(root)))
    result = json.loads(sweep.result_file(target, 'example', key).read_text())
    with pytest.raises(ValueError):
        sweep.validate(result, 'example', keys[1], ledger.read_settings(root))
    with pytest.raises(ValueError, match='unattempted|open current plan'):
        papers_smoke.preflight(target, *job, 180, 64)


def test_cli_names_the_only_fit_and_never_overwrites_a_check(source, capsys):
    root, target, keys = source
    args = ['--run', str(target), 'sweep-smoke', '--source', str(root),
            '--task', 'example', '--unit', keys[0]]
    ledger.main(args)
    current = ledger.PapersLedger(target)
    current.load()
    task, key = sweep.check_smoke(current, current.settings())
    assert f'--dataset {task} --unit {key}' in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        ledger.main(args)
    with pytest.raises(ValueError, match='original Papers run'):
        ledger.make_sweep_smoke(target, target.parent / 'nested', 'example', key)


@pytest.mark.parametrize('change', ['other', 'unknown', 'disabled', 'drift', 'membership'])
def test_refuse_unplanned_source_fit_before_creating_a_directory(source, change):
    root, target, keys = source
    options = ledger.read_settings(root)
    if change == 'disabled':
        options['future_work'] = ['example']
    if change == 'drift':
        options[sweep.STEP]['example']['fits'][0]['view'] = 'different'
    if change == 'membership':
        options[sweep.STEP].clear()
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(options))
    with pytest.raises(ValueError):
        ledger.make_sweep_smoke(root, target, 'other' if change == 'other' else 'example',
                                'unplanned' if change == 'unknown' else keys[1])
    assert not target.exists()


@pytest.mark.parametrize('issue', ['wrong_fit', 'marker', 'production', 'paper', 'settings',
                                   'another_step', 'another_unit', 'wrong_task'])
def test_only_the_selected_isolated_fit_can_be_started(source, issue):
    current, name, key = make(source)
    step = current.stage_of(current.row(name), sweep.STEP)
    cfg = current.settings()
    if issue == 'wrong_fit':
        cfg[sweep.SMOKE]['unit'] = source[2][0]
    elif issue == 'marker':
        del cfg[sweep.SMOKE]
    elif issue == 'production':
        del cfg['worker_smoke']
    elif issue == 'paper':
        cfg['open']['paper2'] = True
    elif issue == 'settings':
        cfg[sweep.STEP]['example']['fits'][1]['view'] = 'different'
    elif issue == 'another_step':
        current.row(name)['stages'].append(plan.OP._stage('reps', ['reps']))
    elif issue == 'another_unit':
        step['units']['extra'] = plan.OP._unit()
    else:
        cfg[sweep.SMOKE]['task'] = 'other'
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    current.path.write_text(json.dumps(current.state))
    assert current.hold_reason(current.row(name), step)
    with pytest.raises(ValueError):
        worker.command_for(name, current.row(name), sweep.STEP, key, current.root)
    with pytest.raises(ValueError):
        papers_smoke.preflight(current.root, name, sweep.STEP, key, 180, 64)
    assert not step['units'][key]['attempts']


def test_ordinary_worker_check_and_unrelated_requests_stay_closed(source):
    current, name, key = make(source)
    with pytest.raises(ValueError, match='exact'):
        see_every_kind.paper_groups(current, SimpleNamespace(what=sweep.STEP, dataset=None, unit=None))
    with pytest.raises(ValueError):
        papers_smoke.checked_request(current.root, name, sweep.STEP, key, 300, 64, gpu=True)
    with pytest.raises(ValueError):
        papers_smoke.checked_request(current.root, name, sweep.STEP, key, 300, 64, retry_timeout=True)
    with pytest.raises(ValueError):
        worker.command_for(name, current.row(name), 'reps', 'reps', current.root)
    with pytest.raises(ValueError):
        worker.command_for(name, current.row(name), sweep.STEP, source[2][0], current.root)


def test_arc_preview_is_bound_to_the_isolated_fit_even_if_the_settings_change(
        source, monkeypatch, capsys):
    from datetime import datetime

    run, name, key = make(source)
    args = ['smoke', '--run', str(run.root), '--dataset', name, '--step', sweep.STEP,
            '--unit', key, '--timeout', '300']
    calls = []

    def probe(*, wall, gpu, clusters):
        assert not gpu and clusters == ('arc',)
        return [dict(cluster='arc', partition='short', wall='00:59:00',
                     start=datetime(2026, 12, 21, 12))]

    def estimate(command, *, env):
        assert command[:2] == ['sbatch', '--test-only']
        assert '--clusters=arc' in command
        assert command[-5:] == [str(run.root), name, sweep.STEP, key, '300']
        calls.append(command)
        if len(calls) == 2:
            settings = run.settings()
            settings[sweep.SMOKE]['unit'] = source[2][0]
            (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
        return 0, 'Job 1 to start at 2026-12-21T12:00:00'

    monkeypatch.setattr(queue_ledgers, 'probe', probe)
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda **kwargs: [])
    monkeypatch.setattr(queue_ledgers, 'run', estimate)
    queue_ledgers.main(args)
    assert 'Preview only' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='Nothing submitted'):
        queue_ledgers.main([*args, '--submit'])
    assert len(calls) == 2


def test_checked_command_reuses_only_verified_outputs(source, monkeypatch):
    run, name, key = make(source)
    calls = []

    def invoke(root, script, job, seconds, log):
        assert (name, sweep.STEP, key) == job
        assert script.name == 'worker.py' and root == run.root
        calls.append(seconds)
        worker.main(['--run', str(root), '--dataset', name, '--stage', sweep.STEP, '--unit', key,
                     '--max-units', '1', '--no-sync', '--unit-timeout', str(seconds)])
        return 0

    monkeypatch.setattr(see_every_kind, 'worker_call', invoke)
    job = name, sweep.STEP, key
    assert see_every_kind.check_paper_unit(run.root, job, 180)[0] == 'FINISHED'
    assert see_every_kind.check_paper_unit(run.root, job, 180)[0] == 'FINISHED'
    result = sweep.result_file(run.root, 'example', key)
    result.write_text(json.dumps(dict(json.loads(result.read_text()), heldout_score=None)))
    assert see_every_kind.check_paper_unit(run.root, job, 180)[0] == 'FAILED'
    assert calls == [180]
