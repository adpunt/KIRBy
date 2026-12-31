"""The same sweep can contain both ordinary ARC fits and CUDA-only feature calculations."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import audit, ledger, model_sweep as sweep, plan, resources, sweep_resources as route, worker
from slurm_scripts import papers_smoke, queue_ledgers, see_every_kind
from test_papers_model_sweep import settings
from test_papers_sweep_smoke import source, make, snapshot


@pytest.fixture
def both(settings):
    fits = settings[sweep.STEP]['example']['fits']
    fits[0]['configuration'] = {'model': {'device': 'cpu'}}
    fits[1]['configuration'] = {'device': 'cpu', 'view': {'settings': {'encoder_device': 'cuda'}}}
    fits[1]['comparison'] = dict(fits[1]['comparison'], requires_gpu=True)
    return settings


def test_registered_robo6_source_fit_and_cpu_fit_keep_keys():
    from test_papers_robo6_sweep import options, planned, model_id, adapter

    cpu = options('robo6')
    source_only = options('robo6')
    source_only['models'][0].update(id=model_id('astroconformer', 'sequence', source_only=True),
                                    device='cuda')
    source_only['views'] = [adapter.view_request('magnitude', 'source', {}, None)]
    for requested, wanted in ((cpu, 'cpu'), (source_only, 'gpu')):
        fits = planned('robo6', requested)
        key, = fits
        assert route.requirements(fits) == {key: wanted}
        assert planned('robo6', requested) == fits


@pytest.mark.parametrize('config,comparison,wanted', [
    ({'device': 'cuda'}, {}, 'gpu'),
    ({'model': {'device': 'cpu'}, 'view': {'settings': {'encoder_device': 'cuda'}}}, {}, 'gpu'),
    ({'model': [{'device': 'cuda'}]}, {'requires_gpu': True}, 'gpu'),
    ({'view': {'device': 'cpu'}}, {'requires_gpu': True}, 'gpu'),
    ({'name': 'neural'}, {}, 'cpu'),
    ({'device': 'cpu'}, {'requires_gpu': False}, 'cpu'),
])
def test_device_reads_the_model_and_its_features(config, comparison, wanted):
    assert route.device(dict(configuration=config, comparison=comparison)) == wanted


@pytest.mark.parametrize('config,comparison', [
    ({'device': 'cuda'}, {'requires_gpu': False}),
    ({'encoder_device': None}, {}),
    ({'device': 'choose_for_me'}, {}),
    ({'device': 'cpu'}, {'requires_gpu': 0}),
])
def test_unknown_device_holds_only_that_fit(config, comparison):
    found = route.requirements({
        'bad': dict(configuration=config, comparison=dict(comparison, input_kind='per_series')),
        'ok': dict(configuration={'device': 'cpu'}, comparison={'input_kind': 'per_series'})})
    assert found['ok'] == 'cpu'
    assert route.hold({}, 'example', 'bad', 'cpu', found)
    assert not route.hold({}, 'example', 'ok', 'cpu', found)


def test_cpu_queue_and_named_workers_leave_cuda_features_pending(both, source, monkeypatch):
    root, target, (cpu, cuda) = source
    settings = ledger.read_settings(root)
    settings['open'][sweep.STEP] = True
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(settings))
    before = snapshot(root)
    current = audit.Snapshot(root)
    current.load()
    task = current.row('sweep:example')
    step = current.stage_of(task, sweep.STEP)
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: {})
    for device in (None, 'cpu', 'gpu'):
        current.worker_device = device
        assert not current.runnable_units(task, step, 64, cuda)
        assert current.runnable_units(task, step, 64) == ([] if device == 'gpu' else [cpu])
    assert current.unit_hold(task, step, cuda)
    job = ('sweep:example', task, sweep.STEP, cuda, root)
    with pytest.raises(ValueError, match='CUDA'):
        worker.command_for(*job)
    worker.command_for(*job, verify_only=True)
    assert snapshot(root) == before


def test_one_isolated_cuda_check_only_on_the_right_worker(both, source, monkeypatch):
    current, name, key = make(source)
    root = current.root
    before = snapshot(root)
    task = current.row(name)
    step = current.stage_of(task, sweep.STEP)
    job = (root, name, sweep.STEP, key, 180, 64)
    assert key != source[-1][1]
    with pytest.raises(ValueError, match='GPU'):
        papers_smoke.checked_request(*job)
    assert papers_smoke.checked_request(*job, gpu=True)[0] == 180
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: {})
    current.worker_device = 'cpu'
    assert not current.runnable_units(task, step, 64)
    current.worker_device = 'gpu'
    assert current.runnable_units(task, step, 64) == [key]
    route.allow_worker(current.settings(), name, key, 1)
    for args in [(None, key, 1), (name, source[-1][1], 1), (name, key, 2), (name, key, None)]:
        with pytest.raises(ValueError):
            route.allow_worker(current.settings(), *args)
    with pytest.raises(ValueError, match='GPU'):
        worker.command_for(name, task, sweep.STEP, key, root)
    assert snapshot(root) == before


def test_an_ordinary_fit_cannot_use_an_htc_gpu(source):
    current, name, key = make(source)
    with pytest.raises(ValueError, match='CPU'):
        route.allow_worker(current.settings(), name, key, 1)
    assert not resources.worker_allows(type('GPU', (), dict(worker_device='gpu'))(), {}, sweep.STEP,
                                       ledger.read_settings(source[0]), {})


def test_isolated_gpu_preview_uses_htc_and_named_fit(both, source, monkeypatch, capsys):
    from datetime import datetime
    current, name, key = make(source)
    args = ['smoke', '--run', str(current.root), '--dataset', name, '--step', sweep.STEP,
            '--unit', key, '--timeout', '300', '--gpu']
    calls = []

    def probe(*, wall, gpu, clusters):
        assert gpu and clusters == ('htc',)
        return [dict(cluster='htc', partition='gpu', wall='00:59:00',
                     start=datetime(2026, 12, 28, 12))]

    def estimate(cmd, *, env):
        assert cmd[:2] == ['sbatch', '--test-only']
        assert '--clusters=htc' in cmd and '--export=ALL,KIRBY_PAPERS_GPU=1' in cmd
        assert cmd[-5:] == [str(current.root), name, sweep.STEP, key, '300']
        calls.append(cmd)
        return 0, 'Job 1 to start at 2026-12-28T12:00:00'

    monkeypatch.setattr(queue_ledgers, 'probe', probe)
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda **kwargs: [])
    monkeypatch.setattr(queue_ledgers, 'run', estimate)
    with pytest.raises(SystemExit, match='requires an HTC GPU'):
        queue_ledgers.main(args[:-1])
    assert not calls
    queue_ledgers.main(args)
    assert len(calls) == 1 and 'Preview only' in capsys.readouterr().out


def test_one_synthetic_fit_through_worker_and_audit_on_mocked_htc(both, source, monkeypatch):
    current, name, key = make(source)
    before = snapshot(source[0])
    monkeypatch.setattr(resources, 'allocation', lambda env: 'gpu')
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: {})
    monkeypatch.setenv('KIRBY_PAPERS_GPU', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(current.root))
    args = ['--run', str(current.root), '--dataset', name, '--stage', sweep.STEP, '--unit', key,
            '--no-sync', '--unit-timeout', '180']
    with pytest.raises(SystemExit, match='one named isolated'):
        worker.main([*args, '--max-units', '2'])
    worker.main([*args, '--max-units', '1'])
    current.load()
    saved = current.stage_of(current.row(name), sweep.STEP)['units'][key]
    assert saved['status'] == 'ok' and saved['attempts'] == 1
    # A CPU process can read the checked result without requiring another allocation.
    monkeypatch.setattr(resources, 'allocation', lambda env: pytest.fail('unneeded allocation check'))
    assert audit.run(current.root, verify=True) == 0
    assert before == snapshot(source[0])


def test_no_gpu_claim_before_an_allocation(both, source, monkeypatch):
    current, name, key = make(source)
    step = sweep.STEP
    before = snapshot(current.root)
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: pytest.fail('Not a view check'))
    # The submission preview may simulate HTC. A normal worker may not.
    assert papers_smoke.checked_request(current.root, name, step, key, 180, 64, gpu=True)[0] == 180
    assert see_every_kind.paper_status(current, name, step, key)[0] == 'HELD'
    assert not current.claim('local', 'test', name, 64, step, key)
    worker.main(['--run', str(current.root), '--dataset', name, '--stage', step, '--unit', key,
                 '--no-sync', '--max-units', '1', '--unit-timeout', '180'])
    current.load()
    assert current.row(name)['claim'] is None
    fit = current.stage_of(current.row(name), step)['units'][key]
    assert fit['attempts'] == 0 and fit['status'] == 'pending'
    after = snapshot(current.root)
    if Path('ledger.lock') not in before:
        assert after.pop(Path('ledger.lock'), b'') == b''
    assert before == after


def test_gpu_check_from_preview_to_saved_result(both, source, monkeypatch):
    current, name, key = make(source)
    before = snapshot(source[0])
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: pytest.fail('Not a view check'))
    monkeypatch.setattr(resources, 'allocation', lambda env: 'gpu')
    monkeypatch.setenv('KIRBY_PAPERS_GPU', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(current.root))
    job = (name, sweep.STEP, key)
    assert papers_smoke.checked_request(current.root, *job, 180, 64, gpu=True)[0] == 180

    def invoke(run, script, requested, seconds, log):
        assert requested == job and seconds == 180
        worker.main(['--run', str(run), '--dataset', name, '--stage', sweep.STEP, '--unit', key,
                     '--no-sync', '--max-units', '1', '--unit-timeout', str(seconds)])
        return 0

    monkeypatch.setattr(see_every_kind, 'worker_call', invoke)
    result = see_every_kind.check_paper_unit(current.root, job, 180)
    assert result[0] == 'FINISHED', result
    monkeypatch.setattr(resources, 'allocation', lambda env: pytest.fail('Saved fit needs no GPU'))
    assert see_every_kind.check_paper_unit(current.root, job, 180)[0] == 'FINISHED'
    assert before == snapshot(source[0])


@pytest.mark.parametrize('kind,why', [('per_time_step', route.WAIT_T), ('T', route.WAIT_T),
                                      (None, route.WAIT_KIND), ('vector', route.WAIT_KIND)])
def test_only_series_initial_fits_are_available_while_defaults_are_open(
        source, kind, why):
    root, _, _ = source
    # Check one S fit alongside one pending fit without changing the saved plan.
    settings = ledger.read_settings(root)
    settings['open'][sweep.STEP] = True
    _, pending = settings[sweep.STEP]['example']['fits']
    pending['comparison'].update(input_kind=kind, tabular_transformation=True)
    fits = sweep.units('example', settings)
    cpu, waiting = fits
    assert route.requirements(fits) == {cpu: 'cpu', waiting: why}
    assert route.hold(settings, 'example', waiting, 'cpu', {}) == why
    assert not route.hold(settings, 'example', cpu, 'cpu', {})
    assert route.requirements(fits, isolated=True) == {cpu: 'cpu', waiting: 'cpu'}
    from experiments.papers import sweep_preview
    state = {'status': 'pending'}
    record = {'status': 'missing', 'unit': waiting}
    assert sweep_preview._fit_status(state, record, why, set(), None) == why
    assert sweep_preview._fit_status({'status': 'ok'}, {'status': 'ok'}, why, set(), None) == 'verified'
    # Named worker commands must repeat the check even if no preview preceded them.
    with pytest.raises(ValueError, match=why.split()[0]):
        route.check(settings, 'example', waiting, 'cpu')


def test_older_series_records_keep_their_keys_and_cannot_override_a_t_label():
    fit = dict(configuration={}, comparison={'input': 'sequence'})
    for task in ('ucr_crop', 'ucr_crop_tabular', 'lsst'):
        assert route.requirements({'fit': fit}, task=task) == {'fit': 'cpu'}
        declared = dict(fit, comparison={'input_kind': 'per_time_step'})
        assert route.requirements({'fit': declared}, task=task) == {'fit': route.WAIT_T}


def test_held_per_time_step_task_leaves_series_available(settings, monkeypatch, tmp_path, capsys):
    from copy import deepcopy
    from experiments.papers import sweep_preview
    from test_papers_model_sweep import Synthetic

    root = tmp_path / 'paired_tasks'
    monkeypatch.setitem(sweep.ADAPTERS, 'synthetic_tabular', Synthetic)
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setattr(worker.L_mod, 'queued_view_jobs', lambda: {})
    state = ledger.default_settings(root / 'cache', None)
    state.update(settings)
    state['open'][sweep.STEP] = True
    other = state[sweep.STEP]['synthetic_tabular'] = deepcopy(state[sweep.STEP]['example'])
    for spec in other['fits']:
        spec['comparison'].update(input_kind='per_time_step', tabular_transformation=True)

    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(state)), state, pointer=False)
    current.load()
    current.settings()
    before = snapshot(root)
    sweep_preview.preview(root)
    out = capsys.readouterr().out
    assert 'CPU fits if open 2' in out and route.WAIT_T in out
    for task in ('example', 'synthetic_tabular'):
        name = sweep.PREFIX + task
        item = current.row(name)
        step = current.stage_of(item, sweep.STEP)
        key = next(iter(step['units']))
        args = (name, item, sweep.STEP, key, root)
        if task == 'example':
            assert current.runnable_units(item, step, 64, key) == [key]
            worker.command_for(*args, verify_only=True)
        else:
            assert not current.runnable_units(item, step, 64)
            assert current.unit_hold_reason(item, step, key) == route.WAIT_T
            with pytest.raises(ValueError, match='per-time-step'):
                worker.command_for(*args)
            worker.command_for(*args, verify_only=True)
    assert snapshot(root) == before
