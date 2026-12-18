"""Exercise allocation checks without starting a GPU, worker or Slurm command."""
from types import SimpleNamespace

import pytest

from experiments.orchestrate import ledger as base
from experiments.papers import ledger, plan, resources


@pytest.mark.parametrize('key, value', [
    ('SLURM_JOB_GPUS', '0'), ('SLURM_STEP_GPUS', '0,1'),
    ('SLURM_GPUS_ON_NODE', '1'), ('SLURM_GPUS', 'a100:1'),
    ('SLURM_GPUS_PER_NODE', '1')])
def test_gpu_zero_and_number_of_allocated_devices(key, value):
    env = {'SLURM_JOB_ID': '10', 'SLURM_CLUSTER_NAME': 'htc', key: value}
    assert resources.allocation(env, lambda: True) == 'gpu'
    with pytest.raises(ValueError, match='PyTorch'):
        resources.allocation(env, lambda: False)
    with pytest.raises(ValueError, match='HTC'):
        resources.allocation(dict(env, SLURM_CLUSTER_NAME='arc'), lambda: True)


def test_inherited_device_settings_do_not_establish_an_allocation():
    env = dict(SLURM_JOB_ID='10', SLURM_CLUSTER_NAME='arc', SLURM_GPUS_ON_NODE='0',
               CUDA_VISIBLE_DEVICES='0', KIRBY_DNN_DEVICE='cuda')
    worker = SimpleNamespace(root='/private/check')
    resources.start_worker(worker, env)
    assert env['KIRBY_PAPERS_RUN'] == '/private/check'
    assert worker.worker_device == 'cpu'
    assert env['CUDA_VISIBLE_DEVICES'] == '' and env['KIRBY_DNN_DEVICE'] == 'cpu'
    assert resources.allocation({}) is None
    with pytest.raises(ValueError, match='Slurm allocation'):
        resources.allocation(dict(KIRBY_PAPERS_GPU='1'))
    with pytest.raises(ValueError, match='confirm'):
        resources.allocation(dict(env, KIRBY_PAPERS_GPU='1', SLURM_CLUSTER_NAME='htc'))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.delenv('KIRBY_VIEW_REQUEST', raising=False)
    monkeypatch.setattr(base, '_LIVE', {'jobs': {}, 'view_jobs': set(), 't': 0, 'queried': None})
    monkeypatch.setattr(base, '_ALIVE_CACHE', {})
    root = tmp_path / 'resources'
    settings = ledger.default_settings(root / 'cache', None)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows(['logd', 'caco2']), settings, pointer=False)
    current.load()
    return current


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_other_worker_cannot_join_a_claim_before_view_dependencies_finish(
        run, monkeypatch, device):
    monkeypatch.setattr(base, 'job_alive', lambda job, *a: job == 'arc:1')
    monkeypatch.setattr(base, 'this_job', lambda: 'arc:1')
    run.worker_device = 'cpu'
    with run.locked():
        assert run.claim('arc:1', 'host', 'logd', 64, 'reps') == 'logd'
        assert run.work_stage(run.row('logd'), 64, 'reps')[1] == ['reps']
    run.worker_device = device
    monkeypatch.setattr(base, 'this_job', lambda: 'htc:2')
    with run.locked():
        assert run.claim('htc:2', 'host', 'logd', 64, 'reps') is None
        assert run.claim('htc:2', 'host', mem_gb=64, stage_name='reps') == 'caco2'
        assert run.row('logd')['claim']['job'] == 'arc:1'
        assert run.stage_of(run.row('logd'), 'reps')['units']['reps']['attempts'] == 0


def test_only_missing_cuda_views_qualify_and_recheck_before_start(run, monkeypatch):
    from _papers_search_fixture import write_views

    monkeypatch.setattr(base, 'job_alive', lambda job, *a: job == 'htc:5')
    monkeypatch.setattr(base, 'this_job', lambda: 'htc:5')
    run.worker_device = 'gpu'
    task = 'logd'
    settings = run.settings()
    row = run.row(task)
    assert run.runnable_units(row, run.stage_of(row, 'reps'), 64) == ['reps']
    assert not run.runnable_units(row, run.stage_of(row, 'search_pruned'), 64)
    with run.locked():
        assert run.claim('htc:5', 'host', task, 64, 'reps', 'reps') == task
    views = resources.missing_cuda_views(settings, task)
    assert 'grover' in views and 'ecfp4' not in views
    write_views(settings, task)
    with run.locked():
        row = run.row(task)
        step = run.stage_of(row, 'reps')
        assert not run.runnable_units(row, step, 64)
        assert step['units']['reps']['attempts'] == 0
        run.release(task, 'htc:5')
        assert run.claim('htc:6', 'host', task, 64, 'reps', 'reps') is None
        run.worker_device = 'cpu'
        assert run.runnable_units(row, step, 64) == ['reps']


@pytest.mark.parametrize('status', ['pending', 'failed'])
def test_interactive_gpu_never_takes_a_cpu_retry(run, monkeypatch, status):
    monkeypatch.setattr(base, 'job_alive', lambda *a: False)
    row = run.row('logd')
    step = run.stage_of(row, 'reps')
    work = step['units']['reps']
    work.update(status=status, job='arc:12', attempts=1)
    run.worker_device = 'gpu'
    assert resources.missing_cuda_views(run.settings(), 'logd')
    assert run.runnable_units(row, step, 64) == []
    assert run.work_stage(run.row('caco2'), 64, 'reps')[1] == ['reps']
    run.worker_device = 'cpu'
    assert run.runnable_units(row, step, 64) == ['reps']
    assert work['attempts'] == 1


def test_view_reservation_survives_cluster_listing_without_stealing_another_task(run, monkeypatch):
    reserved = resources.view_job_name(run.root, 'logd')
    reply = SimpleNamespace(returncode=0, stdout=(
        f'CLUSTER: arc\n10 RUNNING bash\nCLUSTER: htc\n36 PENDING {reserved}\n'))
    monkeypatch.setattr(base.subprocess, 'run', lambda *a, **kw: reply)
    assert base.refresh_live_jobs(force=True) == {'arc': {'10'}, 'htc': {'36'}}
    run.worker_device = 'cpu'
    assert not run.work_stage(run.row('logd'), 64, 'reps')[1]
    assert run.work_stage(run.row('caco2'), 64, 'reps')[1] == ['reps']
    reply.stdout = 'CLUSTER: arc\n10 RUNNING bash\nCLUSTER: htc\n'
    base.refresh_live_jobs(force=True)
    assert run.work_stage(run.row('logd'), 64, 'reps')[1] == ['reps']


def test_qm9_tasks_share_the_view_folder_only(run):
    settings = run.settings()
    assert 'selformer' in resources.missing_cuda_views(settings, 'qm9_mu')
    folder = run.root / 'cache/rep_cache/qm9'
    folder.mkdir(parents=True)
    (folder / 'selformer.npy').touch()
    for name in ('qm9', 'qm9_alpha', 'qm9_mu'):
        assert 'selformer' not in resources.missing_cuda_views(settings, name)
    assert resources.view_job_name(run.root, 'qm9') != resources.view_job_name(run.root, 'qm9_mu')
