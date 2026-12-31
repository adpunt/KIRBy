"""Concurrent interactive checks share views, preserve attempts and never open work."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from experiments.papers import arc_allocation, ledger, plan
from slurm_scripts import papers_interactive as app


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    root = tmp_path / 'production'
    shared = tmp_path / 'shared'
    shared.mkdir()
    settings = ledger.default_settings(root / 'cache', shared)
    settings['experiments_search'] = 'pruned'
    settings['open']['search_pruned'] = True
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([app.early.TASK]), settings, pointer=False)
    before = {p: p.read_bytes() for p in (current.path, root / ledger.SETTINGS_NAME)}
    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '8')
    monkeypatch.setattr(app.early, 'remaining_wall_s', lambda: 14000)
    monkeypatch.setattr(app.early, 'session', lambda source: None)
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: ACCEPT)
    yield root
    assert all(path.read_bytes() == val for path, val in before.items())
    assert not ledger.CURRENT_PAPERS_FILE.exists()


ACCEPT = ('JobId=12345 JobState=RUNNING Partition=interactive NumCPUs=8 '
          'MinMemoryNode=64G AllocTRES=cpu=8,mem=64G')


@pytest.mark.parametrize('change', [
    ('JobId=12345', 'JobId=789'), ('RUNNING', 'PENDING'),
    ('interactive', 'medium'), ('NumCPUs=8', 'NumCPUs=4'),
    ('MinMemoryNode=64G', 'MinMemoryNode=64000M'),
    ('mem=64G', 'mem=64G,gres/gpu=1'), ('mem=64G', 'mem=64G\nJobId=12345')])
def test_wrong_allocation_cannot_create_check(source, monkeypatch, change):
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: ACCEPT.replace(*change))
    with pytest.raises(ValueError, match='allocation'):
        app.run(source)
    assert not list(source.parent.glob('check_early_*'))


@pytest.mark.parametrize('job', [None, '', ' ', 'all', '0', '-1', '1,2', '2_3', '１２'])
def test_invalid_job_stops_before_slurm(source, monkeypatch, job):
    if job is None:
        monkeypatch.delenv('SLURM_JOB_ID')
    else:
        monkeypatch.setenv('SLURM_JOB_ID', job)

    def refuse(*args, **kwargs):
        pytest.fail('Must not query Slurm without one job ID')

    monkeypatch.setattr(app.early, 'session', refuse)
    monkeypatch.setattr(app.subprocess, 'check_output', refuse)
    with pytest.raises(ValueError, match='one job ID'):
        app.allocation(source)


SMALL = ('JobId=12345 JobState=RUNNING Partition=interactive NumCPUs=4 '
         'NumNodes=1 NumTasks=1 CPUs/Task=4 AllocTRES=cpu=4,mem=16G,node=1')


def test_beans_allocation_is_specific_to_the_archived_calls(source, monkeypatch):
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: SMALL)
    assert app.allocation(source, beans_check=True) == 16
    for other in (dict(group_check=True), dict(c01_task='cdr_flexibility_l3'), dict(crop_task='ucr_crop')):
        with pytest.raises(ValueError, match='archived calls'):
            app.allocation(source, beans_check=True, **other)
    for line in (SMALL.replace('mem=16G', 'mem=15G'), SMALL.replace('CPUs/Task=4', 'CPUs/Task=3')):
        monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: line)
        with pytest.raises(ValueError, match='need 4 CPUs and 16G'):
            app.allocation(source, beans_check=True)


def test_small_crop_allocation_is_specific_to_the_sequence_check(source, monkeypatch):
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: SMALL)
    assert app.allocation(source, crop_task='ucr_crop') == 16
    for options in (dict(crop_task='ucr_crop_tabular'), dict(crop_task='ucr_crop', group_check=True),
                    dict(crop_task='ucr_crop', c01_task='cdr_flexibility_l3')):
        with pytest.raises(ValueError, match='smaller Crop allocation'):
            app.allocation(source, **options)
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '3')
    with pytest.raises(ValueError, match='need 4 CPUs and 16G'):
        app.allocation(source, crop_task='ucr_crop')


def test_small_c01_allocation_is_only_for_the_l3_example(source, monkeypatch):
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: SMALL)
    task = 'cdr_flexibility_l3'
    assert app.allocation(source, c01_task=task) == 16
    for options in ({'c01_task': 'herg_ki'}, {'c01_task': task, 'group_check': True}):
        with pytest.raises(ValueError, match='CDR L3'):
            app.allocation(source, **options)
    with pytest.raises(ValueError, match='need 8 CPUs and 64G'):
        app.allocation(source)
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '2')
    with pytest.raises(ValueError, match='need 4 CPUs and 16G'):
        app.allocation(source, c01_task=task)


@pytest.mark.parametrize('change', [
    ('mem=16G', 'mem=16000M'), ('NumCPUs=4', 'NumCPUs=3'),
    ('cpu=4', 'cpu=3'), ('CPUs/Task=4', 'CPUs/Task=2'),
    ('mem=16G', 'mem=16G,gres/gpu=1'), ('NumNodes=1', 'NumNodes=2'),
    ('12345', '12346'), ('RUNNING', 'PENDING'), ('interactive', 'medium')])
def test_c01_small_session_requires_confirmed_resources(source, monkeypatch, change):
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: SMALL.replace(*change))
    with pytest.raises(ValueError, match='allocation'):
        app.allocation(source, c01_task='cdr_flexibility_l3')
    with pytest.raises(ValueError, match='allocation'):
        app.allocation(source, crop_task='ucr_crop')
    assert not list(source.parent.glob('check_early_*'))


def test_memory_from_the_current_job_only(source, monkeypatch):
    calls = []

    def lookup(args, **kwargs):
        calls.append(args)
        if args[0] == 'scontrol':
            return SMALL.split(' AllocTRES=')[0]
        return '12345|interactive|RUNNING|1|16G|arc-c297\n'

    monkeypatch.setattr(arc_allocation.socket, 'gethostname', lambda: 'arc-c297.local')
    monkeypatch.setattr(app.subprocess, 'check_output', lookup)
    assert app.allocation(source, group_check=True) == 16
    assert calls == [['scontrol', 'show', 'job', '12345', '-o'],
                     ['squeue', '-h', '-j', '12345', '-o', '%i|%P|%T|%D|%m|%N']]


@pytest.mark.parametrize('job', ['', '0', '-1', '12345,12346', '123*', 'all', '12345\n'])
def test_no_unrestricted_queue_request(job, monkeypatch):
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: pytest.fail('Unexpected query'))
    with pytest.raises(ValueError, match='job ID'):
        arc_allocation.interactive_memory_mb(job)


@pytest.mark.parametrize('change', [
    ('12345', '12344'), ('interactive', 'medium'), ('RUNNING', 'PENDING'),
    ('|1|', '|2|'), ('64G', '0'), ('64G', 'N/A'), ('64G', '64Gc'),
    ('arc-c297', 'arc-c296'), ('arc-c297', 'arc-c297\n12346|interactive|RUNNING|1|64G|arc-c297')])
def test_reject_ambiguous_memory(change, monkeypatch):
    record = '12345|interactive|RUNNING|1|64G|arc-c297'
    monkeypatch.setattr(arc_allocation.socket, 'gethostname', lambda: 'arc-c297')
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: record.replace(*change))
    with pytest.raises(ValueError, match='allocation 12345'):
        arc_allocation.interactive_memory_mb('12345')


@pytest.mark.parametrize('per_task', [None, '4'])
def test_serial_group_check_in_smaller_session(source, monkeypatch, capsys, per_task):
    def allocation(args, **kwargs):
        assert args == ['scontrol', 'show', 'job', '12345', '-o']
        return SMALL

    monkeypatch.setattr(app.subprocess, 'check_output', allocation)
    if per_task:
        monkeypatch.setenv('SLURM_CPUS_PER_TASK', per_task)
    else:
        monkeypatch.delenv('SLURM_CPUS_PER_TASK')
    app.allocation(source, group_check=True)
    assert '4 CPUs per task | 16384 MB' in capsys.readouterr().out
    with pytest.raises(ValueError, match='need 8 CPU'):
        app.allocation(source)


def test_missing_shell_cpu_count_uses_scheduler_task_count(source, monkeypatch):
    monkeypatch.delenv('SLURM_CPUS_PER_TASK')
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: ACCEPT + ' CPUs/Task=8')
    app.allocation(source)
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: ACCEPT + ' NumTasks=8')
    with pytest.raises(ValueError, match='need 8 CPU'):
        app.allocation(source)
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: SMALL.replace('CPUs/Task=4', 'CPUs/Task=N/A'))
    app.allocation(source, group_check=True)


@pytest.mark.parametrize('change', [
    ('12345', '12346'), ('RUNNING', 'COMPLETED'), ('interactive', 'medium'),
    ('NumNodes=1', 'NumNodes=2'), ('cpu=4', 'cpu=0'), ('mem=16G', 'mem=16000M'),
    ('mem=16G', 'mem=16G,gres/gpu=1'), ('mem=16G,', ''), ('mem=16G', 'mem=invalid'),
    ('mem=16G', 'mem=16G\nJobId=12345')])
def test_group_replay_still_checks_slurm(source, monkeypatch, change):
    monkeypatch.setattr(app.subprocess, 'check_output', lambda *a, **k: SMALL.replace(*change))
    with pytest.raises(ValueError, match='allocation'):
        app.allocation(source, group_check=True)


def test_too_little_time(source, monkeypatch):
    monkeypatch.setattr(app.early, 'remaining_wall_s', lambda: 300)
    with pytest.raises(ValueError, match='time'):
        app.run(source)
    assert not list(source.parent.glob('check_early_*'))


def test_distinct_sessions_and_repeat(source, monkeypatch):
    states = dict(reps='READY', s01='READY', c04='READY')
    starts, pairs = [], []
    both = threading.Barrier(3, timeout=15)
    proceed = threading.Event()
    original = app.early.prepare

    def state(root, job):
        flag = states[job[-1]]
        return flag, '', None, dict(attempts=int(flag != 'READY'))

    def worker(root, job, limit, **options):
        key = job[-1]
        assert job in (app.VIEWS, *app.DISTANCES.values())
        assert root == original(source, existing=True) and root != source
        assert states[key] == 'READY'
        starts.append(key)
        states[key] = 'RUNNING'
        if key != 'reps':
            assert states['reps'] == 'FINISHED'
            both.wait()
            assert proceed.wait(timeout=15)
        states[key] = 'FINISHED'
        return True

    def compare(prod, root):
        assert root != prod == source and set(states.values()) == {'FINISHED'}
        pairs.append(root)

    monkeypatch.setattr(app, 'state', state)
    monkeypatch.setattr(app.early, 'run_one', worker)
    monkeypatch.setattr(app.early, 'compare_distances', compare)
    monkeypatch.setattr(app.early, '_distance_report', lambda results: None)
    with ThreadPoolExecutor(max_workers=2) as sessions:
        checks = [sessions.submit(app.run, source) for _ in range(2)]
        try:
            both.wait()
            app.run(source)
            assert starts[0] == 'reps' and sorted(starts[1:]) == ['c04', 's01']
        finally:
            proceed.set()
        for check in checks:
            check.result()
    assert len(set(pairs)) == 1
    app.run(source)
    assert len(starts) == 3 and len(pairs) >= 2


def test_lost_shell_releases_lock(tmp_path):
    # A different process disappears without unwinding its Python context.
    source = tmp_path / 'source'
    code = ('from slurm_scripts.papers_interactive import reservation\n'
            'from pathlib import Path\nimport os, sys\n'
            'with reservation(Path(sys.argv[1]), "s01") as ok:\n'
            '    os._exit(0 if ok else 1)\n')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, '-B', '-c', code, str(source)], env=env, check=True, timeout=20)
    with app.reservation(source, 's01') as mine:
        assert mine
        with app.reservation(source, 's01') as other:
            assert not other
    lock, = tmp_path.glob('*.lock')
    lock.rename(tmp_path / 'old')
    lock.symlink_to(tmp_path / 'old')
    with pytest.raises(OSError), app.reservation(source, 's01'):
        pytest.fail('Linked lock should be refused')


@pytest.mark.parametrize('status', ['RUNNING', 'FINISHED', 'HELD', 'FAILED', 'READY'])
def test_second_session_never_refits_existing_attempt(source, monkeypatch, status):
    monkeypatch.setattr(app, 'distance_root', lambda path: source.parent / 'copy')
    monkeypatch.setattr(app, 'state', lambda *a: (status, 'earlier', None, dict(attempts=1)))
    monkeypatch.setattr(app.early, 'run_one', lambda *a, **k: pytest.fail('New attempt'))
    monkeypatch.setattr(app, 'review_distances', lambda *a: None)
    if status in ('RUNNING', 'FINISHED'):
        app.run(source, 'c04')
    else:
        with pytest.raises(ValueError, match='earlier'):
            app.run(source, 'c04')


def test_reviewed_retry_only(source, monkeypatch, capsys):
    monkeypatch.setattr(app, 'distance_root', lambda path: source.parent / 'copy')
    current = SimpleNamespace(settings=lambda: {})
    starts = []
    monkeypatch.setattr(app, 'state', lambda *a: (
        'FINISHED' if starts else 'TIMEOUT', 'timed', current, dict(attempts=1)))
    monkeypatch.setattr(app.smoke_retry, 'attempt_id', lambda *a: 'a'*64)
    monkeypatch.setattr(app.early, 'run_one', lambda *a, **k: starts.append((a[1], k)) or True)
    monkeypatch.setattr(app, 'review_distances', lambda *a: None)
    app.run(source, 'c04')
    assert 'RETRY=c04 ' + 'a'*64 in capsys.readouterr().out
    with pytest.raises(ValueError, match='changed'):
        app.run(source, 'c04', resume='b'*64)
    with pytest.raises(ValueError, match='exact'):
        app.run(source, resume='a'*64)
    assert not starts
    app.run(source, 'c04', resume='a'*64)
    assert starts == [(app.DISTANCES['c04'], {'retry': True, 'expected': 'a'*64})]
    with pytest.raises(ValueError, match='changed'):
        app.run(source, 'c04', resume='a'*64)
    assert len(starts) == 1


def test_moleculeace_does_not_use_distance_inputs(source, monkeypatch, capsys):
    data, check = source.parent / 'data', source.parent / 'check'
    data.mkdir()
    check.mkdir()
    seen = []
    monkeypatch.setattr(app.early, 'review_moleculeace',
                        lambda *a, **k: seen.append((a, k)) or 'c'*64)
    args = ['--run', str(source), '--only', 'moleculeace', '--check', str(check),
            '--moleculeace-dir', str(data)]
    with app.reservation(source, 'moleculeace'):
        app.main(args)
        assert not seen
    app.main(args)
    assert 'RETRY=moleculeace ' + 'c'*64 in capsys.readouterr().out
    assert seen == [((source, data, check), {'resume': None})]
    assert not list(source.parent.glob('check_early_*'))
