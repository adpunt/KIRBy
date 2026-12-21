"""Waiting workers use different units when estimating a second batch."""
from datetime import datetime, timedelta
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import worker
from experiments.papers import ledger, resources, worker_queue
from slurm_scripts import queue_ledgers as queue


def waiting(root, number=1, seconds=43140, **kwargs):
    job = dict(id=str(number), name=worker_queue.prefix(root) + str(seconds),
               cluster='arc', state='PD', reason='Priority')
    return {**job, **kwargs}


def test_reservations_on_one_run(tmp_path):
    jobs = [waiting(tmp_path), waiting(tmp_path), waiting(tmp_path, 2, state='CF'),
            waiting(tmp_path, 3, state='R'), waiting(tmp_path, 4, reason='JobHeldUser'),
            waiting(tmp_path, 5, name='kp'), waiting(tmp_path, 6, name='kpv_0123456789ab'),
            waiting(tmp_path, 7, name='kp_0123456789ab'), waiting(tmp_path / 'older', 8),
            waiting(tmp_path, 9, cluster='htc')]
    assert worker_queue.pending(tmp_path, jobs) == {'1': 43140, '2': 43140}
    with pytest.raises(ValueError):
        worker_queue.pending(tmp_path, jobs + [waiting(tmp_path, 1, 3600)])
    with pytest.raises(ValueError):
        worker_queue.pending(tmp_path, [waiting(tmp_path, seconds='bad')])


def test_one_unit_for_each_sufficient_wall():
    required = [0, 120, 9000, 15000, 80000]
    assert worker_queue.remaining(required, {'1': 15000, '2': 420, '3': 10000}, 2) == [15000, 80000]
    assert worker_queue.remaining(required[1:], {'1': 120}, 4) == required[1:]
    assert worker_queue.remaining(required, {}, 2) is required
    assert required == [0, 120, 9000, 15000, 80000]


@pytest.mark.parametrize('step,prefix', [('search_pruned', 'search'), ('full_check', 'full__dnn_')])
def test_delayed_first_claim_needs_a_longer_wall(batch, monkeypatch, step, prefix, capsys):
    root, run, jobs, sent = batch
    current = ledger.PapersLedger(root)
    row = dict(stages=[dict(name=step, units={
        prefix + '_f0': dict(status='ok', seconds=35949),
        prefix + '_f1': dict(status='pending')})])
    required = current.required_wall(row, step, prefix + '_f1')
    assert required == pytest.approx(43138.8)
    assert worker_queue.unmatched([required], {'1': 43140}) == [required]
    monkeypatch.setattr(queue, 'papers_run', lambda n, path: (path, [required]))
    jobs.append(waiting(root))
    run(1)
    assert sent == ['47:59:00']
    assert '1 units remain' in capsys.readouterr().out


def test_setup_inclusive_boundary_matches_waiting_and_new_jobs(batch, monkeypatch, capsys):
    root, run, jobs, sent = batch
    # Exactly equal still fails the worker's strict remaining wall check.
    requirements = [0, 42839, 42840]
    assert worker_queue.unmatched(requirements, {'1': 43140}) == [0, 42840]
    assert worker_queue.unmatched([0], {'1': 300}) == [0]
    monkeypatch.setattr(queue, 'papers_run', lambda n, path: (path, requirements))
    run(3)
    assert sent == ['11:59:00', '11:59:00', '47:59:00']
    output = capsys.readouterr().out
    assert '11:59:00 fits 2 eligible units' in output
    assert '47:59:00 fits 3 eligible units' in output


def test_papers_order_ignores_another_tasks_failed_timing():
    step = dict(name='search_pruned', units={'search_f0': dict(status='failed', seconds=13 * 3600)})
    state = dict(rows={'logd': dict(stages=[step])})
    units = ['search_f0', 'search_f1']
    assert worker.pick_unit(dict(state, kind='papers'), step, units, 43140) == 'search_f0'
    assert worker.pick_unit(state, step, units, 43140) == 'search_f1'


@pytest.fixture
def batch(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    root.mkdir()
    jobs, sent = [], []
    monkeypatch.setattr(queue, 'REPO', tmp_path)
    monkeypatch.setattr(queue, 'papers_run', lambda n, path: (path, [4320, 56160, 56160]))
    monkeypatch.setattr(queue, 'my_jobs', lambda **kwargs: jobs)
    options = [dict(cluster='arc', partition=partition, wall=wall,
                    start=datetime(2026, 12, 18, 9) + timedelta(days=day))
               for day, (partition, wall) in enumerate([('short', '11:59:00'), ('medium', '47:59:00')])]
    monkeypatch.setattr(queue, 'probe', lambda **kwargs: options)

    def submit(cmd, **kwargs):
        assert cmd[0] == 'sbatch'
        if '--test-only' in cmd:
            return 0, 'Job 1 to start at 2026-12-18T10:00:20'
        assert '--parsable' in cmd and '--clusters=arc' in cmd
        name, = [arg.split('=', 1)[1] for arg in cmd if arg.startswith('--job-name=')]
        wall, = [arg.split('=', 1)[1] for arg in cmd if arg.startswith('--time=')]
        assert name == worker_queue.prefix(root) + str(queue.wall_seconds(wall))
        number = len(jobs) + 1
        jobs.append(waiting(root, number, name=name))
        sent.append(wall)
        return 0, f'{number};arc'

    monkeypatch.setattr(queue, 'run', submit)

    def run(n, *args):
        queue.main(['submit', str(n), '--papers-only', '--run', str(root), *args])

    return root, run, jobs, sent


def test_two_batches_on_one_queue(batch, capsys):
    root, run, jobs, sent = batch
    run(1, '--dry-run')
    assert not jobs and not sent and not (root / 'worker_submissions.lock').exists()
    run(1)
    run(2)
    assert sent == ['11:59:00', '47:59:00', '47:59:00']
    assert '2 units remain' in capsys.readouterr().out
    run(1)
    assert sent[-1] == '47:59:00'
    assert '0 units after the waiting workers' in capsys.readouterr().err


def test_waiting_list_changes_during_probe(batch, monkeypatch):
    root, run, jobs, sent = batch
    original = queue.probe

    def probe(**kwargs):
        jobs.append(waiting(root))
        return original(**kwargs)

    monkeypatch.setattr(queue, 'probe', probe)
    with pytest.raises(SystemExit, match='Waiting workers changed'):
        run(1)
    assert not sent


def test_overlapping_submissions_do_not_hold_up_view_claims(batch):
    root, run, jobs, sent = batch
    with resources.worker_submissions(root) as acquired:
        assert acquired
        with pytest.raises(SystemExit, match='Another batch'):
            run(1)
        with resources.view_reservations(root) as ready:
            assert ready
    assert not sent


def test_general_batch_reads_named_reservations_after_locking(batch, monkeypatch):
    root, run, jobs, sent = batch
    original = queue.papers_run

    def check(n, path):
        with resources.worker_submissions(path) as acquired:
            assert not acquired
        return original(n, path)

    monkeypatch.setattr(queue, 'papers_run', check)
    run(1)
    assert sent == ['11:59:00']
