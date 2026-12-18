"""Synthetic Slurm listings and claims. No scheduler or worker processes."""
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.orchestrate import ledger


def stamp(seconds):
    return datetime.fromtimestamp(seconds).isoformat(timespec='seconds')


@pytest.fixture
def queue(monkeypatch):
    clock = SimpleNamespace(now=1_797_552_000.75, calls=0,
                            listing='CLUSTER: arc\n10 RUNNING\nCLUSTER: htc\n11 RUNNING\n')

    def query(command, **kwargs):
        assert command[0] == 'squeue'
        clock.calls += 1
        clock.now += 4
        return SimpleNamespace(returncode=0, stdout=clock.listing)

    monkeypatch.setattr(ledger, 'time', SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(ledger, '_LIVE', dict(t=0, queried=None, jobs=None))
    monkeypatch.setattr(ledger, '_ALIVE_CACHE', {})
    monkeypatch.setattr(ledger.subprocess, 'run', query)
    monkeypatch.setattr(ledger, '_pid_alive_here', lambda host, pid: None)
    return clock


@pytest.mark.parametrize('cluster', ['arc', 'htc', 'slurm'])
@pytest.mark.parametrize('offset', [0, 2, 5])
def test_listing_cannot_reclaim_a_newer_worker(queue, tmp_path, cluster, offset):
    start = queue.now
    job = f'{cluster}:12:other:45'
    ledger.refresh_live_jobs(force=True)
    # The same job may have been checked with an older heartbeat.
    assert not ledger.job_alive(job, stamp(start - 1))
    queue.now += 2
    beat = stamp(start + offset)
    run = ledger.Ledger(tmp_path)
    stage = ledger.plan._stage('reps', ['reps'])
    run.state = dict(rows={'task': dict(stages=[stage], claim=dict(job=job, heartbeat=beat))})
    unit = stage['units']['reps']
    unit.update(status='running', attempts=1, job=job, heartbeat=beat)

    assert not run.unit_runnable(unit)
    assert not run.start_unit('task', 'reps', 'reps', 'arc:10:here:22', 'here')
    assert unit['job'] == job and unit['attempts'] == 1
    assert queue.calls == 1

    # A later listing can confirm the job ended without a six-hour wait.
    queue.now += ledger.LIVE_TTL_S + 1
    assert run.unit_runnable(unit)
    assert run.start_unit('task', 'reps', 'reps', 'arc:10:here:22', 'here')
    assert unit['attempts'] == 2 and queue.calls == 2


def test_later_listing_sees_the_new_worker_and_then_its_departure(queue):
    ledger.refresh_live_jobs(force=True)
    beat = stamp(queue.now)
    assert ledger.job_alive('htc:12', beat)
    queue.now += 1
    queue.listing += '12 RUNNING\n'
    ledger.refresh_live_jobs(force=True)
    assert ledger.job_alive('htc:12', beat)
    assert not ledger.job_alive('arc:12', beat)
    queue.listing = 'CLUSTER: arc\nCLUSTER: htc\n'
    ledger.refresh_live_jobs(force=True)
    assert not ledger.job_alive('htc:12', beat)
    assert queue.calls == 3


def test_older_claims_and_missing_cluster_keep_existing_rules(queue):
    queue.listing = 'CLUSTER: arc\n10 RUNNING\n'
    old = stamp(queue.now - ledger.HEARTBEAT_STALE_S - 1)
    recent = stamp(queue.now - 1)
    assert ledger.job_alive('arc:10', old)
    for beat in (None, 'invalid', old, recent):
        assert not ledger.job_alive('arc:11', beat)
    assert ledger.job_alive('htc:11', recent)
    assert not ledger.job_alive('htc:11', old)
    assert queue.calls == 1
