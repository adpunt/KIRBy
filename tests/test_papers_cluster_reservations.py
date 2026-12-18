"""Reservation checks with synthetic Slurm responses and no worker processes."""
from types import SimpleNamespace

import pytest

from experiments.orchestrate import ledger as base
from experiments.papers import ledger, plan, representation_cache as views, resources


ARC = 'CLUSTER: arc\nJOBID STATE NAME\n10 RUNNING kp\n'
HTC = 'CLUSTER: htc\nJOBID STATE NAME\n'


@pytest.fixture
def worker(monkeypatch, tmp_path):
    run = ledger.PapersLedger(tmp_path / 'papers')
    run.init(plan.build_rows(['logd']), ledger.default_settings(run.root / 'cache', None),
             pointer=False)
    run.load()
    run.worker_device = 'cpu'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run.root))
    monkeypatch.setenv('SLURM_JOB_ID', '10')
    monkeypatch.delenv('KIRBY_VIEW_REQUEST', raising=False)
    monkeypatch.setattr(base, '_LIVE', dict(t=0, queried=None, jobs=None))
    monkeypatch.setattr(base, '_ALIVE_CACHE', {})
    calls = []
    replies = []

    def query(cmd, **kwargs):
        assert cmd[0] == 'squeue'
        calls.append(cmd)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, warning = reply if isinstance(reply, tuple) else (reply or '', '')
        return SimpleNamespace(returncode=int(reply is None), stdout=text, stderr=warning)

    monkeypatch.setattr(base.subprocess, 'run', query)
    return run, calls, replies


@pytest.mark.parametrize('listing', [
    ARC, ARC + HTC + '35 PENDING\n', '10 RUNNING kp\n', '',
    (ARC + HTC, 'squeue: error: cannot contact htc')])
def test_incomplete_listing_blocks_generic_builds_only(worker, listing, monkeypatch):
    run, calls, replies = worker
    replies.append(listing)
    base.refresh_live_jobs(force=True)
    assert len(calls) == 1 and '-h' not in calls[0]
    assert base.queued_view_jobs() is None
    row = run.row('logd')
    assert resources.worker_allows(run, row, 'search_pruned', run.settings(), None)
    for flag in ('worker_smoke', 'paper3_smoke'):
        assert resources.worker_allows(run, row, 'reps', dict(run.settings(), **{flag: True}), None)
    with run.locked():
        assert run.claim('arc:10', 'host', mem_gb=64) is None
        assert run.stage_of(run.row('logd'), 'reps')['units']['reps']['attempts'] == 0
        key = views.first_build_request(run.root, run.settings(), 'logd')
        monkeypatch.setenv('KIRBY_VIEW_REQUEST', key)
        assert run.claim('arc:10', 'host', 'logd', 64, 'reps', 'reps') == 'logd'
    assert len(calls) == 1


def test_single_cluster_fallback_keeps_liveness_and_cannot_clear_reservations(worker):
    run, calls, replies = worker
    name = resources.view_job_name(run.root, 'logd')
    replies.extend([ARC + HTC + f'35 PENDING {name}\n', None, ARC, ARC + HTC])
    base.refresh_live_jobs(force=True)
    assert base.queued_view_jobs() == {name}
    assert base.refresh_live_jobs(force=True) == {'arc': {'10'}}
    assert '-M' in calls[1] and '-M' not in calls[2]
    assert base.job_alive('arc:10')
    assert base.queued_view_jobs() is None
    assert not run.work_stage(run.row('logd'), 64, 'reps')[1]
    assert base.refresh_live_jobs(force=True) == {'arc': {'10'}, 'htc': set()}
    assert base.queued_view_jobs() == set()
    assert run.work_stage(run.row('logd'), 64, 'reps')[1] == ['reps']
    assert len(calls) == 4


def test_all_listed_names_are_reserved_without_changing_worker_liveness(worker):
    run, calls, replies = worker
    name = resources.view_job_name(run.root, 'logd')
    replies.append(ARC + HTC + f'35 REQUEUE_HOLD {name}\n')
    assert base.refresh_live_jobs(force=True) == {'arc': {'10'}, 'htc': set()}
    assert base.queued_view_jobs() == {name}
    assert not run.work_stage(run.row('logd'), 64, 'reps')[1]
    assert len(calls) == 1


@pytest.mark.parametrize('failure', [[None, None], [base.subprocess.TimeoutExpired('squeue', 120)]])
def test_failed_listing_uses_heartbeats_without_repeated_queries(worker, failure):
    run, calls, replies = worker
    replies.extend(failure)
    assert base.refresh_live_jobs(force=True) is None
    assert base.queued_view_jobs() is None
    for job in ('htc:51', 'arc:22'):
        assert base.job_alive(job, base.now())
    assert not run.work_stage(run.row('logd'), 64, 'reps')[1]
    assert len(calls) == len(failure)
    replies.append(ARC + HTC)
    assert base.refresh_live_jobs(force=True) == {'arc': {'10'}, 'htc': set()}
    assert base.queued_view_jobs() == set()


def test_shared_ledger_keeps_its_original_lookup(worker, monkeypatch):
    _, calls, replies = worker
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    replies.extend([None, None, ARC + HTC])
    assert base.refresh_live_jobs(force=True) is None
    assert base.refresh_live_jobs() == {'arc': {'10'}, 'htc': set()}
    assert len(calls) == 3 and all('-h' in cmd for cmd in calls)
