"""Only synthetic ledger claims and mocked queue and accounting output."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import job_status as jobs


START = '2026-12-16T10:00:00'
END = '2026-12-16T14:00:00'


def snapshot(*tokens):
    units = {f'search_f{i}': dict(status='running', job=token, attempts=i + 1,
                                 started='2026-12-16T11:00:00', log=f'logs/f{i}.log')
             for i, token in enumerate(tokens)}
    units['finished'] = dict(status='ok', job='arc:900:node:1')
    return dict(rows={'logd': dict(stages=[dict(name='search_pruned', units=units)])})


def fake_slurm(monkeypatch, replies):
    calls = []

    def run(args, **kwargs):
        assert not kwargs.get('shell') and kwargs['timeout'] > 0
        cluster, ids, user = args[-3:]
        assert user.startswith('--user=') and '900' not in ids
        key = args[0], cluster, ids
        calls.append(key)
        reply = replies[key]
        if isinstance(reply, Exception):
            raise reply
        return subprocess.CompletedProcess(args, int(reply is None), reply, 'private error')

    monkeypatch.setattr(jobs.subprocess, 'run', run)
    return calls


def test_separate_clusters_shared_allocation_and_final_states(monkeypatch, capsys):
    state = snapshot('arc:11:a:1', 'arc:11:a:2', 'htc:11:b:3', 'htc:12:b:4')
    state['rows']['logd']['stages'].append(dict(name='search_full', units={
        'search_f1': dict(status='running', attempts=4, job='htc:11:b:5',
                          started=START, log='logs/full.log')}))
    original = deepcopy(state)
    calls = fake_slurm(monkeypatch, {
        ('squeue', '--clusters=arc', '--jobs=11'): f'11|RUNNING|long|{START}\n',
        ('squeue', '--clusters=htc', '--jobs=11,12'): '',
        ('sacct', '--clusters=htc', '--jobs=11,12'): (
            f'11|OUT_OF_MEMORY|short|{START}|{END}\n'
            f'12|TIMEOUT|medium|{START}|{END}\n'
            f'12.batch|FAILED|medium|{START}|{END}\n'
            f'9999|FAILED|unrelated|{START}|{END}\n')})
    assert jobs.report(state) == 1
    output = capsys.readouterr().out
    assert 'search_pruned | arc | 2 | 0 | 0 | 0 | 0' in output
    assert 'search_pruned | htc | 0 | 1 | 1 | 0 | 1' in output
    assert 'search_full | htc | 0 | 0 | 1 | 0 | 1' in output
    assert 'OUT_OF_MEMORY' in output and 'logs/full.log' in output
    assert 'htc:12:b:4 | timeout | TIMEOUT | 4 of 4 attempts exhausted | log logs/f3.log' in output
    assert 'log logs/f3.log | 10800 seconds from unit start to job end' in output
    assert 'log logs/full.log | 14400 seconds from unit start to job end' in output
    assert 'unrelated' not in output and '.batch' not in output
    assert state == original and len(calls) == 3


@pytest.mark.parametrize('accounting', [
    None, '', 'lost', FileNotFoundError(), subprocess.TimeoutExpired('sacct', 30),
    f'22|RUNNING|long|{START}|Unknown',
    f'22|TIMEOUT|long|{END}|2026-12-17T10:00:00',
    f'22|COMPLETED|long|{START}|{START}',
    f'22|FAILED|long|{START}|{END}\n22|TIMEOUT|long|{START}|{END}',
])
def test_absence_is_not_a_final_state(monkeypatch, capsys, accounting):
    fake_slurm(monkeypatch, {('squeue', '--clusters=arc', '--jobs=22'): '',
                              ('sacct', '--clusters=arc', '--jobs=22'): accounting})
    assert jobs.report(snapshot('arc:22:a:1')) == 1
    output = capsys.readouterr().out
    assert 'search_pruned | arc | 0 | 0 | 0 | 1 | 0' in output
    assert 'private error' not in output


def test_matching_final_record_when_queue_query_fails(monkeypatch, capsys):
    fake_slurm(monkeypatch, {('squeue', '--clusters=htc', '--jobs=3'): None,
                              ('sacct', '--clusters=htc', '--jobs=3'):
                              f'3|CANCELLED by 789|short|{START}|{END}'})
    assert jobs.report(snapshot('htc:3:h:1')) == 1
    output = capsys.readouterr().out
    assert 'other final | CANCELLED' in output and '789' not in output


def test_only_a_matching_timeout_with_attempts_left_can_help_the_queue(monkeypatch):
    state = snapshot('htc:11', 'htc:12', 'htc:13', 'htc:14', 'arc:15')
    state['rows']['logd']['stages'][0]['units']['search_f4']['attempts'] = 1
    original = deepcopy(state)
    fake_slurm(monkeypatch, {
        ('squeue', '--clusters=arc', '--jobs=15'): f'15|RUNNING|long|{START}',
        ('squeue', '--clusters=htc', '--jobs=11,12,13,14'): '',
        ('sacct', '--clusters=htc', '--jobs=11,12,13,14'): (
            f'11|TIMEOUT|long|{START}|{END}\n'
            f'12|TIMEOUT|long|{END}|2026-12-17T18:00:00\n'
            f'13|OUT_OF_MEMORY|long|{START}|{END}\n'
            f'14|TIMEOUT|long|{START}|{END}')})
    elapsed = {}
    assert list(jobs.timeout_retries(state, elapsed=elapsed)) == [('logd', 'search_pruned', 'search_f0')]
    assert elapsed == {('logd', 'search_pruned', 'search_f0'): 10800}
    assert state == original


def test_only_active_allocations(monkeypatch, capsys):
    fake_slurm(monkeypatch, {('squeue', '--clusters=arc', '--jobs=22'):
                              f'CLUSTER: arc\n22|RUNNING|short|{START}'})
    assert jobs.report(snapshot('arc:22:a:1')) == 0
    assert 'arc short' in capsys.readouterr().out


def test_no_slurm_for_unknown_clusters_or_local_workers(monkeypatch, capsys):
    calls = fake_slurm(monkeypatch, {})
    assert jobs.report(snapshot()) == 0
    assert jobs.report(snapshot('local:host:42', 'slurm:15:h:2', None, 'arc:12,13:h:4')) == 1
    assert not calls
    assert 'unconfirmed' in capsys.readouterr().out


@pytest.fixture
def claims(tmp_path, monkeypatch):
    from experiments.papers import ledger, plan

    monkeypatch.delenv('KIRBY_VIEW_REQUEST', raising=False)
    monkeypatch.setattr(ledger.L_mod, 'queued_view_jobs', lambda: set())
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *args: False)
    current = ledger.PapersLedger(tmp_path / 'new')
    rows = plan.build_rows(['caco2', 'logd'])
    rows['caco2']['priority'], rows['logd']['priority'] = 1, 2
    step = current.stage_of(rows['caco2'], 'reps')
    step['status'] = 'running'
    step['units']['reps'].update(status='running', job='htc:11:node:17', attempts=1,
                                 started=START, heartbeat=START)
    current.init(rows, ledger.default_settings(current.root / 'cache', None), pointer=False)
    current.worker_device = 'cpu'
    return current


def check_missing(current, monkeypatch, state):
    calls = fake_slurm(monkeypatch, {
        ('squeue', '--clusters=htc', '--jobs=11'): '',
        ('sacct', '--clusters=htc', '--jobs=11'): (
            f'11|{state}|long|{START}|{END}' if state else None)})
    current.check_ended_workers({'arc': {'22'}, 'htc': set()})
    assert len(calls) == 2
    monkeypatch.setattr(jobs, '_read', lambda *a, **k: pytest.fail('lookup under lock'))


def saved_view(current):
    return current.stage_of(current.row('caco2'), 'reps')['units']['reps']


@pytest.mark.parametrize('end', ['OUT_OF_MEMORY', 'COMPLETED', 'FAILED', 'CANCELLED', None])
def test_worker_skips_non_timeouts_and_keeps_next_task(claims, monkeypatch, end):
    check_missing(claims, monkeypatch, end)
    before = saved_view(claims).copy()
    with claims.locked():
        assert claims.claim('arc:22', 'host', mem_gb=64) == 'logd'
        assert claims.claim('arc:22', 'host', 'caco2', 64, 'reps', 'reps') is None
        assert not claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')
        assert saved_view(claims) == before


@pytest.mark.parametrize('hours,alternative,expected', [
    (1, True, 'logd'), (5, True, 'caco2'), (1, False, 'caco2'),
])
def test_short_job_prefers_other_work_before_a_long_timeout(claims, monkeypatch, hours,
                                                          alternative, expected):
    # The confirmed Caco-2 attempt ran for four hours.
    check_missing(claims, monkeypatch, 'TIMEOUT')
    claims.set_remaining_wall(hours * 3600)
    with claims.locked():
        if not alternative:
            claims.state['rows'].pop('logd')
        assert claims.claim('arc:22', 'host', mem_gb=64) == expected
        assert claims.work_stage(claims.row(expected), 64)[1] == ['reps']
        assert saved_view(claims)['attempts'] == 1
        assert claims.start_unit(expected, 'reps', 'reps', 'arc:22', 'host')
        assert saved_view(claims)['attempts'] == (1 if expected == 'logd' else 2)


def test_timeout_history_uses_confirmed_job_elapsed_once_after_reload(claims, monkeypatch, capsys):
    check_missing(claims, monkeypatch, 'TIMEOUT')
    with claims.locked():
        assert claims.claim('arc:22', 'host', mem_gb=64) == 'caco2'
        assert claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')
        assert not claims.start_unit('caco2', 'reps', 'reps', 'arc:23', 'host')
    with claims.locked():
        current = saved_view(claims)
        assert current['seconds'] is None
        earlier, = current['previous_failures']
        assert (earlier['job'], earlier['attempts'], earlier['status'], earlier['seconds']) == (
            'htc:11:node:17', 1, 'timeout', 4 * 3600)
        checked = [('arc', 'reps', 'caco2', 'reps', current, 'active')]
        before = deepcopy(claims.state)
        jobs.retry_history(claims.state, checked, details=True)
        assert claims.state == before
        text = capsys.readouterr().out
        assert 'attempt 1 | htc:11:node:17 | timeout | 14400 seconds' in text
        assert '1 confirmed active' in text and '1 reached the time limit' in text
        claims.finish_unit('caco2', 'reps', 'reps', 'ok', rc=0, seconds=520)
    with claims.locked():
        assert saved_view(claims)['seconds'] == 520
        assert saved_view(claims)['previous_failures'] == [earlier]
        jobs.retry_history(claims.state, [])
        output = capsys.readouterr().out
        assert '1 recorded complete' in output and '0 confirmed active' in output
        assert 'htc:11:node:17' not in output


def test_failed_retry_clears_old_seconds_and_records_previous_error(claims):
    with claims.locked():
        current = saved_view(claims)
        current.update(status='failed', error='all fits failed', seconds=23, rc=1, ended=END,
                       log='caco2.log')
        original = deepcopy(current)
        assert claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')
        assert current['previous_failures'] == [original]
        assert current['seconds'] is None and current['error'] is None and current['rc'] is None
        claims.finish_unit('caco2', 'reps', 'reps', 'failed', rc=1, error='again', seconds=3)
        unchanged = deepcopy(current)
        assert not claims.start_unit('caco2', 'reps', 'reps', 'arc:23', 'host')
        assert current == unchanged and current['attempts'] == 2


def test_retry_history_does_not_duplicate_private_build_or_infer_older_jobs(claims, capsys):
    from experiments.papers import retry_failed_views

    with claims.locked():
        current = saved_view(claims)
        current.update(status='failed', attempts=2, error='saved sample order differs', rc=1)
        retry_failed_views._pending(claims, 'caco2')
        previous = deepcopy(current['previous_failures'])
        jobs.retry_history(claims.state, [])
        text = capsys.readouterr().out
        assert '1 pending' in text and '1 without details' in text
        assert claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')
        assert current['previous_failures'] == previous
        jobs.retry_history(claims.state, [], details=True)
        text = capsys.readouterr().out
        assert '1 to check' in text and '0 confirmed active' in text
        assert 'attempt 2 | htc:11:node:17 | failed | saved sample order differs' in text
        assert '1 without details' in text and 'attempt 1 |' not in text


def test_old_unconfirmed_claim_does_not_acquire_timeout_evidence(claims):
    with claims.locked():
        current = saved_view(claims)
        original = deepcopy(current)
        assert not claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')
        assert current == original
        claims.worker_device = None
        current['seconds'] = 17
        assert claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')
        saved, = current['previous_failures']
        assert saved['status'] == 'interrupted' and saved['seconds'] is None


def test_timeout_retry_preserves_attempts_and_cannot_be_taken_twice(claims, monkeypatch):
    check_missing(claims, monkeypatch, 'TIMEOUT')
    with claims.locked():
        assert claims.claim('arc:22', 'host', mem_gb=64) == 'caco2'
    with claims.locked():
        assert claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')
        assert not claims.start_unit('caco2', 'reps', 'reps', 'arc:23', 'host')
        assert saved_view(claims)['attempts'] == 2


@pytest.mark.parametrize('change', [
    {'attempts': 2}, {'job': 'arc:11:node:17'}, {'started': END}, {'heartbeat': END}])
def test_worker_rechecks_claim_after_accounting(claims, monkeypatch, change):
    check_missing(claims, monkeypatch, 'TIMEOUT')
    with claims.locked():
        saved_view(claims).update(change)
    with claims.locked():
        assert claims.claim('arc:22', 'host', mem_gb=64) == 'logd'
        assert not claims.start_unit('caco2', 'reps', 'reps', 'arc:22', 'host')


@pytest.mark.parametrize('end,expected', [(None, 'running'), ('TIMEOUT', 'failed'),
                                         ('OUT_OF_MEMORY', 'failed')])
def test_worker_confirms_end_before_marking_exhausted(claims, monkeypatch, end, expected):
    with claims.locked():
        saved_view(claims)['attempts'] = 4
    check_missing(claims, monkeypatch, end)
    with claims.locked():
        assert claims.claim('arc:22', 'host', mem_gb=64) == 'logd'
        assert saved_view(claims)['status'] == expected
        assert saved_view(claims)['attempts'] == 4


def test_listing_active_jobs_or_first_build_needs_no_accounting(claims, monkeypatch):
    calls = fake_slurm(monkeypatch, {})
    claims.check_ended_workers({'arc': set(), 'htc': {'11'}})
    assert not claims.unit_runnable(saved_view(claims))
    monkeypatch.setenv('KIRBY_VIEW_REQUEST', 'first')
    claims.check_ended_workers(None)
    assert not calls
