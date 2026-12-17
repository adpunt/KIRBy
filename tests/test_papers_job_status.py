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
    assert list(jobs.timeout_retries(state)) == [('logd', 'search_pruned', 'search_f0')]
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
