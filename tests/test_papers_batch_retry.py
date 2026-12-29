"""Retry one timed-out isolated search. All scheduler calls are synthetic."""
import json
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_papers_batch_smoke import _queue, change, root, smoke, write  # noqa: F401
from experiments.papers import ledger, representation_cache, search_inputs
from experiments.papers.search_inputs import resume_hold
from see_every_kind import verify_cached, worker_call as REAL_CALL


TIMEOUT = 'Timed check ended after 600 seconds'
SEARCH = ('logd', 'search_pruned', 'search_f0')


def _edit(run, **fields):
    path = run / 'ledger.json'
    state = json.loads(path.read_text())
    stages = state['rows']['logd']['stages']
    stage = next(s for s in stages if s['name'] == 'search_pruned')
    stage['status'] = 'running'
    stage['started'] = '2026-12-17T02:00:00'
    stage['units']['search_f0'].update(fields)
    write(path, state)


@pytest.fixture
def timed_out(root, monkeypatch):
    # Restore the actual view and search checks stubbed by the shared fixture.
    monkeypatch.setattr(search_inputs, 'resume_hold', resume_hold)
    monkeypatch.setattr(smoke.checks, 'verify_cached', verify_cached)
    change(root, finished='reps')
    reps = smoke.runner.log_path(root, 'logd', 'reps', 'reps')
    reps.parent.mkdir(exist_ok=True)
    n = len(representation_cache.required_views('logd'))
    reps.write_text(f'=== summary\n  logd  {n}/{n}  COMPLETE\n')
    change(root, reps=dict(attempts=1, log=str(reps)))
    log = smoke.runner.log_path(root, *SEARCH)
    log.write_text('=== 2026-12-17 02:00:00 python -u search_unit.py logd --fold 0 --n-folds 5\n'
                   f'\n{TIMEOUT}\n')
    _edit(root, status='failed', attempts=1, rc=124, seconds=600, job='arc:123',
          host='arc-c001', started='2026-12-17T02:00:00', ended='2026-12-17T02:10:00',
          heartbeat='2026-12-17T02:05:00', log=str(log), error=TIMEOUT)
    return root


def _retry(run, monkeypatch, **options):
    queue, args, calls = _queue(run, monkeypatch, **options)
    for flag, value in [('--step', SEARCH[1]), ('--unit', SEARCH[2]), ('--timeout', '900')]:
        args[args.index(flag) + 1] = value
    return queue, [*args, '--retry-timeout'], calls


def test_preview_and_submission_bind_one_failed_attempt(timed_out, monkeypatch):
    queue, args, calls = _retry(timed_out, monkeypatch)
    saved = [timed_out / 'ledger.json', timed_out / ledger.SETTINGS_NAME,
             smoke.runner.log_path(timed_out, *SEARCH)]
    before = [path.read_bytes() for path in saved]
    with pytest.raises(SystemExit):
        queue.main(args[:-1])
    assert not calls
    queue.main(args)
    assert len(calls) == 1 and calls[0][1] == '--test-only'
    preview = calls[0]
    assert preview[-7].endswith('/papers_smoke.sh')
    assert preview[-6:-1] == [str(timed_out), *SEARCH, '900']
    assert re.fullmatch(r'--retry-timeout=[0-9a-f]{64}', preview[-1])
    queue.main([*args, '--submit'])
    assert [cmd[1] for cmd in calls] == ['--test-only', '--test-only', '--parsable']
    assert preview == calls[1] and preview[2:] == calls[2][2:]
    assert [path.read_bytes() for path in saved] == before


@pytest.mark.parametrize('case', [
    'error', 'exit', 'other_log', 'missing_log', 'wrong_seconds', 'older_timeout',
    'exhausted', 'running', 'unverified_views', 'settings', 'unrecorded_work',
])
def test_retry_requires_the_original_timeout_and_search(timed_out, monkeypatch, case):
    log = smoke.runner.log_path(timed_out, *SEARCH)
    settings = ledger.read_settings(timed_out)
    if case == 'error':
        _edit(timed_out, error='Child exited with code 124')
    elif case == 'exit':
        log.write_text('Child exited with code 124\n')
    elif case == 'other_log':
        other = smoke.runner.log_path(timed_out, 'logd', 'search_pruned', 'search_f1')
        other.write_bytes(log.read_bytes())
        _edit(timed_out, log=str(other))
    elif case == 'missing_log':
        log.rename(log.with_suffix('.previous'))
    elif case == 'wrong_seconds':
        log.write_text(log.read_text().replace('600 seconds', '60 seconds'))
    elif case == 'older_timeout':
        log.write_text(log.read_text() + '=== next attempt\nChild exited with code 124\n')
    elif case == 'exhausted':
        _edit(timed_out, attempts=2)
    elif case == 'running':
        _edit(timed_out, status='running')
    elif case == 'unverified_views':
        smoke.runner.log_path(timed_out, 'logd', 'reps', 'reps').write_text('logd MISSING\n')
    elif case == 'settings':
        settings['searches']['pruned']['pruning'] = None
        write(timed_out / ledger.SETTINGS_NAME, settings)
    elif case == 'unrecorded_work':
        db, _ = search_inputs._paths(settings, 'logd', 'pruned', 0)
        db.parent.mkdir(exist_ok=True, parents=True)
        db.touch()
    queue, args, calls = _retry(timed_out, monkeypatch)
    with pytest.raises(SystemExit):
        queue.main([*args, '--submit'])
    assert not calls


@pytest.mark.parametrize('case', ['queued', 'claimed', 'replaced', 'new_inputs', 'changed_inputs'])
def test_probe_cannot_authorize_another_retry(timed_out, monkeypatch, case):
    if case in ('new_inputs', 'changed_inputs'):
        from _papers_search_fixture import write_scores
        settings = ledger.read_settings(timed_out)
    if case == 'changed_inputs':
        write_scores(timed_out, 'logd', 'pruned', 0)
        _, marker = search_inputs._paths(settings, 'logd', 'pruned', 0)

    def during_probe():
        if case == 'claimed':
            change(timed_out, claim={'job': 'arc:456'})
        elif case == 'replaced':
            _edit(timed_out, job='arc:456')
        elif case == 'new_inputs':
            write_scores(timed_out, 'logd', 'pruned', 0)
            assert not resume_hold(settings, 'logd', 'pruned', 0)
        elif case == 'changed_inputs':
            record = json.loads(marker.read_text())
            record['labels_sha256'] = 'e' * 64
            write(marker, record)
            assert not resume_hold(settings, 'logd', 'pruned', 0)

    queue, args, calls = _retry(timed_out, monkeypatch, pending=case == 'queued',
                                before_submit=during_probe)
    with pytest.raises(SystemExit) as error:
        queue.main([*args, '--submit'])
    if case == 'queued':
        assert 'Already queued' in str(error.value)
    assert len(calls) == 1 and calls[0][1] == '--test-only'


def test_allocation_rejects_a_replaced_timeout(timed_out, monkeypatch):
    queue, args, calls = _retry(timed_out, monkeypatch)
    queue.main(args)
    dispatch = calls[0][-6:]
    monkeypatch.setenv('SLURM_JOB_ID', '456')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(timed_out))
    monkeypatch.setattr(smoke, 'remaining_wall_s', lambda: 3600)
    checked = []
    def dispatch_worker(args, *, expected_retry):
        assert expected_retry == dispatch[-1].split('=')[1]
        assert '--retry-timeout' in args
        checked.append(args)
        return 0

    monkeypatch.setattr(smoke.checks, 'main', dispatch_worker)
    assert smoke.main(dispatch) == 0
    _edit(timed_out, job='arc:789')
    with pytest.raises(SystemExit):
        smoke.main(dispatch)
    assert len(checked) == 1


def test_interactive_and_batch_retry_reach_one_worker(timed_out, monkeypatch):
    from types import SimpleNamespace
    import subprocess

    queue, args, calls = _retry(timed_out, monkeypatch)
    queue.main(args)
    dispatch = calls[0][-6:]
    seen = []

    def launch(command, **kwargs):
        assert kwargs['env']['KIRBY_PAPERS_RUN'] == str(timed_out)
        assert command[-2:] == ['--expected-smoke-retry', dispatch[-1].split('=')[1]]
        assert command[3:-2] == ['--run', str(timed_out), '--dataset', 'logd',
                                 '--stage', 'search_pruned', '--unit', 'search_f0',
                                 '--no-sync', '--max-units', '1', '--unit-timeout', '900.0']
        seen.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setenv('SLURM_JOB_ID', '456')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    monkeypatch.setattr(smoke, 'remaining_wall_s', lambda: 3600)
    monkeypatch.setattr(smoke.checks, 'worker_call', REAL_CALL)
    monkeypatch.setattr(subprocess, 'run', launch)
    assert smoke.main(dispatch) == 1
    assert len(seen) == 1


@pytest.mark.parametrize('change_at_start', [None, 'claim', 'job', 'log', 'settings', 'reset', 'inputs'])
def test_only_the_original_failed_attempt_can_start(timed_out, monkeypatch, change_at_start):
    from experiments.orchestrate import ledger as base
    from experiments.papers import worker
    import os

    monkeypatch.setattr(os, 'environ', {k: v for k, v in os.environ.items()
                                       if not k.startswith(('SLURM_', 'KIRBY_', 'KW_'))})
    monkeypatch.setenv('SLURM_JOB_ID', '456')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setattr(worker.exp_worker, '_DONE', [0])
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 3600)
    monkeypatch.setattr(base, 'queued_view_jobs', lambda: set())
    monkeypatch.setattr(base, 'refresh_live_jobs', lambda **kw: {'arc': {'456'}, 'htc': set()})
    monkeypatch.setattr(base, 'job_alive', lambda *args: False)
    monkeypatch.setattr(worker, 'verify_search', lambda *args: None)
    current = ledger.PapersLedger(timed_out)
    checked = []
    log_path = smoke.runner.log_path(timed_out, *SEARCH)

    def run(name, row, step, key, root, **kwargs):
        checked.append((name, step, key))
        assert (name, step, key) == SEARCH
        assert log_path.read_text().endswith(TIMEOUT + '\n')
        # The worker got the time left from Slurm, with no end time in the shell.
        import time
        before = time.time()
        _, env, _ = kwargs['command_builder'](name, row, step, key, root)
        assert int(before) < int(env['KIRBY_PAPERS_TIMEOUT_AT']) <= int(time.time() + 3600)
        assert 'SLURM_JOB_END_TIME' not in env
        return dict(status='ok', rc=0, error=None, log=str(log_path), seconds=750)

    monkeypatch.setattr(worker.runner, 'run_unit', run)
    _, token = smoke.prepare(timed_out, *SEARCH, 900, 64, retry_timeout=True)
    original = worker.exp_worker.work_row

    def after_claim(*args):
        # The row is held but start_unit has not spent an attempt yet.
        if change_at_start == 'claim':
            change(timed_out, claim={'job': 'arc:505'})
        elif change_at_start == 'job':
            _edit(timed_out, job='arc:789')
        elif change_at_start == 'log':
            log_path.write_text('changed evidence\n' + TIMEOUT + '\n')
        elif change_at_start == 'settings':
            settings = ledger.read_settings(timed_out)
            settings['notes'].append('changed after submission')
            write(timed_out / ledger.SETTINGS_NAME, settings)
        elif change_at_start == 'reset':
            _edit(timed_out, status='pending', attempts=0, job=None, started=None, ended=None,
                  rc=None, error=None, log=None)
        elif change_at_start == 'inputs':
            from _papers_search_fixture import write_scores
            write_scores(timed_out, 'logd', 'pruned', 0)
        return original(*args)

    monkeypatch.setattr(worker.exp_worker, 'work_row', after_claim)
    args = ['--run', str(timed_out), '--dataset', 'logd', '--stage', 'search_pruned',
            '--unit', 'search_f0', '--max-units', '1', '--unit-timeout', '900',
            '--no-sync', '--mem-gb', '64', '--expected-smoke-retry', token]
    if change_at_start:
        with pytest.raises(ValueError, match='attempt|claim|timeout'):
            worker.main(args)
        assert not checked
    else:
        assert worker.main(args) == 0
        assert checked == [SEARCH]
    current.load()
    row = current.row('logd')
    assert row['claim'] == ({'job': 'arc:505'} if change_at_start == 'claim' else None)
    units = current.stage_of(row, 'search_pruned')['units']
    assert units['search_f0']['attempts'] == (0 if change_at_start == 'reset' else 1 if change_at_start else 2)
    assert all(unit['attempts'] == 0 for key, unit in units.items() if key != 'search_f0')


@pytest.mark.parametrize('timed_out', [False, True])
def test_runner_distinguishes_program_exit_124_from_worker_timeout(tmp_path, monkeypatch, timed_out):
    import os

    runner = smoke.runner
    monkeypatch.delenv('KW_RUNNER_CMD', raising=False)
    program = 'import time; time.sleep(10)' if timed_out else 'raise SystemExit(124)'

    def build(*args):
        return [sys.executable, '-c', program], dict(os.environ), None

    result = runner.run_unit('logd', {'kind': 'dataset'}, 'search_pruned', 'search_f0', tmp_path,
                             timeout_s=.15 if timed_out else 5, command_builder=build)
    assert result['rc'] == 124 and result['status'] == 'failed'
    if timed_out:
        assert result['kind'] == 'timeout'
        assert result['error'] == 'Timed check ended after 0.15 seconds'
        smoke.smoke_retry.timeout_log(tmp_path, *SEARCH, result)
    else:
        assert result['kind'] == 'failed'
        assert result['error'].startswith('Program exited with code 124')
        with pytest.raises(ValueError):
            smoke.smoke_retry.timeout_log(tmp_path, *SEARCH, result)


@pytest.mark.parametrize('extra,allowed', [
    ([], True),
    (['--retry-timeout=' + 'a' * 64], True),
    (['--retry-timeout'], False),
    (['--retry-timeout=' + 'g' * 64], False),
    (['--retry-timeout=' + 'a' * 64, 'another'], False),
])
def test_batch_script_forwards_only_the_requested_check(tmp_path, extra, allowed):
    import os
    import subprocess

    # This setup belongs to the test. The script cannot run an actual worker.
    (tmp_path / 'setup.sh').write_text('export PATH="$PWD:$PATH"\n')
    fake = tmp_path / 'python'
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > received\n')
    fake.chmod(0o700)
    script = Path(smoke.__file__).with_suffix('.sh')
    args = [str(tmp_path), *SEARCH, '900', *extra]
    env = dict(PATH=os.environ['PATH'], KIRBY_REPO=str(tmp_path), SLURM_JOB_ID='456')
    result = subprocess.run(['bash', str(script), *args], cwd=tmp_path, env=env,
                            text=True, capture_output=True)
    received = tmp_path / 'received'
    assert result.returncode == (0 if allowed else 2), result.stderr
    if allowed:
        assert received.read_text().splitlines() == ['-u', 'tests/slurm_scripts/papers_smoke.py', *args]
    else:
        assert not received.exists()


def test_report_latest_exception_after_long_budget_warning(tmp_path):
    log = tmp_path / 'fold3.log'
    message = 'TypeError: pruning_revisions() takes 2 positional arguments but 3 were given'
    log.write_text('=== 2026-12-26 00:00:00 earlier\nValueError: old failure\n'
                   '=== 2026-12-26 01:00:00 current\n'
                   'warning: error in fit ' + 'x' * 900 + '\n'
                   'Traceback (most recent call last):\n  report()\n' + message + '\n')
    assert smoke.runner._error_text(None, {}, 'search_f3', 0, log) == message
    with log.open('a') as stream:
        stream.write('=== 2026-12-26 02:00:00 retry\njob ended\n')
    assert smoke.runner._error_text(None, {}, 'search_f3', 0, log) == 'job ended'


@pytest.mark.parametrize('papers', [True, False])
def test_timed_worker_child_knows_its_own_deadline_only_for_papers(tmp_path, monkeypatch, papers):
    import os
    import time
    from experiments import _checkpoint

    monkeypatch.delenv('KW_RUNNER_CMD', raising=False)
    env = dict(os.environ)
    env.pop('KIRBY_PAPERS_TIMEOUT_AT', None)
    env.pop('KIRBY_PAPERS_RUN', None)
    if papers:
        env['KIRBY_PAPERS_RUN'] = str(tmp_path)
    command = [sys.executable, '-B', '-c',
               "import os; print(os.environ.get('KIRBY_PAPERS_TIMEOUT_AT', 'absent'))"]
    start = time.time()
    report = smoke.runner.run_unit('herg_ki', {}, 'search_pruned', 'search_f3', tmp_path, timeout_s=10,
                                   command_builder=lambda *_: (command, env, None))
    assert report['rc'] == 0 and 'KIRBY_PAPERS_TIMEOUT_AT' not in env
    value = Path(report['log']).read_text().splitlines()[-1]
    if papers:
        assert int(start + 10) <= int(value) <= int(time.time() + 10)
        monkeypatch.setenv('KIRBY_PAPERS_TIMEOUT_AT', value)
        assert 'KIRBY_PAPERS_TIMEOUT_AT' not in _checkpoint.env_identity()
    else:
        assert value == 'absent'


@pytest.mark.parametrize('timeout', [None, 20, 120])
def test_worker_keeps_the_earliest_end_time_for_saving(tmp_path, monkeypatch, timeout):
    import os
    import time
    from experiments.papers import worker

    monkeypatch.delenv('KW_RUNNER_CMD', raising=False)
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    monkeypatch.delenv('KIRBY_PAPERS_TIMEOUT_AT', raising=False)
    current = ledger.PapersLedger(tmp_path)
    assert current.job_end_time() is None
    start = time.time()
    current.set_remaining_wall(60)
    assert current.set_remaining_wall(None)  # a later time check failed
    env = dict(os.environ, KIRBY_PAPERS_RUN=str(tmp_path))
    command = [sys.executable, '-B', '-c',
               "import os; print(os.environ['KIRBY_PAPERS_TIMEOUT_AT'])"]
    monkeypatch.setattr(worker, 'command_for', lambda *a, **kw: (command, env, None))

    def build(*args):
        return worker.prepared_command(*args, job_end=current.job_end_time)

    report = smoke.runner.run_unit('herg_ki', {}, 'search_pruned', 'search_f1', tmp_path,
                                   timeout_s=timeout, command_builder=build)
    assert report['rc'] == 0 and 'KIRBY_PAPERS_TIMEOUT_AT' not in env
    value = int(Path(report['log']).read_text().splitlines()[-1])
    seconds = min(timeout or 60, 60)
    assert int(start + seconds) <= value <= int(time.time() + seconds)
    assert 'KIRBY_PAPERS_TIMEOUT_AT' not in os.environ
