"""Run the Papers claim and completion loop with synthetic tasks and simulated allocations."""
import json
import os

import pytest

from experiments.orchestrate import ledger as base
from experiments.papers import (
    check_numbering, check_reaction, ledger, plan, representation_cache, resources, worker,
)


@pytest.fixture
def allocation(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'environ', {k: v for k, v in os.environ.items()
                                       if not k.startswith(('SLURM_', 'KIRBY_', 'KW_'))})
    monkeypatch.setenv('SLURM_JOB_ID', '101')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setattr(worker.exp_worker, '_DONE', [0])
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 3600)
    monkeypatch.setattr(base, 'queued_view_jobs', lambda: set())
    monkeypatch.setattr(base, 'refresh_live_jobs', lambda **kw: {'arc': {'101'}, 'htc': set()})
    monkeypatch.setattr(base, 'job_alive', lambda *args: False)
    monkeypatch.setattr(worker, 'verify_search', lambda *args: None)
    calls = []
    outcomes = {}

    def run(name, row, step, key, root, **kwargs):
        calls.append((name, step, key))
        if len(calls) > 12:
            pytest.fail('A worker restarted a finished or failed unit')
        status = outcomes.get((name, step, key), outcomes.get(name, 'ok'))
        return dict(status=status, rc=int(status != 'ok'), error='failure' if status != 'ok' else None,
                    log=str(root / 'logs' / f'{name}.log'), seconds=100)

    monkeypatch.setattr(worker.runner, 'run_unit', run)
    current = ledger.PapersLedger(tmp_path / 'papers')
    args = ['--run', str(current.root), '--no-sync', '--stage', 'reps', '--mem-gb', '64']

    def setup(*tasks):
        settings = ledger.default_settings(current.root / 'cache', None)
        rows = plan.build_rows(list(tasks))
        for n, name in enumerate(tasks):
            rows[name]['priority'] = n
        current.init(rows, settings, pointer=False)
        return current, args, calls, outcomes
    return setup


def _unit(current, name):
    current.load()
    assert not current.row(name).get('claim')
    return current.stage_of(current.row(name), 'reps')['units']['reps']


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_named_submissions_cannot_pass_between_queue_listing_and_claim(
        allocation, monkeypatch, device):
    import fcntl

    current, args, calls, _ = allocation('logd')
    monkeypatch.setattr(resources, 'allocation', lambda env: device)
    observed = []

    def check(point):
        with (current.root / 'view_claims.lock').open('a+b') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                observed.append((point, 'held'))
            else:
                observed.append((point, 'free'))

    def listing(force=False):
        if force:
            check('listing')
        return {'arc': {'101'}, 'htc': set()}

    claim = ledger.PapersLedger.claim

    def under_lock(self, *args):
        check('claim')
        return claim(self, *args)

    monkeypatch.setattr(base, 'refresh_live_jobs', listing)
    monkeypatch.setattr(ledger.PapersLedger, 'claim', under_lock)
    monkeypatch.setattr(resources, 'check_view_dependencies', lambda *a: check('load'))
    assert worker.main([*args, '--max-units', '1']) == 0
    assert calls == [('logd', 'reps', 'reps')]
    assert observed == [('listing', 'held'), ('claim', 'held'), ('load', 'free')]


def test_stalled_submission_leaves_searches_available_and_wait_bounded(allocation, monkeypatch):
    from types import SimpleNamespace

    current, args, calls, _ = allocation('logd', 'caco2')
    current.load()
    current.worker_device = 'cpu'
    clock = [0.]
    monkeypatch.setattr(resources, 'time', SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    with resources.view_reservations(current.root, submitting=True) as acquired:
        assert acquired
        with resources.view_claim_window(current, 'reps'):
            assert not current.work_stage(current.row('logd'), 64, 'reps')[1]
            assert clock[0] == base.LIVE_TTL_S
        settings = current.settings()
        settings['open']['search_pruned'] = True
        path = current.root / ledger.SETTINGS_NAME
        new = path.with_suffix('.new')
        new.write_text(json.dumps(settings))
        new.replace(path)
        with resources.view_claim_window(current, None):
            assert not current.work_stage(current.row('logd'), 64, 'reps')[1]
            assert resources.worker_allows(current, current.row('logd'), 'search_pruned', settings, set())
            assert clock[0] == base.LIVE_TTL_S
    with resources.view_claim_window(current, None):
        assert current.work_stage(current.row('logd'), 64, 'reps')[1] == ['reps']
    assert _unit(current, 'logd')['attempts'] == 0


@pytest.mark.parametrize('release, queued', [(True, False), (True, True), (False, False)])
def test_idle_worker_rechecks_named_jobs_after_a_slow_submission(
        allocation, monkeypatch, release, queued):
    from contextlib import ExitStack
    from types import SimpleNamespace

    current, args, calls, _ = allocation('logd')
    now = [0.]
    listed = []
    reservations = set()

    def listing(force=False):
        if force:
            listed.append(now[0])
        return {'arc': {'101'}, 'htc': set()}

    def wait(seconds):
        now[0] += seconds
        if release and now[0] >= 30:
            if queued:
                reservations.add(resources.view_job_name(current.root, 'logd'))
            locks.close()

    monkeypatch.setattr(base, 'refresh_live_jobs', listing)
    monkeypatch.setattr(base, 'queued_view_jobs', lambda: reservations)
    monkeypatch.setattr(resources, 'time', SimpleNamespace(monotonic=lambda: now[0], sleep=wait))
    monkeypatch.setattr(resources, 'check_view_dependencies', lambda *a: None)
    with ExitStack() as locks:
        assert locks.enter_context(resources.view_reservations(current.root, submitting=True))
        assert worker.main([*args, '--max-units', '1']) == 0
    assert listed == [base.LIVE_TTL_S, 30 if release else 3 * base.LIVE_TTL_S]
    expected = release and not queued
    assert calls == ([('logd', 'reps', 'reps')] if expected else [])
    assert _unit(current, 'logd')['attempts'] == int(expected)


@pytest.mark.parametrize('task', ['buchwald_hartwig', 'ginkgo_hic'])
@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_failing_control_leaves_attempts_available_and_other_work_runs(
        allocation, task, device, monkeypatch, capsys):
    current, args, calls, _ = allocation(task, 'logd')
    if device == 'gpu':
        monkeypatch.setattr(resources, 'allocation', lambda env: 'gpu')
    checks = []

    def unavailable(*args):
        checks.append(os.environ.get('KIRBY_PAPERS_GPU'))
        current.load()
        step = current.stage_of(current.row(task), 'reps')
        assert step['units']['reps']['attempts'] == 0
        assert len(checks) == 1
        raise ValueError('missing dependency')

    if task == 'ginkgo_hic':
        monkeypatch.setattr(check_numbering, '_check_worker', unavailable)
    else:
        original = check_reaction.require_for
        monkeypatch.setattr(check_reaction, 'require_for', lambda names, root:
                            unavailable() if 'rxnfp' in names else original(names, root))
    assert worker.main(args) == 1
    assert 'missing dependency' in capsys.readouterr().out
    assert checks == ['1' if device == 'gpu' else None]
    assert calls == [('logd', 'reps', 'reps')]
    assert _unit(current, task)['attempts'] == 0
    assert _unit(current, task)['status'] == 'pending'
    assert _unit(current, 'logd')['status'] == 'ok'


def test_one_failure_does_not_consume_the_next_attempt_in_the_same_worker(allocation):
    current, args, calls, outcomes = allocation('logd', 'caco2')
    outcomes['logd'] = 'failed'
    assert worker.main(args) == 1
    assert [task for task, *_ in calls] == ['logd', 'caco2']
    assert _unit(current, 'logd')['attempts'] == 1
    assert _unit(current, 'logd')['status'] == 'failed'
    assert _unit(current, 'caco2')['status'] == 'ok'
    outcomes.clear()
    assert worker.main(args) == 0
    assert [task for task, *_ in calls] == ['logd', 'caco2', 'logd']
    assert _unit(current, 'logd')['attempts'] == 2
    assert _unit(current, 'logd')['status'] == 'ok'


def test_unrestricted_worker_controls_do_not_count_towards_the_unit_limit(
        allocation, monkeypatch):
    current, args, calls, _ = allocation('ginkgo_hic', 'logd', 'caco2')
    del args[args.index('--stage'):args.index('--stage') + 2]

    def unavailable():
        raise ValueError('missing dependency')

    monkeypatch.setattr(check_numbering, '_check_worker', unavailable)
    assert worker.main([*args, '--max-units', '1']) == 1
    assert calls == [('logd', 'reps', 'reps')]
    for name in ('ginkgo_hic', 'caco2'):
        assert _unit(current, name)['attempts'] == 0


@pytest.mark.parametrize('named,opens', [(False, True), (True, True), (False, False)])
def test_paper3_opening_during_a_fit_returns_generic_workers_to_the_queue(
        allocation, monkeypatch, named, opens):
    current, args, calls, _ = allocation('herg_ic50', 'logd')
    assert 'herg_ic50' not in plan.CHECKPOINT and 'logd' in plan.CHECKPOINT
    assert worker.main(args) == 0
    assert _unit(current, 'logd')['status'] == 'ok'
    calls.clear()
    del args[args.index('--stage'):args.index('--stage') + 2]
    if named:
        args += ['--dataset', 'herg_ic50']
    args += ['--max-units', '2']
    settings = current.settings()
    settings['open']['search_pruned'] = True
    settings['experiments_search'] = 'pruned'
    path = current.root / ledger.SETTINGS_NAME
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(representation_cache, 'check_complete', lambda *args: None)
    run = worker.runner.run_unit

    def finish(*args, **kwargs):
        result = run(*args, **kwargs)
        if opens and len(calls) == 1:
            settings['open']['paper3'] = True
            path.write_text(json.dumps(settings))
        return result

    monkeypatch.setattr(worker.runner, 'run_unit', finish)
    assert worker.main(args) == 0
    second = 'logd' if opens and not named else 'herg_ic50'
    assert [(task, step) for task, step, unit in calls] == [
        ('herg_ic50', 'search_pruned'), (second, 'search_pruned')]
    current.load()
    assert all(row.get('claim') is None for row in current.state['rows'].values())
    for task in ('logd', 'herg_ic50'):
        units = current.stage_of(current.row(task), 'search_pruned')['units']
        assert sum(u['attempts'] for u in units.values()) == sum(name == task for name, *_ in calls)


def test_one_failed_fold_allows_the_same_fold_in_another_search(allocation, monkeypatch):
    current, args, calls, outcomes = allocation('logd')
    assert worker.main(args) == 0
    assert _unit(current, 'logd')['status'] == 'ok'
    calls.clear()
    del args[args.index('--stage'):args.index('--stage') + 2]
    settings = current.settings()
    settings['open'].update(search_pruned=True, search_fast=True)
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    # The runner above records completion without calculating any real views.
    monkeypatch.setattr(representation_cache, 'check_complete', lambda *args: None)
    monkeypatch.setattr(resources, 'check_view_dependencies',
                        lambda *args: pytest.fail('No view build needed'))
    outcomes['logd', 'search_pruned', 'search_f0'] = 'failed'
    assert worker.main(args) == 1
    wanted = {('logd', step, f'search_f{i}') for step in ('search_pruned', 'search_fast')
              for i in range(5)}
    assert len(calls) == len(wanted)
    assert set(calls) == wanted
    current.load()
    for step, status in [('search_pruned', 'failed'), ('search_fast', 'ok')]:
        unit = current.stage_of(current.row('logd'), step)['units']['search_f0']
        assert unit['status'] == status
        assert unit['attempts'] == 1


@pytest.mark.parametrize('remaining, expected', [(1, 1), (120, 1), (130, 2)])
def test_another_build_uses_elapsed_seconds_on_the_same_worker_only(
        allocation, remaining, expected, monkeypatch):
    current, args, calls, _ = allocation('logd', 'caco2')
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: remaining if calls else 3600)
    assert worker.main(args) == 0
    assert len(calls) == expected
    assert _unit(current, 'logd')['seconds'] == 100
    assert _unit(current, 'caco2')['attempts'] == expected - 1
    if expected == 1:
        monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 3600)
        assert worker.main(args) == 0
        assert _unit(current, 'caco2')['status'] == 'ok'
        assert _unit(current, 'caco2')['attempts'] == 1


def test_failed_build_time_still_matters_near_the_wall(allocation, monkeypatch):
    current, args, calls, outcomes = allocation('logd', 'caco2')
    outcomes['logd'] = 'failed'
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 1 if calls else 3600)
    assert worker.main(args) == 1
    assert calls == [('logd', 'reps', 'reps')]
    assert _unit(current, 'caco2')['attempts'] == 0


def test_missing_wall_query_preserves_the_previous_deadline(allocation, monkeypatch):
    from types import SimpleNamespace

    current, args, calls, _ = allocation('logd', 'caco2')
    # A 100-second build and 200 seconds of other work leave exactly
    # the 120-second requirement when the next wall query fails.
    monkeypatch.setattr(ledger, 'time', SimpleNamespace(monotonic=lambda: 300 if calls else 0))
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: None if calls else 420)
    assert worker.main(args) == 0
    assert calls == [('logd', 'reps', 'reps')]
    assert _unit(current, 'caco2')['attempts'] == 0


def test_untimed_build_cannot_use_an_attempt_inside_setup_allowance(allocation, monkeypatch):
    from experiments.papers.worker_queue import SETUP_SECONDS

    current, args, calls, _ = allocation('logd')
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: SETUP_SECONDS)
    assert worker.main(args) == 0
    assert calls == [] and _unit(current, 'logd')['attempts'] == 0
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 3600)
    assert worker.main(args) == 0
    assert calls == [('logd', 'reps', 'reps')]
    assert _unit(current, 'logd')['attempts'] == 1


def test_array_worker_takes_no_attempt_when_time_left_is_unknown(allocation, monkeypatch, capsys):
    from slurm_scripts import papers_install

    current, args, calls, _ = allocation('logd')
    monkeypatch.setenv('SLURM_ARRAY_JOB_ID', '91')
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '3')
    monkeypatch.setattr(papers_install, 'head', lambda repo: 'b' * 40)
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: None)
    assert worker.main(args) == 0
    assert not calls
    assert _unit(current, 'logd')['attempts'] == 0
    assert 'remaining time' in capsys.readouterr().out


def test_array_worker_keeps_conflicting_log_and_leaves_work_available(allocation, monkeypatch, capsys):
    from experiments.papers import cache_history
    from slurm_scripts import papers_install

    current, args, calls, _ = allocation('logd')
    monkeypatch.setenv('SLURM_ARRAY_JOB_ID', '91')
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '3')
    monkeypatch.setattr(papers_install, 'head', lambda repo: 'b' * 40)
    path = cache_history.array_log(current.root, 'arc', '101')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('Keep this record')
    assert worker.main(args) == 1
    assert path.read_text() == 'Keep this record'
    assert not calls
    assert _unit(current, 'logd')['attempts'] == 0
    assert 'Keep the existing launch log' in capsys.readouterr().out
