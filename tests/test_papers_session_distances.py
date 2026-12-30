"""Keep interactive distance experiments within production eligibility and attempt limits."""
import json
from pathlib import Path
import time

import pytest

from experiments.orchestrate import ledger as base
from experiments.papers import audit, ledger, plan, representation_cache, session_distances as app, worker
from slurm_scripts import papers_interactive as sessions

TASK = 'herg_ki'
OTHER = 'arc:456:other:7'


def entry(current, step, key):
    return current.stage_of(current.row(TASK), step)['units'][key]


@pytest.fixture
def production(tmp_path, monkeypatch):
    root = tmp_path / 'production'
    shared = tmp_path / 'shared'
    shared.mkdir()
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    settings = ledger.default_settings(root / 'cache', shared)
    settings['experiments_search'] = 'pruned'
    settings['open']['search_pruned'] = True
    settings['early_experiments'] = {'paper2': ['c04'], 'paper3': ['s01']}
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([TASK]), settings, pointer=False)
    with current.locked():
        current.stage_of(current.row(TASK), 'reps')['status'] = 'done'
        entry(current, 'reps', 'reps').update(status='ok', attempts=1, rc=0)

    for name in ('CUDA_VISIBLE_DEVICES', 'KIRBY_DNN_DEVICE', 'KIRBY_PAPERS_RUN',
                 'KIRBY_VIEW_REQUEST', 'KW_RUNNER_CMD', 'KIRBY_PAPERS_GPU'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '8')
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '65536')
    monkeypatch.setenv('SLURM_JOB_END_TIME', str(int(time.time()) + 14000))
    monkeypatch.setattr(sessions, 'allocation', lambda source: None)
    monkeypatch.setattr(sessions.early, 'remaining_wall_s', lambda: 14000)
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 14000)
    monkeypatch.setattr(base, 'refresh_live_jobs', lambda *args, **kw: {'arc': {'123', '456'}})
    monkeypatch.setattr(base, 'job_alive', lambda *args: True)
    monkeypatch.setattr(worker.exp_worker, '_DONE', [0])
    monkeypatch.setattr(representation_cache, 'check_complete', lambda *a: None)
    yield current
    assert not ledger.CURRENT_PAPERS_FILE.exists()


def invoke(current, action='start', *args):
    return worker.main(['--run', str(current.root), '--interactive-distances', action, *args])


def change_settings(current, **changes):
    settings = current.settings()
    settings.update(changes)
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))


@pytest.fixture
def calls(production, monkeypatch):
    seen = []

    def examples(root, selected, repo):
        assert root == production.root
        assert set(selected) <= {'c04', 's01'}
        seen.append(('review', tuple(selected)))
        return '4' * 40

    def run(name, row, step, key, root, *, heartbeat, timeout_s, command_builder):
        assert name == TASK and root == production.root
        assert (step, key) in [('paper2', 'c04'), ('paper3', 's01')]
        assert timeout_s is None
        assert heartbeat()
        production.load()
        item = entry(production, step, key)
        assert (item['status'], item['attempts'], item['job']) == ('running', 1, base.this_job())
        path = plan.result_file(root, step, name, key)
        assert not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"result_status":"ok"}')
        seen.append(('start', key))
        return dict(status='ok', seconds=1.5, rc=0, error=None, log=item['log'])

    monkeypatch.setattr(app, 'verified_inputs', examples)
    monkeypatch.setattr(worker.runner, 'run_unit', run)
    monkeypatch.setattr(ledger.PapersLedger, 'read_result',
                        lambda self, path, *args, **kw: json.loads(Path(path).read_text()))
    monkeypatch.setattr(audit, '_compare_early',
                        lambda current, name, key, result: seen.append(('audit', key)))
    return seen


def test_preview_and_closed_do_not_write(production, calls, capsys):
    before = production.path.read_bytes()
    assert invoke(production, 'preview') == 0
    text = capsys.readouterr().out
    for key in ('C04', 'S01'):
        assert f'{key} | 1 fresh' in text
    change_settings(production, early_experiments={})
    assert invoke(production) == 0
    assert 'closed' in capsys.readouterr().out
    assert not calls
    assert production.path.read_bytes() == before


def test_only_one_new_calculation_per_invocation(production, calls, capsys):
    previous = (production.root / ledger.SETTINGS_NAME).read_bytes()
    before = entry(production, 'search_pruned', 'search_f0').copy()
    for step, key in [('paper2', 'c04'), ('paper3', 's01')]:
        assert invoke(production) == 0
        assert f'Verified {TASK} {key.upper()}' in capsys.readouterr().out
        assert calls == [('review', ('c04', 's01')), ('start', key), ('audit', key)]
        calls.clear()
        production.load()
        assert entry(production, step, key)['status'] == 'ok'
        assert entry(production, 'search_pruned', 'search_f0') == before
    assert invoke(production) == 0
    assert not calls
    assert (production.root / ledger.SETTINGS_NAME).read_bytes() == previous


def test_missing_views_hold_the_experiments(production, monkeypatch, calls):
    def missing(*args):
        raise ValueError('missing view')

    monkeypatch.setattr(representation_cache, 'check_complete', missing)
    before = production.path.read_bytes()
    assert invoke(production) == 0
    assert not calls
    assert production.path.read_bytes() == before


@pytest.mark.parametrize('status', ['pending', 'failed', 'running', 'ok', 'skipped'])
def test_no_attempt_started_on_earlier_work(production, calls, status):
    with production.locked():
        entry(production, 'paper2', 'c04').update(status=status, attempts=1)
        entry(production, 'paper3', 's01')['previous_failures'] = [{'status': 'failed'}]
    before = production.path.read_bytes()
    assert invoke(production) == 0
    assert not calls
    assert production.path.read_bytes() == before


@pytest.mark.parametrize('option', [
    ('--stage', 'paper2'), ('--dataset', TASK), ('--max-units', '1'),
    ('--unit-timeout', '5'), ('--unit', 'c01'), ('--mem-gb', '128'),
    ('--no-sync',), ('--dry-run',), ('--sleep', '1'), ('--require-paper3-smoke',)])
def test_cannot_combine_with_another_worker_request(production, calls, option):
    before = production.path.read_bytes()
    with pytest.raises(SystemExit):
        invoke(production, 'start', *option)
    assert not calls and production.path.read_bytes() == before


def test_never_displace_claims_even_at_retry_limit(production, calls):
    with production.locked():
        row = production.row(TASK)
        row['claim'] = {'job': OTHER, 'host': 'other', 'heartbeat': 1}
        entry(production, 'search_pruned', 'search_f0').update(
            status='running', job=OTHER, attempts=base.MAX_ATTEMPTS_STALE, heartbeat=1)
        before = entry(production, 'search_pruned', 'search_f0').copy()
    assert invoke(production) == 0
    production.load()
    assert production.row(TASK)['claim']['job'] == OTHER
    assert entry(production, 'search_pruned', 'search_f0') == before
    assert ('start', 'c04') in calls


def test_batch_worker_wins_during_review(production, calls, monkeypatch):
    def review(root, selected, repo):
        with production.locked():
            assert production.start_unit(TASK, 'paper2', 'c04', OTHER, 'other')
        return '4' * 40

    monkeypatch.setattr(app, 'verified_inputs', review)
    assert invoke(production) == 0
    assert calls == [('start', 's01'), ('audit', 's01')]
    production.load()
    assert entry(production, 'paper2', 'c04')['job'] == OTHER
    assert entry(production, 'paper2', 'c04')['attempts'] == 1


def test_batch_worker_wins_after_choice(production, calls, monkeypatch):
    previous = worker.exp_worker.work_row

    def compete(current, name, job, host, mem, request):
        if request.experiment == 'c04':
            with production.locked():
                assert production.start_unit(TASK, 'paper2', 'c04', OTHER, 'other')
        return previous(current, name, job, host, mem, request)

    monkeypatch.setattr(worker.exp_worker, 'work_row', compete)
    assert invoke(production) == 0
    assert calls == [('review', ('c04', 's01')), ('start', 's01'), ('audit', 's01')]
    production.load()
    assert entry(production, 'paper2', 'c04')['job'] == OTHER
    assert entry(production, 'paper2', 'c04')['attempts'] == 1


def test_other_session_has_reserved_c04(production, calls):
    with sessions.reservation(production.root, f'{TASK}_c04') as reserved:
        assert reserved
        assert invoke(production) == 0
    assert ('start', 's01') in calls and ('start', 'c04') not in calls
    assert invoke(production) == 0
    assert ('start', 'c04') in calls


def test_saved_file_and_broken_link_survive(production, calls):
    path = plan.result_file(production.root, 'paper2', TASK, 'c04')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('previous')
    other = plan.result_file(production.root, 'paper3', TASK, 's01')
    other.parent.mkdir(parents=True, exist_ok=True)
    other.symlink_to(other.with_name('elsewhere'))
    assert invoke(production) == 0
    assert path.read_text() == 'previous' and other.is_symlink()
    assert not calls


def test_skip_pending_when_allocated_too_little_memory(production, calls, monkeypatch):
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '64000')
    with pytest.raises(SystemExit):
        invoke(production)
    assert not calls


def test_verified_allocation_survives_missing_memory_variables(production, calls, monkeypatch, capsys):
    monkeypatch.delenv('SLURM_MEM_PER_NODE')
    monkeypatch.delenv('SLURM_MEM_PER_CPU', raising=False)
    monkeypatch.setattr(sessions, 'allocation', lambda source: 64.0)
    assert invoke(production) == 0
    assert ('start', 'c04') in calls or ('start', 's01') in calls
    assert '  mem 64.0 GB  ' in capsys.readouterr().out


def test_ordinary_interactive_worker_checks_memory_before_claim(production, monkeypatch, capsys):
    from experiments import dataset_policy
    from experiments.papers import arc_allocation

    monkeypatch.delenv('SLURM_MEM_PER_NODE')
    monkeypatch.delenv('SLURM_MEM_PER_CPU', raising=False)
    monkeypatch.setenv('KIRBY_JOB_MEMORY_GB', '128')
    seen = []

    def lookup(args, **kwargs):
        assert args[:4] == ['squeue', '-h', '-j', '123']
        seen.append('queue')
        return '123|interactive|RUNNING|1|65536M|' + worker.socket.gethostname()

    def claim(current, job, host, dataset, mem_gb, step, key):
        seen.append(('claim', mem_gb, dataset_policy.job_memory_gb(),
                     worker.runner.common_env(current.root)['KIRBY_JOB_MEMORY_GB']))

    monkeypatch.setattr(arc_allocation.subprocess, 'check_output', lookup)
    monkeypatch.setattr(ledger.PapersLedger, 'claim', claim)
    worker.main(['--run', str(production.root), '--no-sync', '--stage', 'search_pruned', '--max-units', '1'])
    assert seen == ['queue', ('claim', 64, 64, '64.0')]
    assert '  mem 64.0 GB  ' in capsys.readouterr().out


def test_cannot_confirm_job_memory_before_claim(production, monkeypatch):
    from experiments.papers import arc_allocation

    monkeypatch.delenv('SLURM_MEM_PER_NODE')
    monkeypatch.delenv('SLURM_MEM_PER_CPU', raising=False)
    before = production.path.read_bytes()

    def reject(*args, **kwargs):
        raise OSError('Scheduler unavailable')

    monkeypatch.setattr(arc_allocation.subprocess, 'check_output', reject)
    with pytest.raises(SystemExit, match='allocation 123.*No work claimed'):
        worker.main(['--run', str(production.root), '--max-units', '1', '--no-sync'])
    assert production.path.read_bytes() == before


@pytest.mark.parametrize('variables,requested,dry,expected', [
    ({'SLURM_MEM_PER_NODE': '32768'}, None, False, 32),
    ({'SLURM_MEM_PER_CPU': '2048'}, None, False, 16),
    ({}, 64, False, 64),
    ({}, None, True, None),
    ({'SLURM_JOB_PARTITION': 'medium'}, None, False, None),
    ({'SLURM_CLUSTER_NAME': 'htc'}, None, False, None),
    ({'SLURM_JOB_ID': ''}, None, False, None),
])
def test_only_query_for_missing_interactive_arc_memory(production, monkeypatch, variables,
                                                       requested, dry, expected):
    from types import SimpleNamespace
    from experiments.papers import arc_allocation

    monkeypatch.delenv('SLURM_MEM_PER_NODE')
    monkeypatch.delenv('SLURM_MEM_PER_CPU', raising=False)
    for key, value in variables.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(arc_allocation, 'interactive_memory_mb', lambda job: pytest.fail('Unexpected query'))
    assert worker._memory_gb(SimpleNamespace(mem_gb=requested, dry_run=dry)) == expected


@pytest.mark.parametrize('at_check', ['first', 'second', 'claim'])
def test_time_must_remain_through_start(production, calls, monkeypatch, at_check):
    if at_check == 'claim':
        monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 20)
        assert invoke(production) == 0
    else:
        values = iter([14000, 20] if at_check == 'second' else [20])
        monkeypatch.setattr(sessions.early, 'remaining_wall_s', lambda: next(values))
        with pytest.raises(SystemExit):
            invoke(production)
    assert not any(action == 'start' for action, _ in calls)


def test_failed_attempt_stops_the_session(production, calls, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError('cannot calculate the requested distances')

    monkeypatch.setattr(worker.runner, 'run_unit', fail)
    assert invoke(production) == 1
    production.load()
    assert entry(production, 'paper2', 'c04')['status'] == 'failed'
    assert entry(production, 'paper2', 'c04')['attempts'] == 1
    assert entry(production, 'paper3', 's01')['attempts'] == 0


def test_changes_during_review_stop_claims(production, calls, monkeypatch):
    def change(*args):
        change_settings(production, early_experiments={'paper3': ['s01']})

    monkeypatch.setattr(app, 'verified_inputs', change)
    with pytest.raises(SystemExit):
        invoke(production)
    assert not calls


def test_only_requested_experiment_can_start(production, calls):
    change_settings(production, early_experiments={'paper3': ['s01']})
    assert invoke(production) == 0
    assert calls == [('review', ('s01',)), ('start', 's01'), ('audit', 's01')]
    assert invoke(production) == 0
    assert ('start', 'c04') not in calls


def test_never_ignore_failed_check(production, monkeypatch):
    def error(*args):
        raise ValueError('verification failed')

    monkeypatch.setattr(app, 'verified_inputs', error)
    before = production.path.read_bytes()
    with pytest.raises(SystemExit):
        invoke(production)
    assert production.path.read_bytes() == before


def test_interactive_job_version_found_by_live_report(production, calls, tmp_path):
    assert invoke(production) == 0
    job = base.this_job()
    logs = tmp_path / 'checkout/logs/papers_workers'
    assert app.cache_history._revision(logs, production.root, TASK, job, {}) == '4' * 40
    # A second calculation in the same session must use the same revision.
    app.record_launch(production.root, job, '4' * 40)
    with pytest.raises(ValueError, match='earlier job record'):
        app.record_launch(production.root, job, '5' * 40)
    assert app.cache_history._revision(logs, production.root, TASK, job, {}) == '4' * 40


def test_refuse_two_workers_using_one_allocation(production, calls):
    before = production.path.read_bytes()
    with sessions.reservation(production.root, 'interactive_123') as reserved:
        assert reserved
        assert invoke(production) == 0
    assert not calls and before == production.path.read_bytes()


def test_cannot_start_from_unreviewed_checkout(production, monkeypatch):
    from slurm_scripts import papers_install, papers_tonight
    before = production.path.read_bytes()
    monkeypatch.setattr(papers_tonight, '_worker_code', lambda *a: True)
    monkeypatch.setattr(papers_install, 'head', lambda where: '4' * 40)
    called = []

    def wrong_branch(repo, root, revision):
        called.append((root, revision))
        raise ValueError('private checkout')

    monkeypatch.setattr(papers_install, 'verify', wrong_branch)
    with pytest.raises(SystemExit):
        invoke(production)
    assert called == [(production.root, '4' * 40)]
    assert before == production.path.read_bytes()


def test_never_replace_a_linked_directory(production, calls, tmp_path):
    path = plan.result_file(production.root, 'paper2', TASK, 'c04')
    target = tmp_path / 'separate'
    target.mkdir()
    path.parent.parent.mkdir(parents=True, exist_ok=True)
    path.parent.symlink_to(target, target_is_directory=True)
    assert invoke(production) == 0
    assert path.parent.is_symlink() and not list(target.iterdir())
    assert ('start', 's01') in calls and ('start', 'c04') not in calls


def test_earlier_job_header_must_be_preserved(production, calls):
    path = app.cache_history.interactive_log(production.root, 'arc', '123')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('unrelated worker')
    before = production.path.read_bytes()
    with pytest.raises(SystemExit):
        invoke(production)
    assert path.read_text() == 'unrelated worker'
    assert before == production.path.read_bytes()


@pytest.fixture
def checked_examples(production, monkeypatch):
    from slurm_scripts import papers_first_experiments as first

    change_settings(production, early_experiments={})
    monkeypatch.setattr(first.paper_start, '_tasks', lambda current, paper: [TASK])
    monkeypatch.setattr(first.checks, 'prepare', lambda root, existing: root)
    saved = dict(distance_metric='manhattan',
                 methods={'deeplift': {'similarity': {'distance_metric': 'manhattan'}}})
    monkeypatch.setattr(first.checks, 'checked_examples',
                        lambda root, private, selected: {key: saved if key == 'c04' else {} for key in selected})
    monkeypatch.setattr(first.report, '_worker_code', lambda repo, root: True)
    monkeypatch.setattr(first.papers_install, 'verify', lambda *args: 0)
    monkeypatch.setattr(first.papers_install, 'head', lambda *_: '1' * 40)
    monkeypatch.setattr(first.queue, 'my_jobs', lambda strict: [])
    monkeypatch.setattr(first.job_status, '_read', lambda *args, **kwargs: {})
    return first


def test_open_verified_pair_and_reuse_same_plan(production, calls, checked_examples, capsys):
    """Use the settings writer and job checks that the two sessions depend on."""
    before = production.settings(False)
    path = production.root / ledger.SETTINGS_NAME
    original = path.read_bytes()
    state = production.path.read_bytes()
    selected = ['c04', 's01']
    checked_examples.open_checked(production.root, selected)
    assert path.read_bytes() == original
    checked_examples.open_checked(production.root, selected, apply=True)
    saved = path.read_bytes()
    expected = dict(before, early_experiments={'paper2': ['c04'], 'paper3': ['s01']})
    assert json.loads(saved) == expected
    checked_examples.open_checked(production.root, selected, apply=True)
    assert 'already open' in capsys.readouterr().out
    assert path.read_bytes() == saved
    assert production.path.read_bytes() == state
    for _ in range(3):
        assert invoke(production) == 0
    assert [k for action, k in calls if action == 'start'] == selected
    assert [k for action, k in calls if action == 'audit'] == selected
    assert path.read_bytes() == saved


def test_do_not_open_during_unidentified_job(production, checked_examples, monkeypatch):
    first = checked_examples
    name = first.worker_queue.prefix(production.root) + '172800'
    job = dict(name=name, cluster='arc', id='99', state='R')
    monkeypatch.setattr(first.queue, 'my_jobs', lambda strict: [job])
    path = production.root / ledger.SETTINGS_NAME
    before = path.read_bytes()
    with pytest.raises(ValueError, match='installed code and active jobs'):
        first.open_checked(production.root, ['c04', 's01'], apply=True)
    assert before == path.read_bytes()
