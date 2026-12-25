"""A QM9 view build has one writer. All prediction tasks still have their own checks."""
import pytest

from _papers_search_fixture import write_views
from experiments.orchestrate import ledger as base
from experiments.papers import ledger, plan, representation_cache as views, resources
from slurm_scripts import papers_views, queue_ledgers


TASKS = ('qm9', 'qm9_mu', 'qm9_alpha')


@pytest.fixture
def current(tmp_path, monkeypatch):
    monkeypatch.delenv('KIRBY_VIEW_REQUEST', raising=False)
    monkeypatch.delenv('KIRBY_PAPERS_GPU', raising=False)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **kw: pytest.fail('Unexpected Slurm call'))
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda strict: [])
    monkeypatch.setattr(base, 'queued_view_jobs', lambda: set())
    monkeypatch.setattr(base, 'job_alive', lambda job, *a: job == 'arc:1')
    root = tmp_path.resolve() / 'papers'
    settings = ledger.default_settings(root / 'cache', None)
    (root / 'cache/rep_cache').mkdir(parents=True)
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    rows = plan.build_rows(TASKS)
    for task, priority in zip(TASKS, (3, 1, 2)):
        rows[task]['priority'] = priority
    run = ledger.PapersLedger(root)
    run.init(rows, settings, pointer=False)
    run.load()
    return run


@pytest.fixture
def returned(current):
    settings = current.settings()
    with current.locked():
        current.state['rows'].update(plan.build_rows(['herg']))
        for task in (*TASKS, 'herg'):
            work = current.stage_of(current.row(task), 'reps')['units']['reps']
            work.update(attempts=2, previous_failures=[{'status': 'failed', 'attempts': 2}])
            resources.order_check_path(settings, task).write_bytes(resources.retry_build_record(task))
    return current


def test_pending_rebuilds_share_files_and_keep_previous_attempts(returned, capsys):
    from slurm_scripts import papers_tonight

    root = returned.root
    settings = returned.settings()
    files = [root / 'ledger.json', root / 'RUN_SETTINGS.json',
             *(resources.order_check_path(settings, task) for task in (*TASKS, 'herg'))]
    before = [path.read_bytes() for path in files]
    queue_ledgers.main(['status', '--run', str(root)])
    output = capsys.readouterr().out
    assert 'reps | 0 | 0 | 0 | 0 | 4 | 2' in output
    assert 'Rebuild | herg, qm9_mu | 2 previous attempts each | ready for ARC' in output
    assert ('Rebuild | qm9, qm9_alpha | 2 previous attempts each | '
            'waiting for shared qm9 views, qm9_mu is ready to build them') in output
    assert 'returned to pending 2' in output

    papers_tonight.report(root, summary=True)
    brief = capsys.readouterr().out

    def lines(report):
        return [line for line in report.splitlines() if line.startswith('Rebuild |')]

    assert lines(brief) == lines(output)
    assert [path.read_bytes() for path in files] == before

    resources.order_check_path(settings, 'herg').write_bytes(b'changed')
    papers_tonight.report(root, summary=True)
    output = capsys.readouterr().out
    assert 'Rebuild | herg | 2 previous attempts | Cannot verify the rebuild request for herg' in output
    assert '.herg.checking-order' in output and '--record' not in output
    assert 'Rebuild | qm9_mu | 2 previous attempts | ready for ARC' in output
    assert 'returned to pending 1' in output


def test_general_workers_start_both_pending_rebuilds_without_racing(returned, monkeypatch):
    jobs = set()
    monkeypatch.setattr(base, 'job_alive', lambda job, *args: job in jobs)
    current = returned
    current.worker_device = 'cpu'
    for i, expected in enumerate(('qm9_mu', 'herg', None)):
        job = f'arc:{i+1}:node:40'
        monkeypatch.setattr(base, 'this_job', lambda: job)
        with current.locked():
            current.set_remaining_wall(12 * 3600)
            assert current.claim(job, 'node', mem_gb=64) == expected
            if expected:
                jobs.add(job)
                assert current.work_stage(current.row(expected), 64)[1] == ['reps']
                assert current.start_unit(expected, 'reps', 'reps', job, 'node')

    current.load()
    for task in (*TASKS, 'herg'):
        work = current.stage_of(current.row(task), 'reps')['units']['reps']
        assert work['previous_failures'] == [{'status': 'failed', 'attempts': 2}]
        started = task in ('qm9_mu', 'herg')
        assert work['attempts'] == 2 + int(started)
        assert work['status'] == ('running' if started else 'pending')


def test_rebuild_report_distinguishes_claims_and_reservations(current, capsys, monkeypatch):
    from slurm_scripts import papers_tonight

    with current.locked():
        for task in TASKS:
            current.stage_of(current.row(task), 'reps')['units']['reps']['attempts'] = 1
        current.row('qm9_mu')['claim'] = {'job': 'arc:11:c1:42'}
    jobs = [dict(cluster='arc', id='11', name='job', state='R')]
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda strict: jobs)
    papers_tonight.report(current.root, summary=True)
    output = capsys.readouterr().out
    assert 'Rebuild | qm9_mu | 1 previous attempt | already claimed by arc:11:c1:42' in output
    assert 'waiting for shared qm9 views, check the existing claim for qm9_mu' in output
    assert 'returned to pending 0' in output
    with current.locked():
        current.row('qm9_mu')['claim'] = None
    jobs[:] = [dict(cluster='htc', id='12', name=resources.view_job_name(current.root, 'qm9'), state='PD')]
    papers_tonight.report(current.root, summary=True)
    output = capsys.readouterr().out
    assert 'Rebuild | qm9 | 1 previous attempt | already has a job for this build' in output
    assert 'waiting for shared qm9 views, job reserved for qm9' in output
    assert 'returned to pending 0' in output


def test_open_input_choices_do_not_consume_attempts(current, monkeypatch):
    monkeypatch.setattr(views, 'HERG_EXPLICIT_HYDROGENS', None)
    for task in TASKS:
        marker = resources.order_check_path(current.settings(), task)
        marker.write_bytes(b'unverified')
        row = current.row(task)
        step = current.stage_of(row, 'reps')
        assert not current.runnable_units(row, step, 64)
        assert step['units']['reps']['attempts'] == 0
        reason = resources.order_check_hold(current.settings(), task)
        assert 'Cannot verify the rebuild request' in reason and '--record' not in reason
        marker.write_bytes(resources.qm9_build_record(task))
        assert resources.order_check_hold(current.settings(), task) is None
    assert 'hydrogen' in resources.order_check_hold(current.settings(), 'herg')
    for task in ('herg_ki', 'herg_ic50', 'logd'):
        assert resources.order_check_hold(current.settings(), task) is None


def test_shared_qm9_views_keep_task_and_fold_specific_searches(current):
    from experiments.papers import search_inputs, worker

    assert {views.folder_name(task) for task in TASKS} == {'qm9'}
    settings = current.settings()
    databases, inputs, checks = set(), set(), set()
    for task in TASKS:
        row = current.row(task)
        for search in ('pruned', 'fast'):
            step = f'search_{search}'
            units = current.stage_of(row, step)['units']
            assert set(units) == {f'search_f{i}' for i in range(5)}
            for fold in range(5):
                argv, _, _ = worker.command_for(task, row, step, f'search_f{fold}', current.root,
                                                verify_only=True)
                assert argv[-5:] == [task, '--fold', str(fold), '--n-folds', '5']
                database, record = search_inputs._paths(settings, task, search, fold)
                assert database not in databases and record not in inputs
                databases.add(database)
                inputs.add(record)
        full = current.stage_of(row, 'full_check')['units']
        assert set(full) == set(plan.full_check_units(task, 5)) and full
        for key in full:
            path = plan.result_file(current.root, 'full_check', task, key)
            assert path and path not in checks
            checks.add(path)
        excluded = current.stage_of(row, 'search_reps_excluded')['units']
        assert len(excluded) == (5 if task in plan.PRETRAINING_DATASETS else 0)
    assert len(databases) == len(inputs) == 30


@pytest.mark.parametrize('gpu', [False, True])
def test_first_build_by_priority_reserves_the_shared_folder(current, monkeypatch, capsys, gpu):
    root = current.root
    name = resources.view_job_name
    jobs = [{'name': name(root.parent / 'earlier', 'qm9')}]
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda strict: jobs)
    assert len({name(root, task) for task in TASKS}) == len(TASKS)
    (task, _), = papers_views._requests(queue_ledgers, root, 1, gpu=gpu)
    assert task == 'qm9_mu'
    with pytest.raises(ValueError, match='1 first builds available'):
        papers_views._requests(queue_ledgers, root, 2, gpu=gpu)
    jobs.append({'name': name(root, 'qm9_alpha')})
    with pytest.raises(ValueError, match='0 first builds available'):
        papers_views._requests(queue_ledgers, root, 1, gpu=gpu)
    papers_views.report(queue_ledgers, root, jobs)
    out = capsys.readouterr().out
    assert '0 available on ARC CPU | 1 already queued' in out
    assert '2 prediction tasks waiting for shared views' in out


@pytest.mark.parametrize('gpu', [False, True])
def test_waiting_arc_worker_already_covers_the_only_shared_build(current, monkeypatch, capsys, gpu):
    from experiments.papers import worker_queue

    jobs = [dict(name=worker_queue.prefix(current.root) + '3600',
                 id='11', cluster='arc', state='PD', reason='Priority')]
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda strict: jobs)
    with pytest.raises(ValueError, match='0 first builds available'):
        papers_views._requests(queue_ledgers, current.root, 1, gpu=gpu)
    papers_views.report(queue_ledgers, current.root, jobs)
    out = capsys.readouterr().out
    assert '0 available on ARC CPU' in out and '0 of the available builds' in out
    assert '1 first builds needed by waiting ARC workers' in out
    assert '2 prediction tasks waiting for shared views' in out


def test_generic_workers_respect_a_named_build_across_devices(current, monkeypatch):
    reserved = resources.view_job_name(current.root, 'qm9_alpha')
    monkeypatch.setattr(base, 'queued_view_jobs', lambda: {reserved})
    assert not resources.view_candidates(current, current.settings(), TASKS, {reserved})
    for device in ('cpu', 'gpu'):
        current.worker_device = device
        with current.locked():
            assert current.claim('htc:2', 'host', mem_gb=64) is None
    key = views.first_build_request(current.root, current.settings(), 'qm9_alpha')
    monkeypatch.setenv('KIRBY_VIEW_REQUEST', key)
    with current.locked():
        assert current.claim('arc:1', 'host', 'qm9_alpha', 64, 'reps', 'reps') == 'qm9_alpha'


def test_generic_submission_counts_shared_work_once(current, monkeypatch):
    walls, running = queue_ledgers.papers_available(current.root)
    assert len(walls) == 1 and running == 0
    name = resources.view_job_name(current.root, 'qm9_alpha')
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda strict: [{'name': name}])
    assert queue_ledgers.papers_available(current.root) == ([], 0)
    write_views(current.settings(), 'qm9')
    walls, running = queue_ledgers.papers_available(current.root)
    assert len(walls) == 2 and running == 0


def test_earlier_overlapping_reservations_use_the_saved_priority(current, monkeypatch):
    reserved = {resources.view_job_name(current.root, t) for t in TASKS}
    monkeypatch.setattr(base, 'queued_view_jobs', lambda: reserved)
    current.worker_device = 'cpu'
    with current.locked():
        for task in ('qm9', 'qm9_mu'):
            key = views.first_build_request(current.root, current.settings(), task)
            monkeypatch.setenv('KIRBY_VIEW_REQUEST', key)
            claimed = current.claim('arc:1', 'host', task, 64, 'reps', 'reps')
            assert claimed == (task if task == 'qm9_mu' else None)


@pytest.mark.parametrize('started', [False, True])
def test_delayed_job_rechecks_on_allocation_and_under_lock(current, monkeypatch, started):
    task = 'qm9_alpha'
    key = views.first_build_request(current.root, current.settings(), task)
    args = papers_views.worker_args(current.root, task)
    papers_views.check_on_allocation(args, queue_ledgers, key)
    current.worker_device = 'cpu'
    with current.locked():
        assert current.claim('arc:1', 'host', mem_gb=64) == 'qm9_mu'
        if started:
            assert current.start_unit('qm9_mu', 'reps', 'reps', 'arc:1', 'host')
            current.release('qm9_mu', 'arc:1')
    with pytest.raises(ValueError, match='No work claimed'):
        papers_views.check_on_allocation(args, queue_ledgers, key)
    current.worker_device = 'gpu'
    with current.locked():
        assert current.claim('htc:2', 'host', task, 64, 'reps', 'reps') is None
        monkeypatch.setenv('KIRBY_VIEW_REQUEST', key)
        assert current.claim('htc:2', 'host', task, 64, 'reps', 'reps') is None
        assert current.stage_of(current.row(task), 'reps')['units']['reps']['attempts'] == 0


def test_confirmed_timeout_can_retry_without_two_builders(current, monkeypatch):
    from experiments.papers import job_status

    row = current.row('qm9_mu')
    row['claim'] = {'job': 'htc:2'}
    step = current.stage_of(row, 'reps')
    step['status'] = 'running'
    unit = step['units']['reps']
    unit.update(status='running', job='htc:2', attempts=1, started='2026-12-16T11:00:00')
    assert not resources.view_candidates(current, current.settings(), ['qm9'], set())
    assert resources.view_candidates(current, current.settings(), TASKS, set()) == {'qm9_mu'}
    current.worker_device = 'cpu'
    assert not current.work_stage(row, 64, 'reps')[1]
    assert not current.work_stage(current.row('qm9'), 64, 'reps')[1]
    records = {'2': {('TIMEOUT', 'short', '2026-12-16T10:00:00', '2026-12-16T14:00:00')}}
    monkeypatch.setattr(job_status, '_read',
                        lambda cluster, ids, *, accounting=False: records if accounting else {})
    current.check_ended_workers({'arc': {'1'}, 'htc': set()})
    assert current.work_stage(row, 64, 'reps')[1] == ['reps']
    current.worker_device = 'gpu'
    for task in TASKS:
        assert not current.work_stage(current.row(task), 64, 'reps')[1]
    assert unit['attempts'] == 1


def test_gpu_request_cannot_repeat_the_same_missing_qm9_build(current, capsys):
    with current.locked():
        step = current.stage_of(current.row('qm9_mu'), 'reps')
        step['units']['reps'].update(status='failed', attempts=1, job='arc:11')
    with pytest.raises(ValueError, match='0 first builds available'):
        papers_views._requests(queue_ledgers, current.root, 1, gpu=True)
    papers_views.report(queue_ledgers, current.root, [])
    assert '0 of the available builds can use HTC GPU' in capsys.readouterr().out


def test_only_complete_private_views_allow_independent_checks(current):
    settings = current.settings()
    folder = write_views(settings, 'qm9')
    reserved = {resources.view_job_name(current.root, 'qm9')}
    assert resources.view_candidates(current, settings, TASKS, reserved) == set(TASKS[1:])
    requests = papers_views._requests(queue_ledgers, current.root, 3)
    assert [task for task, _ in requests] == ['qm9_mu', 'qm9_alpha', 'qm9']
    current.worker_device = 'cpu'
    with current.locked():
        assert current.claim('arc:1', 'host', mem_gb=64) == 'qm9_mu'
        assert current.claim('htc:2', 'host', mem_gb=64) == 'qm9_alpha'
        current.release('qm9_mu')
        current.release('qm9_alpha')
    path = folder / 'selformer.npy'
    earlier = path.rename(current.root / 'earlier.npy')
    assert resources.view_candidates(current, settings, TASKS, set()) == {'qm9_mu'}
    path.symlink_to(earlier)
    assert not resources.view_candidates(current, settings, TASKS, reserved)
    path.unlink()
    path.write_bytes(b'incomplete array')
    assert resources.view_candidates(current, settings, TASKS, set()) == {'qm9_mu'}
