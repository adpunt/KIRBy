"""Waiting workers use different units when estimating a second batch."""
from datetime import datetime, timedelta
import json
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


def test_status_separates_general_jobs_and_future_work(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    tasks = {}
    available = []
    for i in range(39):
        step = dict(name='reps', units={'reps': dict(status='pending')})
        search = dict(name='search_pruned', units={f'search_f{f}': dict(status='pending') for f in range(5)})
        row = dict(kind='dataset', stages=[step, search])
        tasks[str(i)] = row
        if i < 34:
            available.append((row, step, 'reps'))
    snapshot = SimpleNamespace(root=tmp_path, state={'rows': tasks},
                               settings=lambda reload=True: ledger.default_settings(tmp_path / 'cache', None),
                               required_wall=lambda *args: 0)
    jobs = [waiting(tmp_path, n, seconds=172740, partition='medium') for n in range(100)]
    jobs.extend([jobs[1], waiting(tmp_path / 'other', 105, partition='medium'),
                 waiting(tmp_path, 106, partition='short', name=resources.view_job_name(tmp_path, '1'),
                         cluster='htc', state='R', reason='None')])
    monkeypatch.setattr(queue, 'papers_available', lambda root, view_snapshot: snapshot)
    monkeypatch.setattr(queue, 'papers_candidates', lambda current, settings, jobs, build_holds: available)
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: jobs)
    monkeypatch.setattr(queue, 'paper_settings', lambda root: {'open': {'search_pruned': False}})
    monkeypatch.setattr(queue, 'run', lambda *a, **k: pytest.fail('Unexpected Slurm request'))
    queue.main(['status', '--run', str(tmp_path)])
    output = capsys.readouterr().out
    assert 'prediction tasks 0/39 | outer folds 0/195 | searches 0/195' in output
    assert 'reps | 0 | 0 | 0 | 0 | 39 | 34' in output
    assert 'Rebuild |' not in output
    assert 'search_pruned | 0 | 0 | 0 | 0 | 195 | 0' in output
    assert 'general | arc | medium | PD | Priority | 100' in output
    assert 'views | htc | short | R | None | 1' in output
    assert '100 waiting ARC jobs | 34 with distinct eligible work by wall time | 66 without current work' in output
    assert not list(tmp_path.iterdir())


def test_status_observes_search_holds_and_failed_units(tmp_path, monkeypatch, capsys):
    from test_queue_ledgers import papers_fixture

    root = papers_fixture(tmp_path, {'search_pruned': True})
    state = (root / 'ledger.json').read_bytes()
    settings = (root / 'RUN_SETTINGS.json').read_bytes()
    jobs = [waiting(root, partition='medium')]
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: jobs)
    monkeypatch.setattr(queue, 'run', lambda *a, **k: pytest.fail('Unexpected Slurm request'))
    queue.main(['status', '--run', str(root)])
    output = capsys.readouterr().out
    assert 'search_pruned | 0 | 2 | 2 | 0 | 1 | 2' in output
    assert 'logd search_pruned search_f2' in output
    assert '1 unit beyond waiting jobs' in output
    assert state == (root / 'ledger.json').read_bytes()
    assert settings == (root / 'RUN_SETTINGS.json').read_bytes()


def test_status_separates_retries_from_running_jobs(tmp_path, monkeypatch, capsys):
    from test_queue_ledgers import papers_fixture
    from experiments.papers import job_status

    root = papers_fixture(tmp_path, {'search_pruned': True})
    path = root / 'ledger.json'
    state = json.loads(path.read_bytes())
    step = next(s for s in state['rows']['logd']['stages'] if s['name'] == 'search_pruned')
    for i, unit in enumerate(step['units'].values()):
        unit.update(status='running', attempts=4 if i == 3 else 1, job=f'arc:{i + 1}',
                    started='2026-12-24T16:00:00')
    path.write_text(json.dumps(state))
    before = path.read_bytes()
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: [waiting(root, 55, partition='medium')])

    def query(cluster, ids, *, accounting=False):
        assert cluster == 'arc'
        if not accounting:
            return {'1': {('RUNNING', 'medium', '2026-12-24T15:00:00', '')}}
        assert ids == {'2', '3', '4', '5'}
        return {k: {(state, 'medium', '2026-12-24T15:00:00', '2026-12-24T18:00:00')}
                for k, state in [('2', 'TIMEOUT'), ('3', 'FAILED'), ('4', 'TIMEOUT')]}

    monkeypatch.setattr(job_status, '_read', query)
    queue.main(['status', '--run', str(root)])
    out = capsys.readouterr().out
    assert 'Claims | 5 recorded running | 1 active in Slurm | 1 eligible retry | 3 other or unconfirmed' in out
    assert '0 confirmed active | 0 pending | 0 failed | 1 to check' in out
    assert '3 without details' in out
    assert 'retries after timeout 1 | retries after failure 0' in out
    assert 'arc job 2 | TIMEOUT | eligible retry' in out
    assert 'arc job 4 | TIMEOUT | excluded from ready work' in out
    assert 'search_pruned | 0 | 5 | 0 | 0 | 0 | 1' in out
    assert 'Progress | 1 running unit |' in out
    assert queue.papers_available(root) == ([0], 4)
    assert before == path.read_bytes()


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


def test_general_wall_keeps_all_steps_under_ledger_control(batch, monkeypatch, capsys):
    root, run, jobs, sent = batch
    wall = '3-00:00:00'

    def probe(*, wall, clusters):
        assert clusters == ('arc',) and wall == '3-00:00:00'
        return [dict(cluster='arc', partition=part, wall=wall, start=datetime(2026, 12, 24, hour))
                for part, hour in [('medium', 18), ('long', 15)]]

    monkeypatch.setattr(queue, 'probe', probe)
    run(2, '--time', wall, '--dry-run')
    commands = [s for s in capsys.readouterr().out.splitlines() if s.startswith('sbatch ')]
    assert len(commands) == 2 and not sent
    for command in commands:
        assert '--clusters=arc -p long --time=3-00:00:00' in command
        assert command.endswith(f'papers_worker.sh --run {root}')
        assert not any(arg in command for arg in ('--dataset', '--stage', '--unit', 'KIRBY_VIEW_REQUEST'))
    for extra in (['--long'], ['--gpu'], ['--cluster', 'htc']):
        with pytest.raises(SystemExit) as exc:
            run(2, '--time', wall, *extra)
        assert exc.value.code == 2
    assert not sent
    run(2, '--time', wall)
    assert sent == [wall, wall]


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


@pytest.mark.parametrize('initial,latest,request_n,reason', [
    ([0], [], 1, 'Fewer eligible'),
    ([0, 0], [0], 2, 'Fewer eligible'),
    ([0], [42840], 1, 'walls no longer fit'),
    ([0, 0, 0], [0, 56160, 56160], 2, 'walls no longer fit'),
])
def test_claim_or_measured_wall_changed_during_probes(
        batch, monkeypatch, initial, latest, request_n, reason):
    root, run, jobs, sent = batch
    jobs.append(waiting(root, state='R'))
    reads = iter((initial, latest))
    monkeypatch.setattr(queue, 'papers_run', lambda n, path: (path, next(reads)))
    with pytest.raises(SystemExit, match=reason):
        run(request_n)
    assert not sent


def test_another_worker_taking_a_fold_does_not_block_a_batch_that_still_fits(batch, monkeypatch):
    root, run, jobs, sent = batch
    jobs.append(waiting(root, state='R'))
    reads = iter(([0, 0, 56160], [0, 56160]))
    monkeypatch.setattr(queue, 'papers_run', lambda n, path: (path, next(reads)))
    run(1)
    assert sent == ['11:59:00']
    assert next(reads, None) is None


def test_recheck_uses_longest_even_when_a_waiting_worker_covers_the_only_unit():
    waiting = {'1': 172740}
    assert worker_queue.recheck([], [200], waiting, [43140]) == []
    with pytest.raises(ValueError, match='walls no longer fit'):
        worker_queue.recheck([], [56160], waiting, [43140])


def test_smoke_checks_share_waiting_list_and_cannot_reserve_future_work(batch, monkeypatch):
    root, _, jobs, sent = batch
    monkeypatch.setattr(queue, '_smoke_requirements', lambda *a: [120])

    def submit(n):
        queue.main(['submit', str(n), '--paper3-smoke', str(root), '--timeout', '120'])

    with pytest.raises(SystemExit, match='1 eligible Paper 3'):
        submit(2)
    assert not sent
    submit(1)
    assert sent == ['11:59:00']
    with pytest.raises(SystemExit, match='0 eligible Paper 3'):
        submit(1)
    assert sent == ['11:59:00']


def test_smoke_rechecks_the_plan_when_a_worker_takes_the_last_unit(batch, monkeypatch):
    root, _, jobs, sent = batch
    readings = iter(([120], []))
    monkeypatch.setattr(queue, '_smoke_requirements', lambda *a: next(readings))
    with pytest.raises(SystemExit, match='Fewer eligible'):
        queue.main(['submit', '1', '--paper3-smoke', str(root), '--timeout', '120'])
    assert not sent


@pytest.mark.parametrize('device', ['cpu', 'gpu'])
def test_no_untimed_unit_at_the_end_of_a_wall(tmp_path, monkeypatch, device):
    current = ledger.PapersLedger(tmp_path)
    current.worker_device = device
    step, key = ('reps', 'reps') if device == 'gpu' else ('search_pruned', 'search_f0')
    unit = dict(status='pending', attempts=0, seconds=None)
    row = dict(stages=[dict(name=step, units={key: unit})])
    monkeypatch.setattr(current, 'row', lambda _: row)
    now = [0.]
    monkeypatch.setattr(ledger.time, 'monotonic', lambda: now[0])
    current.set_remaining_wall(worker_queue.SETUP_SECONDS + 1)
    assert current.required_wall(row, step, key) == 0
    assert current.fits_wall(step, key, row=row)
    now[0] = 1.
    assert not current.fits_wall(step, key, row=row)
    now[0] = worker_queue.SETUP_SECONDS
    current.set_remaining_wall(None)
    assert not current.start_unit('logd', step, key, 'arc:1', 'test')
    assert unit['attempts'] == 0 and unit['status'] == 'pending'


@pytest.mark.parametrize('change,reason', [
    ('claim', 'No eligible Papers work'),
    ('duration', 'walls no longer fit'),
    ('closed', 'No eligible Papers work'),
])
def test_real_eligibility_after_the_final_simulated_start_check(tmp_path, change, reason):
    from test_queue_ledgers import FAKE_SBATCH, fake, papers_fixture

    root = papers_fixture(tmp_path, {'search_pruned': True})
    target = root / ('RUN_SETTINGS.json' if change == 'closed' else 'ledger.json')
    revised = json.loads(target.read_text())
    if change == 'closed':
        revised['open']['search_pruned'] = False
    else:
        steps = {s['name']: s['units'] for s in revised['rows']['logd']['stages']}
        if change == 'duration':
            steps['search_pruned']['search_f1'].update(status='ok', seconds=11 * 3600)
        else:
            for fold in (0, 2):
                steps['search_pruned'][f'search_f{fold}'].update(status='running', attempts=2)
    (tmp_path / 'revised.json').write_text(json.dumps(revised))
    fake_scheduler = FAKE_SBATCH.replace(
        '*--test-only*)', '*--test-only*)\n    if [[ "$*" == *--begin=* ]]; then '
        f'cp revised.json tests/results/live/{target.name}; fi')
    out, calls = fake(tmp_path, 'submit', '2', '--papers-only', sbatch=fake_scheduler, expect=1)
    assert reason in out and any('--begin=' in line for line in calls)
    assert all('--test-only' in line for line in calls)
    assert json.loads(target.read_text()) == revised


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


def test_ready_adds_only_uncovered_calculations_that_fit(batch, capsys, monkeypatch):
    root, run, jobs, sent = batch
    options = queue.probe()
    monkeypatch.setattr(queue, 'probe', lambda wall, **kw: [o for o in options if o['wall'] == wall])
    run('ready', '--time', '11:59:00', '--dry-run')
    preview = capsys.readouterr().out
    assert '1 more fit' in preview and '2 need a longer job' in preview
    assert not jobs and not sent and not (root / 'worker_submissions.lock').exists()
    run('ready', '--time', '11:59:00')
    run('ready', '--time', '11:59:00')
    assert sent == ['11:59:00']
    run('ready', '--long')
    run('ready', '--long')
    assert sent == ['11:59:00', '47:59:00', '47:59:00']
    assert '3 waiting ARC jobs cover 3 of 3' in capsys.readouterr().out


def test_ready_requires_a_named_run_and_wall_and_rechecks_the_queue(batch, monkeypatch):
    root, run, jobs, sent = batch
    for extras in ([], ['--papers-only', '--time', '12:00:00'],
                   ['--papers-only', '--run', str(root)],
                   ['--papers-only', '--run', str(root), '--step', 'reps', '--time', '12:00:00']):
        with pytest.raises(SystemExit) as exc:
            queue.main(['submit', 'ready', *extras])
        assert exc.value.code == 2
    monkeypatch.setattr(queue, 'papers_run', lambda n, path: (path, []))
    run('ready', '--long')
    monkeypatch.setattr(queue, 'papers_run',
                        lambda n, path: (path, [1234, 5000] if n == 'ready' else [1234]))
    with pytest.raises(SystemExit, match='Fewer eligible'):
        run('ready', '--long')
    assert not sent


def test_memory_reservations_and_allocation_priority(tmp_path, monkeypatch, capsys):
    from experiments.papers import plan
    root = tmp_path / 'run'
    current = ledger.PapersLedger(root)
    cfg = ledger.default_settings(root / 'cache', None)
    rows = plan.build_rows(datasets=['herg_ki', 'logd'])
    rows['logd'].update(mem='big', priority=600)
    rows['herg_ki'].update(mem='small', priority=1)
    current.init(rows, cfg, pointer=False)
    with current.locked():
        assert current.claim('arc:12', 'host', mem_gb=128) == 'logd'
        assert current.claim('arc:13', 'host', mem_gb=64) == 'herg_ki'
    jobs = [waiting(root, 12, partition='medium', mem_mb=64 * 1024)]
    ready = [(row, current.stage_of(row, 'reps'), 'reps') for row in rows.values()]
    worker_queue.report(current, jobs, ready)
    first = capsys.readouterr().out
    assert 'at least 100G needed for 1 calculation' in first and '1 uncovered' in first
    jobs.append(waiting(root, 13, partition='medium', mem_mb=128 * 1024))
    assert worker_queue.pending(root, jobs) == {'12': 43140}
    assert worker_queue.pending(root, jobs, large=True) == {'13': 43140}
    worker_queue.report(current, jobs, ready)
    output = capsys.readouterr().out
    assert '0 uncovered' in output and '0 units beyond waiting jobs' in output


def test_ready_checks_memory_on_both_probes_and_submission(batch, monkeypatch):
    root, run, jobs, sent = batch
    jobs.append(waiting(root, 1, seconds=172740, mem_mb=64 * 1024))
    options = queue.probe()
    calls = []
    send = queue.run

    def request(n, path, *, mem):
        assert mem == '128G'
        return path, [120, 200]

    def submit(cmd, **kwargs):
        assert '--mem=128G' in cmd
        calls.append(cmd)
        result = send(cmd, **kwargs)
        if '--parsable' in cmd:
            jobs[-1]['mem_mb'] = 128 * 1024
        return result

    def probe(*, mem, wall, clusters):
        assert mem == '128G' and clusters == ('arc',)
        return [o for o in options if o['wall'] == wall]

    monkeypatch.setattr(queue, 'run', submit)
    monkeypatch.setattr(queue, 'probe', probe)
    monkeypatch.setattr(queue, 'papers_run', request)
    for _ in range(2):
        run('ready', '--mem', '128G', '--time', '11:59:00')
    assert sent == ['11:59:00'] * 2
    assert any('--test-only' in cmd for cmd in calls)
    with pytest.raises(SystemExit, match='at least 100G'):
        run('ready', '--mem', '96G', '--time', '11:59:00')


def test_ready_work_counts_each_previous_attempt_once():
    work = dict(first=dict(status='pending', attempts=0), repair=dict(status='pending', attempts=1),
                failed=dict(status='failed', attempts=1), timeout=dict(status='running', attempts=1),
                active=dict(status='running', attempts=1))
    available = [({}, {'units': work}, key) for key in work if key != 'active']
    assert worker_queue.ready_breakdown(available) == (
        'Included in ready work | first attempts 1 | returned to pending 1 | '
        'retries after timeout 1 | retries after failure 1')
