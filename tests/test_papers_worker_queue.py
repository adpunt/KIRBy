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


def test_waiting_estimates_show_only_distinct_jobs_with_matching_memory(tmp_path, capsys):
    first = waiting(tmp_path, 1, partition='medium', start='2026-12-29T14:56:00')
    jobs = [first, dict(first), waiting(tmp_path, 2, partition='short', reason='Resources',
                                      start='2026-12-29T14:32:00'),
            waiting(tmp_path, 3, partition='medium', start='2026-12-28T12:31:00'),
            waiting(tmp_path, 4, partition='medium', start='N/A'),
            waiting(tmp_path, 5, partition='medium', start='2026-02-30T12:00:00'),
            waiting(tmp_path, 6, partition='medium', state='CF', reason='None'),
            waiting(tmp_path, 7, reason='JobHeldUser'), waiting(tmp_path, 8, state='R'),
            waiting(tmp_path / 'other', 9), waiting(tmp_path, 1, cluster='htc'),
            waiting(tmp_path, 10, partition='long', mem_mb=worker_queue.large_gb() * 1024)]
    for large, size in ((False, '64G'), (True, 'large')):
        matching = worker_queue.pending(tmp_path, jobs, large=large)
        worker_queue._waiting_report(tmp_path, jobs, matching, size, now=datetime(2026, 12, 28, 15))
        out = capsys.readouterr().out
        if large:
            assert 'large | long Priority 1' in out and '1 without a start estimate' in out
            assert 'medium' not in out
        else:
            assert 'medium Priority 4' in out and 'short Resources 1' in out
            assert 'Configuring 1' in out and 'long Priority' not in out
            assert '2 with future times, earliest 2026-12-29 14:32:00 for job 2' in out
            assert '1 still pending after the listed time' in out
            assert '2 without a start estimate' in out


def test_job_time_can_change_without_the_job_name_changing(tmp_path):
    jobs = [waiting(tmp_path, 1, 172800, left='12:00:00'),
            waiting(tmp_path, 2, 43200, left='2-00:00:00'),
            waiting(tmp_path, 3, 600, left='05:00', state='CF'),
            waiting(tmp_path, 4, 600, left=None)]
    pending = worker_queue.pending(tmp_path, jobs)
    assert pending == {'1': 43200, '2': 172800, '3': 300, '4': 600}
    assert worker_queue.unmatched([0, 0, 43000, 86400], pending) == [43000]
    with pytest.raises(ValueError, match='Different walls'):
        worker_queue.pending(tmp_path, jobs + [dict(jobs[0], left='1-00:00:00')])
    for bad in ('not a time', '-01:00', '2-00:61:00'):
        with pytest.raises(ValueError, match='time left'):
            worker_queue.pending(tmp_path, [dict(jobs[0], left=bad)])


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


def test_track_queue_across_login_sessions_and_reports(tmp_path, monkeypatch, capsys):
    from experiments.papers import job_progress, job_status
    from test_queue_ledgers import papers_fixture

    root = papers_fixture(tmp_path, {'search_pruned': True})
    (root / 'logs').mkdir(exist_ok=True)
    jobs = [waiting(root, i, partition='medium') for i in range(1, 4)]
    jobs.extend([jobs[0], waiting(root, 4, partition='medium', reason='JobHeldUser'),
                 waiting(tmp_path, 5, partition='medium')])
    now = 1_800_000_000
    monkeypatch.setattr(job_progress.time, 'time', lambda: now)
    monkeypatch.setattr(job_status, '_checked_claims', lambda state: [])
    monkeypatch.setattr(queue, 'run', lambda *a, **k: pytest.fail('unexpected scheduler command'))
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: jobs)
    before = {p: p.read_bytes() for p in (root / 'ledger.json', root / 'RUN_SETTINGS.json')}
    cmd = ['status', '--run', str(root)]
    log = root / 'logs/progress/checks.jsonl'
    queue.main(cmd + ['--track'])
    assert 'compare completed units and the queue' in capsys.readouterr().out
    first = log.read_bytes()
    assert json.loads(first)['queue'] == dict(waiting=3, active=0, ready=2, uncovered=0)
    jobs[:] = jobs[2:3]
    now += 600
    queue.main(cmd + ['--summary'])
    assert '1 uncovered' in capsys.readouterr().out
    assert log.read_bytes() == first
    now += 60
    queue.main(cmd + ['--track', '--summary'])
    out = capsys.readouterr().out
    assert 'Queue over 11 min | waiting ARC jobs 3 to 1 | uncovered 0 to 1' in out
    assert 'Change in completed units over 11 min | none' in out
    now += 60
    queue.main(cmd + ['--track', '--details'])
    assert 'Queue over 1 min | counts unchanged' in capsys.readouterr().out
    assert len(log.read_bytes().splitlines()) == 3
    assert all(p.read_bytes() == saved for p, saved in before.items())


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
    queue.main(['status', '--summary', '--run', str(root)])
    summary = capsys.readouterr().out
    assert '1 confirmed active | 1 ready' in summary
    assert '3 other claims to check' in summary
    assert 'Claims | 5 recorded running | 1 confirmed active' in summary
    assert 'timeout 2' in summary
    # Only two hours of the three-hour allocation belong to the calculation.
    # Neither the exhausted timeout nor the failed or unconfirmed jobs can add work.
    assert 'Ready retries after time limits | 2.0 h used on the latest attempts | 1 of 1 timed' in summary
    assert 'Last automatic attempt next' not in summary
    assert 'retries after timeout 1' in summary
    assert '1 waiting ARC job | 1 matched | 0 uncovered' in summary
    assert 'Progress | 1 active' in summary
    (root / 'logs').mkdir(exist_ok=True)
    queue.main(['status', '--track', '--summary', '--run', str(root)])
    record = json.loads((root / 'logs/progress/checks.jsonl').read_text())
    assert record['queue'] == dict(waiting=1, active=1, ready=1, uncovered=0)
    assert before == path.read_bytes()


def test_summary_counts_work_after_claims_without_opening_or_finishing_it(tmp_path, monkeypatch, capsys):
    from _papers_search_fixture import write_views
    from experiments.papers import plan, search_start

    root = tmp_path / 'run'
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'].update(search_pruned=True, pretraining_searches=True)
    settings['experiments_search'] = 'pruned'
    settings[search_start.TASKS] = ['herg_ki']
    write_views(settings, 'herg_ki')
    tasks = plan.build_rows(['herg_ki'])
    current = ledger.PapersLedger(root)
    stage = current.stage_of(tasks['herg_ki'], 'reps')
    stage['status'] = 'done'
    stage['units']['reps']['status'] = 'ok'
    current.init(tasks, settings, pointer=False)
    waiting_jobs = [waiting(root, n, partition='medium') for n in range(7)]
    waiting_jobs += [waiting_jobs[0], waiting(root, 10, partition='medium', reason='JobHeldUser'),
                     waiting(tmp_path / 'other', 11), waiting(root, 12, cluster='htc')]
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: waiting_jobs)
    monkeypatch.setattr(queue, 'run', lambda *a, **k: pytest.fail('unexpected scheduler command'))
    monkeypatch.setattr(queue, 'submit_worker', lambda *a, **k: pytest.fail('submitted a job'))
    saved = {p: p.read_bytes() for p in (root / 'ledger.json', root / 'RUN_SETTINGS.json')}
    with monkeypatch.context() as mp:
        # The earlier December plan kept pretraining comparisons behind the main searches.
        mp.setattr(plan, 'BACK_OF_QUEUE', (*plan.BACK_OF_QUEUE, plan.PRETRAINING_COMPARISON))
        queue.main(['status', '--run', str(root), '--summary'])
    first = capsys.readouterr().out
    assert '1 recorded complete | 0 skipped' in first
    assert '0 confirmed active | 5 ready' in first
    assert 'Ready now | search_pruned 5' in first
    assert '5 calculations | 7 waiting ARC jobs | 5 matched | 0 uncovered' in first
    assert 'additional pretraining_searches 5' in first
    assert '5 behind ready work' in first
    assert '10 calculations | 7 waiting ARC jobs | 7 matched | 3 uncovered' in first
    assert '10 without measured times' in first
    assert first.count('Time limits | 64G | 83.9 h across waiting jobs') == 1
    assert first.count('ARC waiting | 64G | medium Priority 7') == 1
    assert first.count('7 without a start estimate') == 1
    monkeypatch.setattr(plan, 'BACK_OF_QUEUE', tuple(
        x for x in plan.BACK_OF_QUEUE if x != plan.PRETRAINING_COMPARISON))
    queue.main(['status', '--run', str(root), '--summary'])
    second = capsys.readouterr().out
    assert '0 confirmed active | 10 ready' in second
    assert '10 calculations | 7 waiting ARC jobs | 7 matched | 3 uncovered' in second
    assert 'additional pretraining_searches' not in second
    assert saved == {p: p.read_bytes() for p in saved}
    assert not (root / 'logs' / 'progress').exists()
    settings['open']['pretraining_searches'] = False
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(settings))
    queue.main(['status', '--run', str(root), '--summary'])
    last = capsys.readouterr().out
    assert '0 confirmed active | 5 ready' in last
    assert 'Including those calculations' not in last
    # Record only what can start now, even when the report also gives a later estimate.
    settings['open']['pretraining_searches'] = True
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(settings))
    (root / 'logs').mkdir(exist_ok=True)
    with monkeypatch.context() as mp:
        mp.setattr(plan, 'BACK_OF_QUEUE', (*plan.BACK_OF_QUEUE, plan.PRETRAINING_COMPARISON))
        queue.main(['status', '--track', '--summary', '--run', str(root)])
    assert 'Including those calculations' in capsys.readouterr().out
    log = root / 'logs/progress/checks.jsonl'
    assert json.loads(log.read_text())['queue'] == dict(waiting=7, active=0, ready=5, uncovered=0)
    queue.main(['status', '--track', '--run', str(root)])
    assert 'ready 5 to 10 | uncovered 0 to 3' in capsys.readouterr().out
    assert json.loads(log.read_text().splitlines()[-1])['queue']['uncovered'] == 3


def test_summary_explains_closed_work_and_failures_by_attempt(tmp_path, monkeypatch, capsys):
    from experiments.papers import plan

    root = tmp_path / 'run'
    task = 'abagym_Ang2'
    rows = plan.build_rows([task])
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'].update(search_pruned=True)
    settings['experiments_search'] = 'pruned'
    settings['early_experiments'] = {'paper2': ['c04'], 'paper3': ['s01']}
    current = ledger.PapersLedger(root)
    current.init(rows, settings, pointer=False)
    current.load()
    row = current.row(task)
    search = current.stage_of(row, 'search_pruned')
    build = current.stage_of(row, 'reps')
    for fold in (2, 3, 4):
        search['units'][f'search_f{fold}'].update(status='failed', attempts=1 if fold == 2 else 2)
    monkeypatch.setattr(worker_queue, '_later_priority', lambda *args: [])
    worker_queue.summary(current, [], [], [(row, build, 'reps')])
    out = capsys.readouterr().out
    # Two original searches and the two individually opened experiments need views.
    assert '4 waiting for views | 3 failed' in out
    assert 'abagym_Ang2 search_pruned | fold 2 | 1 attempt' in out
    assert 'abagym_Ang2 search_pruned | folds 3, 4 | 2 attempts each' in out
    assert '1 ready' in out
    with pytest.raises(ValueError, match='claims and outstanding'):
        missing = ('arc', 'reps', 'other', 'reps', {}, 'active')
        worker_queue.summary(current, [], [missing], [])


def test_status_keeps_elapsed_retry_time_separate_from_hours_waiting(capsys):
    from experiments.papers.job_status import MAX_ATTEMPTS_STALE

    def claim(fold, tries, duration, status='timeout'):
        return ('arc', 'search_pruned', 'herg_ki', f'search_f{fold}', {'attempts': tries},
                status, 'TIMEOUT', 'medium', duration)

    claims = [claim(0, 1, 3600), claim(1, MAX_ATTEMPTS_STALE - 1, 7200),
              claim(2, 1, None), claim(3, 1, float('nan')), claim(4, MAX_ATTEMPTS_STALE, 7200)]
    worker_queue._timeout_cost([*claims, claims[0]], {id(c[4]) for c in claims[:4]})
    text = capsys.readouterr().out
    assert '3.0 h used on the latest attempts | 2 of 4 timed' in text
    assert text.count('Last automatic attempt next') == 1
    assert 'herg_ki search_pruned search_f1' in text
    worker_queue._timeout_cost(claims, {id(claims[2][4])})
    assert 'time unavailable | 0 of 1 timed' in capsys.readouterr().out
    worker_queue._timeout_cost(claims, set())
    assert not capsys.readouterr().out


def test_summary_reserves_big_workers_and_matches_time_once(tmp_path, capsys):
    from types import SimpleNamespace

    current = SimpleNamespace(root=tmp_path, required_wall=lambda row, step, key: row['seconds'])
    tasks = [({'seconds': sec, 'mem': mem}, {'name': 'paper2'}, 'c01')
             for sec, mem in [(0, 'standard'), (28800, 'standard'), (0, 'big')]]
    jobs = [waiting(tmp_path, 1, 3600),
            waiting(tmp_path, 2, 172800, mem_mb=worker_queue.large_gb() * 1024),
            waiting(tmp_path, 3, 172800, mem_mb=worker_queue.large_gb() * 1024)]
    jobs[1]['left'] = '12:00:00'
    coverage = worker_queue._capacity(current, jobs, tasks, 'Now', show_limits=True)
    assert coverage == dict(waiting=3, ready=3, uncovered=1)
    out = capsys.readouterr().out
    assert '64G | 1.0 h across waiting jobs' in out
    assert f'at least {worker_queue.large_gb()}G | 60.0 h across waiting jobs' in out
    assert '2 calculations | 1 waiting ARC job | 1 matched | 1 uncovered | 1 without measured times' in out
    assert '1 calculation | 2 waiting ARC jobs | 1 matched | 0 uncovered | 1 without measured times' in out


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


def test_estimate_uses_only_the_same_search_and_prediction_task(tmp_path, capsys):
    from test_queue_ledgers import ledger_row

    root = tmp_path / 'run'
    root.mkdir()
    tasks = {
        'herg_ki': ledger_row('search_pruned', search_f0=('ok', 3600), search_f1=('pending', None),
                              search_f0__capped=('ok', 7200), search_f1__capped=('pending', None),
                              search_f1__uncapped=('pending', None), search_f2__capped=('failed', 90000)),
        'logd': ledger_row('search_pruned', search_f0=('pending', None)),
    }
    steps = tasks['herg_ki']['stages']
    steps += ledger_row('pretraining_searches', search_f0=('ok', 3600), search_f1=('pending', None))['stages']
    steps += ledger_row('paper2', c01=('pending', None), c04=('ok', 3600))['stages']
    steps += ledger_row('paper3', s01=('pending', None))['stages']
    steps += ledger_row('paper3_noise_rest', n43__gaussian=('pending', None))['stages']
    tasks['logd']['stages'] += ledger_row('pretraining_searches', search_f0=('pending', None))['stages']
    tasks['logd']['stages'] += ledger_row('paper2', c04=('pending', None))['stages']
    timings = queue.estimate_steps(tasks, tasks, papers=True)
    assert timings['search_pruned'] == dict(left=4, seconds=10800, no_time=2, longest=7200)
    assert timings['pretraining_searches'] == dict(left=2, seconds=3600, no_time=1, longest=3600)
    assert timings['paper2'] == dict(left=2, seconds=0, no_time=2, longest=0)
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'].update(search_pruned=True, pretraining_searches=True)
    settings['experiments_search'] = 'pruned'
    settings['early_experiments'] = {'paper2': ['c04'], 'paper3': ['s01']}
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(settings))
    (root / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows=tasks)))
    saved = {p: p.read_bytes() for p in root.iterdir()}
    queue.main(['estimate', '--run', str(root)])
    out = capsys.readouterr().out
    assert 'open steps have 4.0 estimated hours for 3 of 6 pending calculations. 3 without matching times' in out
    assert 'partly open steps have 3 pending calculations without matching times' in out
    assert 'Paper 2 | only these experiments are open | c04' in out
    assert 'Paper 3 | only these experiments are open | s01' in out
    assert queue.estimate_group('paper3_noise_rest', settings) == 'closed'
    assert saved == {p: p.read_bytes() for p in root.iterdir()}


def test_hours_for_new_folds_do_not_assume_they_can_resume(capsys):
    from test_queue_ledgers import ledger_row

    task = ledger_row('search_pruned', search_f0=('pending', None), search_f1=('pending', None),
                      search_f2=('pending', None), search_f3=('ok', 215.7), search_f4=('pending', None),
                      search_f3__capped=('ok', 3600), search_f4__capped=('pending', None))
    task['dataset'] = 'herg_ki'
    step = task['stages'][0]
    units = step['units']
    units['search_f3']['attempts'] = 2
    rows = {'herg_ki': task}

    def report():
        candidates = [(task, step, key) for key, unit in units.items() if unit['status'] == 'pending']
        worker_queue.report_retry_times(candidates)
        return capsys.readouterr().out

    assert 'Only retry times available for 4 first attempts | herg_ki search_pruned (4)' in report()
    assert queue.estimate_steps(rows, {}, papers=True)['search_pruned'] == dict(
        left=5, seconds=3600, longest=3600, no_time=4)
    assert queue.done_seconds(rows)['herg_ki', 'search_pruned', 'search_f3'] == 215.7
    units['search_f4'].update(status='ok', attempts=1, seconds=26364.5)
    assert report() == ''
    assert queue.estimate_steps(rows, {}, papers=True)['search_pruned'] == dict(
        left=4, seconds=3600 + 3 * 26364.5, longest=26364.5, no_time=0)
    units['search_f0']['attempts'] = 1
    assert queue.estimate_steps(rows, {}, papers=True)['search_pruned'] == dict(
        left=4, seconds=3600 + 2 * 26364.5, longest=26364.5, no_time=1)


def test_success_after_failure_only_counts_in_the_comparison_history(capsys):
    from test_queue_ledgers import ledger_row

    task = ledger_row('full_check', full__svm__f0=('ok', 120), full__svm__f1=('pending', None),
                      full__dnn__f0=('ok', 300), full__dnn__f1=('pending', None))
    task['dataset'] = 'logd'
    step = task['stages'][0]
    step['units']['full__svm__f0'].update(attempts=1, previous_failures=[{'status': 'failed'}])
    tasks = {'logd': task}
    worker_queue.report_retry_times([(task, step, 'full__svm__f1'), (task, step, 'full__dnn__f1')])
    assert 'logd full_check (1)' in capsys.readouterr().out
    assert queue.estimate_steps(tasks, {}, papers=True)['full_check'] == dict(
        left=2, seconds=300, longest=300, no_time=1)
    assert queue.comparison_times(queue.done_seconds(tasks))['full_check', 'logd', 'svm'] == {0: 120}
    assert queue.estimate_steps(tasks, {})['full_check']['seconds'] == 420


def test_estimate_keeps_pretraining_objectives_and_noise_experiments_separate():
    from test_queue_ledgers import ledger_row

    tasks = {'qm9': ledger_row('pretraining', chembl_activity__f0=('ok', 300),
                               hidden_features__f1=('pending', None), chembl_activity__f2=('pending', None))}
    noise = ledger_row('paper3', n43__gaussian=('ok', 30), n43__grouped_shifted=('pending', None),
                       n45__grouped_shifted=('pending', None), s01=('ok', 111))
    tasks['qm9']['stages'].extend(noise['stages'])
    estimates = queue.estimate_steps(tasks, {}, papers=True)
    assert estimates['pretraining'] == dict(left=2, seconds=300, no_time=1, longest=300)
    assert estimates['paper3'] == dict(left=2, seconds=0, no_time=2, longest=0)
    noise['stages'][0]['units']['n43__gaussian']['verified_fold0'] = True
    updated = queue.estimate_steps(tasks, {}, papers=True)
    assert updated['paper3'] == dict(left=2, seconds=30, no_time=1, longest=30)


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


def test_time_remaining_changes_during_probe(batch, monkeypatch):
    root, run, jobs, sent = batch
    jobs.append(waiting(root, seconds=172800, left='2-00:00:00'))
    original = queue.probe

    def probe(**kwargs):
        jobs[0]['left'] = '11:59:00'
        return original(**kwargs)

    monkeypatch.setattr(queue, 'probe', probe)
    with pytest.raises(SystemExit, match='Waiting workers changed'):
        run('ready', '--long')
    assert not sent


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


def test_advance_jobs_use_the_requested_time_only_after_covering_actual_needs():
    day = 24 * 3600
    wall, longer = 2 * day, 3 * day
    times = [0] * 114 + [day] * 12 + [wall]
    workers = {str(i): wall for i in range(119)}
    assert worker_queue.ahead_plan(times, workers, wall, 15, longer) == (7, 1, 15, 0)
    workers.update({str(i): wall for i in range(119, 126)})
    workers['long'] = longer
    assert worker_queue.ahead_plan(times, workers, wall, 15) == (0, 0, 15, 0)
    workers.update({str(i): wall for i in range(126, 141)})
    assert worker_queue.ahead_plan(times, workers, wall, 15) == (0, 0, 0, 15)
    assert worker_queue.ahead_plan(times + [0] * 15, workers, wall, 0) == (0, 0, 0, 0)
    assert worker_queue.ahead_plan([day], {'1': wall, '2': day}, wall, 1) == (0, 0, 1, 0)
    assert worker_queue.ahead_plan([day], {'1': wall, '2': day + 301}, wall, 1) == (0, 0, 0, 1)
    with pytest.raises(ValueError, match='48:01:00'):
        worker_queue.ahead_plan([wall - 300], {}, day, 15, wall)


def test_review_names_only_pending_jobs_that_can_be_removed_together(tmp_path, capsys):
    jobs = [waiting(tmp_path, i, seconds=3600, dep='') for i in range(1, 6)]
    jobs += [waiting(tmp_path, 6, seconds=7200, dep=''), waiting(tmp_path, 7, state='CF'),
             waiting(tmp_path, 8, dep='afterok:99'), waiting(tmp_path, 9, state='R'),
             waiting(tmp_path, 10, reason='JobHeldUser'), waiting(tmp_path, 11, reason='JobHeldAdmin'),
             waiting(tmp_path, 12, cluster='htc'), waiting(tmp_path / 'other', 13),
             waiting(tmp_path, 14, mem_mb=worker_queue.large_gb() * 1024)]
    workers = worker_queue.pending(tmp_path, jobs)
    worker_queue.pending_review(tmp_path, jobs, [6800, 1, 2], workers, 3600, 3)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith(' | 10')
    assert lines[1].endswith(' | 5, 4')
    assert lines[2].endswith('No jobs held or released.')
    worker_queue.pending_review(tmp_path, jobs, [50000], workers, 3600, 0)
    assert 'Pending ARC jobs beyond' not in capsys.readouterr().out


def test_advancing_the_queue_protects_long_work_and_rechecks_the_request(batch, monkeypatch, capsys):
    root, run, jobs, sent = batch
    needs = [0, 0, 56160]
    monkeypatch.setattr(queue, 'papers_run', lambda n, path, **kw: (path, needs.copy()))
    args = ('--time', '11:59:00', '--longer', '47:59:00', '--ahead', '2')
    jobs.append(waiting(root, 1))
    run('ready', *args, '--dry-run')
    text = capsys.readouterr().out
    assert '1 job on arc medium' in text and '3 jobs on arc short' in text
    assert '2 uncovered' in text and '2 to add' in text
    assert not sent and not (root / 'worker_submissions.lock').exists()
    preview = text.split('--preview-id ')[1].split()[0]
    with pytest.raises(SystemExit, match='request changed'):
        run('ready', *args, '--preview-id', '0' * 16)
    assert not sent
    run('ready', *args, '--preview-id', preview)
    assert sent == ['47:59:00', '11:59:00', '11:59:00', '11:59:00']
    run('ready', *args)
    assert len(sent) == 4
    needs.append(1)
    with pytest.raises(SystemExit, match='request changed'):
        run('ready', *args, '--preview-id', preview)
    assert len(sent) == 4


def test_advance_keeps_only_verified_starts_across_both_checks(batch, monkeypatch, capsys):
    root, run, jobs, sent = batch
    jobs.extend(waiting(root, n, mem_mb=65536) for n in range(2))
    target = [('test', 'search_pruned', f'search_f{i}') for i in range(3)]
    requests = ('--time', '11:59:00', '--longer', '47:59:00', '--ahead', '2')
    starts = []

    def available(n, path, *, review, **kwargs):
        if not n and len(starts) == 1:
            start(1)
        ready = {key: (1, 500 if i < 2 else 56160)
                 for i, key in enumerate(target) if i >= len(starts)}
        review.update(work=(ready, starts.copy()), settings={})
        return path, [seconds for attempt, seconds in ready.values()]

    def start(i):
        jobs[i].update(state='R', start='2026-12-28T15:00:00', left='11:56:00')
        starts.append((str(i), '2026-12-28T15:01:00', target[i], 1, 500))

    monkeypatch.setattr(queue, 'papers_run', available)
    run('ready', *requests, '--dry-run')
    token = capsys.readouterr().out.split('--preview-id ')[1].split()[0]
    start(0)
    run('ready', *requests, '--preview-id', token)
    assert sent == ['47:59:00', '11:59:00', '11:59:00']
    assert '0 waiting ARC jobs | 1 ready calculations | same request' in capsys.readouterr().out
    run('ready', *requests, '--preview-id', token)
    assert len(sent) == 3


@pytest.mark.parametrize('change', ['missing', 'wrong_job', 'before_job', 'retry',
                                    'different_fold', 'time', 'settings', 'unclaimed',
                                    'different_wall', 'different_run', 'other_cluster'])
def test_advance_rejects_unverified_start_even_for_the_same_number_of_jobs(
        batch, monkeypatch, capsys, change):
    root, run, jobs, sent = batch
    jobs.append(waiting(root, 7, mem_mb=65536))
    key = 'herg_ki', 'search_pruned', 'search_f3'
    ready = {key: (2, 1000)}
    claimed = []
    settings = {}
    args = ('--time', '11:59:00', '--ahead', '1')

    def available(n, path, *, review, **kwargs):
        review.update(work=(ready.copy(), claimed.copy()), settings=dict(settings))
        return path, [seconds for attempt, seconds in ready.values()]

    monkeypatch.setattr(queue, 'papers_run', available)
    run('ready', *args, '--dry-run')
    token = capsys.readouterr().out.split('--preview-id ')[1].split()[0]
    jobs[0].update(state='R', start='2026-12-28T15:00:00')
    ready.clear()
    if change == 'settings':
        settings['changed'] = True
    if change == 'different_wall':
        jobs[0]['name'] = worker_queue.prefix(root) + '20000'
    if change == 'different_run':
        jobs[0]['name'] = worker_queue.prefix(root / 'elsewhere') + '43140'
    if change == 'other_cluster':
        jobs[0]['cluster'] = 'htc'
    if change == 'missing':
        jobs.clear()
    if change == 'unclaimed':
        jobs.append(waiting(root, 9, state='R', mem_mb=65536))
    claimed.append(('9' if change == 'wrong_job' else '7',
                    '2026-12-28T14:59:00' if change == 'before_job' else '2026-12-28T15:01:00',
                    ('herg_ki', 'search_pruned', 'search_f4') if change == 'different_fold' else key,
                    3 if change == 'retry' else 2, 1100 if change == 'time' else 1000))
    with pytest.raises(SystemExit, match='request changed'):
        run('ready', *args, '--preview-id', token)
    assert not sent


def test_ahead_refuses_inadequate_or_unverified_limits_before_sending_anything(batch, monkeypatch):
    root, run, jobs, sent = batch
    monkeypatch.setattr(queue, 'papers_run', lambda n, path, **kw: (path, [0, 56160]))
    args = ('--time', '11:59:00', '--ahead', '2')
    with pytest.raises(SystemExit, match='--longer'):
        run('ready', *args)
    with pytest.raises(SystemExit, match='--longer'):
        run('ready', *args, '--longer', '15:00:00')
    with pytest.raises(SystemExit, match='No verified ARC start time'):
        run('ready', *args, '--longer', '25:00:00')
    assert not sent


def test_ahead_never_uses_an_earlier_waiting_list_or_changed_demand(batch, monkeypatch):
    root, run, jobs, sent = batch
    args = ('--time', '47:59:00', '--ahead', '3')
    monkeypatch.setattr(queue, 'papers_run', lambda n, path, **kw: (path, [4320] if n else []))
    with pytest.raises(SystemExit, match='Ready work changed'):
        run('ready', *args)
    checks = iter(([], [waiting(root, 1)]))
    monkeypatch.setattr(queue, 'my_jobs', lambda **kw: next(checks))
    with pytest.raises(SystemExit, match='Waiting workers changed'):
        run('ready', *args)
    assert not sent


def test_advance_requires_explicit_run_time_and_count(tmp_path):
    args = ['submit', 'ready', '--papers-only', '--run', str(tmp_path)]
    for extras in (['--ahead', '1'], ['--time', '12:00:00', '--longer', '24:00:00'],
                   ['--time', '12:00:00', '--ahead', '-1'],
                   ['--time', '12:00:00', '--ahead', '1', '--longer', 'bad'],
                   ['--time', '12:00:00', '--ahead', '1', '--mem', '512G'],
                   ['--time', '00:05:00', '--ahead', '1']):
        with pytest.raises(SystemExit) as exc:
            queue.main(args + extras)
        assert exc.value.code == 2
