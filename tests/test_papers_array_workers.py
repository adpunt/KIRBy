"""A job originally submitted for another study can run the standard Papers worker."""
from datetime import datetime
from types import SimpleNamespace

import pytest


from experiments.orchestrate import ledger as base
from experiments.papers import job_progress, job_status, worker_queue
from slurm_scripts import queue_ledgers as queue


START = '2026-12-28T13:59:00'
CLAIM = '2026-12-28T14:04:00'
END = '2026-12-28T19:17:00'


def claimed():
    unit = dict(status='running', attempts=1, job='arc:731:compute:11',
                heartbeat=CLAIM, started=CLAIM)
    return dict(rows={'example': dict(stages=[
        dict(name='search_pruned', units={'search_f0': unit})])})


def test_running_element_confirmed_without_reading_the_end_of_another_element(monkeypatch):
    calls = []

    def slurm(args, **kwargs):
        calls.append(args[0])
        if args[0] == 'squeue':
            assert '--jobs=731' in args
            ident = '731' if args[args.index('-o')+1].startswith('%A|') else '700_3'
            stdout = f'{ident}|RUNNING|medium|{START}\n'
        else:
            stdout = f'732|TIMEOUT|medium|{START}|{END}\n'
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(job_status.subprocess, 'run', slurm)
    work = claimed()
    checked = list(job_status._checked_claims(work))
    assert checked[0][5:7] == ('active', 'RUNNING')
    assert list(job_status.timeout_retries(work, checked=checked)) == []
    assert calls == ['squeue']


def test_another_array_element_does_not_keep_a_timeout_active(monkeypatch):
    def slurm(args, **kwargs):
        if args[0] == 'squeue':
            stdout = f'733|RUNNING|medium|{START}\n'
        else:
            assert any('JobIDRaw' in field for field in args)
            stdout = f'731|TIMEOUT|medium|{START}|{END}\n'
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(job_status.subprocess, 'run', slurm)
    assert list(job_status.timeout_retries(claimed())) == [('example', 'search_pruned', 'search_f0')]


def test_worker_cannot_take_an_array_claim_while_another_process_is_running(monkeypatch):
    def query(args, **kwargs):
        value = '731' if args[args.index('-o')+1].startswith('%A ') else '700_3'
        stdout = f'CLUSTER: arc\nJOBID STATE NAME\n{value} RUNNING F45\nCLUSTER: htc\nJOBID STATE NAME\n'
        return SimpleNamespace(returncode=0, stdout=stdout, stderr='')

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'papers')
    monkeypatch.setenv('SLURM_JOB_ID', '800')
    monkeypatch.setattr(base, '_LIVE', dict(t=0, queried=None, jobs=None))
    monkeypatch.setattr(base, '_ALIVE_CACHE', {})
    monkeypatch.setattr(base.subprocess, 'run', query)
    live = base.refresh_live_jobs(force=True)
    assert live == {'arc': {'731'}, 'htc': set()}
    assert base.job_alive('arc:731:compute:11', '2001-01-01T00:00:00')
    assert not base.job_alive('arc:700:compute:11', '2001-01-01T00:00:00')
    assert not base.job_alive('htc:731:compute:11', '2001-01-01T00:00:00')


def test_progress_matches_allocation_but_retains_array_name_for_other_commands(monkeypatch, tmp_path, capsys):
    def query(args, **kwargs):
        assert args[0] == 'squeue'
        if '--clusters=htc' in args:
            return 0, ''
        fields = {'%i': '700_3', '%A': '731', '%j': 'F45', '%t': 'R', '%r': 'None',
                  '%m': '64G', '%E': '', '%P': 'medium', '%a': 'stat-ecr',
                  '%L': '10:09:31', '%S': START}
        fmt = args[args.index('-o')+1]
        active = '|'.join(fields[part] for part in fmt.split('|'))
        fields.update({'%i': '700_[5-9]', '%A': '700', '%t': 'PD', '%r': 'Priority'})
        waiting = '|'.join(fields[part] for part in fmt.split('|'))
        return 0, active + '\n' + waiting + '\n'

    monkeypatch.setattr(queue, 'run', query)
    jobs = queue.my_jobs(strict=True)
    assert [j['id'] for j in jobs] == ['700_3', '700_[5-9]']
    assert not worker_queue.pending(tmp_path, jobs)
    job_progress.report(tmp_path, claimed(), jobs, now=int(datetime.fromisoformat(CLAIM).timestamp()),
                        details=True)
    report = capsys.readouterr().out
    assert 'arc job 731 medium' in report and 'wall left 10 h 9 min' in report
    assert 'CHECK JOB' not in report


def test_only_recorded_handoffs_are_checked_between_claims(tmp_path, monkeypatch, capsys):
    from experiments.papers import cache_history, ledger, plan, worker
    from slurm_scripts import papers_install, papers_tonight

    live = ledger.PapersLedger(tmp_path.resolve() / 'run with spaces')
    live.init(plan.build_rows(['herg_ki']), ledger.default_settings(live.root / 'cache', None),
              pointer=False)
    root = live.root
    jobs = [dict(id='700_3', allocation_id='731', cluster='arc', name='F45', state='R'),
            dict(id='700_7', allocation_id='707', cluster='arc', name='F45', state='R')]
    monkeypatch.setattr(queue, 'my_jobs', lambda **kwargs: jobs)
    monkeypatch.setattr(job_status, '_checked_claims', lambda state: iter(()))
    monkeypatch.setattr(papers_install, 'head', lambda repo: '4' * 40)
    monkeypatch.setattr(papers_tonight, '_git', lambda *args: '')
    monkeypatch.setenv('SLURM_ARRAY_JOB_ID', '700')
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '3')
    before = live.path.read_bytes()
    papers_tonight._check_worker_update(root)
    assert not list(cache_history.array_workers(root, jobs))
    worker._array_launch(root, 'arc:731:compute:11')
    path = cache_history.array_log(root, 'arc', '731')
    assert 'array 700_3' in path.read_text()
    assert list(cache_history.array_workers(root, jobs)) == [('arc', '731')]
    assert not list(cache_history.array_workers(root, [dict(jobs[0], state='PD')]))
    assert not list(cache_history.array_workers(root, [dict(jobs[0], cluster='htc')]))
    with pytest.raises(ValueError, match='arc:731'):
        papers_tonight._check_worker_update(root)
    assert papers_tonight._active_code(root, tmp_path, [], jobs)
    assert 'launch ' + '4' * 40 in capsys.readouterr().out
    assert not papers_tonight._active_code(root, tmp_path, [
        ('arc', 'reps', 'herg_ki', 'reps', {'job': 'arc:731:other:11'}, 'active')], jobs)
    assert live.path.read_bytes() == before
    assert not worker_queue.pending(root, jobs)


def test_array_record_does_not_change_an_earlier_log(tmp_path, monkeypatch, capsys):
    from experiments.papers import cache_history, worker
    from slurm_scripts import papers_install

    root = tmp_path.resolve()
    filename = cache_history.array_log(root, 'arc', '731')
    job = 'arc:731:compute:11'
    monkeypatch.delenv('SLURM_ARRAY_JOB_ID', raising=False)
    worker._array_launch(root, job)
    assert not filename.exists()
    monkeypatch.setenv('SLURM_ARRAY_JOB_ID', '700')
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '3')
    monkeypatch.setattr(papers_install, 'head', lambda repo: '5' * 40)
    worker._array_launch(root, job)
    original = filename.read_bytes(), filename.stat().st_mtime_ns
    worker._array_launch(root, job)
    monkeypatch.setattr(papers_install, 'head', lambda repo: '6' * 40)
    worker._array_launch(root, job)
    assert 'Keep the existing launch log' in capsys.readouterr().out
    assert (filename.read_bytes(), filename.stat().st_mtime_ns) == original
    linked = cache_history.array_log(root, 'arc', '732')
    linked.symlink_to(filename)
    worker._array_launch(root, 'arc:732:compute:21')
    assert 'Keep the existing launch log' in capsys.readouterr().out
    assert cache_history._revision(root, root, 'x', 'arc:732', {}) == 'unknown'
    assert (filename.read_bytes(), filename.stat().st_mtime_ns) == original


@pytest.mark.parametrize('job_id', ['700', '731'])
def test_array_clock_requests_only_the_current_element(monkeypatch, job_id):
    from experiments import worker

    def query(args, **kwargs):
        # The array's parent number can also be one running allocation's number.
        job = args[args.index('-j') + 1]
        if job == '700':
            return SimpleNamespace(returncode=0, stdout='00:45\n12:00:00\n')
        assert job == '700_3'
        assert args[args.index('-o') + 1] == '%A|%L'
        return SimpleNamespace(returncode=0, stdout=f'CLUSTER: arc\n{job_id}|00:45\n')

    monkeypatch.setenv('SLURM_JOB_ID', job_id)
    monkeypatch.setenv('SLURM_ARRAY_JOB_ID', '700')
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '3')
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    monkeypatch.setattr(worker.subprocess, 'run', query)
    assert worker.remaining_wall_s() == 45


@pytest.mark.parametrize('reply', ['731|00:45\n735|12:00:00', '735|12:00:00',
                                   '731|00:65', '731|INVALID', '731|', '12:00:00', ''])
def test_array_clock_rejects_ambiguous_or_malformed_times(monkeypatch, reply):
    from experiments import worker

    monkeypatch.setenv('SLURM_JOB_ID', '731')
    monkeypatch.setenv('SLURM_ARRAY_JOB_ID', '700')
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '3')
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    monkeypatch.setattr(worker.subprocess, 'run', lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout=reply))
    assert worker.remaining_wall_s() is None


def test_array_end_time_uses_the_allocation_clock_first(monkeypatch):
    from experiments import worker

    monkeypatch.setenv('SLURM_JOB_ID', '731')
    monkeypatch.setenv('SLURM_ARRAY_JOB_ID', '700')
    monkeypatch.delenv('SLURM_ARRAY_TASK_ID', raising=False)
    monkeypatch.setattr(worker.subprocess, 'run', lambda *a, **kw: pytest.fail('ambiguous array'))
    monkeypatch.setattr(worker.time, 'time', lambda: 810)
    monkeypatch.setenv('SLURM_JOB_END_TIME', '830')
    assert worker.remaining_wall_s() == 20
    monkeypatch.delenv('SLURM_JOB_END_TIME')
    assert worker.remaining_wall_s() is None
