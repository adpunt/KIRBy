"""Job reports use synthetic logs and queue replies. No model fits or submissions."""
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.orchestrate import runner
from experiments.papers import job_progress as progress, progress_log as logs
from slurm_scripts import queue_ledgers as queue


START = int(datetime(2026, 12, 23, 12).timestamp())


def stamp(after):
    return datetime.fromtimestamp(START + after).isoformat(timespec='seconds')


def score(i, size=3344, seconds=30.5, model='svm'):
    return (f'      step seconds: build hybrid 28.6, total {seconds}\n'
            f'  [{i}/{size}] {model}/wglobal_power2/treeshap/b=2000/ev=dnn: score=0.6152+/-0.05, dim=1333\n')


@pytest.fixture
def live(tmp_path, capsys):
    root = tmp_path
    log = runner.log_path(root, 'herg_ki', 'search_pruned', 'search_f0')
    log.parent.mkdir()
    log.write_text(f'=== {stamp(0).replace("T", " ")} search.py\n')
    unit = dict(status='running', attempts=1, started=stamp(0), heartbeat=stamp(0),
                job='arc:123:node:8', log=str(log))
    step = dict(name='search_pruned', units=dict(search_f0=unit))
    row = dict(stages=[step], kind='dataset')
    state = dict(rows=dict(herg_ki=row), kind='papers')
    jobs = [dict(id='123', cluster='arc', partition='medium', start=stamp(-16000), left='1-01:00:00',
                 state='R', reason='None', name='general')]

    def check(after, text='', record=True, beat=True):
        if text:
            with log.open('a') as stream:
                stream.write(text)
            os.utime(log, (START + after, START + after))
        if beat:
            unit['heartbeat'] = stamp(after)
        before = deepcopy(state)
        progress.report(root, state, jobs, record=record, details=True, now=START + after)
        assert state == before
        return capsys.readouterr().out

    return SimpleNamespace(**locals())


def test_tonight_tracks_only_live_jobs_and_only_on_request(live, monkeypatch, capsys):
    from slurm_scripts import papers_tonight as tonight

    running = live.step['units']['search_f0']
    ended = dict(running, job='arc:124:node:9')
    live.step['units']['search_f1'] = ended
    checked = [('arc', 'search_pruned', 'herg_ki', key, work, state)
               for key, work, state in [('search_f0', running, 'active'), ('search_f1', ended, 'timeout')]]
    live.check(100, score(90), record=False)
    monkeypatch.setattr(tonight.time, 'time', lambda: START + 100)
    tonight._warnings(live, checked, live.jobs, details=True)
    output = capsys.readouterr().out
    assert 'configuration 90/3344' in output and 'search_f1' not in output
    assert not (live.root / 'logs/progress').exists()
    tonight._warnings(live, checked, live.jobs, track=True)
    assert 'First progress check saved' in capsys.readouterr().out
    live.check(400, score(120), record=False)
    monkeypatch.setattr(tonight.time, 'time', lambda: START + 400)
    live.step['units']['search_f2'] = dict(status='ok')
    tonight._warnings(live, checked, live.jobs, track=True, details=True)
    output = capsys.readouterr().out
    assert 'Progress | 1 running unit' in output and 'search_f1' not in output
    assert '90 to 120 in 5 min' in output and 'search_pruned +1' in output
    assert ended['status'] == 'running'


def test_moleculeace_counts_targets_without_assuming_equal_cost(live):
    live.check(100, 'MoleculeACE progress: 1/30 targets saved\n')
    output = live.check(700, 'MoleculeACE progress: 3/30 targets saved\n')
    assert 'MoleculeACE 3/30 targets saved' in output and '1 to 3 in 10 min' in output
    assert 'per sample' not in output and 'WALL RISK' not in output
    assert 'QUIET' in live.check(1400)


def test_moving_but_slow_and_wall_uses_slurm_time_left(live):
    live.check(100, score(90))
    live.check(400, score(120))
    live.jobs[0]['left'] = '00:40:00'
    output = live.check(700, score(130))
    assert 'SLOW' in output and 'WALL RISK' in output
    assert '120 to 130 in 5 min' in output and 'previously 10.00 s' in output
    assert 'wall left 40 min' in output and 'arc job 123 medium' in output
    assert 'QUIET' not in output and 'CHECK JOB' not in output


def test_summary_saves_progress_and_shows_all_warnings_once_per_job(live, capsys):
    live.check(100, score(90))
    live.check(400, score(120))
    live.jobs[0]['left'] = '00:40:00'
    live.check(700, score(130), record=False)
    progress.report(live.root, live.state, live.jobs, record=True, brief=True, now=START + 700)
    report = capsys.readouterr().out
    assert 'Change in completed' in report and '1 active | 1 needing attention' in report
    assert 'WALL RISK | 1 affected | arc:123' in report
    assert 'SLOW | 1 affected | arc:123' in report
    assert 'configuration 130/' not in report
    assert '130 to 150' in live.check(1000, score(150))


def test_first_report_evidence_without_history(live):
    live.jobs[0]['left'] = '00:55:00'
    out = live.check(1000, score(3048) + score(3049), record=False)
    assert 'configuration 3049/3344 svm 2000 features' in out
    assert '30.50 s per configuration' in out and 'WALL RISK' in out
    assert not (live.root / 'logs/progress').exists()
    out = live.check(1010, score(3061), record=False)
    assert 'WALL RISK' not in out  # intervening positions were skipped


def test_lively_log_and_heartbeat_can_hide_no_progress(live):
    live.check(100, 'ProstT5 progress: 20/480\r')
    out = live.check(730, 'warning\nProstT5 progress: 20/480\r')
    assert 'CHECK PROGRESS' in out and '10 min' in out and 'ProstT5 20/480' in out
    assert 'QUIET' not in out and 'CHECK JOB' not in out
    assert 'CHECK PROGRESS' not in live.check(750, 'ProstT5 progress: 30/480\n')
    out = live.check(1550, beat=False)
    assert 'QUIET' in out and 'CHECK JOB' in out and 'no log output for 13 min' in out


def test_main_process_time_uses_only_own_linux_child(monkeypatch):
    file = Path('/proc/567/stat')

    def read(path):
        assert path == file
        return f'567 (a ) name) S {os.getpid()} 1 2 3 4 5 6 7 8 9 154 66 100 200'.encode()

    monkeypatch.setattr(Path, 'read_bytes', read)
    monkeypatch.setattr(os, 'sysconf', lambda key: 100)
    assert logs._cpu_time(567) == (567, 2200)
    monkeypatch.setattr(Path, 'read_bytes', lambda path: b'567 (other) R 0 1 2')
    assert logs._cpu_time(567) == (0, 0)
    monkeypatch.setattr(Path, 'read_bytes', lambda path: b'')
    assert logs._cpu_time(567) == (0, 0)


def test_quiet_cpu_readings_are_separate_from_manual_checks(live, monkeypatch):
    live.check(1, score(42))
    path, = (p for p in (live.root / 'logs/progress').iterdir() if p.name != 'checks.jsonl')
    assert 'pid' not in json.loads(path.read_text())
    assert 'CPU seconds' not in live.check(620)
    readings = iter([500, 1700, 1700, 1700, 1700])
    monkeypatch.setattr(logs, '_cpu_time', lambda pid: (pid, next(readings)) if pid else (0, 0))

    def observe(after, pid=123):
        logs.observe(live.root, 'herg_ki', live.step['name'], 'search_f0', live.unit,
                     START + after, record=True, pid=pid)

    observe(630)
    live.check(650)
    observe(930)
    assert 'CHECK CPU' not in live.check(940)
    observe(1230)
    assert 'main process used 1.2 CPU seconds in 10 min' in live.check(1240)
    observe(1530)
    out = live.check(1540)
    assert 'CHECK CPU' in out and '0 CPU seconds in 10 min' in out
    assert 'CPU seconds' not in live.check(2200)  # counters are stale
    observe(2250, pid=900)
    assert 'CPU seconds' not in live.check(2260)
    assert 'CHECK CPU' not in live.check(2270, score(43))


def test_new_fit_between_sparse_pruning_counts(live):
    live.check(10, '  fold 0: 200/4000\n')
    out = live.check(800, '  step seconds: other 0.3, total 31.2\n')
    assert 'pruning configuration 200/4000' in out
    assert 'CHECK PROGRESS' not in out and 'QUIET' not in out


def test_search_reports_baselines_before_configuration_counts(live):
    live.check(5, 'Evaluating full-dimension baselines [auc, BIGGER IS BETTER]...\n')
    out = live.check(700, '  esm2 (dim=1280): dnn=0.872, svm=0.851\n')
    assert 'last baseline reported for esm2' in out and 'CHECK PROGRESS' not in out
    quiet = live.check(1310)
    assert 'QUIET' in quiet and 'last baseline reported for esm2' in quiet
    out = live.check(1400, '  Pre-computing importance: 4 methods × 5 folds × 10 reps...\n')
    assert 'feature importance started' in out and 'esm2' not in out
    out = live.check(2100, '  Importance pre-computed in 700.0s (20/20 successful, 0 read from disk)\n')
    assert 'feature importance reported' in out and 'CHECK PROGRESS' not in out
    assert 'allocation scores reported' in live.check(2300, '  Allocation scores pre-computed in 200.0s\n')
    out = live.check(2400, '  Adaptive pruning: evaluating fold 0 for 4000 configs...\n')
    assert 'adaptive pruning started' in out and 'allocation scores' not in out
    assert 'pruning configuration 200/4000' in live.check(2510, '    fold 0: 200/4000\n')
    out = live.check(2600, '  Evaluating 3344 configs (all 5 folds)...\n')
    assert 'scoring across folds started' in out and '200/4000' not in out
    assert 'scoring across folds started' not in live.check(2650, score(1))


def test_prostt5_pace_uses_progress_times_when_first_check_is_late(live):
    live.jobs[0]['left'] = '20:52:00'
    live.check(100, '    ProstT5 progress: 740/4277\n', record=False)
    first = live.check(1000)
    assert 'QUIET' in first and 'wall allows 21.24 s per sequence' in first
    assert 'WALL RISK' not in first
    live.check(1100, '    ProstT5 progress: 760/4277\n', record=False)
    second = live.check(1810)
    assert 'QUIET' in second and 'WALL RISK' in second
    assert '50.00 s per sequence' in second
    assert '740 to 760 in 16 min' in second
    assert '20 sequences between reports take about 16 min' in second
    assert 'more than one warning' in second
    # A different encoder cannot inherit the last ProstT5 position or speed.
    other = live.check(1820, '  Loading SaProt (westlake-repl/SaProt_650M_AF2)...\n')
    assert 'last view mentioned SaProt' in other and 'ProstT5' not in other


def test_esmc_counts_use_separate_times_for_heavy_and_light_sequences(live):
    live.check(100, 'ESM-C-heavy progress: 0/5000\n')
    out = live.check(500, 'ESM-C-heavy progress: 20/5000\n')
    assert 'ESM-C-heavy 20/5000' in out and '20.00 s per sequence' in out
    assert 'WALL RISK' in out
    late = live.check(12500, record=False)
    assert 'next count overdue by 3 h 13 min' in late and 'WALL RISK' in late
    light = live.check(13000, 'ESM-C-heavy progress: 5000/5000\nESM-C-light progress: 0/5000\n')
    assert 'ESM-C-light 0/5000' in light and '20.00 s per sequence' not in light
    assert 'WALL RISK' not in light
    assert '10.00 s per sequence' in live.check(13400, 'ESM-C-light progress: 40/5000\n')


def test_quiet_view_log_shows_new_private_files_only(live):
    live.step.update(name='reps', units={'reps': live.unit})
    live.log = runner.log_path(live.root, 'herg_ki', 'reps', 'reps')
    live.unit.update(log=str(live.log))
    live.log.write_text('  [dedup] embed_esm2_midlayers: 100 -> 90 unique pairs (1x)\n')
    os.utime(live.log, (START + 7, START + 7))
    folder = live.root / 'cache/rep_cache/herg_ki'
    folder.mkdir(parents=True)
    for view, seconds in [('old', -1), ('esm2', 700)]:
        for ext in ('.npy', '.build.json'):
            path = folder / (view + ext)
            path.write_bytes(b'private')
            os.utime(path, (START + seconds, START + seconds))
    (folder / 'interrupted.build.json').write_bytes(b'no array')
    (folder / 'linked.build.json').symlink_to(folder / 'esm2.build.json')
    (folder / 'linked.npy').symlink_to(folder / 'esm2.npy')
    out = live.check(820, record=False)
    assert 'QUIET' in out and 'last view mentioned esm2_midlayers' in out
    assert '1 private view file since start' in out and 'latest esm2 2 min ago' in out
    folder.rename(live.root / 'shared')
    folder.symlink_to(live.root / 'shared')
    assert 'private view file' not in live.check(920)


def test_noise_progress_while_a_fit_is_still_running(live, monkeypatch, capsys):
    from experiments.noise import n07_remediation as n07, noise_identity
    from experiments.noise import d_vs_dprime

    now = 0
    monkeypatch.setattr(n07, 'monotonic', lambda: now)
    monkeypatch.setattr(noise_identity, 'expected_ids', lambda *a: {'logd': 'synthetic'})

    def writer():
        return n07.RowSink(live.root, 'n44_detect_and_clean', 'logd', 'outlier_p05')

    def entry(name):
        return dict(method=name, fold=0, level=1., draw=2, model_input='rf:base_1')

    sink = writer()
    live.check(10, score(94))
    assert sink.write([entry('first')]) == 1
    first = live.check(20, capsys.readouterr().out)
    assert 'noise records saved 1' in first and '94/3344' not in first
    assert 'fold 0 level 1.0 repetition 2 rf:base_1' in first
    now = progress.PROGRESS_EVERY_S - 1
    assert sink.write([entry('second')]) == 1
    assert not capsys.readouterr().out
    now += 1
    assert sink.write([entry('second')]) == 0
    assert not capsys.readouterr().out
    assert sink.write([entry('third')]) == 1
    next_report = live.check(320, capsys.readouterr().out)
    assert '1 to 3 in 5 min' in next_report and '150.00 s per saved record' in next_report
    assert 'WALL RISK' not in next_report and 's per sample' not in next_report

    # Earlier saves and a failed write must never look like new results.
    resumed = writer()
    assert resumed.write([entry('first')]) == 0
    with monkeypatch.context() as check:
        def fail(*args):
            raise OSError('no space')
        check.setattr(d_vs_dprime, 'append_rows', fail)
        with pytest.raises(OSError, match='no space'):
            resumed.write([entry('fourth')])
    assert not capsys.readouterr().out
    assert resumed.write([entry('fourth')]) == 1
    after = live.check(640, capsys.readouterr().out)
    assert 'noise records saved 4' in after and '3 saved before this attempt' in after
    assert '3 to 4' not in after and 's per saved record' not in after
    assert 'QUIET' in live.check(1300)
    final = live.check(1400, '    fold 0 level 1 draw 2: 4 rows, 798s\n')
    assert 'noise records saved' not in final and 'QUIET' not in final


def test_ordinary_noise_writer_keeps_previous_output(tmp_path, monkeypatch, capsys):
    from experiments.noise import n07_remediation as n07

    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    sink = n07.RowSink(tmp_path, 'n44_detect_and_clean', 'logd', 'gaussian')
    assert sink.write([dict(method='standard')]) == 1
    assert not capsys.readouterr().out


def test_noise_completion_replaces_earlier_search_count(live):
    live.check(10, score(94))
    one = live.check(800, '    fold 0 level 0.1 draw 2: 92 rows, 790s\n')
    assert 'fold 0 level 0.1 repetition 2' in one
    assert '94/3344' not in one and 'CHECK PROGRESS' not in one
    two = live.check(1500, '    fold 0 level 0.1 draw 2 dnn:1: 2 graded, 6 rows, 700s\n')
    assert 'fold 0 level 0.1 repetition 2 dnn:1' in two and 'CHECK PROGRESS' not in two


def test_restarts_new_pass_retry_and_rotation(live):
    live.check(100, score(25))
    live.check(400, score(200))
    out = live.check(700, '  Evaluating 3344 configs (all 5 folds)...\n' + score(250))
    assert '200 to 250' not in out and 'SLOW' not in out
    out = live.check(1000, score(255))
    assert 'SLOW' not in out and '250 to 255' in out
    live.unit.update(attempts=2, started=stamp(1100))
    assert '255/3344' not in live.check(1200, 'preparing\n')
    out = live.check(1250, f'=== {stamp(1101).replace("T", " ")} new command\n' + score(300))
    assert '255 to 300' not in out and 'configuration 300/3344' in out
    live.log.rename(live.root / 'first.log')
    assert '300 to 310' not in live.check(1600, score(310))


def test_allowance_and_warning_use_the_same_augmentation_method(live):
    from experiments.papers import ledger

    units = live.step['units']
    units['search_f0__capped'] = units.pop('search_f0')
    units.update(search_f1=dict(status='ok', seconds=100, job='arc:101'),
                 search_f2__capped=dict(status='ok', seconds=500, job='arc:102'),
                 search_f3__uncapped=dict(status='ok', seconds=3000, job='arc:103'),
                 search_f4__capped=dict(status='failed', seconds=7000, job='arc:104'))
    current = ledger.PapersLedger(live.root)
    for suffix, seconds in (('', 120), ('__capped', 600), ('__uncapped', 3600)):
        assert current.required_wall(live.row, 'search_pruned', 'search_f0' + suffix) == seconds
    current.set_remaining_wall(1000)
    assert current.fits_wall('search_pruned', 'search_f0__capped', row=live.row)
    assert not current.fits_wall('search_pruned', 'search_f0__uncapped', row=live.row)
    output = live.check(700, score(22))
    assert 'SLOW' in output and 'longest completed fold 8 min' in output


def test_fast_retry_alone_is_not_a_slowdown_threshold(live):
    units = live.step['units']
    units['search_f3'] = dict(status='ok', attempts=2, seconds=215.7, job='arc:201')
    assert 'SLOW' not in live.check(700, score(22))
    units['search_f3'].update(attempts=1, previous_failures=[dict(status='timeout')])
    assert 'SLOW' not in live.check(800, score(23))
    units['search_f1'] = dict(status='ok', attempts=1, seconds=500, job='arc:202')
    assert 'SLOW' in live.check(900, score(24))
    del units['search_f1']
    units['search_f3'].update(seconds=7000)
    live.jobs[0]['left'] = '01:00:00'
    assert 'WALL RISK' in live.check(1000, score(25))
    assert 'QUIET' in live.check(1700)


def test_cohort_is_scoped_to_matching_model_and_cluster(live):
    live.step['units'].update(search_f1=dict(status='ok', seconds=500, job='arc:201'),
                              search_f2=dict(status='failed', seconds=2000, job='arc:202'),
                              search_f3=dict(status='ok', seconds=3000, job='htc:203'),
                              full__dnn__f2=dict(status='ok', seconds=9000, job='arc:204'))
    out = live.check(700, score(22))
    assert 'SLOW' in out and 'longest completed fold 8 min' in out
    live.jobs[0].update(start=stamp(1))
    assert 'CHECK JOB' in live.check(800, score(23))
    live.jobs[0].update(state='S', start=stamp(-1))
    assert 'Slurm state S' in live.check(850)
    live.jobs[0].update(state='R', cluster='htc')
    assert 'no matching allocation' in live.check(900)


def test_old_attempt_log_and_shared_paths(live):
    live.unit.update(started=stamp(2))
    out = live.check(55, score(21), record=False)
    assert '21/3344' not in out and 'current attempt' in out
    other = live.root / 'elsewhere'
    other.mkdir()
    (live.root / 'logs/progress').symlink_to(other)
    assert 'CHECK LOG' in live.check(60, 'text\n')
    assert not list(other.iterdir())


def test_torn_observation_large_log_and_duplicate_check(live):
    live.check(10, score(42))
    path, = (p for p in (live.root / 'logs/progress').iterdir() if p.name != 'checks.jsonl')
    with path.open('ab') as stream:
        stream.write(b'{"at":\n')
    live.check(10)
    assert len(path.read_bytes().splitlines()) == 2
    out = live.check(1230, 'x' * logs.TAIL + '\n' + score(500))
    assert '500/3344' in out and '42 to 500' not in out
    assert '500/3344' in runner._tail(live.log, 1)


def test_queue_command_includes_warnings_without_extra_requests(live, monkeypatch):
    from experiments.papers import job_status, ledger

    def check_claims(checked):
        assert len(checked) == 1 and checked[0][5] == 'active'
        assert checked[0][4] is live.unit

    def allocation(cluster, ids, *, accounting=False):
        assert cluster == 'arc'
        if accounting:
            assert not ids
            return {}
        assert ids == {'123'}
        return {'123': {('RUNNING', 'medium', stamp(-1200), '')}}

    monkeypatch.setattr(job_status, '_read', allocation)
    snapshot = SimpleNamespace(root=live.root, state=live.state, confirm_timeouts=check_claims,
                               settings=lambda reload=True: ledger.default_settings(live.root / 'cache', None))
    monkeypatch.setattr(queue, 'papers_available', lambda root, view_snapshot: snapshot)
    monkeypatch.setattr(queue, 'papers_candidates', lambda *args: [])
    monkeypatch.setattr(queue, 'print_closed', lambda *args: None)
    monkeypatch.setattr(progress.time, 'time', lambda: START + 1200)
    calls = []

    def listing(cmd, **kwargs):
        assert cmd[0] == 'squeue' and '%L' in cmd[-1] and '%S' in cmd[-1]
        calls.append(cmd[1])
        return 0, f'123|general|R|None|64G|(null)|medium|stat-ecr|04:59|{stamp(-1200)}'

    monkeypatch.setattr(queue, 'run', listing)
    live.check(12, score(300), record=False)
    queue.main(['status', '--run', str(live.root), '--track'])
    out = live.capsys.readouterr().out
    assert '1 recorded running | 1 active in Slurm' in out
    assert 'QUIET' in out and 'WALL RISK' in out
    assert 'wall left 4 min' in out and 'CHECK JOB' in out
    assert calls == ['--clusters=arc', '--clusters=htc']
    assert len(list((live.root / 'logs/progress').iterdir())) == 2


def test_totals_include_work_finished_between_checks(live):
    assert 'First progress check saved' in live.check(60, score(3))
    live.unit.update(status='ok')
    assert 'search_pruned +1' in live.check(660)
    assert 'Change in completed units over 10 min | none' in live.check(1260)


def test_isolated_search_status_and_ledger_progress(live, monkeypatch):
    from experiments.papers import ledger

    live.row.update(priority=1)
    live.check(720, score(1761, 1920, 0.8, 'dnn') + score(1762, 1920, 1.0, 'dnn')
               + score(1763, 1920, 1.9, 'dnn'), record=False)
    saved = json.dumps(live.state)
    (live.root / 'ledger.json').write_text(saved)
    (live.root / 'RUN_SETTINGS.json').write_text('{"worker_smoke":true}')
    monkeypatch.setattr(progress.time, 'time', lambda: START + 720)
    live.jobs[0].update(left='05:14:31')
    monkeypatch.setattr(queue, 'my_jobs', lambda strict: live.jobs)
    monkeypatch.setattr(queue, 'papers_available', lambda *a, **k: pytest.fail('No live plan check'))
    queue.main(['status', '--run', str(live.root)])
    output = live.capsys.readouterr().out
    assert 'Isolated Papers check' in output and 'wall left 5 h 14 min' in output
    assert 'configuration 1763/1920 dnn 2000 features' in output
    assert 'WALL RISK' not in output and 'QUIET' not in output
    assert not (live.root / 'logs/progress').exists()
    ledger.main(['--run', str(live.root), 'progress', '--details', '--track'])
    assert 'configuration 1763/1920' in live.capsys.readouterr().out
    assert (live.root / 'ledger.json').read_text() == saved
    assert (live.root / 'logs/progress/checks.jsonl').is_file()


def test_queue_history_skips_legacy_and_broken_counts(live, capsys):
    # The earlier progress report knew only how many calculations had finished.
    live.check(10)
    path = live.root / 'logs/progress/checks.jsonl'
    original = path.read_bytes()
    assert 'queue' not in json.loads(original)
    counts = dict(waiting=119, active=0, ready=113, uncovered=0)
    progress.report(live.root, live.state, now=START + 20, record=True,
                    active_ids=set(), coverage=counts)
    out = capsys.readouterr().out
    assert 'Change in completed units over 10 s' in out and 'Queue counts saved' in out
    assert path.read_bytes().startswith(original)
    # Other progress reports can run between two job checks.
    live.check(30)
    with path.open('ab') as stream:
        for bad in ([], {}, dict(counts, ready=-1), dict(counts, active=True),
                    dict(counts, uncovered=200), dict(counts, ready=120)):
            stream.write(json.dumps(dict(at=START + 35, ok={}, queue=bad)).encode() + b'\n')
        stream.write(b'{"at":')
    changed = dict(waiting=119, active=1, ready=127, uncovered=8)
    progress.report(live.root, live.state, now=START + 60, record=True,
                    active_ids={id(live.unit)}, coverage=changed)
    out = capsys.readouterr().out
    assert 'Queue over 40 s | active calculations 0 to 1 | ready 113 to 127 | uncovered 0 to 8' in out
    latest = json.loads(path.read_bytes().splitlines()[-1])
    assert latest['queue'] == changed
    before = path.read_bytes()
    progress.report(live.root, live.state, now=START + 60, record=True,
                    active_ids={id(live.unit)}, coverage=changed)
    assert path.read_bytes() == before


def test_first_progress_after_incomplete_log_survives(live):
    live.check(60, score(100))
    path, = (p for p in (live.root / 'logs/progress').iterdir() if p.name != 'checks.jsonl')
    with path.open('ab') as stream:
        stream.write(b'{"at":')
    before = path.read_bytes()
    live.check(360, score(120))
    assert path.read_bytes().startswith(before + b'\n')
    assert json.loads(path.read_bytes().splitlines()[-1])['count'] == 120
    assert '120 to 140' in live.check(660, score(140))


def test_invalid_queue_counts_cannot_change_progress(live):
    live.check(100)
    path = live.root / 'logs/progress/checks.jsonl'
    before = path.read_bytes()
    with pytest.raises(ValueError, match='Inconsistent counts'):
        logs.record_counts(live.root, live.state, START + 150,
                           coverage=dict(waiting=0, active=0, ready=127, uncovered=8))
    assert path.read_bytes() == before


def test_no_changes_to_november_even_with_tracking(live):
    old = live.root / 'run_2026_11_03'
    old.mkdir()
    (old / 'logs').mkdir()
    with pytest.raises(ValueError, match='November'):
        logs.step_counts(old, live.state, START)
    assert not list((old / 'logs').iterdir())


@pytest.mark.parametrize('broken', [True, False])
def test_real_runner_updates_outside_lock_and_keeps_working(live, monkeypatch, broken):
    updates = []
    env = {'KIRBY_PAPERS_RUN': str(live.root)}
    if broken:
        (live.root / 'logs/progress').write_text('cannot use this directory')
    live.unit['started'] = datetime.now().replace(microsecond=0).isoformat()

    class Child:
        calls = 0
        pid = 678

        def wait(self, timeout):
            self.calls += 1
            if self.calls == 1:
                # Simulate child output. The external drive can retain the old
                # modification time while the parent holds its log open.
                timestamp = datetime.fromisoformat(live.unit['started']).timestamp()
                os.utime(live.log, (timestamp, timestamp))
                raise subprocess.TimeoutExpired('example', timeout)
            return 0

    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: Child())
    monkeypatch.setattr(logs, '_cpu_time', lambda pid: (pid, 1450))
    monkeypatch.setattr(runner, 'PROGRESS_EVERY_S', 0)
    result = runner.run_unit('herg_ki', live.row, 'search_pruned', 'search_f0', live.root,
                             heartbeat=lambda: updates.append(True),
                             command_builder=lambda *a: (['example'], env, None))
    assert result['status'] == 'ok' and updates == [True]
    if not broken:
        path, = (live.root / 'logs/progress').iterdir()
        saved = json.loads(path.read_text())
        assert saved['size'] == live.log.stat().st_size
        assert saved['pid'] == Child.pid and saved['cpu_ms'] == 1450


def test_database_scores_are_not_fresh_pruning_configs(live):
    live.check(10, '  fold 0: 200/3360\n')
    result = live.check(700, '  fold 0: 3000/3360 read from the result database instead of re-fitted\n')
    assert '3000 pruning scores read from the database' in result
    assert 'pruning configuration 3000' not in result and 's per configuration' not in result
    result = live.check(730, '    Pruning restart | 2998 scores reused\n')
    assert '2998 pruning scores reused' in result
    result = live.check(950, '    fold 0: 3200/3360\n')
    assert 'pruning configuration 3200/3360' in result and '2998 to 3200' not in result


@pytest.mark.parametrize('pad', [0, logs.TAIL - 7])
def test_detailed_retry_report_reads_only_latest_attempt_and_no_old_counts(live, capsys, pad):
    from experiments.papers import job_status

    def heading(after):
        return f'=== {stamp(after).replace("T", " ")} search_unit.py\n'

    live.state.update(root=str(live.root))
    live.unit.update(status='ok', attempts=2, started=stamp(60), ended=stamp(1200))
    live.log.write_text(heading(0)
        + '    Pruning restart | 24 scores reused\n'
        + '  ResultCache: 32 stored configs reused; computing only the remainder of 180\n'
        + 'x' * pad + heading(60)
        + '    fold 0: RESUMED from checkpoint -- 3000/3360 already scored (path)\n'
        + '    Resuming fold 0: 3000/3360 already done\n'
        + '    Pruning restart | 2998 scores reused\n'
        + '  ResultCache: 1700 stored configs reused; computing only the remainder of 3352 (more)\n'
        + '  ResultCache: 5 stored configs reused; computing only the remainder of 180\n'
        + 'x' * (2 * logs.TAIL) + '\n')
    before = deepcopy(live.state), live.log.read_bytes()
    job_status.retry_history(live.state, [], details=False)
    assert 'Retry |' not in capsys.readouterr().out
    job_status.retry_history(live.state, [], details=True)
    text = capsys.readouterr().out
    assert 'Retry | herg_ki search_pruned search_f0 | attempt 2' in text
    assert '3000 pruning scores found' in text and '2998 pruning scores reused' in text
    assert '1700/3352 scores reused' in text and '5/180 scores reused' in text
    assert '32/180' not in text and '24 pruning scores' not in text
    assert (live.state, live.log.read_bytes()) == before
    live.log.write_text(live.log.read_text() + heading(1250) + '    Pruning restart | 2 scores reused\n')
    job_status.retry_history(live.state, [], details=True)
    assert 'Retry |' not in capsys.readouterr().out


def test_old_worker_checkpoint_count_is_not_reuse(live):
    live.check(60, '    fold 0: RESUMED from checkpoint -- 3000/3360 already scored (path)\n')
    evidence = logs.retry_scores(live.root, 'herg_ki', 'search_pruned', 'search_f0', live.unit)
    assert evidence == ['3000 pruning scores found in the progress file']
    live.unit.update(started=stamp(500))
    assert not logs.retry_scores(live.root, 'herg_ki', 'search_pruned', 'search_f0', live.unit)


def test_new_attempt_after_cut_line_does_not_inherit_last_count(live):
    live.check(10, '    fold 0: 200/3360\npartial message')
    live.unit.update(started=stamp(300), attempts=2)
    text = live.check(305, f'=== {stamp(300).replace("T", " ")} search_unit.py\n')
    assert 'no count' in text and '200/3360' not in text


def test_retry_log_must_belong_to_this_attempt_and_task(live):
    target = live.log.with_suffix('.old')
    live.log.rename(target)
    live.log.symlink_to(target)
    with pytest.raises(ValueError, match='unexpected retry log'):
        logs.retry_scores(live.root, 'herg_ki', 'search_pruned', 'search_f0', live.unit)
    with pytest.raises(ValueError, match='unexpected retry log'):
        logs.retry_scores(live.root, 'herg_ki', 'search_pruned', 'search_f1', live.unit)


@pytest.mark.parametrize('options', [{}, {'summary': True}, {'track': True, 'details': True}])
def test_slow_score_check_does_not_age_job_updates(tmp_path, monkeypatch, capsys, options):
    from experiments.papers import job_status, plan, search_report, search_start, worker_queue
    from slurm_scripts import papers_tonight as tonight
    from test_papers_search_start import _make, _done

    task, key = 'herg_ki', 'search_f2'
    run = _make(tmp_path, plan.PAPER2_DATASETS)
    _done(run, [task])
    search_start.start(run.root, ['search_pruned'], apply=True)
    now = START + 1300
    monkeypatch.setattr(tonight.time, 'time', lambda: now)
    with run.locked():
        stage = run.stage_of(run.row(task), 'search_pruned')
        stage['status'] = 'running'
        stage['units'][key].update(status='running', attempts=1, job='arc:82:a:1',
                                   started=stamp(50),
                                   heartbeat=stamp(1290))

    def checked(state):
        work = run.stage_of(state['rows'][task], 'search_pruned')['units'][key]
        yield 'arc', 'search_pruned', task, key, work, 'active', 'RUNNING', 'medium', None

    def slow_check(live, show_scores):
        nonlocal now
        now += progress.QUIET_SECONDS + 1
        print('Finished reading saved scores')
        return 0

    job = dict(cluster='arc', id='82', name=worker_queue.prefix(run.root) + '172800',
               start=stamp(0), left='1-23:00:00', partition='medium',
               reason='None', state='R', mem_mb=65536)
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda strict: [job])
    monkeypatch.setattr(job_status, '_checked_claims', checked)
    monkeypatch.setattr(search_report, 'completed_pruned', slow_check)
    capsys.readouterr()
    tonight.report(run.root, scores=True, **options)
    first = capsys.readouterr().out
    assert 'Finished reading saved scores' in first and 'CHECK JOB' not in first
    # The heartbeat really is stale at the start of the next report.
    tonight.report(run.root, scores=True, **options)
    second = capsys.readouterr().out
    assert 'Finished reading saved scores' in second and 'CHECK JOB' in second


def test_report_distinguishes_job_updates_from_changes_to_work(live, capsys):
    from slurm_scripts import papers_tonight as tonight

    live.row['claim'] = dict(job=live.unit['job'], heartbeat=stamp(0))
    before = deepcopy(live.state)
    source = deepcopy(live.state)
    row = source['rows']['herg_ki']
    work = row['stages'][0]['units']['search_f0']
    row['claim']['heartbeat'] = work['heartbeat'] = stamp(720)
    current = SimpleNamespace(settings=lambda: {}, load=lambda: deepcopy(source))
    updated = deepcopy(source)
    tonight._finish(current, live, {}, False)
    changed = capsys.readouterr().out
    assert 'Only job update times changed' in changed and 'Work changed' not in changed
    assert live.state == before and source == updated

    # A different attempt, claim or invalid update must still be visible.
    for record, key, value in [(work, 'attempts', 2), (work, 'status', 'ok'),
                               (row['claim'], 'job', 'arc:25:node:8'),
                               (work, 'heartbeat', None), (work, 'heartbeat', stamp(-5))]:
        previous = record[key]
        record[key] = value
        tonight._finish(current, live, {}, False)
        assert 'Work changed' in capsys.readouterr().out
        record[key] = previous
    assert live.state == before and source == updated
