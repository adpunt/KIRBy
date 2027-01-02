"""General jobs launched earlier must be distinguishable from scheduled jobs."""
import pytest

from experiments.papers import ledger, plan, worker_queue
from slurm_scripts import papers_tonight as tonight


def test_check_active_jobs_including_between_calculations(tmp_path, monkeypatch, capsys):
    root = (tmp_path / 'run').resolve()
    repo = tmp_path / 'production'
    logs = repo / 'logs/papers_workers'
    logs.mkdir(parents=True)
    prefix = worker_queue.prefix(root)
    jobs = [dict(cluster='arc', id=n, name=prefix + '7200', state=state)
            for n, state in [('1', 'R'), ('2', 'R'), ('3', 'R'), ('4', 'R'), ('5', 'PD')]]
    jobs.append(dict(cluster='arc', id='6', name='unrelated', state='R'))
    checked = [('arc', 'reps', 'logd', 'reps', {'job': 'arc:1:c1:9'}, 'active'),
               ('arc', 'reps', 'caco2', 'reps', {'job': 'arc:7:c2:2'}, 'timeout')]
    for job, rev in [('1', '12345678'), ('2', '12345678'), ('3', 'aaabbcc'), ('4', 'dddeeff')]:
        folder = root if job != '4' else tmp_path / 'different'
        (logs / f'kp_arc_{job}.out').write_text(f'papers job {job} cluster arc node c1\n'
                                                f'commit {rev}  run {folder}\n')
    calls = []

    def changes(directory, *args):
        assert directory == tonight.TESTS.parent
        assert args[:3] == ('diff', '--no-ext-diff', '--name-only')
        assert args[4:6] == ('HEAD', '--')
        assert set(args[6:]) == set(tonight._worker_paths())
        calls.append(args[3])
        return 'tests/experiments/papers/worker.py' if args[3].startswith('123') else ''

    monkeypatch.setattr(tonight, '_git', changes)
    tonight._active_code(root, repo, checked, jobs)
    text = capsys.readouterr().out
    assert 'launch 12345678 | 2 | job files differ | arc:1, arc:2' in text
    assert 'launch aaabbcc | 1 | job files match' in text
    assert 'launch unknown | 1 | check launch log | arc:4' in text
    assert all(f'arc:{n}' not in text for n in (5, 6, 7))
    assert 'Check active jobs' in text
    assert calls == ['12345678^{commit}', 'aaabbcc^{commit}']


def test_saved_claim_host_and_cluster_must_match(tmp_path, monkeypatch, capsys):
    root = (tmp_path / 'run').resolve()
    logs = tmp_path / 'logs/papers_workers'
    logs.mkdir(parents=True)
    checked = [('arc', 'reps', 'logd', 'reps', {'job': 'arc:2:node1:9'}, 'active')]
    (logs / 'kp_arc_2.out').write_text(f'papers job 2 cluster arc node node2\ncommit 12345678 run {root}\n')
    (logs / 'kp_2.out').write_text(f'papers job 2 cluster htc node node1\ncommit 12345678 run {root}\n')
    tonight._active_code(root, tmp_path, checked, [])
    assert 'launch unknown' in capsys.readouterr().out

    (logs / 'kp_arc_2.out').write_text(f'papers job 2 cluster arc node node1\ncommit 12345678 run {root}\n')
    monkeypatch.setattr(tonight, '_git', lambda *a: '')
    tonight._active_code(root, tmp_path, checked, [])
    text = capsys.readouterr().out
    assert 'job files match' in text
    assert 'Check active jobs' not in text


def _temporary_run(tmp_path):
    current = ledger.PapersLedger(tmp_path)
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    current.init(plan.build_rows(['herg_ki']), cfg, pointer=False)
    return current


@pytest.mark.parametrize('state', ['R', 'CF', 'CG', 'S'])
def test_worker_update_refuses_jobs_between_claims(tmp_path, monkeypatch, state):
    current = _temporary_run(tmp_path)
    before = current.path.read_bytes()
    jobs = [dict(cluster='arc', state=state, id='14381211', name=worker_queue.prefix(tmp_path) + '7200')]
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda *, strict: jobs if strict else [])
    monkeypatch.setattr(tonight.job_status, '_checked_claims', lambda state: iter(()))
    with pytest.raises(ValueError, match='arc:14381211'):
        tonight._check_worker_update(tmp_path)
    assert current.path.read_bytes() == before


@pytest.mark.parametrize('status', ['active', 'unconfirmed'])
def test_worker_update_checks_claims_even_if_job_listing_empty(tmp_path, monkeypatch, status):
    current = _temporary_run(tmp_path)
    before = current.path.read_bytes()
    checked = [('arc', 'search_pruned', 'herg_ki', 'search_f3', {'job': 'arc:14381211:c1:9'}, status)]
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda **kw: [])
    monkeypatch.setattr(tonight.job_status, '_checked_claims', lambda state: iter(checked))
    with pytest.raises(ValueError, match=f'14381211.*herg_ki.*search_f3.*{status}'):
        tonight._check_worker_update(tmp_path)
    assert current.path.read_bytes() == before


def test_waiting_jobs_other_runs_and_final_claims_allow_update(tmp_path, monkeypatch, capsys):
    current = _temporary_run(tmp_path)
    before = current.path.read_bytes()
    jobs = [dict(cluster='arc', state='PD', id='10', name=worker_queue.prefix(tmp_path) + '7200'),
            dict(cluster='arc', state='R', id='11', name='unrelated')]
    checked = [('arc', 'search_pruned', 'logd', 'search_f0', {'job': 'arc:1:c1:9'}, 'timeout'),
               ('htc', 'reps', 'qm9', 'reps', {'job': 'htc:3:c1:7'}, 'other final')]
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda **kw: jobs)
    monkeypatch.setattr(tonight.job_status, '_checked_claims', lambda state: iter(checked))
    tonight._check_worker_update(tmp_path)
    assert 'No active or unconfirmed Papers jobs' in capsys.readouterr().out
    assert current.path.read_bytes() == before


@pytest.mark.parametrize('node', ['arc-login01', 'arc-login02.cluster', 'htc-login01'])
def test_worker_stops_before_setup_on_login(tmp_path, node):
    import os
    from pathlib import Path
    import subprocess

    fake = tmp_path / 'hostname'
    fake.write_text(f'#!/bin/bash\necho {node}\n')
    fake.chmod(0o700)
    (tmp_path / 'setup.sh').write_text('echo setup-started\nexit 7\n')
    script = Path(__file__).resolve().parent / 'slurm_scripts/papers_worker.sh'
    env = dict(os.environ, KIRBY_REPO=str(tmp_path), SLURM_JOB_ID='1234',
               PATH=str(tmp_path) + os.pathsep + os.environ['PATH'])

    def call(*args, view=''):
        return subprocess.run(['bash', str(script), '--run', '/papers/december', *args],
                              env=dict(env, KIRBY_VIEW_REQUEST=view), text=True, capture_output=True)

    for stopped in (call(), call('--max-units', '1'), call('--dry-run', view='requested')):
        assert stopped.returncode == 2 and not stopped.stdout
        assert 'No work claimed.' in stopped.stderr
    preview = call('--dry-run')
    assert preview.returncode == 7 and preview.stdout.strip() == 'setup-started'


@pytest.mark.parametrize('arguments, environment, expected', [
    (['--run', '/papers/december', '--max-units', '1'], '', '/papers/december'),
    (['--no-sync', '--run=/papers/december'], '/papers/other', '/papers/december'),
    (['--run', 'papers/december with spaces'], '/papers/other', 'papers/december with spaces'),
    ([], '/papers/from-env', '/papers/from-env'),
    ([], '', '/papers/november'),
])
def test_worker_prints_the_requested_run(tmp_path, arguments, environment, expected):
    import os
    from pathlib import Path
    import subprocess

    repo = tmp_path.resolve()
    (repo / 'tests/results').mkdir(parents=True)
    (repo / 'tests/results/CURRENT_PAPERS').write_text('/papers/november\n')
    (repo / 'setup.sh').write_text('git() { echo abc12345; }\n')
    hostname = repo / 'hostname'
    hostname.write_text('#!/bin/bash\necho arc-c297\n')
    hostname.chmod(0o700)
    python = repo / 'python'
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    python.chmod(0o700)
    script = Path(__file__).resolve().parent / 'slurm_scripts/papers_worker.sh'
    env = dict(os.environ, KIRBY_REPO=str(repo), KIRBY_PAPERS_RUN=environment,
               KIRBY_VIEW_REQUEST='', PATH=str(repo) + os.pathsep + os.environ['PATH'])
    output = subprocess.check_output(['bash', str(script), *arguments], env=env, text=True)
    assert f'commit abc12345  run {repo / expected}' in output.splitlines()
    if arguments:
        assert output.splitlines()[-len(arguments):] == arguments
