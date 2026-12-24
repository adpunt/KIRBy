"""General jobs launched earlier must be distinguishable from scheduled jobs."""
from experiments.papers import worker_queue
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
