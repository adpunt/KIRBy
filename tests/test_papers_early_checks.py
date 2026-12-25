"""Independent paper checks must leave the running ledger untouched."""
import pytest

from experiments.papers import ledger, plan
from slurm_scripts import papers_early_checks as early


def test_five_folds_without_any_search(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    root = tmp_path / 'production'
    shared = tmp_path / 'shared'
    shared.mkdir()
    settings = ledger.default_settings(root / 'cache', shared)
    settings['experiments_search'] = 'pruned'
    settings['open']['search_pruned'] = True
    del settings['open'][plan.REDUCED_STEP]
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([early.TASK]), settings, pointer=False)
    before = {p: p.read_bytes() for p in (current.path, root / ledger.SETTINGS_NAME)}
    copy = early.prepare(root)
    assert copy.parent == tmp_path and copy != root and early.prepare(root) == copy
    assert all(path.read_bytes() == val for path, val in before.items())
    assert not ledger.CURRENT_PAPERS_FILE.exists()
    with pytest.raises(ValueError):
        early.prepare(copy)


def test_wait_for_time_and_keep_the_independent_check(tmp_path, monkeypatch):
    monkeypatch.setattr(early, 'session', lambda source: None)
    monkeypatch.setattr(early, 'prepare', lambda *args: tmp_path)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    calls = []

    def verify(root, job, limit):
        calls.append(job)
        return ('FAILED', 'bad views') if job[1] == 'reps' else ('FINISHED', 'ok')

    monkeypatch.setattr(early.see_every_kind, 'check_paper_unit', verify)
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 900)
    assert early.run(tmp_path, tmp_path, 600) == 1
    assert not calls
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 901)
    assert early.run(tmp_path, tmp_path, 600) == 1
    assert calls == [early.CASES[0], early.BENCHMARK]


def test_no_job_on_login_or_in_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(early.papers_first_checks.socket, 'gethostname', lambda: 'arc-login02')
    with pytest.raises(ValueError, match='No check started') as error:
        early.run(tmp_path, None, 600)
    assert f'--mem 64G --time 00:59:00 --run {tmp_path}' in str(error.value)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(early.papers_first_checks, '_check_session', lambda **kwargs: None)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'short')
    with pytest.raises(ValueError, match='interactive'):
        early.run(tmp_path, None, 600)


def test_choose_remaining_checks_on_short_session(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(early, 'session', lambda source: None)
    monkeypatch.setattr(early, 'prepare', lambda source, data=None: tmp_path)
    monkeypatch.setattr(early, 'run_one', lambda root, job, seconds: not calls.append(job[2]))
    monkeypatch.setattr(early, 'run_augmentation', lambda *a: not calls.append('augmentation'))
    monkeypatch.setattr(early, 'timed_out', lambda *a: not calls.append('saved-work'))
    flags = ['--run', str(tmp_path), '--check', str(tmp_path), '--saved-work',
             '--moleculeace-dir', str(tmp_path)]
    assert early.main(flags) == 0
    assert calls == ['augmentation', 'saved-work', 'reps', 's01', 'c04', 'c01', early.BENCHMARK[2]]
    calls.clear()
    assert early.main(flags + ['--only', 'augmentation']) == 0
    assert calls == ['augmentation']
    calls.clear()
    assert early.main(flags + ['--only', 's01', 'c01']) == 0
    assert calls == ['reps', 's01', 'c01']
    calls.clear()
    assert early.main(['--run', str(tmp_path), '--only', 'saved-work']) == 0
    assert calls == ['saved-work']
    with pytest.raises(SystemExit):
        early.main(['--run', str(tmp_path), '--only', 'augmentation'])
    assert calls == ['saved-work']


def _environment(directory):
    import json
    (directory / '.lock').touch()
    (directory / 'environment.json').write_text(json.dumps(dict(
        run=str(directory.parent.parent), revision='ab123456', files={'file': 'sha'},
        machine='x86_64', settings={'KIRBY_STANDARD_PRUNED': '1'},
        version='3.11', versions={'torch': '2.2.2'})))


def test_only_the_isolated_search_can_be_used_for_augmentation(tmp_path, monkeypatch, capsys):
    import hashlib
    import sqlite3
    import json
    from experiments.papers import check_augmentation as check

    root = tmp_path / 'separate'
    current = ledger.PapersLedger(root)
    settings = ledger.default_settings(root / 'cache', None)
    settings['open']['search_pruned'] = True
    current.init(plan.build_rows([early.TASK]), settings, pointer=False)
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 3600)
    with pytest.raises(ValueError, match='separate hERG Ki'):
        early.run_augmentation(root, 600)
    settings['worker_smoke'] = True
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    with pytest.raises(ValueError, match='Finish the isolated'):
        early.run_augmentation(root, 600)
    original = current.stage_of(current.row(early.TASK), 'search_pruned')
    original['units']['search_f0']['status'] = 'ok'
    current.save()
    before = {p: p.read_bytes() for p in (current.path, root / ledger.SETTINGS_NAME)}

    def examples(name, seconds, args, log, env):
        assert name == 'check_augmentation' and seconds == 600
        assert env['KIRBY_PAPERS_RUN'] == str(root)
        assert env['KIRBY_STANDARD_PRUNED'] == '1' and env['CUDA_VISIBLE_DEVICES'] == ''
        assert args == ['--run', str(root), '--directory', str(log.parent)]
        assert log.parent.parent == root / 'logs'
        log.write_text('completed\n')
        _environment(log.parent)
        for model in ('svm', 'dnn'):
            for method in check.aug.METHODS:
                folder = log.parent / f'{model}_{method}'
                folder.mkdir()
                digest = check._request(folder, {'fold': 0}, {'budgets': [10]})
                db = check.full_budget._database(folder, 'herg_ki', 5, 0)
                db.parent.mkdir()
                with sqlite3.connect(db) as conn:
                    conn.execute('CREATE TABLE results(model TEXT, aug_strategy TEXT, score_mean REAL)')
                    conn.execute('INSERT INTO results VALUES (?,?,.45)', (model, method))
                data = dict(model=model, method=method, score=.45, db=str(db),
                            metric='rmse', features=10, added=3)
                data['verified_sha256'] = check._digest([digest, data, hashlib.sha256(db.read_bytes()).hexdigest()])
                (folder / 'check.json').write_text(json.dumps(data))
        return 0

    def timeout(name, seconds, args, log, env):
        log.write_text('fit\n')
        return None

    monkeypatch.setattr(early.papers_first_checks, '_run', examples)
    assert early.run_augmentation(root, 600)
    assert '4/4 feature checks' in capsys.readouterr().out
    monkeypatch.setattr(early.papers_first_checks, '_run', timeout)
    assert not early.run_augmentation(root, 600)
    message = capsys.readouterr().out
    assert 'cannot resume' in message and '--resume-augmentation' not in message
    assert len(list((root / 'logs').glob('check_augmentation_*'))) == 2
    assert all(path.read_bytes() == val for path, val in before.items())
    assert not (root / 'cache').exists()
    folder, = (d for d in (root / 'logs').glob('check_augmentation_*') if not (d / '.lock').exists())
    _environment(folder)

    def continue_check(name, seconds, args, log, env):
        assert seconds == 3299
        assert args == ['--run', str(root), '--directory', str(folder), '--resume']
        assert log.parent == folder and log.name != 'check.log'
        return timeout(name, seconds, args, log, env)

    monkeypatch.setattr(early.papers_first_checks, '_run', continue_check)
    assert not early.run_augmentation(root, None, folder.name)
    assert f'--resume-augmentation {folder.name}' in capsys.readouterr().out

    def damaged(name, seconds, args, log, env):
        examples(name, seconds, args, log, env)
        file = log.parent / 'dnn_capped' / 'check.json'
        file.write_text(json.dumps(dict(json.loads(file.read_text()), score=.40)))
        return 0
    monkeypatch.setattr(early.papers_first_checks, '_run', damaged)
    assert not early.run_augmentation(root, 600)
    message = capsys.readouterr().out
    assert 'could not verify' in message and 'FINISHED' not in message
    for bad in ('../other', 'check_augmentation_../a', str(folder), 'check_augmentation_missing'):
        with pytest.raises(ValueError, match='previous check'):
            early.run_augmentation(root, 600, bad)


def test_timeout_counts_only_verified_sequence_predictions(tmp_path, monkeypatch):
    from experiments.papers import check_antibody_views, timeout_progress
    from kirby.representations import protein

    folder = tmp_path / 'cache' / 'prostt5_3di'
    folder.mkdir(parents=True)
    monkeypatch.setattr(check_antibody_views, '_sequences',
                        lambda task, cache: (['AC', ' ac ', 'DE'], ['FG', 'DE', '']))
    seq = 'AC'
    path = folder / f'checked_v2_{protein._seq_hash(seq)}.3di'
    path.write_bytes(b'ac')
    marker = path.with_suffix('.3di.sha256')
    marker.write_bytes(protein._prediction_digest(path, ('ProstT5', seq), b'ac'))
    message = timeout_progress.sequences(tmp_path, 'flab_binding_adams')
    assert '2 left' in message and '1/3' in message
    path.write_bytes(b'xx')
    with pytest.raises(ValueError, match='ProstT5'):
        timeout_progress.sequences(tmp_path, 'flab_binding_adams')


def test_timeout_report_skips_active_and_changed_attempts(tmp_path, monkeypatch, capsys):
    from experiments.papers import timeout_progress as saved

    root = tmp_path / 'production'
    current = ledger.PapersLedger(root)
    settings = ledger.default_settings(root / 'cache', None)
    current.init(plan.build_rows([early.TASK]), settings, pointer=False)
    step = current.stage_of(current.row(early.TASK), 'search_pruned')
    claims = []
    for i, status in enumerate(('timeout', 'active', 'unconfirmed', 'timeout')):
        key = f'search_f{i}'
        unit = step['units'][key]
        unit.update(status='running', job=f'arc:{i}:node:1', attempts=1)
        claims.append(('arc', 'search_pruned', early.TASK, key, unit.copy(), status))
    current.save()
    monkeypatch.setattr(saved.job_status, '_checked_claims', lambda state: claims)
    calls = []

    def check(root, settings, task, name, key):
        calls.append(key)
        if key == 'search_f3':
            step['units'][key].update(job='arc:999:node:1', attempts=2)
            current.save()
            raise ValueError('obsolete failure')
        return '3 recorded scores'

    monkeypatch.setattr(saved, 'saved_work', check)
    assert saved.report(root) == 1
    assert calls == ['search_f0', 'search_f3']
    output = capsys.readouterr().out
    assert '3 recorded scores' in output and 'Slurm did not confirm' in output
    assert 'Changed | 3' in output and 'obsolete failure' not in output


def test_augmentation_progress_counts_scores_separately_from_rebuilt_features(tmp_path, capsys):
    import hashlib
    import json
    import sqlite3
    from experiments.papers import check_augmentation as check

    folder = tmp_path / 'logs' / 'check_augmentation_one'
    root = folder / 'dnn_capped'
    db = check.full_budget._database(root, 'herg_ki', 5, 0)
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE results(model TEXT, aug_strategy TEXT, score_mean REAL)')
        conn.commit()
    (folder / 'environment.json').write_text(json.dumps(dict(run=str(tmp_path), revision='6dd51f30')))
    before = db.stat()
    check.progress(tmp_path)
    output = capsys.readouterr().out
    assert '0/4 scores saved' in output and 'cannot resume' in output
    assert before.st_mtime_ns == db.stat().st_mtime_ns
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO results VALUES ('dnn','capped',.45)")
    _environment(folder)
    request = dict(inputs={'fold': 0}, configuration={'budgets': [10]})
    (root / 'request.json').write_text(json.dumps(request))
    check.progress(tmp_path)
    output = capsys.readouterr().out
    assert '1/4 scores saved' in output and '0/4 feature checks' in output
    assert '--resume-augmentation check_augmentation_one' in output
    data = dict(model='dnn', method='capped', score=.45, db=str(db), metric='rmse', features=10, added=3)
    data['verified_sha256'] = check._digest([check._digest(request), data,
                                             hashlib.sha256(db.read_bytes()).hexdigest()])
    (root / 'check.json').write_text(json.dumps(data))
    check.progress(tmp_path)
    output = capsys.readouterr().out
    assert '1/4 feature checks' in output and 'inner RMSE 0.45' in output
    import fcntl
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not check.progress(tmp_path)
        message = capsys.readouterr().out
        assert 'in use' in message and '--resume-augmentation' not in message
    (root / 'request.json').write_text(json.dumps(dict(request, configuration={'budgets': [20]})))
    assert not check.progress(tmp_path)
    assert 'could not verify' in capsys.readouterr().out
    (root / 'request.json').write_text(json.dumps(request))
    with sqlite3.connect(db) as conn:
        conn.execute('DELETE FROM results')
    assert not check.progress(tmp_path)
    message = capsys.readouterr().out
    assert 'Missing score' in message and '--resume-augmentation' not in message

def test_no_donor_chosen_needs_real_validation_scores():
    from experiments.papers import check_augmentation as check

    assert check.checked_choice(dict(added=0, admission_scores={'0': -.6, '5': -.7}))
    assert check.checked_choice(dict(added=0, admission_scores={'0': -.6, '5': -.6}))
    assert check.checked_choice(dict(added=5, admission_scores={'0': -.6, '5': -.5}))
    for scores in (None, {}, {'0': -.6}, {'0': -.6, '5': float('nan')}, {'0': -.6, '5': -.5}):
        assert not check.checked_choice(dict(added=0, admission_scores=scores))


@pytest.mark.parametrize('exit_code', [0, 1, None])
def test_augmentation_gets_remaining_time_after_independent_checks(
        tmp_path, monkeypatch, capsys, exit_code):
    root = tmp_path / 'production'
    check = tmp_path / 'isolated'
    (root / 'logs').mkdir(parents=True)
    check.mkdir()
    calls = []
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 3300)
    monkeypatch.setattr(early, 'session', lambda source: None)
    monkeypatch.setattr(early, 'prepare', lambda source, data=None: check)
    monkeypatch.setattr(early, 'run_one', lambda root, job, t: not calls.append((job[-1], t)))
    monkeypatch.setattr(early, 'run_augmentation',
                        lambda root, limit, resume: not calls.append(('augmentation', limit)))

    def diagnostic(name, seconds, args, log, env):
        assert name == 'check_ginkgo' and args == ['--run', str(root.resolve())]
        assert env['CUDA_VISIBLE_DEVICES'] == '' and env['KIRBY_PAPERS_GPU'] == '0'
        assert log.parent.parent == root.resolve() / 'logs'
        log.write_text('Outer fold 3 | gp\n  2 views | previous selection a, b\n'
                       '  Check | undefined Spearman\n'
                       '  Current selection | 3/4 fits with finite Spearman\n'
                       'Ginkgo AC-SINS | current fit still fails on outer folds 3\n')
        calls.append(('ginkgo', seconds))
        return exit_code

    monkeypatch.setattr(early.papers_first_checks, '_run', diagnostic)
    args = ['--run', str(root), '--check', str(check), '--moleculeace-dir', str(tmp_path),
            '--only', 'augmentation', 's01', 'c01', 'c04', 'moleculeace', 'ginkgo', '--use-remaining']
    assert early.main(args) == int(exit_code != 0)
    assert calls == [('ginkgo', 600), ('reps', 600), ('s01', 600), ('c04', 600),
                     ('c01', 600), (early.BENCHMARK[2], 600), ('augmentation', None)]
    report = capsys.readouterr().out
    assert 'previous selection a, b' in report and 'undefined Spearman' in report
    assert '3/4 fits with finite Spearman' in report and 'current fit still fails on outer folds 3' in report
    assert ('report saved' in report) == (exit_code == 0)
    assert list(root.iterdir()) == [root / 'logs']
    calls.clear()
    with pytest.raises(SystemExit):
        early.main(['--run', str(root), '--only', 'ginkgo', '--use-remaining'])
    assert calls == []
