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


def test_search_changes_preserve_the_separate_checks(tmp_path):
    from copy import deepcopy
    root = tmp_path / 'source'
    cfg = ledger.default_settings(root / 'cache', None)
    cfg['experiments_search'] = 'pruned'
    cfg['open_search_tasks'] = ['ginkgo_acsins', 'herg_ki']
    first = early._check_root(root, cfg)
    augmented = deepcopy(cfg)
    augmented['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    augmented['searches']['fast']['augmentation'] = ['uncapped']
    augmented['open_search_tasks'] = ['herg_ki']
    augmented['paused_search_tasks'] = ['ginkgo_acsins']
    augmented['early_experiments'] = {'paper2': ['c01', 'c04'], 'paper3': ['s01']}
    before = deepcopy(augmented)
    assert early._check_root(root, augmented) == first and augmented == before
    different = deepcopy(augmented)
    different['n_outer_folds'] = 4
    assert early._check_root(root, different) != first
    # Already created under an older release after adding augmentation.
    previous = early._check_path(root, augmented, None, None)
    assert previous != first
    previous.mkdir()
    assert early._check_root(root, augmented) == previous
    augmented['searches']['fast']['augmentation'] = ['capped']
    with pytest.raises(ValueError, match='only uncapped'):
        early._check_root(root, augmented)


def test_wait_for_time_and_keep_the_independent_check(tmp_path, monkeypatch):
    monkeypatch.setattr(early, 'session', lambda source: None)
    monkeypatch.setattr(early, 'prepare', lambda *args: tmp_path)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    calls = []

    def verify(root, job, limit, *, activity):
        activity.update(previous='READY', worker_called=True)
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

    source = {'fold': 0, 'metric': 'rmse'}
    monkeypatch.setattr(check.pruned_winners, 'load', lambda *a, **k: source)

    def examples(name, seconds, args, log, env):
        assert name == 'check_augmentation' and seconds == 600
        assert env['KIRBY_PAPERS_RUN'] == str(root)
        assert env['KIRBY_STANDARD_PRUNED'] == '1' and env['CUDA_VISIBLE_DEVICES'] == ''
        assert args == ['--run', str(root), '--directory', str(log.parent)]
        assert log.parent.parent == root / 'logs'
        log.write_text('completed\n')
        _environment(log.parent)
        results = []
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
                results.append(data)
        with pytest.raises(ValueError, match='changed original scores'):
            check._verify_final(root, log.parent, settings, dict(source, fold=1), results)
        assert not (log.parent / 'comparison.json').exists()
        assert not check.progress(root, log.parent)
        assert 'Missing final comparison' in capsys.readouterr().out
        check._verify_final(root, log.parent, settings, source, results)
        return 0

    def timeout(name, seconds, args, log, env):
        log.write_text('fit\n')
        return None

    monkeypatch.setattr(early.papers_first_checks, '_run', examples)
    assert early.run_augmentation(root, 600)
    assert '4/4 feature checks' in capsys.readouterr().out
    finished, = (root / 'logs').glob('check_augmentation_*')
    source['fold'] = 1
    assert not check.progress(root, finished)
    assert 'original search' in capsys.readouterr().out
    source['fold'] = 0
    assert check.progress(root, finished)
    (finished / 'environment_2.json').write_text((finished / 'environment.json').read_text())
    assert not check.progress(root, finished)
    assert 'final comparison' in capsys.readouterr().out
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


def test_interrupted_diagnosis_keeps_observations_and_marks_missing_tasks(tmp_path, capsys):
    from experiments.papers import antibody_diagnostic as diagnosis

    root = tmp_path / 'run'
    folder = root / 'logs' / 'check_ginkgo_123'
    folder.mkdir(parents=True)
    state = {'rows': {}}
    for name in diagnosis.TASKS:
        units = {f'search_f{i}': dict(status='failed', attempts=2, job=f'arc:{i}') for i in range(5)}
        state['rows'][name] = dict(stages=[dict(name='search_pruned', units=units)])
    log = folder / 'check.log'
    log.write_text('Checking failed searches | Ginkgo AC-SINS\n'
                   'Ginkgo AC-SINS | checked 5 of 5 failed outer folds\n'
                   'Checking failed searches | Ginkgo HIC\nOuter fold 0 | training samples\n')
    initial = log.read_bytes()
    early.progress(root, ledger.default_settings(root / 'cache', None), state=state)
    out = capsys.readouterr().out
    assert 'final message missing' in out and 'Ginkgo AC-SINS | checked 5 of 5' in out
    assert 'no complete fold check for AbCoV KD, Ginkgo HIC' in out
    assert 'Earlier check only' in out
    assert str(log) in out and log.read_bytes() == initial


def test_only_a_changed_failed_original_affects_the_saved_diagnosis():
    from io import StringIO
    from experiments.papers import antibody_diagnostic as diagnosis

    task = 'ginkgo_hic'
    units = dict(search_f0=dict(status='failed', attempts=2, job='arc:123', error='error'),
                 search_f1=dict(status='running', attempts=1, job='arc:456'))
    state = dict(rows={task: dict(stages=[dict(name='search_pruned', units=units)])})
    log = (f'{diagnosis.BEGIN}Ginkgo HIC\n'
           f'{diagnosis.IDENTITY}{task} | {diagnosis.attempts(units)}\n'
           f'Ginkgo HIC | checked 1 of 1 failed outer folds\n{diagnosis.FINISH}\n')
    units['search_f1']['status'] = 'ok'
    units['search_f0__capped'] = dict(status='failed', attempts=1, job='arc:457')
    assert diagnosis.read(StringIO(log), state=state)[1]
    units['search_f0']['job'] = 'arc:789'
    lines, ok = diagnosis.read(StringIO(log), state=state)
    assert not ok and 'failed attempts have changed for Ginkgo HIC' in lines[0]


@pytest.mark.parametrize('condition', ['complete', 'incomplete', 'old error', 'missing', 'timeout'])
def test_all_failed_searches_can_use_the_remainder_of_one_allocation(
        tmp_path, monkeypatch, capsys, condition):
    from experiments.papers import antibody_diagnostic as diagnosis

    root = tmp_path / 'run'
    (root / 'logs').mkdir(parents=True)
    monkeypatch.setattr(early, 'session', lambda run: None)
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 3300)
    checks = []

    def run(name, seconds, args, log, env):
        checks.append((name, seconds))
        assert args == ['--run', str(root.resolve()), '--datasets', *diagnosis.TASKS]
        lines = []
        for task, title in diagnosis.TASKS.items():
            if condition == 'missing' and task == 'abcov_kd':
                continue
            lines.append(f'{diagnosis.BEGIN}{title}')
            if task == 'abcov_kd':
                lines.append(f'No failed original {title} folds to inspect.')
            else:
                lines.append(f'{title} | checked 5 of 5 failed outer folds')
        if condition == 'old error':
            lines.append('Ginkgo HIC | current fit still fails on outer folds 2')
        if condition not in ('incomplete', 'timeout'):
            lines.append(diagnosis.FINISH)
        log.write_text('\n'.join(lines) + '\n')
        return None if condition == 'timeout' else 0

    monkeypatch.setattr(early.papers_first_checks, '_run', run)
    command = ['--run', str(root), '--only', 'failed-searches', '--use-remaining']
    assert early.main(command) == int(condition != 'complete')
    assert checks == [('check_ginkgo', 2999)]
    out = capsys.readouterr().out
    assert ('report saved' in out) == (condition == 'complete')
    assert list(root.iterdir()) == [root / 'logs']
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: early.RESERVE + 1)
    assert early.main(command) == 1 and len(checks) == 1
    assert 'WAIT' in capsys.readouterr().out


def test_failed_searches_report_keeps_independent_checks(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'production'
    (root / 'logs').mkdir(parents=True)
    calls = []
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 3300)
    monkeypatch.setattr(early, 'session', lambda source: None)
    monkeypatch.setattr(early, 'prepare', lambda source: tmp_path)
    monkeypatch.setattr(early, 'run_one', lambda root, job, t: not calls.append(job[-1]))

    def diagnostic(name, seconds, args, log, env):
        assert name == 'check_ginkgo'
        assert args == ['--run', str(root.resolve()), '--datasets',
                        'ginkgo_acsins', 'ginkgo_hic', 'abcov_kd']
        log.write_text('Checking failed searches | Ginkgo HIC\n'
                       'Outer fold 2 | training samples\n  Inner fold 1 | groups\n'
                       '  Check | same views | No finite score for gp | constant predictions\n'
                       '  Check | same views | No finite score for gp | constant predictions\n'
                       'Ginkgo HIC | checked 5 of 5 failed outer folds\n'
                       'Checking failed searches | AbCoV KD\n'
                       'Cannot check outer fold 0 | invalid scores\n'
                       'AbCoV KD | incomplete check on outer folds 0\n'
                       'Diagnostic fits only. No changes to ledger attempts, saved scores or settings.\n')
        calls.append(name)
        return 1

    monkeypatch.setattr(early.papers_first_checks, '_run', diagnostic)
    assert early.main(['--run', str(root), '--only', 'failed-searches', 's01']) == 1
    assert calls == ['check_ginkgo', 'reps', 's01']
    lines = capsys.readouterr().out
    assert lines.count('constant predictions') == 1
    assert 'Ginkgo HIC | Outer fold 2 | Inner fold 1' in lines
    assert 'AbCoV KD | Cannot check outer fold 0 | invalid scores' in lines
    assert 'AbCoV KD | incomplete check' in lines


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
        title = 'Ginkgo AC-SINS'
        message = ('  Current selection | 4/4 fits with finite Spearman\n'
                   if exit_code == 0 else '  Current selection | 3/4 fits with finite Spearman\n'
                   'Ginkgo AC-SINS | current fit still fails on outer folds 3\n')
        log.write_text(f'Checking failed searches | {title}\n'
                       'Outer fold 3 | gp\n  2 views | previous selection a, b\n'
                       '  Check | undefined Spearman\n' + message +
                       'Ginkgo AC-SINS | checked 1 of 1 failed outer folds\n' +
                       early.antibody_diagnostic.FINISH + '\n')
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
    if exit_code == 0:
        assert '4/4 fits with finite Spearman' in report
    else:
        assert '3/4 fits with finite Spearman' in report and 'current fit still fails on outer folds 3' in report
    assert ('report saved' in report) == (exit_code == 0)
    assert list(root.iterdir()) == [root / 'logs']
    calls.clear()
    with pytest.raises(SystemExit):
        early.main(['--run', str(root), '--only', 'ginkgo', '--use-remaining'])
    assert calls == []


@pytest.mark.parametrize('change', [None, 'views', 'log', 'exhausted', 'no_attempt'])
def test_one_paper_check_can_retry_a_confirmed_timeout(tmp_path, monkeypatch, capsys, change):
    """Use the normal claim and attempt checks with a synthetic fit. No Slurm calls."""
    import json
    import os
    from _papers_search_fixture import write_views
    from experiments.orchestrate import ledger as base, runner
    from experiments.papers import worker

    monkeypatch.setattr(os, 'environ', {k: v for k, v in os.environ.items()
                                       if not k.startswith(('SLURM_', 'KIRBY_', 'KW_'))})
    monkeypatch.setenv('SLURM_JOB_ID', '456')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setattr(worker.exp_worker, '_DONE', [0])
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: 3600)
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 3000)
    monkeypatch.setattr(base, 'queued_view_jobs', lambda: set())
    monkeypatch.setattr(base, 'refresh_live_jobs', lambda **kw: {'arc': {'456'}, 'htc': set()})
    monkeypatch.setattr(base, 'job_alive', lambda *args: False)
    monkeypatch.setattr(early, 'session', lambda source: None)
    root = tmp_path / 'live'
    cfg = ledger.default_settings(root / 'cache', None)
    cfg.update(experiments_search='pruned')
    live = ledger.PapersLedger(root)
    live.init(plan.build_rows([early.TASK]), cfg, pointer=False)
    isolated = early.prepare(root)
    current = early.see_every_kind.papers_ledger(isolated)
    folder = write_views(current.settings(), early.TASK)
    row = current.row(early.TASK)
    stage = current.stage_of(row, 'reps')
    stage['status'] = 'done'
    reps = runner.log_path(isolated, *early.CASES[0])
    reps.parent.mkdir(exist_ok=True)
    reps.write_text('herg_ki 15/15 COMPLETE\n')
    stage['units']['reps'].update(status='ok', rc=0, attempts=1, log=str(reps))
    job = (early.TASK, 'paper2', 'c01')
    timed = runner.log_path(isolated, *job)
    reason = 'Timed check ended after 600 seconds'
    timed.write_text('different exit\n' if change == 'log' else reason + '\n')
    previous = base.MAX_ATTEMPTS_FAILED if change == 'exhausted' else 1
    current.stage_of(row, 'paper2')['units']['c01'].update(
        status='failed', attempts=previous, job='arc:123', started='start', ended='end',
        error=reason, log=str(timed), seconds=600, rc=124)
    current.save()
    # Opening the unrelated S01 in production must not hide the private check.
    cfg['early_experiments'] = {'paper3': ['s01']}
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    assert early.prepare(root) == isolated
    saved = {p: p.read_bytes() for p in (live.path, root / ledger.SETTINGS_NAME)}
    diagnostic = root / 'logs' / 'check_ginkgo_123'
    diagnostic.mkdir(parents=True)
    diagnostic.joinpath('check.log').write_text('Ginkgo AC-SINS | incomplete check on outer folds 2\n')
    early.progress(root, cfg)
    report = capsys.readouterr().out
    assert 'incomplete check on outer folds 2' in report
    assert ('--only c01 --retry-timeout --use-remaining' in report) == (change not in ('log', 'exhausted'))
    calls = []

    def run(name, row, step, key, path, **kwargs):
        assert path == isolated and timed.read_text().endswith(reason + '\n')
        calls.append((name, step, key))
        # A real error on the second fit must stay visible.
        return dict(status='failed', rc=1, error='fit error', log=str(timed), seconds=2)

    def dispatch(path, program, request, seconds, log, *, expected_retry):
        assert request == job and seconds == 2699
        if change == 'no_attempt':
            return 1
        if change == 'views':
            (folder / '_identity.json').touch()
        return worker.main(['--run', str(path), '--dataset', request[0], '--stage', request[1],
                            '--unit', request[2], '--max-units', '1', '--no-sync', '--mem-gb', '64',
                            '--unit-timeout', str(seconds), '--expected-smoke-retry', expected_retry])

    monkeypatch.setattr(worker.runner, 'run_unit', run)
    monkeypatch.setattr(early.see_every_kind, 'worker_call', dispatch)
    flags = ['--run', str(root), '--only', 'c01']
    assert early.main(flags) == 1 and not calls
    output = capsys.readouterr().out
    assert 'VERIFIED SAVED RESULT | herg_ki reps reps' in output
    assert ('PREVIOUS TIMEOUT | herg_ki paper2 c01' in output) == (change != 'log')
    with pytest.raises(SystemExit):
        early.main(flags + ['s01', '--retry-timeout'])
    if change in ('log', 'exhausted'):
        with pytest.raises(SystemExit):
            early.main(flags + ['--retry-timeout', '--use-remaining'])
    else:
        assert early.main(flags + ['--retry-timeout', '--use-remaining']) == 1
    assert calls == ([] if change else [job])
    if change == 'no_attempt':
        assert 'No new retry attempt recorded' in capsys.readouterr().out
    if change in (None, 'no_attempt'):
        record = json.loads((isolated / 'early_checks.jsonl').read_text().splitlines()[-1])
        assert record['previous'] == 'TIMEOUT' and record['worker_called']
        assert record['word'] == 'FAILED'
    current.load()
    row = current.row(early.TASK)
    tried = current.stage_of(row, 'paper2')['units']['c01']
    assert tried['attempts'] == previous + len(calls) and row['claim'] is None
    assert all(work['attempts'] == 0 for stage in row['stages'] for key, work in stage['units'].items()
               if key not in ('c01', 'reps'))
    assert all(p.read_bytes() == content for p, content in saved.items())
