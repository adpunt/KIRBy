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
    monkeypatch.setattr(early, 'session', lambda: None)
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
    monkeypatch.setattr(early.papers_first_checks, '_check_session', lambda: None)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'short')
    with pytest.raises(ValueError, match='interactive'):
        early.run(tmp_path, None, 600)


def test_only_the_isolated_search_can_be_used_for_augmentation(tmp_path, monkeypatch):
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
        for model in ('svm', 'dnn'):
            for method in check.aug.METHODS:
                folder = log.parent / f'{model}_{method}'
                folder.mkdir()
                database = folder / 'results.db'
                database.touch()
                (folder / 'check.json').write_text(json.dumps(dict(
                    model=model, method=method, db=str(database), added=3, metric='rmse')))
        return 0

    def timeout(name, seconds, args, log, env):
        log.write_text('fit\n')
        return None

    monkeypatch.setattr(early.papers_first_checks, '_run', examples)
    assert early.run_augmentation(root, 600)
    monkeypatch.setattr(early.papers_first_checks, '_run', timeout)
    assert not early.run_augmentation(root, 600)
    assert len(list((root / 'logs').glob('check_augmentation_*'))) == 2
    assert all(path.read_bytes() == val for path, val in before.items())
    assert not (root / 'cache').exists()
