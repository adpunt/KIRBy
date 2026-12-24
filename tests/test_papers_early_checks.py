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
