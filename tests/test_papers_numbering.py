"""Worker controls must detect a broken installation before a dependent build."""
from pathlib import Path
import subprocess

import pytest

from experiments.papers import check_numbering as checks


@pytest.mark.parametrize('failure', ['heavy', 'light'])
@pytest.mark.parametrize('incorrect', [{'FULL': [1]}, {'CDR1': [1], 'CDR2': [], 'CDR3': [3]}])
def test_anarci_checks_both_controls(failure, incorrect):
    def get_regions(seq):
        if seq == checks.CONTROLS[failure]:
            return incorrect
        return {'CDR1': [1], 'CDR2': [2], 'CDR3': [3]}
    with pytest.raises(ValueError, match=failure):
        checks.check_controls(get_regions)


def test_only_dependent_views_trigger_controls(monkeypatch):
    calls = []
    monkeypatch.setattr(checks, '_check_worker', lambda: calls.append(1))
    checks.require_for(['onehot', 'esm2', 'paratope'])
    assert not calls
    for name in ('esm2_cdr', 'esm2_per_cdr', 'antiberty_cdr', 'structural', 'esm2_entropy_top20'):
        checks.require_for([name])
    assert len(calls) == 5


def test_a_timeout_cannot_count_as_a_success(monkeypatch):
    calls = []
    def invoke(command, check, timeout):
        assert check and timeout > 0 and Path(command[1]).is_file()
        calls.append(True)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
    monkeypatch.setattr(checks.subprocess, 'run', invoke)
    checks._check_worker.cache_clear()
    try:
        with pytest.raises(ValueError, match='ANARCI'):
            checks.require_for(['esm2_cdr'])
        checks.require_for(['esm2_cdr'])
        checks.require_for(['antiberty_cdr'])
        assert len(calls) == 2
    finally:
        checks._check_worker.cache_clear()


def test_first_build_checks_before_a_claim(tmp_path, monkeypatch):
    from experiments.papers import ledger, plan, representation_cache as views
    from slurm_scripts import papers_views, queue_ledgers

    task = 'ginkgo_hic'
    root = tmp_path.resolve() / 'papers'
    settings = ledger.default_settings(root / 'cache', None)
    (root / 'cache/rep_cache').mkdir(parents=True)
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([task]), settings, pointer=False)
    request = views.first_build_request(root, settings, task)
    def fail():
        raise ValueError('ANARCI unavailable')
    monkeypatch.setattr(checks, '_check_worker', fail)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **k: pytest.fail('Unexpected Slurm command'))
    monkeypatch.delenv('KIRBY_PAPERS_GPU', raising=False)
    with pytest.raises(ValueError, match='ANARCI unavailable'):
        papers_views.check_on_allocation(papers_views.worker_args(root, task), queue_ledgers, request)
    current.load()
    step = current.stage_of(current.row(task), 'reps')
    assert step['units']['reps']['attempts'] == 0
