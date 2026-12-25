"""Check the earlier December plan against the additions for activity cliffs."""
from copy import deepcopy

import pytest

from experiments.papers import audit, early_experiments, ledger, paper_start, plan
from slurm_scripts import queue_ledgers


LATER = {'coefficient_overlap', 'substitution_effects', 'prediction_intervals'}


@pytest.fixture
def earlier(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    run = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(run.root / 'cache', None)
    settings['open']['search_pruned'] = True
    settings['experiments_search'] = 'pruned'
    del settings['open'][plan.REDUCED_STEP]
    rows = plan.build_rows()
    for row in rows.values():
        if row['kind'] != 'dataset':
            continue
        row['stages'].remove(run.stage_of(row, plan.REDUCED_STEP))
        for key in LATER:
            run.stage_of(row, 'paper3')['units'].pop(key, None)
    run.init(rows, settings, pointer=False)
    run.load()
    # Exercise the compatibility check on both sides of the change to the plan.
    original = plan.build_row

    def expanded(name, *args, **kwargs):
        row = original(name, *args, **kwargs)
        units = run.stage_of(row, 'paper3')['units']
        if 'cliff_sets' in units:
            keys = {'coefficient_overlap'} if row['task_type'] == 'classification' else LATER
            for key in keys:
                units.setdefault(key, plan.OP._unit())
        return row

    monkeypatch.setattr(plan, 'build_row', expanded)
    return run


def test_closed_cliffs_leave_queue_and_separate_experiments_available(earlier, capsys, monkeypatch):
    monkeypatch.setattr(queue_ledgers, 'my_jobs', lambda strict: [])
    run = earlier
    before = run.path.read_bytes()
    queue_ledgers.papers_available(run.root, view_snapshot=True)
    assert '40 later cliff calculations absent' in capsys.readouterr().out
    assert queue_ledgers.papers_available(run.root)[1] == 0
    paper_start.start(run.root, paper='paper3', only=['s01', 'opig_moleculeace_cliff_check'], apply=True)
    cfg = run.settings()
    assert not cfg['open']['paper3']
    assert early_experiments.chosen(cfg, 'paper3') == ('s01', 'opig_moleculeace_cliff_check')
    queue_ledgers.papers_available(run.root, view_snapshot=True)
    assert run.path.read_bytes() == before
    errors = []
    audit._verify_plan(run, set(plan.PAPER2_DATASETS), cfg, errors)
    assert len(errors) == 14 and all('coefficient_overlap' in e for e in errors)
    with pytest.raises(ValueError, match='extend'):
        paper_start.proposal(run, 'paper3')


def test_mixed_or_broken_plans_are_rejected(earlier):
    run = earlier
    cfg = run.settings()
    tasks = set(plan.PAPER2_DATASETS)
    old = run.stage_of(run.row('qm9'), 'paper3')['units']
    for remove, add in [(None, 'coefficient_overlap'), ('cliff_sets', None), ('s01', None)]:
        with pytest.MonkeyPatch.context() as change:
            if add:
                change.setitem(old, add, plan.OP._unit())
            if remove:
                change.delitem(old, remove)
            errors = []
            audit._verify_plan(run, tasks, cfg, errors, allow_earlier_cliffs=True)
            assert errors
            with pytest.raises(ValueError, match='extend'):
                paper_start.proposal(run, 'paper3', only=['s01'])
    for group, field, value in [('open', 'paper3', True), ('paper3', 'cliff_experiments', ['cliff_sets'])]:
        pending = deepcopy(cfg)
        pending[group][field] = value
        errors = []
        audit._verify_plan(run, tasks, pending, errors, allow_earlier_cliffs=True)
        assert errors
