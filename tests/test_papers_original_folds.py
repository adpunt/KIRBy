"""Small synthetic ledgers, with no cluster calls, timeouts or model fitting."""
from copy import deepcopy

import pytest

from experiments.papers import job_status, ledger, original_folds as folds, plan, recover_search_summary
from slurm_scripts import papers_tonight as tonight
from test_papers_recover_search_summary import example, step, TASK, KEY  # noqa: F401


def _report(root, monkeypatch, capsys):
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda **kw: [])
    monkeypatch.setattr(job_status, '_checked_claims', lambda *a, **kw: iter(()))
    tonight.main(['--run', str(root), '--original-folds', '--details'])
    return capsys.readouterr().out


def test_summary_verifies_a_missed_result_without_queuing_a_refit(example, monkeypatch, capsys):
    current, db, log = example
    saved = current.path.read_bytes()
    before = {f: f.read_bytes() for f in (db, log, current.root / ledger.SETTINGS_NAME)}
    assert KEY not in current.runnable_units(current.row(TASK), step(current))
    assert 'recover_search_summary' in current.unit_hold_reason(current.row(TASK), step(current), KEY)
    out = _report(current.root, monkeypatch, capsys)
    assert '1 of 5 verified | 4 outstanding' in out and 'verified inner AUROC' in out
    assert folds.RECOVER + ' | 1' in out and folds.RETRY + ' | 1' in out
    assert folds.READY + ' | 3' in out and 'All currently open work | 4 ready' in out
    assert 'No settings, results or jobs changed' in out
    assert 'PRODUCTION_PREVIEW=' not in out
    assert current.path.read_bytes() == saved
    token = out.split('verified folds | --apply ')[1].splitlines()[0]
    recover_search_summary.review(current.root, TASK, token)
    capsys.readouterr()
    out = _report(current.root, monkeypatch, capsys)
    assert '1 of 5 verified | 4 outstanding' in out and folds.VERIFIED + ' | 1' in out
    assert folds.RECOVER not in out and '--apply' not in out
    assert {f: f.read_bytes() for f in before} == before


def test_refuse_to_credit_a_changed_summary(example, monkeypatch, capsys):
    current, _, log = example
    log.write_text(log.read_text() + 'more output')
    with pytest.raises(SystemExit):
        _report(current.root, monkeypatch, capsys)
    out = capsys.readouterr().out
    assert folds.INVALID + ' | 1' in out and '0 of 5 verified' in out
    assert '--apply' not in out


def test_only_a_saved_success_waits_for_review(example):
    current, _, _ = example
    work = step(current)['units'][KEY]
    assert recover_search_summary.pending(current.root, TASK, 0, work)
    for change in (dict(rc=1), dict(rc=None), dict(rc=False), dict(status='running'),
                   dict(log='/another.log'), dict(error='All folds failed')):
        assert not recover_search_summary.pending(current.root, TASK, 0, dict(work, **change))
    assert not recover_search_summary.pending(current.root, TASK, 1, work)


def test_all_original_folds_accounted_for_once(tmp_path, monkeypatch):
    # Recreate the count across the two papers. Extra searches and experiment
    # units should never change the denominator for the original searches.
    current = ledger.PapersLedger(tmp_path)
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    cfg['open'][folds.STEP] = True
    current.state = {'rows': dict(plan.build_rows(datasets=list(plan.PAPER2_DATASETS)))}
    live = tonight._preview(current, cfg, set())
    statuses = iter(['ok'] * 39 + ['recover'] * 4 + ['active'] * 2 + ['timeout'] * 15
                    + ['failed'] * 15 + ['ready'] * 80 + ['views'] * 40)
    checked, ready = [], []
    for task, row in live.state['rows'].items():
        if row['kind'] != 'dataset':
            continue
        search = live.stage_of(row, folds.STEP)
        units = search['units']
        units['search_f0__capped'] = dict(status='ok', attempts=1)
        units['search_f1__uncapped'] = dict(status='failed', attempts=2)
        for i in range(5):
            key = f'search_f{i}'
            state = next(statuses)
            item = units[key]
            if state == 'ok':
                item.update(status='ok', attempts=1)
            if state == 'recover':
                item.update(status='failed', attempts=1, error=recover_search_summary._error(task, key))
            if state == 'failed':
                item.update(status='failed', attempts=2)
            if state in ('active', 'timeout'):
                item.update(status='running', attempts=1)
                checked.append(('arc', folds.STEP, task, key, item, state, '', '', 400.))
            if state in ('timeout', 'ready'):
                ready.append((row, search, key))
    before = deepcopy(live.state)
    monkeypatch.setattr(folds, 'verify', lambda *a: None)
    monkeypatch.setattr(folds, '_recoverable', lambda *a: None)
    tasks, n, counts = folds.tally(live, checked, ready)
    assert (tasks, n) == (39, 5)
    assert {key: len(val) for key, val in counts.items()} == {
        folds.VERIFIED: 39, folds.RECOVER: 4, folds.ACTIVE: 2, folds.TIMEOUT: 15,
        folds.FAILED: 15, folds.READY: 80, folds.VIEWS: 40}
    assert len({(task, fold) for group in counts.values() for task, fold, _ in group}) == 195
    assert live.state == before


def test_no_false_credit_for_missing_outputs_or_unconfirmed_jobs(example, monkeypatch):
    current, _, _ = example
    live = tonight._preview(current, current.settings(), set())
    units = step(live)['units']
    units.pop(KEY)
    units['search_f1'].update(status='running')
    units['search_f2'].update(status='ok', attempts=1)
    units['search_f3'].update(status='running', attempts=4)
    units['search_f4'].update(status='skipped')
    checked = [('arc', folds.STEP, TASK, 'search_f3', units['search_f3'], 'timeout', '', '', 0)]
    _, _, counts = folds.tally(live, checked, [])
    assert set(counts) == {folds.MISSING, folds.UNKNOWN, folds.INVALID, folds.HELD, folds.SKIPPED}
    assert 'exhausted' in counts[folds.HELD][0][-1]
