"""Check per-fit limits independently of the Slurm wall and the diagnostic timer."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from test_papers_crop_inventory import DIRECT, direct
from experiments import worker as shared
from experiments.papers import crop_data, crop_inventory, ledger, model_sweep as sweep
from experiments.papers import plan, sweep_inventory as inventory, sweep_preview, worker_queue


NAME = sweep.PREFIX + DIRECT


@pytest.fixture
def review(tmp_path, monkeypatch):
    root = tmp_path / 'ledger'
    request = direct()
    for case in request['cases'].values():
        case.update(split=crop_data.TRAIN_SPLIT, fit_limit_seconds=10800)
    options, record = crop_inventory.build(DIRECT, **request)
    raw = json.dumps(dict(schema=inventory.REQUESTS, tasks={DIRECT: record})).encode()
    st = ledger.default_settings(root / 'cache', None)
    st[sweep.STEP] = {DIRECT: options}
    st['open'][sweep.STEP] = True
    st[inventory.PIN] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setattr(shared.L_mod, 'refresh_live_jobs', lambda: None)
    monkeypatch.setattr(shared, '_DONE', [0])
    monkeypatch.setattr(shared, 'remaining_wall_s', lambda: 14400)
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(st)), st, pointer=False)
    (root / inventory.FILE).write_bytes(raw)
    current.load()
    row = current.row(NAME)
    step = current.stage_of(row, sweep.STEP)
    key = next(iter(step['units']))
    return current, row, step, key


def test_reserve_whole_allowance_for_new_fit_even_before_listing(review):
    current, row, step, key = review
    assert current.required_wall(row, sweep.STEP, key) == 10800
    assert worker_queue.usable_seconds(10800 + worker_queue.SETUP_SECONDS) == 10800
    current.worker_device = 'cpu'
    current.set_remaining_wall(10800 + worker_queue.SETUP_SECONDS)
    assert not current.fits_wall(sweep.STEP, key, row=row)
    assert not current.runnable_units(row, step, 64)
    assert not current.start_unit(NAME, sweep.STEP, key, 'local:1', 'local')
    assert step['units'][key]['attempts'] == 0
    current.set_remaining_wall(14400)
    assert key in current.runnable_units(row, step, 64)
    assert current.fit_limit(row, 'search_pruned', 'search_f0') is None


@pytest.mark.parametrize('kind,shorter,hold', [
    ('timeout', None, True), ('timeout', 120, False), ('failed', None, False),
])
def test_only_an_exhausted_fit_is_held_for_review(review, kind, shorter, hold, monkeypatch, capsys):
    current, row, step, key = review
    calls = []

    def run(name, task, stage, unit, root, *, timeout_s, **kwargs):
        calls.append((name, stage, unit, timeout_s))
        return dict(status='failed', kind=kind, seconds=timeout_s, rc=124,
                    error='test failure', log=str(root / 'worker.log'))

    monkeypatch.setattr(shared.runner, 'run_unit', run)
    args = SimpleNamespace(stage=sweep.STEP, experiment=key, max_units=1, one_stage=False,
                           unit_timeout=shorter)
    shared.work_row(current, NAME, 'local:1', 'local', 64, args)
    assert calls == [(NAME, sweep.STEP, key, shorter or 10800)]
    fresh = ledger.PapersLedger(current.root)
    fresh.load()
    row = fresh.row(NAME)
    step = fresh.stage_of(row, sweep.STEP)
    unit = step['units'][key]
    assert unit['status'] == 'failed' and unit['attempts'] == 1
    assert bool(unit.get('fit_limit_reached')) is hold
    assert fresh.unit_runnable(unit) is not hold
    eligible = fresh.runnable_units(row, step, 64)
    assert bool(eligible) and (key in eligible) is not hold
    if hold:
        assert not fresh.start_unit(NAME, sweep.STEP, key, 'local:2', 'local')
        assert 'Step 5' in unit['error']
        sweep_preview.preview(fresh.root, details=True)
        assert 'fit limit reached' in capsys.readouterr().out
        report = list(sweep.remaining(DIRECT, step, sweep.comparison(fresh.root, DIRECT, fresh.settings())))
        assert any('Step 5' in line for line in report)
        assert unit['attempts'] == 1
