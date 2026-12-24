"""Use completed views immediately without accepting a partial hybrid search."""
import json

import pytest

from _papers_search_fixture import write_views
from experiments.papers import audit, enable_augmentation, ledger, main_augmentation, plan, worker


@pytest.fixture
def current(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    run = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(run.root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['open'].update(search_pruned=True, paper2=True, paper3=True)
    run.init(plan.build_rows(['logd']), settings, pointer=False)
    return run


def build(run):
    task = 'logd'
    folder = write_views(run.settings(), task)
    with run.locked():
        step = run.stage_of(run.row(task), 'reps')
        step['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(task, step)
    return folder


@pytest.mark.parametrize('name,early,dependent', [
    ('paper2', ('c01', 'c04'), 'c02'), ('paper3', ('s01',), 's02'),
])
def test_generic_targeted_audit_and_start_agree(current, name, early, dependent):
    run = current
    row = run.row('logd')
    assert not run.work_stage(row, stage_name=name, only_unit=early[0])[1]
    folder = build(run)
    row = run.row('logd')
    stage = run.stage_of(row, name)
    assert stage in run.open_stages(row)
    assert set(run.runnable_units(row, stage)) == set(early)
    assert not run.work_stage(row, stage_name=name, only_unit=dependent)[1]
    assert not run.work_stage(dict(row, mem='big'), mem_gb=64, stage_name=name, only_unit=early[0])[1]
    snap = audit.Snapshot(run.root)
    snap.load()
    snap.settings()
    assert not snap.step_hold(row, stage)
    assert 'search' in snap.unit_hold(row, stage, dependent)
    for key in early:
        assert not snap.unit_hold(row, stage, key)
        assert run.work_stage(row, stage_name=name, only_unit=key)[1] == [key]
        _, env, _ = worker.prepared_command('logd', row, name, key, run.root)
        assert env.get('KIRBY_PAPERS_CLEAN_READ') == '1'
        assert 'KIRBY_PAPERS_MAIN_AUGMENTATION' not in env
    with pytest.raises(ValueError, match='pruned'):
        worker.prepared_command('logd', row, name, dependent, run.root)
    # An 'ok' search status cannot substitute for a missing score file.
    for saved in run.stage_of(row, 'search_pruned')['units'].values():
        saved['status'] = 'ok'
    assert set(run.runnable_units(row, stage)) == set(early)
    source = next(folder.glob('*.npy'))
    source.rename(folder / 'missing')
    assert not run.runnable_units(row, stage)
    with pytest.raises((OSError, ValueError)):
        worker.prepared_command('logd', row, name, early[0], run.root)


def test_views_only_scores_survive_adding_augmentation(current):
    build(current)
    with current.locked():
        row = current.row('logd')
        for step, key in [('paper2', 'c01'), ('paper2', 'c04'), ('paper3', 's01')]:
            current.stage_of(row, step)['units'][key].update(status='ok', attempts=1)
    methods = main_augmentation.METHODS
    preview = enable_augmentation.change(current.root, methods)
    enable_augmentation.change(current.root, methods, preview)
    current.load()
    row = current.row('logd')
    assert len(current.stage_of(row, 'search_pruned')['units']) == 15
    for step, key in [('paper2', 'c01'), ('paper2', 'c04'), ('paper3', 's01')]:
        unit = current.stage_of(row, step)['units'][key]
        assert (unit['status'], unit['attempts']) == ('ok', 1)
        assert not current.runnable_units(row, current.stage_of(row, step))


def test_started_hybrid_blocks_new_conditions(current):
    build(current)
    with current.locked():
        row = current.row('logd')
        current.stage_of(row, 'paper2')['units']['c02'].update(status='running', attempts=1)
    with pytest.raises(ValueError, match='has already started'):
        enable_augmentation.change(current.root, main_augmentation.METHODS)


def test_no_claim_without_matching_choice(current):
    build(current)
    path = current.root / ledger.SETTINGS_NAME
    settings = current.settings()
    settings['open']['paper2'] = False
    path.write_text(json.dumps(settings))
    with current.locked():
        assert not current.claim('test', 'host', dataset='logd', stage_name='paper2', only_unit='c04')
        assert not current.claim('test', 'host', dataset='logd', stage_name='paper3', only_unit='s02')
        assert current.claim('test', 'host', dataset='logd', stage_name='paper3', only_unit='s01') == 'logd'


def test_isolated_paper_checks_leave_all_searches_closed(current, tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    source = current.root / ledger.SETTINGS_NAME
    settings = current.settings()
    settings['open'].update(paper2=False, paper3=False)
    source.write_text(json.dumps(settings))
    saved = source.read_bytes(), current.path.read_bytes()
    destination = tmp_path / 'isolated'
    ledger.main(['worker-smoke', '--source', str(current.root), '--run', str(destination),
                 '--datasets', 'logd', '--check-papers', 'paper2', 'paper3'])
    separate = ledger.PapersLedger(destination)
    separate.load()
    config = separate.settings()
    assert config['worker_smoke']
    assert {k for k, enabled in config['open'].items() if enabled} == {'paper2', 'paper3'}
    build(separate)
    row = separate.row('logd')
    assert separate.work_stage(row, stage_name='paper3')[1] == ['s01']
    assert set(separate.work_stage(row, stage_name='paper2')[1]) == {'c01', 'c04'}
    assert (source.read_bytes(), current.path.read_bytes()) == saved
    assert not ledger.CURRENT_PAPERS_FILE.exists()
