"""The Paper 3 start is independent of Paper 2 and preserves existing results."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores, write_views
from experiments.papers import ledger, paper3_start, plan, verify_reduced, worker


@pytest.fixture
def production(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    run = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(run.root / 'cache', None)
    settings['open'].update(search_pruned=True, search_fast=True)
    run.init(plan.build_rows(), settings, pointer=False)
    return run


def test_ready_while_paper2_is_closed(production, capsys):
    run = production
    cfg = run.settings()
    path = run.root / ledger.SETTINGS_NAME
    before = {p: p.read_bytes() for p in (path, run.path, run.events, run.md)}
    ledger.main(['paper3-start', '--run', str(run.root)])
    assert '150 pruned folds' in capsys.readouterr().out
    assert all(p.read_bytes() == data for p, data in before.items())
    with pytest.raises(ValueError, match='needs capped and uncapped Pruned searches on 23'):
        paper3_start.start(run.root, apply=True)
    assert all(p.read_bytes() == data for p, data in before.items())
    from _papers_search_fixture import plan_all_methods
    cfg = plan_all_methods(run)
    before = {p: p.read_bytes() for p in before}
    ledger.main(['paper3-start', '--run', str(run.root), '--apply'])
    cfg.update(experiments_search='pruned')
    cfg['open']['paper3'] = True
    assert run.settings() == cfg
    assert all(p.read_bytes() == data for p, data in before.items() if p != path)
    stamp = path.stat().st_mtime_ns
    paper3_start.start(run.root, apply=True)
    assert path.stat().st_mtime_ns == stamp
    ds = 'chembl_qsar_fxa'
    write_views(cfg, ds)
    with run.locked():
        row = run.row(ds)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(ds, reps)
        main = run.stage_of(row, 'search_pruned')
        from experiments.papers import main_augmentation as aug
        assert len(run.runnable_units(row, main)) == 15
        for method in aug.methods(cfg, ds):
            for i in range(5):
                assert run.runnable_units(row, run.stage_of(row, 'paper3')) == ['s01']
                write_scores(run.root, ds, 'pruned', i, winners=True, labels_hash=i+1, method=method)
                main['units'][aug.key(i, method)]['status'] = 'ok'
        run.close_stage_if_done(ds, main)
        full = run.stage_of(row, 'full_check')
        assert len(full['units']) == 15
        for unit in full['units'].values():
            assert run.runnable_units(row, run.stage_of(row, 'paper3'), only_unit='s01') == ['s01']
            unit['status'] = 'ok'
        run.close_stage_if_done(ds, full)
        ready = run.runnable_units(row, run.stage_of(row, 'paper3'))
        assert {'s01', 's02', 's08', 'n43__gaussian'} <= set(ready)
        assert not set(ready).intersection({'s05', 's10', 's09', *plan.CLIFF_EXPERIMENTS})
        assert not run.runnable_units(row, run.stage_of(row, 'paper2'))
        assert not run.runnable_units(row, run.stage_of(row, plan.NOISE_REST_STEP))
    assert verify_reduced.verify_task(run.root, ds) == 0
    assert '3 models' in capsys.readouterr().out
    assert not (run.root / 'cache_pruned/reduced_search').exists()
    _, env, _ = worker.prepared_command(ds, row, 'paper3', 'n43__gaussian', run.root)
    req = json.loads(env['KIRBY_REDUCED_SEARCH'])
    assert req['folds'] == list(range(5)) and list(req['records']) == [ds]
    assert req['augmentation'][ds] == ['capped', 'uncapped']
    assert json.loads(env['KIRBY_PAPERS_MAIN_AUGMENTATION']) == [ds, ['capped', 'uncapped']]
    assert env['KIRBY_NOISE_ONLY_FOLDS'] == '0'
    assert verify_reduced.verify_task(run.root, 'logd') == 1
    assert '0 of 15 standard pruned searches across five folds' in capsys.readouterr().out


def test_smoke_selects_pruned_only_in_copy(production, tmp_path):
    run = production
    before = run.settings()
    root = tmp_path / 'smoke'
    ledger.main(['smoke', '--source', str(run.root), '--run', str(root), '--search', 'pruned'])
    smoke = ledger.check_paper3_smoke(root)
    assert smoke.settings()['experiments_search'] == 'pruned'
    assert run.settings() == before
    with pytest.raises(ValueError, match='production'):
        paper3_start.start(root, apply=True)
    assert not ledger.CURRENT_PAPERS_FILE.exists()


def test_conflicts_leave_settings_unchanged(production):
    run = production
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    for changes in (dict(worker_smoke=True), dict(experiments_search='fast'),
                    dict(open=dict(cfg['open'], paper2=True)), dict(n_outer_folds=4)):
        path.write_text(json.dumps(dict(cfg, **changes)))
        original = path.read_bytes()
        with pytest.raises(ValueError):
            paper3_start.start(run.root, apply=True)
        assert path.read_bytes() == original


def test_preview_older_settings_without_writing(production, capsys):
    run = production
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    del cfg['open']['reduced_check']
    path.write_text(json.dumps(cfg))
    before = path.read_bytes(), run.path.read_bytes()
    paper3_start.start(run.root)
    out = capsys.readouterr().out
    assert 'extend --all' in out and '150 pruned folds' in out
    with pytest.raises(ValueError, match='extend'):
        paper3_start.start(run.root, apply=True)
    assert before == (path.read_bytes(), run.path.read_bytes())


def test_december_preview_uses_the_current_plan_and_skips_closed_searches(production, capsys):
    run = production
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    del cfg['open'][plan.REDUCED_STEP]
    cfg['open'].update(search_fast=False, pretraining_searches=True)
    cfg['experiments_search'] = 'pruned'
    path.write_text(json.dumps(cfg))
    with run.locked():
        for row in run.state['rows'].values():
            if row['kind'] == 'dataset':
                row['stages'].remove(run.stage_of(row, plan.REDUCED_STEP))
        task = run.row('logd')
        search = run.stage_of(task, 'search_pruned')
        search['units']['search_f0'].update(status='running', job='arc:test', attempts=1)
    before = path.read_bytes(), run.path.read_bytes()
    ledger.main(['--run', str(run.root), 'paper3-start'])
    out = capsys.readouterr().out
    assert 'extend --all' not in out
    assert '1 marked running, check Slurm' in out
    assert 'paper3 | 1040 planned' in out and 'paper3_noise_rest | 800 planned' in out
    assert 'opig:opig_moleculeace_cliff_check | 1 eligible' not in out
    assert 'logd |' not in out
    assert before == (path.read_bytes(), run.path.read_bytes())
    with pytest.raises(ValueError, match='enable_augmentation'):
        paper3_start.start(run.root, apply=True)
    assert before == (path.read_bytes(), run.path.read_bytes())
    from _papers_search_fixture import plan_all_methods
    cfg = plan_all_methods(run)
    prior = run.path.read_bytes()
    ledger.main(['--run', str(run.root), 'paper3-start', '--apply'])
    cfg['open']['paper3'] = True
    assert run.settings() == cfg and run.path.read_bytes() == prior


def test_legacy_search_cannot_be_released_by_paper3_start(production):
    run = production
    with run.locked():
        run.row('logd')['stages'].append(plan.OP._stage(plan.LEGACY_FULL_STEP, ['search_f0']))
    original = run.settings()
    with pytest.raises(ValueError, match='November'):
        paper3_start.start(run.root, apply=True)
    assert run.settings() == original
