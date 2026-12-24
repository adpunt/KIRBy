"""Opening Paper 2 must leave Paper 3, the search caches and open questions alone."""
import json

import pytest

from _papers_search_fixture import write_scores, write_views
from experiments.papers import ledger, paper_start, plan, worker


@pytest.fixture
def december(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    run = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(run.root / 'cache', None)
    settings['open'].update(search_pruned=True, pretraining_searches=True)
    del settings['open'][plan.REDUCED_STEP]
    rows = plan.build_rows()
    for row in rows.values():
        if row['kind'] == 'dataset':
            row['stages'].remove(run.stage_of(row, plan.REDUCED_STEP))
    run.init(rows, settings, pointer=False)
    return run


def test_paper2_choices_and_ready_work_are_separate(december, capsys):
    run = december
    path = run.root / ledger.SETTINGS_NAME
    settings = run.settings()
    before = {p: p.read_bytes() for p in (path, run.path, run.events, run.md)}
    args = ['--run', str(run.root), 'paper2-start']
    ledger.main(args)
    out = capsys.readouterr().out
    assert '39 prediction tasks | 195 pruned folds' in out
    assert '526 pending' in out and '351 waiting' in out
    assert 'paper2 | 877 planned' in out and '0 eligible before memory' in out
    assert 'c08 | 2 pending' in out and 'c19 | 1 pending' in out
    assert 'c17 | 39 pending' in out and 'opig_shared_vectors_census | 31 pending' in out
    assert all(p.read_bytes() == b for p, b in before.items())
    ledger.main(args + ['--apply'])
    settings['experiments_search'] = 'pruned'
    settings['open']['paper2'] = True
    assert run.settings() == settings
    assert all(p.read_bytes() == b for p, b in before.items() if p != path)
    assert not ledger.CURRENT_PAPERS_FILE.exists()
    ds = 'herg_ki'
    write_views(settings, ds)
    with run.locked():
        row = run.row(ds)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(ds, reps)
        main = run.stage_of(row, 'search_pruned')
        paper = run.stage_of(row, 'paper2')
        for fold in range(5):
            assert set(run.runnable_units(row, paper)) == {'c01', 'c04'}
            write_scores(run.root, ds, 'pruned', fold, winners=True, labels_hash=fold + 1)
            main['units'][f'search_f{fold}']['status'] = 'ok'
        run.close_stage_if_done(ds, main)
        ready = run.runnable_units(row, paper)
        assert 'c02' in ready
        assert not set(ready).intersection({'c16', 'c17', 'c21', 'meta_f0', 'opig_shared_vectors_remedy'})
        assert not run.runnable_units(row, run.stage_of(row, 'paper3'))
    capsys.readouterr()
    ledger.main(args)
    out = capsys.readouterr().out
    assert f'herg_ki | {len(ready)} eligible' in out and 'c02' in out
    assert 'logd |' not in out and 'opig:opig_moleculeace_cliff_check' not in out
    _, env, _ = worker.prepared_command(ds, row, 'paper2', 'c02', run.root)
    assert env['KIRBY_SEARCH_PRUNING'] == 'calibrated'
    assert env['KIRBY_SEARCH_SPACE'] == 'full'
    stamp = path.stat().st_mtime_ns
    ledger.main(args + ['--apply'])
    assert path.stat().st_mtime_ns == stamp


def test_paper2_does_not_release_other_work_or_change_a_previous_search(december):
    run = december
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    for change in (dict(worker_smoke=True), dict(paper3_smoke=True),
                   dict(open=dict(cfg['open'], paper3=True)), dict(experiments_search='fast'),
                   dict(open=dict(cfg['open'], search_pruned=False))):
        path.write_text(json.dumps(dict(cfg, **change)))
        before = path.read_bytes()
        with pytest.raises(ValueError):
            paper_start.start(run.root, paper='paper2', apply=True)
        assert path.read_bytes() == before
    path.write_text(json.dumps(cfg))
    with run.locked():
        del run.stage_of(run.row('logd'), 'paper2')['units']['c02']
    with pytest.raises(ValueError, match='logd paper2'):
        paper_start.start(run.root, paper='paper2', apply=True)
    assert run.settings() == cfg


def test_paper2_preserves_an_edit_during_preview(december, monkeypatch):
    run = december
    path = run.root / ledger.SETTINGS_NAME
    changed = run.settings()
    changed['notes'].append('Concurrent edit')
    monkeypatch.setattr(paper_start, 'describe', lambda *a: path.write_text(json.dumps(changed)))
    with pytest.raises(ValueError, match='changed'):
        paper_start.start(run.root, paper='paper2', apply=True)
    assert run.settings() == changed


def test_open_individual_experiments_while_older_jobs_finish(december, capsys):
    from experiments.papers import early_experiments
    from slurm_scripts import queue_ledgers

    run = december
    initial = run.settings()
    source = run.path.read_bytes()
    args = ['--run', str(run.root), 'paper2-start', '--only', 'c01']
    ledger.main(args)
    assert initial == run.settings()
    ledger.main(args + ['--apply'])
    ledger.main(['--run', str(run.root), 'paper3-start', '--only', 'opig_moleculeace_cliff_check',
                 's01', '--apply'])
    settings = run.settings()
    assert run.path.read_bytes() == source
    assert settings['open'] == initial['open']
    assert not settings['open']['paper2'] and not settings['open']['paper3']
    assert settings['experiments_search'] == 'pruned'
    assert early_experiments.chosen(settings, 'paper2') == ('c01',)
    assert set(early_experiments.chosen(settings, 'paper3')) == {'opig_moleculeace_cliff_check', 's01'}
    capsys.readouterr()
    queue_ledgers.print_closed(run.root)
    summary = capsys.readouterr().out
    assert 'only these experiments are open | c01' in summary
    assert 'opig_moleculeace_cliff_check' in summary and 's01' in summary
    assert 'paper2,' not in summary and 'paper3,' not in summary
    ds = 'herg_ki'
    write_views(settings, ds)
    with run.locked():
        row = run.row(ds)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(ds, reps)
        assert run.runnable_units(row, run.stage_of(row, 'paper2')) == ['c01']
        assert run.runnable_units(row, run.stage_of(row, 'paper3')) == ['s01']
        comparison = run.row('opig:opig_moleculeace_cliff_check')
        assert run.runnable_units(comparison, run.stage_of(comparison, 'paper3')) == [comparison['dataset']]
    with pytest.raises(ValueError, match='outside'):
        worker.prepared_command(ds, row, 'paper2', 'c04', run.root)
    ledger.main(args[:-1] + ['c04', '--apply'])
    assert early_experiments.chosen(run.settings(), 'paper2') == ('c01', 'c04')
    ledger.main(args[:-2] + ['--apply'])
    complete = run.settings()
    assert complete['open']['paper2'] and not complete['open']['paper3']
    assert not early_experiments.chosen(complete, 'paper2')
    assert early_experiments.chosen(complete, 'paper3') == early_experiments.chosen(settings, 'paper3')
    with pytest.raises(ValueError, match='already open'):
        paper_start.start(run.root, paper='paper2', apply=True, only=['c01'])
    assert complete == run.settings()
