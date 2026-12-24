"""Extend an isolated production-sized ledger without workers or search files."""
from collections import Counter
import json

import pytest

from experiments.papers import ledger, plan, preview_extend


OLD_SEARCHES = ('search_pruned', 'search_full', 'search_fast')
NEW_STEPS = tuple(k for k in plan.GATED_STEPS if k not in (*OLD_SEARCHES, 'paper2', 'paper3'))


@pytest.mark.parametrize('steps, expected', [
    (['full_check'], {'search_pruned', 'full_check'}),
    (['search_fast', 'full_check'], {'search_fast', 'search_pruned', 'full_check'}),
    (['full_check', 'reduced_check', 'search_fast'],
     {'search_pruned', 'full_check', 'reduced_check', 'search_fast'}),
    (['search_reps_excluded'], {'search_reps_excluded'}),
])
def test_search_checks_can_use_november_settings_without_touching_the_source(tmp_path, monkeypatch,
                                                                         steps, expected):
    source = tmp_path / 'november'
    smoke = tmp_path / 'isolated'
    original = ledger.PapersLedger(source)
    settings = ledger.default_settings(source / 'cache', None)
    settings['open'].update(dict.fromkeys(OLD_SEARCHES, True))
    for key in NEW_STEPS:
        del settings['open'][key]
    del settings['pretraining'], settings['searches']['reps_excluded']
    pointer = tmp_path / 'CURRENT_PAPERS'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', pointer)
    original.init(plan.build_rows(['caco2', 'logd']), settings)
    before = {p: p.read_bytes() for p in (original.path, source / ledger.SETTINGS_NAME, pointer)}
    ledger.main(['worker-smoke', '--source', str(source), '--run', str(smoke),
                 '--datasets', 'caco2', '--check-searches', *steps])
    current = ledger.PapersLedger(smoke)
    current.load()
    assert {p: p.read_bytes() for p in before} == before
    copy = current.settings()
    assert copy['worker_smoke'] and copy['n_outer_folds'] == 5
    assert set(k for k, v in copy['open'].items() if v) == expected
    assert set(current.state['rows']) == {'caco2'}
    for step in expected:
        work = current.stage_of(current.row('caco2'), step)['units']
        assert len(work) == (10 if step in plan.COMPARISON_STEPS else 5)
        assert all(u['status'] == 'pending' and not u['attempts'] for u in work.values())
    assert not current.stage_of(current.row('caco2'), 'search_full')
    assert not ledger.excluded_search_hold(copy)
    settings['searches']['pruned']['space'] = 'decided'
    (source / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    with pytest.raises(ValueError, match='searches.pruned'):
        ledger.make_worker_smoke(source, tmp_path / 'refused', check_searches=['full_check'])
    assert not (tmp_path / 'refused').exists()


@pytest.fixture
def earlier(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'unused_pointer')
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *a, **kw: pytest.fail('job lookup'))
    monkeypatch.setattr(ledger.L_mod, 'refresh_live_jobs', lambda *a, **kw: pytest.fail('job lookup'))
    shared = tmp_path / 'shared'
    shared.mkdir()
    cfg = ledger.default_settings(tmp_path / 'cache', shared)
    for name in NEW_STEPS:
        del cfg['open'][name]
    del cfg['searches']['reps_excluded'], cfg['pretraining'], cfg['model_sweep']
    cfg['open'].update(dict.fromkeys(OLD_SEARCHES, True))
    run = ledger.PapersLedger(tmp_path)
    tasks = plan.PAPER2_DATASETS
    assert len(set(tasks)) == 39
    rows = plan.build_rows(tasks)
    stamp = '2026-12-01T00:00:00'
    for i, task in enumerate(tasks):
        row = rows[task]
        row['priority'] = 500 + i
        row['stages'] = [s for s in row['stages'] if s['name'] not in NEW_STEPS]
        row['stages'].insert(3, plan.OP._stage('search_full', [f'search_f{i}' for i in range(5)]))
        reps = run.stage_of(row, 'reps')
        reps['status'] = 'done'
        reps['units']['reps'].update(status='ok', attempts=1, seconds=12.)
        # Reproduce each step's November counts without real task results.
        for name, ok, running in [('search_pruned', 85, 34), ('search_fast', 75, 0),
                                  ('search_full', 66, 7)]:
            step = run.stage_of(row, name)
            for j, unit in enumerate(step['units'].values()):
                index = i * 5 + j
                if index < ok:
                    unit.update(status='ok', attempts=1, ended=stamp, seconds=120.)
                elif index < ok + running:
                    step['status'] = 'running'
                    job = f'arc:{1000 + index + (200 if name == "search_full" else 0)}'
                    row['claim'] = dict(job=job, host='node', since=stamp, heartbeat=stamp)
                    unit.update(status='running', attempts=2 if index == 85 else 1,
                                job=job, host='node', started=stamp, heartbeat=stamp,
                                ended=None, seconds=None,
                                log=str(tmp_path / 'logs' / f'{task}_{name}__search_f{j}.log'))
            if (i + 1) * 5 <= ok:
                step['status'] = 'done'
    run.path.write_text(json.dumps(dict(kind='papers', root=str(tmp_path), run='earlier',
                                        created=stamp, rows=rows)))
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    run.load()
    run.settings()
    return run


def test_preview_matches_extension_and_repeat(earlier, capsys):
    run = earlier
    original = run.load()
    projected, _ = preview_extend.project(run)
    args = ['--run', str(run.root), 'extend', '--all']
    ledger.main(args + ['--dry-run'])
    out = capsys.readouterr().out
    assert 'search_reps_excluded | 0 | 55 | 0 | 55' in out
    assert 'pretraining | 0 | 220 | 0 | 220' in out
    assert 'search_reps_excluded | closed after extension' in out
    assert 'pretraining | closed after extension' in out
    assert '"learning_rates": [0.001, 0.0001]' in out
    assert '"standardize_features": true' in out
    assert 'cache_reps_excluded' in out
    assert 'full_check | 0 | 400 | 0 | 400' in out
    assert 'full_check | closed after extension' in out
    assert 'search_pruned | open after extension' in out
    assert 'search_fast | open after extension' in out
    assert 'reduced_check | 0 | 400 | 0 | 400' in out
    assert 'reduced_check | closed after extension' in out
    assert 'Paper 3 | 30 of 30 prediction tasks | 150 main pruned folds | experiments_search unset' in out
    assert '124 standard noise units planned on 4 of 4 representative prediction tasks' in out
    assert '30 units | paper3.s05_selection is unset' in out
    assert '30 units | paper3.importance_exponent is unset' in out
    assert '56 units | not selected in paper3.cliff_experiments' in out
    assert '1 unit | paper3.metric_folds is unset' in out
    assert 'Paper 3 model checks required' not in out
    assert run.load() == original
    assert 'pretraining' not in run.settings()
    ledger.main(args)
    saved = run.load()
    settings = run.settings()
    assert saved == projected.state
    assert settings == projected.settings(False)
    assert saved['rows'].keys() == original['rows'].keys()
    assert {k for k, v in settings['open'].items() if v} == set(OLD_SEARCHES)
    assert all(settings['open'][k] is False for k in NEW_STEPS)
    assert settings['experiments_search'] is None and settings['model_sweep'] == {}
    pt = settings['pretraining']
    assert pt['molecule_lists'] == dict.fromkeys(('chembl', 'chembl_zinc15'))
    assert pt['losses'] == dict(chembl_activity='mean_squared_error', rdkit_descriptors='mean_squared_error',
                                rdkit_functional_groups='binary_cross_entropy')
    assert pt['standardize_features'] is True
    assert pt['further_training'] == dict(learning_rates=[0.001, 0.0001], batch_size=256, patience=20,
                                         frozen_layers=0, compare_from_scratch=True)
    assert 'checkpoint' not in saved
    counts = Counter()
    assert len(plan.PRETRAINING_DATASETS) == 11
    for task in plan.PAPER2_DATASETS:
        old = original['rows'][task]
        row = run.row(task)
        for key in ('priority', 'claim', 'mem'):
            assert row[key] == old[key]
        for name in OLD_SEARCHES:
            step = run.stage_of(row, name)
            assert step == run.stage_of(old, name)
            counts.update(u['status'] for u in step['units'].values())
        for name, n in [('search_reps_excluded', 5), ('pretraining', 20)]:
            step = run.stage_of(row, name)
            assert len(step['units']) == (n if task in plan.PRETRAINING_DATASETS else 0)
            assert all(u['status'] == 'pending' and u['attempts'] == 0
                       for u in step['units'].values())
            assert run.hold_reason(row, step)
    assert counts == Counter(ok=226, running=41, pending=318)
    ledger.main(args)
    assert run.load() == saved
    assert run.settings() == settings
    assert not ledger.CURRENT_PAPERS_FILE.exists()


def test_pretraining_report_names_all_open_inputs_without_editing_settings(earlier, capsys):
    run = earlier
    args = ['--run', str(run.root)]
    ledger.main([*args, 'extend', '--all'])
    capsys.readouterr()
    path = run.root / ledger.SETTINGS_NAME
    before = run.path.read_bytes(), path.read_bytes()
    with pytest.raises(SystemExit) as error:
        ledger.main([*args, 'audit', '--pretraining'])
    assert error.value.code == 1
    output = capsys.readouterr().out
    assert '11 pretraining prediction tasks' in output
    assert 'pretraining | closed | 220 units' in output
    assert '0 of 55 required search folds verified' in output
    assert 'search_reps_excluded | closed | 55 units' in output
    assert 'losses.chembl_activity' not in output and 'losses.hidden_features' not in output
    assert 'losses.rdkit_functional_groups' not in output
    assert 'molecule_lists.chembl_zinc15' in output and 'standardize_features' not in output
    assert 'further_training.patience' not in output
    assert 'learning rates 0.001 and 0.0001 | 256 samples per batch | patience 20 epochs' in output
    assert before == (run.path.read_bytes(), path.read_bytes())


def test_audit_reports_incompatible_saved_loss_before_list_selection(earlier, capsys):
    path = earlier.root / ledger.SETTINGS_NAME
    st = json.loads(path.read_text())
    st['pretraining'] = dict(losses=dict(rdkit_functional_groups='mean_squared_error'))
    path.write_text(json.dumps(st))
    args = ['--run', str(earlier.root)]
    ledger.main([*args, 'extend', '--all'])
    saved = path.read_bytes()
    assert json.loads(saved)['pretraining']['losses']['rdkit_functional_groups'] == 'mean_squared_error'
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        ledger.main([*args, 'audit', '--pretraining'])
    assert error.value.code == 1
    output = capsys.readouterr().out
    assert 'pretraining.losses.rdkit_functional_groups must be binary_cross_entropy' in output
    assert 'molecule_lists.chembl_zinc15' in output
    assert path.read_bytes() == saved


@pytest.mark.parametrize('saved', [False, None])
def test_existing_scaling_setting_is_preserved_and_reported(earlier, capsys, saved):
    path = earlier.root / ledger.SETTINGS_NAME
    st = json.loads(path.read_text())
    st['pretraining'] = {'standardize_features': saved}
    path.write_text(json.dumps(st))
    args = ['--run', str(earlier.root)]
    ledger.main([*args, 'extend', '--all'])
    assert json.loads(path.read_text())['pretraining']['standardize_features'] is saved
    capsys.readouterr()
    before = path.read_bytes()
    with pytest.raises(SystemExit) as error:
        ledger.main([*args, 'audit', '--pretraining'])
    assert error.value.code == 1
    output = capsys.readouterr().out
    assert 'standardize_features' in output
    if saved is False:
        assert 'pretraining.standardize_features must be true' in output
    assert before == path.read_bytes()


@pytest.mark.parametrize('problem', ['shared_cache', 'kind'])
def test_rejected_extension_keeps_settings_and_work(earlier, problem):
    run = earlier
    path = run.root / ledger.SETTINGS_NAME
    if problem == 'shared_cache':
        path.write_text(json.dumps(dict(run.settings(), shared_cache=str(run.root / 'absent'))))
        run.settings()
        projected, _ = preview_extend.project(run)
        assert projected.settings(False)['open']['pretraining'] is False
    else:
        run.path.write_text(json.dumps(dict(run.state, kind='other')))
    before = path.read_bytes(), run.path.read_bytes()
    for extra in (['--dry-run'], []):
        with pytest.raises((SystemExit, ValueError, FileNotFoundError)) as exc:
            ledger.main(['--run', str(run.root), 'extend', '--all', *extra])
        expected = ('shared', 'absent') if problem == 'shared_cache' else ('papers',)
        assert any(word in str(exc.value).lower() for word in expected)
        assert (path.read_bytes(), run.path.read_bytes()) == before
        assert not ledger.CURRENT_PAPERS_FILE.exists()


@pytest.mark.parametrize('contents', [
    None, '{', '{"datasets": {}}', '{"datasets":{"logd":{"general":{"models":"rf"}}}}',
], ids=['missing', 'truncated', 'empty', 'string'])
def test_unavailable_model_grid_preserves_november_work(earlier, monkeypatch, contents):
    from experiments import decided_grid

    grid = earlier.root / 'decided_grid.json'
    if contents is not None:
        grid.write_text(contents)
    monkeypatch.setattr(decided_grid, 'GRID_FILE', grid)
    assert 'decided_grid.json' in plan.model_hold('logd')
    files = earlier.path, earlier.root / ledger.SETTINGS_NAME
    original = [file.read_bytes() for file in files]
    for extra in (['--dry-run'], []):
        with pytest.raises(ValueError, match='Cannot read model lists'):
            ledger.main(['--run', str(earlier.root), 'extend', '--all', *extra])
        assert [file.read_bytes() for file in files] == original
        assert not earlier.events.exists()
    assert not (earlier.root / 'cache_reps_excluded').exists()


def test_missing_task_cannot_retire_existing_comparisons(earlier, monkeypatch):
    from experiments import decided_grid

    args = ['--run', str(earlier.root), 'extend', '--all']
    ledger.main(args)
    files = earlier.path, earlier.root / ledger.SETTINGS_NAME, earlier.events
    original = [file.read_bytes() for file in files]
    data = {'datasets': {decided_grid.ROW_ALIASES.get(ds, ds): {
        'general': {'models': plan._registered_models(ds)}}
        for ds in plan.PAPER2_DATASETS if ds != 'logd'}}
    grid = earlier.root / 'decided_grid.json'
    grid.write_text(json.dumps(data))
    monkeypatch.setattr(decided_grid, 'GRID_FILE', grid)
    # Still allow an unselected task to be represented and held in a fresh plan.
    assert plan.model_hold('logd') == 'models not recorded in decided_grid.json'
    assert not earlier.stage_of(plan.build_row('logd'), plan.FULL_CHECK_STEP)['units']
    for extra in (['--dry-run'], []):
        with pytest.raises(ValueError, match='Missing model list for logd'):
            ledger.main([*args, *extra])
        assert [file.read_bytes() for file in files] == original


@pytest.mark.parametrize('existing', [None, dict(learning_rate=.001, batch_size=256, patience=20)])
def test_extension_never_substitutes_settings_for_saved_null_or_single_rate(earlier, existing, capsys):
    path = earlier.root / ledger.SETTINGS_NAME
    settings = json.loads(path.read_text())
    settings['pretraining'] = dict(further_training=existing)
    path.write_text(json.dumps(settings))
    args = ['--run', str(earlier.root)]
    ledger.main([*args, 'extend', '--all'])
    settings = json.loads(path.read_text())
    assert settings['pretraining']['further_training'] == existing
    assert settings['open']['pretraining'] is False
    capsys.readouterr()
    with pytest.raises(SystemExit) as problem:
        ledger.main([*args, 'audit', '--pretraining'])
    assert problem.value.code == 1
    assert 'further_training.learning_rates' in capsys.readouterr().out
