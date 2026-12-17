"""Extend an isolated production-sized ledger without workers or search files."""
from collections import Counter
import json

import pytest

from experiments.papers import ledger, plan, preview_extend


NEW_STEPS = ('search_reps_excluded', 'pretraining', 'model_sweep', 'full_check')
OLD_SEARCHES = ('search_pruned', 'search_full', 'search_fast')


@pytest.mark.parametrize('steps, expected', [
    (['full_check'], {'search_pruned', 'full_check'}),
    (['search_fast', 'full_check'], {'search_fast', 'search_pruned', 'full_check'}),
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
        assert len(work) == (10 if step == 'full_check' else 5)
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
    assert 'full_check | 0 | 400 | 0 | 400' in out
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
    assert pt['losses'] == dict.fromkeys(set(plan.PRETRAINING_OBJECTIVES) - {'hidden_features'})
    assert pt['standardize_features'] is True and pt['further_training'] is None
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
    assert 'search_reps_excluded | closed | 55 units' in output
    assert 'losses.chembl_activity' in output and 'losses.hidden_features' not in output
    assert 'molecule_lists.chembl_zinc15' in output and 'standardize_features' not in output
    assert 'further_training' in output
    assert before == (run.path.read_bytes(), path.read_bytes())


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
