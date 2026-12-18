"""Synthetic search stores and molecule lists, no training or queue calls."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import audit, ledger, plan, pretraining_ready as ready, search_inputs, worker
from experiments.reduction_record import source_path
from test_papers_full_search_audit import _write, _snapshot
from test_papers_pretraining_files import prepared  # noqa: F401


@pytest.fixture
def current(tmp_path, prepared, monkeypatch):
    from experiments.noise.noise_helpers import DATASET_REPS

    pt, repo = prepared
    monkeypatch.chdir(repo)
    monkeypatch.setitem(DATASET_REPS, 'logd', dict(general=['a', 'b', *plan.REPS_EXCLUDED_REPS]))
    path, _ = _write(tmp_path)
    cfg = ledger.read_settings(tmp_path)
    cfg['open']['pretraining'] = True
    cfg['pretraining'] = pt
    cfg['pretraining']['molecule_lists'] = {k: str(repo / v) for k, v in pt['molecule_lists'].items()}
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    target = source_path(ledger.search_cache(cfg, plan.REPS_EXCLUDED_SEARCH), 'logd', 5, 0)
    target.parent.mkdir(parents=True)
    path.rename(target)
    _, marker = search_inputs._paths(cfg, 'logd', plan.REPS_EXCLUDED_SEARCH, 0)
    general, knn = search_inputs.expected_grid('logd', 'full')
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(dict(
        task='logd', fold=0, n_outer_folds=5, seed=42, metric='rmse', condition=None,
        space='full', pruning=None, excluded=sorted(plan.REPS_EXCLUDED_REPS),
        general=general, distance=knn, labels_hash='1', groups_hash='2', inner_folds=5,
        inner_splits_sha256='f' * 64,
        view_order=['a', 'b'], distance_metric='manhattan',
        widths=dict(a=50, b=100), views_sha256={'a': 'a' * 64, 'b': 'b' * 64},
        **{k + '_sha256': 'f' * 64 for k in ('train', 'heldout', 'labels', 'groups')})))
    run = ledger.PapersLedger(tmp_path)
    run.state = dict(kind='papers', rows=plan.build_rows(['logd']))
    row = run.row('logd')
    for name in ('reps', ready.STEP):
        step = run.stage_of(row, name)
        step['status'] = 'done'
        for unit in step['units'].values():
            unit['status'] = 'ok'
    run.path.write_text(json.dumps(run.state))
    run.settings()
    return run, target


def test_synthetic_grid_and_inputs_release_only_the_matching_fold(current, monkeypatch):
    run, path = current
    row = run.row('logd')
    step = run.stage_of(row, 'pretraining')
    before = _snapshot(run.root)
    calls = []
    inspect = audit.verify_search_scores

    def record(*args):
        calls.append(args[-1])
        return inspect(*args)

    monkeypatch.setattr(audit, 'verify_search_scores', record)
    ready.prepare(run)
    assert ready.hold(run, row, 'hidden_features', 0) is None
    assert 'fold 1' in ready.hold(run, row, 'hidden_features', 1)
    keys = run.runnable_units(row, step)
    assert set(keys) == {f'{k}__f0' for k in plan.PRETRAINING_OBJECTIVES}
    for key in keys:
        args = 'logd', row, 'pretraining', key, run.root
        assert worker.prepared_command(*args)[0] == worker.command_for(*args)[0]
    assert calls == ['search_f0']
    assert audit._verify_unit(run, 'logd', ready.STEP, 'search_f0')
    assert all(u['attempts'] == 0 for u in step['units'].values())
    assert _snapshot(run.root) == before
    path.rename(path.with_suffix('.moved'))
    assert not run.runnable_units(row, step)
    assert not run.claim('test:1', 'test', 'logd', None, 'pretraining')
    assert all(u['attempts'] == 0 for u in step['units'].values())


def test_changed_distance_holds_a_previously_verified_fold(current, monkeypatch):
    from kirby.similarity import distance_config

    run, _ = current
    row = run.row('logd')
    assert ready.hold(run, row, 'hidden_features', 0) is None
    monkeypatch.setattr(distance_config, '_current', 'cosine')
    assert 'distance_metric' in ready.hold(run, row, 'hidden_features', 0)
    assert not run.runnable_units(row, run.stage_of(row, 'pretraining'), only_unit='hidden_features__f0')


def test_changed_input_record_holds_a_previously_verified_fold(current):
    run, path = current
    row = run.row('logd')
    assert ready.hold(run, row, 'hidden_features', 0) is None
    _, marker = search_inputs._paths(run.settings(), 'logd', plan.REPS_EXCLUDED_SEARCH, 0)
    record = json.loads(marker.read_text())
    record['groups_hash'] = '222'
    marker.write_text(json.dumps(record))
    assert 'disagree' in ready.hold(run, row, 'hidden_features', 0)
    marker.unlink()
    assert 'papers_inputs' in ready.hold(run, row, 'hidden_features', 0)


@pytest.mark.parametrize('tier, expected', [
    ('general', 'general'), ('general_distance', 'kNN'), ('general__obj-similarity', 'similarity')])
def test_other_views_neither_block_nor_complete_the_pretraining_search(current, tier, expected):
    run, path = current
    settings = run.settings()
    before = ready.inspect_fold(settings, 'logd', 0)
    wanted = repr((('a', 50), ('b', 100)))
    other = repr((('a', 50), ('b', 100), ('mordred', 1613)))
    with closing(sqlite3.connect(path)) as db:
        # The separate search has a lower RMSE and all 3 kinds of scores.
        fields = [r[1] for r in db.execute('pragma table_info(results)')]
        changed = dict(rep_pool='?', score_mean='0.125', fold_scores_json="'[0.125,0.125,0.125,0.125,0.125]'")
        expressions = ','.join(changed.get(k, k) for k in fields)
        assert db.execute('INSERT INTO results SELECT ' + expressions + ' FROM results '
                          'WHERE rep_pool=?', (other, wanted)).rowcount
        db.commit()
    original = path.read_bytes()
    assert ready.inspect_fold(settings, 'logd', 0) == before
    assert path.read_bytes() == original
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('DELETE FROM results WHERE rep_pool=? AND tier=?', (wanted, tier)).rowcount
        db.commit()
    assert f'Missing {expected} search' in ready.hold(run, run.row('logd'), 'chembl_activity', 0)


def test_server_test_list_cannot_reach_command_or_claim(current, capsys):
    run, _ = current
    cfg = run.settings()
    cfg['pretraining']['molecule_lists']['chembl'] = 'pretraining_lists/smoke_api_1000.list'
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    run.settings()
    row = run.row('logd')
    step = run.stage_of(row, 'pretraining')
    key = 'hidden_features__f0'
    assert run.runnable_units(row, step, only_unit=key) == []
    assert step['units'][key]['attempts'] == 0
    with pytest.raises(ValueError, match='separate server test'):
        worker.command_for('logd', row, 'pretraining', key, run.root)
    assert ready.report(run.root) == 1
    assert 'separate server test' in capsys.readouterr().out


def test_complete_grid_still_requires_all_recorded_inner_folds(current):
    run, path = current
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE results SET fold_scores_json='[0.25,0.25,0.25,0.25]'")
        db.commit()
    row = run.row('logd')
    assert 'Expected 5 inner folds' in ready.hold(run, row, 'hidden_features', 0)
    step = run.stage_of(row, 'pretraining')
    assert run.runnable_units(row, step, only_unit='hidden_features__f0') == []
    assert step['units']['hidden_features__f0']['attempts'] == 0
    _, marker = search_inputs._paths(run.settings(), 'logd', plan.REPS_EXCLUDED_SEARCH, 0)
    record = json.loads(marker.read_text())
    record['inner_folds'] = 4
    marker.write_text(json.dumps(record))
    assert ready.hold(run, row, 'hidden_features', 0) is None


def test_missing_configuration_holds_a_previously_valid_fold(current):
    run, path = current
    row = run.row('logd')
    assert ready.hold(run, row, 'hidden_features', 0) is None
    with closing(sqlite3.connect(path)) as db:
        db.execute("DELETE FROM results WHERE rowid=(SELECT rowid FROM results "
                   "WHERE model='dnn' AND tier='general' AND objective='predictive' LIMIT 1)")
        db.commit()
    assert 'missing configurations' in ready.hold(run, row, 'hidden_features', 0)
    step = run.stage_of(row, 'pretraining')
    assert run.runnable_units(row, step, only_unit='hidden_features__f0') == []
    assert step['units']['hidden_features__f0']['attempts'] == 0


def test_missing_other_model_blueprint_stops_a_pretraining_claim(current):
    run, path = current
    with closing(sqlite3.connect(path)) as db:
        count = db.execute("UPDATE results SET blueprint=NULL WHERE model!='dnn' "
                           "AND tier='general' AND objective='predictive'").rowcount
        assert count
        db.commit()
    assert 'blueprint' in ready.hold(run, run.row('logd'), 'hidden_features', 0)


def test_inputs_use_worker_directory_even_if_ledger_started_elsewhere(current, monkeypatch):
    run, _ = current
    cfg = run.settings()
    cfg['pretraining']['molecule_lists'] = {'chembl': 'chembl', 'chembl_zinc15': 'chembl_zinc15'}
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    monkeypatch.chdir(run.root)
    run.settings()
    assert ready.hold(run, run.row('logd'), 'hidden_features', 0) is None
    command = worker.prepared_command('logd', run.row('logd'), 'pretraining',
                                      'hidden_features__f0', run.root)[0]
    assert command[command.index('--pretraining-molecules') + 1] == str(plan.REPO / 'chembl')


def test_old_result_needs_the_current_search_and_settings(current):
    from _papers_search_fixture import write_pretraining_choice
    from experiments.papers.pretraining_artifacts import fingerprint

    run, path = current
    choices, names = ready.inspect_fold(run.settings(), 'logd', 0)
    _, marker = search_inputs._paths(run.settings(), 'logd', plan.REPS_EXCLUDED_SEARCH, 0)
    saved = json.loads(marker.read_text())
    result = write_pretraining_choice(run.root, next(iter(choices)), names)
    args = run, 'logd', 'hidden_features', 0
    with pytest.raises(ValueError, match='search inputs differ'):
        ready.verify_result(*args, result)
    result['search_inputs_sha256'] = fingerprint(saved)
    ready.verify_result(*args, result)
    for field, change in [('blueprint_score_mean', 0.91), ('blueprint_reps', ['b']),
                          ('blueprint_budget', -1), ('blueprint_allocation', 'changed')]:
        with pytest.raises(ValueError, match='differ'):
            ready.verify_result(*args, dict(result, **{field: change}))
    marker.write_text(json.dumps(saved, indent=2, sort_keys=True))
    ready.verify_result(*args, result)
    # A changed held-out view can leave all training scores and settings unchanged.
    saved['views_sha256']['a'] = 'c' * 64
    marker.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='search inputs differ'):
        ready.verify_result(*args, result)
    marker.unlink()
    with pytest.raises(ValueError, match='papers_inputs'):
        ready.verify_result(*args, result)
    unit = run.stage_of(run.row('logd'), ready.STEP)['units']['search_f3']
    unit['status'] = 'pending'
    with pytest.raises(ValueError, match='Waiting for all 5'):
        ready.verify_result(*args, result)


@pytest.mark.parametrize('change', ['false', 'folds', 'aug', 'exclusions', 'reps'])
def test_invalid_settings_never_use_an_attempt(current, change):
    run, _ = current
    cfg = run.settings()
    row = run.row('logd')
    if change == 'false':
        cfg['open']['pretraining'] = 'false'
    elif change == 'folds':
        cfg['n_outer_folds'] = 1
    elif change == 'aug':
        cfg['aug_conditions'] = ['none', 'extra']
    elif change == 'exclusions':
        cfg['searches']['reps_excluded']['reps_excluded'].append('mordred')
    else:
        row['stages'].remove(run.stage_of(row, 'reps'))
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    step = run.stage_of(row, 'pretraining')
    assert not run.runnable_units(row, step, only_unit='hidden_features__f0')
    assert step['units']['hidden_features__f0']['attempts'] == 0


def test_pretraining_audit_checks_all_saved_folds_without_writing(current, capsys):
    run, _ = current
    path = run.root / ledger.SETTINGS_NAME
    settings = run.settings()
    settings['worker_smoke'] = True
    settings['open']['pretraining'] = False
    path.write_text(json.dumps(settings))
    before = _snapshot(run.root)
    cmd = ['audit', '--pretraining', '--run', str(run.root)]
    with pytest.raises(SystemExit) as exit_info:
        ledger.main(cmd)
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert 'pretraining | closed | 20 units' in out
    assert '1 verified out of 5 completed units' in out
    assert out.count('input checks passed') == 4
    assert _snapshot(run.root) == before
    step = run.stage_of(run.row('logd'), ready.STEP)
    for fold in range(1, 5):
        step['units'][f'search_f{fold}']['status'] = 'pending'
    run.path.write_text(json.dumps(run.state))
    before = _snapshot(run.root)
    with pytest.raises(SystemExit) as exit_info:
        ledger.main(cmd)
    assert exit_info.value.code == 0
    assert '1 verified out of 1 completed units' in capsys.readouterr().out
    assert _snapshot(run.root) == before
    # A separate search with the same filename has no ledger input record.
    path, _ = search_inputs._paths(settings, 'logd', plan.REPS_EXCLUDED_SEARCH, 1)
    path.write_bytes(b'unverified')
    before = _snapshot(run.root)
    with pytest.raises(SystemExit) as exit_info:
        ledger.main(cmd)
    assert exit_info.value.code == 1
    assert 'Unverified earlier search for logd fold 1' in capsys.readouterr().out
    assert _snapshot(run.root) == before
