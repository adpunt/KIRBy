"""Synthetic production snapshots and score files. No worker or model is launched."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, plan as P, verify_reduced as check
from _papers_search_fixture import write_scores


def _save(root, rows, **changes):
    settings = ledger.default_settings(root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings.update(changes)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    (root / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows=rows)))


def _rows():
    rows = {ds: P.build_row(ds, n_folds=5) for ds in P.PAPER2_DATASETS}
    rows.update(P.comparison_rows(P.PAPER2_DATASETS))
    for ds in P.PAPER2_DATASETS:
        for unit in check._units(rows[ds], 'search_pruned').values():
            unit['status'] = 'ok'
    return rows


def _snapshot(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in root.rglob('*')}


def test_one_paper3_task_does_not_wait_for_the_other_tasks(tmp_path, capsys):
    task, pending = 'chembl_qsar_fxa', 'logd'
    rows = {name: P.build_row(name, n_folds=5) for name in (task, pending)}
    main = check._units(rows[task], 'search_pruned')
    for unit in main.values():
        unit['status'] = 'ok'
    _save(tmp_path, rows)
    for fold in range(5):
        write_scores(tmp_path, task, 'pruned', fold, labels_hash=fold + 1, winners=True)
    before = _snapshot(tmp_path)
    for name, expected in ((task, 0), (pending, 1)):
        with pytest.raises(SystemExit) as done:
            ledger.main(['--run', str(tmp_path), 'audit', '--verify-paper3-task', name])
        assert done.value.code == expected
    out = capsys.readouterr().out
    assert 'verified 5 pruned folds, 3 models' in out
    assert '0 of 5 standard pruned folds complete' in out
    assert _snapshot(tmp_path) == before


def test_one_paper3_task_checks_each_pruned_method_before_reducing(tmp_path, capsys):
    from experiments.papers import main_augmentation as aug

    task = 'logd'
    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['searches']['pruned'][aug.FIELD] = list(aug.METHODS)
    rows = {task: P.build_row(task, settings=settings)}
    units = check._units(rows[task], 'search_pruned')
    _save(tmp_path, rows, searches=settings['searches'])
    for fold, best in enumerate(('none', 'capped', 'uncapped', 'capped', 'uncapped')):
        for method in ('none', 'capped', 'uncapped'):
            rmse = .25 if method == best else .5
            write_scores(tmp_path, task, 'pruned', fold, method=method, labels_hash=fold + 1,
                         score_mean=rmse, score_std=0., fold_scores=[rmse] * 5, winners=True)
            units[aug.key(fold, method)]['status'] = 'ok'
        source = check.pruned_winners.load(tmp_path, settings, task, fold)
        for selected in source['models'].values():
            assert selected['score'] == .25
            assert {w['aug_condition'] for budget in selected['budgets'].values()
                    for w in budget['winners']} == {best}
    _save(tmp_path, rows, searches=settings['searches'])
    before = _snapshot(tmp_path)
    assert check.verify_task(tmp_path, task) == 0
    assert 'verified 5 pruned folds, 2 models, 8 budgets' in capsys.readouterr().out
    assert _snapshot(tmp_path) == before
    units['search_f2__uncapped']['status'] = 'pending'
    _save(tmp_path, rows, searches=settings['searches'])
    before = _snapshot(tmp_path)
    assert check.verify_task(tmp_path, task) == 1
    assert '14 of 15 standard pruned searches across five folds' in capsys.readouterr().out
    assert _snapshot(tmp_path) == before


def test_every_production_fold_required_before_any_database_access(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('Premature access to a search or worker')

    monkeypatch.setattr(check.records, 'source_path', forbidden)
    monkeypatch.setattr(check.worker, 'prepared_command', forbidden)
    monkeypatch.setattr(check.audit, 'verify_search_scores', forbidden)
    monkeypatch.setattr(check.pruned_winners, 'load', forbidden)
    rows = _rows()
    for setting in ({'worker_smoke': True}, {'paper3_smoke': True}, {'n_outer_folds': 4},
                    {'experiments_search': 'fast'}):
        _save(tmp_path, rows, **setting)
        assert check.run(tmp_path) == 1
    units = check._units(rows[P.PAPER2_DATASETS[-1]], 'search_pruned')
    for status in ('pending', 'running', 'skipped', 'failed'):
        units['search_f4']['status'] = status
        _save(tmp_path, rows)
        before = _snapshot(tmp_path)
        assert check.run(tmp_path) == 1
        assert '194 of 195' in capsys.readouterr().out
        assert _snapshot(tmp_path) == before
    del units['search_f4']
    _save(tmp_path, rows)
    assert check.run(tmp_path) == 1
    del rows[P.PAPER2_DATASETS[-1]]
    _save(tmp_path, rows)
    assert check.run(tmp_path) == 1


def _completed(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    monkeypatch.delenv('KIRBY_SEARCH_REPS_EXCLUDE', raising=False)
    rows = _rows()
    _save(tmp_path, rows)
    for ds in P.PAPER2_DATASETS:
        for i in range(5):
            write_scores(tmp_path, ds, 'pruned', i, labels_hash=i + 1, winners=True)
    return rows


@pytest.fixture
def production(tmp_path, monkeypatch):
    # Include the cross-task comparison, a third model, molecule means and a Paper 2-only task.
    paper3 = P.CHECKPOINT + ('chembl_qsar_fxa', 'herg_ic50')
    monkeypatch.setattr(P, 'PAPER3_DATASETS', paper3)
    monkeypatch.setattr(P, 'PAPER2_DATASETS', paper3 + ('buchwald_hartwig',))
    return _completed(tmp_path, monkeypatch)


def test_actual_worker_records_and_comparison_without_writes(tmp_path, production, monkeypatch, capsys):
    from experiments.decided_grid import decided_models

    original = check.worker.prepared_command
    load = check.pruned_winners.load
    verified = []
    calls = {}

    def inspect_winners(root, settings, ds, fold, *, verify=False, method=None):
        # The combined result calls load once per requested method. Count actual database checks.
        if verify and method is not None:
            verified.append((ds, fold, method))
        return load(root, settings, ds, fold, verify=verify, method=method)

    def inspect(name, row, step, key, root, *, verify_only):
        assert verify_only
        result = original(name, row, step, key, root, verify_only=True)
        calls[name, step, key] = set(result[1]) & {'KIRBY_REDUCED_SEARCH', 'KIRBY_PAPERS_EXTRA_SEARCH'}
        return result

    monkeypatch.setattr(check.worker, 'prepared_command', inspect)
    monkeypatch.setattr(check.pruned_winners, 'load', inspect_winners)
    before = _snapshot(tmp_path)
    assert check.run(tmp_path) == 0
    assert _snapshot(tmp_path) == before
    assert verified == [(ds, i, 'none') for ds in P.PAPER2_DATASETS for i in range(5)]
    winners = 5 * sum(len(decided_models(ds)) for ds in P.PAPER2_DATASETS)
    assert f'{winners} best model scores' in capsys.readouterr().out
    for key in P.METRIC_UNITS:
        assert calls['cross:' + key, 'paper3', key] == {'KIRBY_REDUCED_SEARCH'}
    assert any(step == P.NOISE_REST_STEP for _, step, _ in calls)
    assert any(key in P.CLIFF_EXPERIMENTS for _, _, key in calls)
    assert calls['herg_ic50', 'paper3', 's08'] == {'KIRBY_REDUCED_SEARCH'}
    assert calls[P.CHECKPOINT[0], 'paper3', 's08'] == {'KIRBY_PAPERS_EXTRA_SEARCH'}
    for unit in ('c06', 'c24', 'meta_f0', 'c23', 'c33'):
        expected = 'KIRBY_REDUCED_SEARCH' if unit in ('c23', 'c33') else 'KIRBY_PAPERS_EXTRA_SEARCH'
        assert any(key == unit and modes == {expected} for (_, _, key), modes in calls.items())


def test_mixed_worker_must_keep_the_main_search_calibrated(tmp_path, production, monkeypatch, capsys):
    original = check.worker.prepared_command

    def wrong(*args, **kwargs):
        argv, env, out = original(*args, **kwargs)
        if 'KIRBY_PAPERS_EXTRA_SEARCH' in env:
            env['KIRBY_SEARCH_PRUNING'] = 'none'
        return argv, env, out

    monkeypatch.setattr(check.worker, 'prepared_command', wrong)
    assert check.run(tmp_path) == 1
    assert 'wrong reduced search settings' in capsys.readouterr().err


def test_changed_inputs_or_winner_report_block_verification(tmp_path, production, capsys):
    ds = P.CHECKPOINT[0]
    settings = ledger.read_settings(tmp_path)
    _, inputs = check.search_inputs._paths(settings, ds, 'pruned', 0)
    original = inputs.read_bytes()
    inputs.write_text(json.dumps(dict(json.loads(original), train_sha256='f' * 64)))
    before = _snapshot(tmp_path)
    assert check.run(tmp_path) == 1
    assert 'different inputs' in capsys.readouterr().err
    assert _snapshot(tmp_path) == before
    inputs.write_bytes(original)
    path = check.pruned_winners._file(tmp_path, ds, 0)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), sha256='f' * 64)))
    before = _snapshot(tmp_path)
    assert check.run(tmp_path) == 1
    assert 'Changed pruned search or report' in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


def test_exact_ties_and_matching_evaluator():
    choice = dict(allocation_method='performance_weighted', importance_method='treeshap',
                  rep_count=None, internal_evaluator='match')
    lists = {k + 's': [v] for k, v in choice.items()}
    lists['internal_evaluators'] = ['svm']
    selected = dict(score=0.5, top_budgets=[10, 50], budgets={
        '10': dict(winners=[dict(choice, importance_method='deeplift')]),
        '50': dict(winners=[choice])})
    assert check._winner_retained('svm', selected, lists)
    selected['top_budgets'] = [10]
    assert not check._winner_retained('svm', selected, lists)


def test_missing_or_misdirected_recovery_fails_before_launch(tmp_path, production, monkeypatch, capsys):
    name = 'cross:' + P.RECOVERY
    missing = production.pop(name)
    _save(tmp_path, production)
    assert check.run(tmp_path) == 1
    assert P.RECOVERY in capsys.readouterr().err
    production[name] = missing
    _save(tmp_path, production)
    original = check.worker.prepared_command

    def wrong(*args, **kwargs):
        argv, env, out = original(*args, **kwargs)
        if args[0] == name:
            argv[argv.index('--recovery-from') + 1] = str(tmp_path / 'other.jsonl')
        return argv, env, out
    monkeypatch.setattr(check.worker, 'prepared_command', wrong)
    assert check.run(tmp_path) == 1
    assert 'original comparison' in capsys.readouterr().err


def test_wrong_cross_task_list_or_reduced_pruning_fails(tmp_path, production, monkeypatch, capsys):
    production['cross:hybrid_metric_scores']['datasets'].pop()
    _save(tmp_path, production)
    assert check.run(tmp_path) == 1
    assert 'representative prediction tasks' in capsys.readouterr().err
    production.update(P.comparison_rows(P.PAPER2_DATASETS))
    _save(tmp_path, production)
    original = check.worker.prepared_command

    def wrong(*args, **kwargs):
        argv, env, out = original(*args, **kwargs)
        if 'KIRBY_REDUCED_SEARCH' in env:
            env['KIRBY_SEARCH_PRUNING'] = 'calibrated'
        return argv, env, out

    monkeypatch.setattr(check.worker, 'prepared_command', wrong)
    assert check.run(tmp_path) == 1
    assert 'wrong reduced search settings' in capsys.readouterr().err


def test_source_score_changes_require_fresh_verification(tmp_path, production, capsys):
    from contextlib import closing
    from experiments._shared import FULL_BUDGETS
    import sqlite3

    cache = ledger.search_cache(ledger.read_settings(tmp_path), 'pruned')
    path = check.records.source_path(cache, P.PAPER2_DATASETS[0], 5, 0)
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM results WHERE budget=?', (FULL_BUDGETS[-1],))
        db.commit()
    before = _snapshot(tmp_path)
    assert check.run(tmp_path) == 1
    assert 'Missing general search scores' in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


def test_existing_record_is_compared_and_never_replaced(tmp_path, production, capsys):
    ds = P.CHECKPOINT[0]
    settings = ledger.read_settings(tmp_path)
    request = ledger.reduction_request(settings, production[ds])
    first = check.records.reduced_record(ds, request, verify_only=True)
    directory = Path(request['cache']) / 'reduced_search'
    assert not directory.exists()
    saved = check.records.reduced_record(ds, request)
    assert saved['id'] == first['id']
    path, = (p for p in directory.glob('*.json') if not p.name.startswith('._'))
    assert check.run(tmp_path) == 0
    bad = json.loads(path.read_text())
    bad['folds'][0]['source'] = 'different_task.db'
    path.write_text(json.dumps(bad))
    before = _snapshot(tmp_path)
    assert check.run(tmp_path) == 1
    assert 'saved reduced search differs' in capsys.readouterr().err
    assert _snapshot(tmp_path) == before


def test_all_registered_tasks_through_ledger_cli(tmp_path, monkeypatch, capsys):
    from experiments.decided_grid import decided_models

    _completed(tmp_path, monkeypatch)
    before = _snapshot(tmp_path)
    with pytest.raises(SystemExit) as result:
        ledger.main(['audit', '--run', str(tmp_path), '--verify-reduced'])
    out, err = capsys.readouterr()
    assert result.value.code == 0, err
    assert '195 of 195' in out and '39 prediction tasks' in out
    assert 'N43 waiting | herg | extra DNN search' in out
    assert 'N43 waiting | herg_ki |' not in out
    assert 'no retained importance_methods' in out
    assert f'{5 * sum(len(decided_models(ds)) for ds in P.PAPER2_DATASETS)} best model scores' in out
    assert _snapshot(tmp_path) == before
