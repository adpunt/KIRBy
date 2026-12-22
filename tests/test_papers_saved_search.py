"""Verify lookup of existing pretraining scores without launching a search."""
from contextlib import closing
from importlib import import_module
from itertools import product
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared, decided_grid
from experiments.noise import noise_helpers
from experiments.papers import ledger, plan, saved_search, search_inputs, show_fold_blueprint
from experiments.reduced_search import clean_tier
from kirby.hybrid import internal_holdout_split
from kirby.result_cache import ResultCache
from test_papers_pretraining_files import prepared  # noqa: F401

engine = import_module('kirby.find_best_hybrid')


def _stored(cache, ds, data, tr, fold=0, *, grid=None):
    """Record synthetic scores in reverse order. All DNN configurations tie."""
    grid = grid or decided_grid.decided_search(ds)
    namespace = ds + '__' + engine.nested_cv_cache_namespace(fold, 5, 42)
    y, g = data['labels'][tr], data['groups'][tr]
    reps = {name: x[tr] for name, x in data['reps'].items()}
    identity = dict(metric='rmse', task_type='regression', seed=42, n_folds=5,
                    labels_hash=engine._hash_bytes(engine._canonical_bytes(y)),
                    groups_hash=engine._hash_bytes(engine._canonical_bytes(g)),
                    rep_pool=engine._rep_pool_key([(k, v.shape) for k, v in reps.items()]),
                    distance_metric=engine._distance_identity_token(), input_kind='V',
                    tier=clean_tier(ds), objective='predictive')
    results, evaluators = [], set()
    for model in grid['models']:
        score = 0.75 if model == 'dnn' else 0.5
        evs = [e for e in grid['internal_evaluators'] if e != 'match']
        if 'match' in grid['internal_evaluators'] and model not in evs:
            evs.append(model)
        evaluators.update(evs)
        for alloc, budget, method, ev, count in product(
                grid['allocation_methods'], grid['budgets'], grid['importance_methods'],
                evs, grid['rep_counts']):
            bp = engine.Blueprint(list(reps), alloc, method, budget, internal_evaluator=ev,
                                  augmentation_strategy='none', metric='rmse', rep_count=count,
                                  n_folds=5, lower_is_better=True)
            record = dict(blueprint=bp, model=model, score_mean=score, score_std=0., fold_scores=[score]*5,
                          allocation_method=alloc, importance_method=method, budget=budget,
                          internal_evaluator=ev, rep_count=count, step_size=5, n_features=budget)
            constants = dict(aug_strategy='none', aug_names='()', aug_budget=bp.augmentation_budget,
                             aug_threshold=bp.augmentation_threshold, candidate_ranking=bp.candidate_ranking,
                             greedy_tolerance=0., augmentation_margin=bp.augmentation_margin,
                             augmentation_fraction=bp.augmentation_fraction)
            results.append(engine._result_to_db_row(identity, record, 'rmse', constants))
        for name, x in reps.items():
            path = engine._baseline_cache_path(namespace, name, model, 'rmse', 5, 42)
            meta = engine._make_baseline_meta(namespace, name, x.shape, model, 'rmse', 5, 42, y, g)
            meta['rep_hash'] = engine._hash_array(x)
            assert engine._save_cache_with_meta(path, meta, dict(score=1., fold_scores=[1.]*5))
    splitter, _ = engine._make_cv_splitter(g, 5, 42, task_type='regression', shrink_to_fit=True)
    for i, (idx, _) in enumerate(splitter.split(next(iter(reps.values())), y, g)):
        carve = internal_holdout_split(len(idx), y[idx], g[idx], 0.2, dataset_name=namespace)
        key = engine._fold_input_hash({k: x[idx] for k, x in reps.items()}, y[idx], *carve)
        for ev in evaluators:
            path = engine._fold_score_cache_path(namespace, 'alloc', i, ev, key)
            meta = dict(kind='fold_alloc', evaluator=ev, fold_idx=i, input_hash=key)
            values = dict(metric_scores={'rmse': dict.fromkeys(reps, -1.)})
            assert engine._save_cache_with_meta(path, meta, values)
    with ResultCache(namespace, cache) as db:
        db.upsert_rows(results[::-1])
        return db.path


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    settings = ledger.default_settings(tmp_path / 'cache', None)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    for k, v in ledger.settings_env(settings, plan.REPS_EXCLUDED_SEARCH).items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    cache = Path(ledger.search_cache(settings, plan.REPS_EXCLUDED_SEARCH))

    def forbidden(*a, **kw):
        pytest.fail('A saved search lookup started a new search or a model fit')
    for name in ('get_fold_best_search', 'fold_searches', 'search_on_fold'):
        monkeypatch.setattr(_shared, name, forbidden)
    monkeypatch.setattr(engine, 'find_best_hybrid', forbidden)
    monkeypatch.setattr(engine, 'get_model', forbidden)
    data = dict(labels=np.arange(30, dtype=float), groups=np.arange(30), task_type='regression',
                reps={f'view{i}': np.full((30, 400), i, np.float32) for i in range(6)})
    tr = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                      5, 42, 'regression')[0][0]
    return cache, data, tr


def _lookup(ds, data, tr, fold=0):
    suffix = noise_helpers.MOLECULE_MEAN_SEARCH_SUFFIX if ds == 'herg_ic50' else None
    return saved_search.get_fold_best_search(
        data['reps'], data['labels'], data['groups'], train_idx=tr, fold_i=fold,
        n_outer_folds=5, downstream_model='dnn', dataset_name=ds, task_type='regression',
        seed=42, condition_suffix=suffix)


@pytest.mark.parametrize('change, reason', [
    ("greedy_tolerance='0.25'", 'wrong search settings'),
    ("candidate_ranking='other'", 'wrong search settings'),
    ("aug_budget='999'", 'wrong search settings'),
    ('score_std=1.', 'inconsistent metric'),
    ('score_mean=score_mean+0.0000000001', 'inconsistent metric'),
])
def test_lookup_checks_all_general_settings_and_scores_without_a_worker(run, change, reason):
    cache, data, tr = run
    path = _stored(cache, 'logd', data, tr)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(f"UPDATE results SET {change} WHERE tier='general'").rowcount
        db.commit()
    before = path.read_bytes()
    with pytest.raises(ValueError, match=reason):
        _lookup('logd', data, tr)
    assert path.read_bytes() == before


def test_lookup_checks_the_blueprint_it_will_apply(run, monkeypatch):
    cache, data, tr = run
    _stored(cache, 'logd', data, tr)
    read = ResultCache.fetch_rows

    def changed(store, identity):
        saved = read(store, identity)
        saved[0]['blueprint'].candidate_ranking = 'other'
        return saved

    monkeypatch.setattr(ResultCache, 'fetch_rows', changed)
    with pytest.raises(ValueError, match='blueprint differs from the search settings'):
        _lookup('logd', data, tr)


def test_pretraining_worker_uses_the_verified_fold_and_keeps_the_search(
        tmp_path, run, prepared, monkeypatch, capsys):
    """Use the real ledger, stored blueprints, worker arguments, Adam and result reader."""
    from types import SimpleNamespace
    from _papers_search_fixture import write_scores
    from experiments.papers import audit, pretraining, pretraining_features, worker
    from experiments.papers.pretraining_artifacts import fingerprint
    from kirby.hybrid import apply_feature_selection

    cache, data, train = run
    pt, repo = prepared
    ds, step, key = 'logd', plan.PRETRAINING_STEP, 'chembl_activity__f0'
    data.update(dataset_name=ds, domain='molecular')
    monkeypatch.setitem(noise_helpers.DATASET_REPS, ds,
                        dict(general=[*data['reps'], *plan.REPS_EXCLUDED_REPS]))
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda _: (data, list(data['reps'])))
    cfg = ledger.read_settings(tmp_path)
    cfg['open'][step] = True
    cfg['pretraining'] = pt
    pt['molecule_lists'] = {k: str(repo / v) for k, v in pt['molecule_lists'].items()}
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    _, held = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                           5, 42, 'regression')[0]
    details = search_inputs.record(ds, data, train, held, fold=0, n=5, seed=42, suffix=None)
    db = _stored(cache, ds, data, train)
    # Only supply distance and similarity here. _stored wrote every general configuration.
    assert write_scores(tmp_path, ds, plan.REPS_EXCLUDED_SEARCH, 0, budgets=[],
                        input_record=details, labels_hash=details['labels_hash'],
                        groups_hash=details['groups_hash']) == db
    _, marker = search_inputs._paths(cfg, ds, plan.REPS_EXCLUDED_SEARCH, 0)
    initial = db.read_bytes(), marker.read_bytes()
    current = ledger.PapersLedger(tmp_path)
    current.state = dict(kind='papers', rows=plan.build_rows([ds]))
    row = current.row(ds)
    for name in ('reps', 'search_pruned', plan.FULL_CHECK_STEP, 'search_' + plan.REPS_EXCLUDED_SEARCH):
        previous = current.stage_of(row, name)
        previous['status'] = 'done'
        for unit in previous['units'].values():
            unit['status'] = 'ok'
    current.path.write_text(json.dumps(current.state))
    current.settings()
    assert current.runnable_units(row, current.stage_of(row, step), only_unit=key) == [key]
    argv, env, output = worker.prepared_command(ds, row, step, key, tmp_path)
    for name, value in env.items():
        if name.startswith('KIRBY_'):
            monkeypatch.setenv(name, value)

    def select(reps, blueprint, **kwargs):
        np.testing.assert_array_equal(kwargs['labels'], data['labels'][train])
        assert blueprint.budget == 10 and blueprint.rep_count == 2
        info = {name: dict(selected_indices=np.arange(5)) for name in blueprint.reps[:2]}
        return apply_feature_selection(reps, info), info

    monkeypatch.setattr(engine, 'get_model', lambda *a, **kw: object())
    monkeypatch.setattr(engine, 'apply_blueprint', select)
    monkeypatch.setitem(sys.modules, 'find_best_hybrid_molecular', SimpleNamespace(FACTORY_REPS=set()))
    monkeypatch.setattr(pretraining_features, '_builder_hash', lambda: 'synthetic')
    monkeypatch.setattr(pretraining_features, '_build',
                        lambda names, name: np.arange(len(names)*400, dtype='f4').reshape(-1, 400))
    assert Path(argv[2]).name == 'pretraining.py'
    pretraining.main(argv[3:])
    result = plan.result_file(tmp_path, step, ds, key)
    assert result.parent == output and audit._verify_unit(current, ds, step, key)
    saved = current.read_result(result, ds, step, key)
    assert saved['search_inputs_sha256'] == fingerprint(details)
    assert set(saved['from_scratch_by_learning_rate']) == {'0.001', '0.0001'}
    assert initial == (db.read_bytes(), marker.read_bytes())
    current.stage_of(row, step)['units'][key].update(status='ok', attempts=1)
    current.path.write_text(json.dumps(current.state))
    unchanged = current.path.read_bytes(), result.read_bytes(), db.read_bytes()
    capsys.readouterr()
    report_args = ['--run', str(tmp_path), 'pretraining-report', ds]
    with pytest.raises(SystemExit) as status:
        ledger.main(report_args)
    assert status.value.code == 0
    output = capsys.readouterr().out
    assert '1 of 20 pretraining units verified' in output
    assert 'Before fine-tuning' in output and output.count('Learning rate ') == 2
    for rate, comparison in saved['from_scratch_by_learning_rate'].items():
        assert f"Learning rate {rate} | from scratch {comparison['heldout_score']} rmse" in output
    assert unchanged == (current.path.read_bytes(), result.read_bytes(), db.read_bytes())
    details['heldout_sha256'] = '1' * 64
    marker.write_text(json.dumps(details))
    with pytest.raises(ValueError, match='search inputs differ'):
        audit._verify_unit(current, ds, step, key)
    with pytest.raises(SystemExit) as status:
        ledger.main(report_args)
    assert status.value.code == 1
    output = capsys.readouterr().out
    assert 'unverified result' in output and 'Learning rate' not in output
    assert unchanged == (current.path.read_bytes(), result.read_bytes(), db.read_bytes())


def test_worker_rejects_a_different_heldout_view_before_reading_scores(tmp_path, run, monkeypatch):
    from experiments.papers.pretraining_artifacts import fingerprint

    cache, data, tr = run
    ds = 'logd'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setitem(noise_helpers.DATASET_REPS, ds,
                        dict(general=[*data['reps'], *plan.REPS_EXCLUDED_REPS]))
    _, va = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                         5, 42, 'regression')[0]
    details = search_inputs.record(ds, data, tr, va, fold=0, n=5, seed=42, suffix=None)
    _, marker = search_inputs._paths(ledger.read_settings(tmp_path), ds, plan.REPS_EXCLUDED_SEARCH, 0)
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(details))
    path = _stored(cache, ds, data, tr)
    original = marker.read_bytes(), path.read_bytes()
    _, meta = _lookup(ds, data, tr)
    assert meta['search_inputs_sha256'] == fingerprint(details)
    monkeypatch.setattr(saved_search, 'read_search', lambda *a, **k: pytest.fail('read changed search'))
    data['reps']['view0'][va[0], 0] += 1
    with pytest.raises(ValueError, match='different pretraining search inputs'):
        _lookup(ds, data, tr)
    assert original == (marker.read_bytes(), path.read_bytes())


def test_search_catches_missing_baselines_and_allocations_before_pretraining(
        tmp_path, run, monkeypatch, capsys):
    from experiments.orchestrate import search_unit

    cache, data, tr = run
    ds = 'logd'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv('KIRBY_STANDARD_PRUNED', raising=False)
    monkeypatch.setitem(noise_helpers.DATASET_REPS, ds,
                        dict(general=[*data['reps'], *plan.REPS_EXCLUDED_REPS]))
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda _: (data, list(data['reps'])))
    monkeypatch.setattr(_shared, 'fold_neighbour_space_recipes',
                        lambda *a, **kw: {m: {} for m in decided_grid.decided_models(ds)})
    _, held = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                           5, 42, 'regression')[0]
    details = search_inputs.record(ds, data, tr, held, fold=0, n=5, seed=42, suffix=None)
    _, marker = search_inputs._paths(ledger.read_settings(tmp_path), ds, plan.REPS_EXCLUDED_SEARCH, 0)
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(details))
    db = _stored(cache, ds, data, tr)
    original = db.read_bytes()
    args = [ds, '--fold', '0', '--n-folds', '5']
    search_unit.main(args)
    assert 'searches stored' in capsys.readouterr().out
    for fn, reason in [('_baseline_cache_path', 'baseline'), ('_fold_score_cache_path', 'allocation')]:
        with monkeypatch.context() as patch:
            patch.setattr(engine, fn, lambda *a, **kw: tmp_path / 'absent')
            with pytest.raises(ValueError, match=reason):
                search_unit.main(args)
            assert 'searches stored' not in capsys.readouterr().out
    assert db.read_bytes() == original


@pytest.mark.parametrize('ds', ['herg_ic50', 'chembl_qsar_fxa'])
def test_only_saved_dnn_blueprint_and_all_untuned_configurations(run, ds):
    cache, data, tr = run
    path = _stored(cache, ds, data, tr)
    before = path.read_bytes(), set(path.parent.iterdir())
    search, meta = _lookup(ds, data, tr)
    assert 'search_inputs_sha256' not in meta
    bp = meta['best_config']['blueprint']
    assert meta['best_config']['model'] == 'dnn' and meta['score_mean'] == 0.75
    assert bp.budget == 10 and bp.rep_count == 2 and bp.internal_evaluator == 'rf'
    assert bp.importance_method == 'deeplift' and bp.allocation_method == 'performance_weighted'
    assert bp.rep_scores == dict.fromkeys(data['reps'], -1.)
    assert set(search.best_by_model_budget['dnn']) == set(_shared.FULL_BUDGETS)
    with pytest.raises(ValueError, match='wrong search identity'):
        _lookup(ds, data, tr[::-1])
    with pytest.raises(ValueError, match='Missing saved search'):
        _lookup(ds, data, tr, fold=1)
    assert (path.read_bytes(), set(path.parent.iterdir())) == before
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM results WHERE rowid IN (SELECT rowid FROM results LIMIT 1)')
        db.commit()
    with pytest.raises(ValueError, match='incomplete unpruned search'):
        _lookup(ds, data, tr)


def test_missing_search_stops_before_loading_representations(run, tmp_path, monkeypatch):
    cache, _, _ = run
    monkeypatch.setattr(noise_helpers, 'load_noise_data',
                        lambda *a: pytest.fail('Loaded input without a saved search'))
    with pytest.raises(SystemExit, match='Missing saved search'):
        show_fold_blueprint.main(['logd', '--run', str(tmp_path), '--fold', '0'])
    assert not (cache / 'result_db').exists()


def test_a_second_search_in_the_same_database_is_not_read(run):
    """One database holds every search run on this dataset, fold and seed.

    The representation list is not part of the namespace, so the fourth search
    and a search over a different representation list write into the same file
    and differ on rep_pool. Seen on the server 2026-12-17 for logd fold 0: 725
    rows under nine representations and 50 under ten. The lookup has to read the
    pool it asked for and leave the other alone.
    """
    cache, data, tr = run
    ds = 'logd'
    path = _stored(cache, ds, data, tr)
    wanted = engine._rep_pool_key([(k, v[tr].shape) for k, v in data['reps'].items()])
    expected = _lookup(ds, data, tr)[1]

    other = wanted.replace("('view0', 400)", "('view0', 400), ('mordred', 1613)")
    assert other != wanted
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        columns = [r[1] for r in db.execute('pragma table_info(results)')]
        rows = [dict(r) for r in db.execute('SELECT * FROM results LIMIT 50')]
        assert rows and all(r['rep_pool'] == wanted for r in rows)
        for r in rows:
            r['rep_pool'] = other
        db.executemany(
            f'INSERT INTO results ({",".join(columns)}) '
            f'VALUES ({",".join("?" * len(columns))})',
            [tuple(r[c] for c in columns) for r in rows])
        db.commit()
        counts = dict(db.execute('SELECT rep_pool, count(*) FROM results GROUP BY 1'))
    assert counts[other] == 50 and counts[wanted] > 50

    meta = _lookup(ds, data, tr)[1]
    assert meta['best_config']['blueprint'].to_dict() == \
        expected['best_config']['blueprint'].to_dict()
    assert meta['score_mean'] == expected['score_mean']

    # With only the other pool left there is no search to read, and the message
    # says that rather than reporting a mixture.
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM results WHERE rep_pool=?', (wanted,))
        db.commit()
    with pytest.raises(ValueError, match='no completed general search'):
        _lookup(ds, data, tr)


def test_pretraining_reads_each_verified_comparison(tmp_path, run, prepared, monkeypatch):
    from experiments.papers import pretraining_searches as comparisons, worker, pretraining_ready

    _, data, train = run
    task = 'logd'
    unit = 'search_f0'
    settings = ledger.read_settings(tmp_path)
    settings['open'][plan.PRETRAINING_COMPARISON] = True
    settings['open']['pretraining'] = True
    pt, repo = prepared
    pt['molecule_lists'] = {k: str(repo / v) for k, v in pt['molecule_lists'].items()}
    settings['pretraining'] = pt
    monkeypatch.setitem(noise_helpers.DATASET_REPS, task,
                        dict(general=[*data['reps'], *plan.REPS_EXCLUDED_REPS]))
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    base, path, fold = comparisons._location(tmp_path, task, unit)
    _, held = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                           5, 42, 'regression')[0]
    record = search_inputs.record(task, data, train, held, fold=fold, n=5, seed=42, suffix=None)
    base.mkdir(parents=True)
    (base / 'inputs.json').write_text(json.dumps(record))
    def write(cache, grid):
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(cache))
        _stored(cache, task, data, train, grid=grid)
    write(base / 'pruned', dict(record['general'], allocation_methods=['power_2'],
          importance_methods=['deeplift'], rep_counts=[2], internal_evaluators=['rf']))
    def fit(ds, fold_i, model, source, grid):
        import os
        write(Path(os.environ['KIRBY_CACHE_DIR']), grid)
    monkeypatch.setattr(comparisons.full_budget, 'run_grid', fit)
    report = comparisons._report(settings, base, task, fold, fit=True)
    comparisons.full_check._save(tmp_path, path, report)
    current = ledger.PapersLedger(tmp_path)
    current.state = dict(kind='papers', rows=plan.build_rows([task]))
    row = current.row(task)
    for name in ('reps', plan.PRETRAINING_COMPARISON):
        step = current.stage_of(row, name)
        step['status'] = 'done'
        for item in step['units'].values():
            item['status'] = 'ok'
    with pytest.raises(ValueError, match='blueprint_search'):
        plan.blueprint_search(settings)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    current.settings()
    assert not current.searches_ready(row, 'pretraining')
    assert 'blueprint_search' in current.hold_reason(row, current.stage_of(row, 'pretraining'))
    fingerprints = set()
    for kind in plan.BLUEPRINT_SEARCHES:
        pt['blueprint_search'] = kind
        (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
        current.settings()
        assert current.searches_ready(row, 'pretraining')
        assert not pretraining_ready.hold(current, row, 'chembl_activity', 0)
        _, env, _ = worker.prepared_command(task, row, 'pretraining', 'chembl_activity__f0', tmp_path)
        for key, value in env.items():
            if key.startswith('KIRBY_'):
                monkeypatch.setenv(key, value)
        _, meta = _lookup(task, data, train)
        assert meta['score_mean'] == .75
        fingerprints.add(meta['search_inputs_sha256'])
    assert len(fingerprints) == 3
    data['reps']['view0'][held[0], 0] += 1
    with pytest.raises(ValueError, match='different pretraining search inputs'):
        _lookup(task, data, train)


def test_copy_comparisons_rechecks_all_five_folds(tmp_path, run, monkeypatch):
    import os
    from experiments.papers import pretraining_searches as checks, pretraining_smoke as smoke

    _, data, _ = run
    task = 'logd'
    settings = ledger.read_settings(tmp_path)
    settings['pretraining']['blueprint_search'] = 'reduced'
    monkeypatch.setitem(noise_helpers.DATASET_REPS, task,
                        dict(general=[*data['reps'], *plan.REPS_EXCLUDED_REPS]))
    folds = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'], 5, 42, 'regression')
    def fit(ds, fold, model, source, grid):
        _stored(Path(os.environ['KIRBY_CACHE_DIR']), ds, data, folds[fold][0], fold, grid=grid)
    monkeypatch.setattr(checks.full_budget, 'run_grid', fit)
    for i, (train, held) in enumerate(folds):
        monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
        base, output, _ = checks._location(tmp_path, task, f'search_f{i}')
        base.mkdir(parents=True)
        record = search_inputs.record(task, data, train, held, fold=i, n=5, seed=42, suffix=None)
        (base / 'inputs.json').write_text(json.dumps(record))
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(base / 'pruned'))
        fit(task, i, None, None, dict(record['general'], allocation_methods=['power_2'],
            importance_methods=['deeplift'], rep_counts=[2], internal_evaluators=['rf']))
        report = checks._report(settings, base, task, i, fit=True)
        checks.full_check._save(tmp_path, output, report)
    for kind in plan.BLUEPRINT_SEARCHES:
        settings['pretraining']['blueprint_search'] = kind
        dest = tmp_path / kind
        isolated = dict(settings, cache_dir=str(dest / 'cache'), worker_smoke=True)
        (dest / 'cache' / 'rep_cache').mkdir(parents=True)
        files = smoke._inventory(settings, task)
        hashes = smoke._copy_comparisons(tmp_path, dest, isolated, task, files)
        assert hashes == {str(k): smoke.pretraining_inputs.digest(dest / k)
                          for k in smoke._inventory(isolated, task)}
