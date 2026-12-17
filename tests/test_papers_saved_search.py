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

engine = import_module('kirby.find_best_hybrid')


def _stored(cache, ds, data, tr):
    """Record synthetic scores in reverse order. All DNN configurations tie."""
    grid = decided_grid.decided_search(ds)
    namespace = ds + '__ocv5f0s42'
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
            record = dict(blueprint=bp, model=model, score_mean=score, fold_scores=[score]*5,
                          allocation_method=alloc, importance_method=method, budget=budget,
                          internal_evaluator=ev, rep_count=count, step_size=5, n_features=budget)
            results.append(engine._result_to_db_row(identity, record, 'rmse',
                                                    dict(aug_strategy='none', aug_names='()')))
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


def test_worker_rejects_a_different_heldout_view_before_reading_scores(tmp_path, run, monkeypatch):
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
    _lookup(ds, data, tr)
    monkeypatch.setattr(saved_search, 'read_search', lambda *a, **k: pytest.fail('read changed search'))
    data['reps']['view0'][va[0], 0] += 1
    with pytest.raises(ValueError, match='different pretraining search inputs'):
        _lookup(ds, data, tr)
    assert original == (marker.read_bytes(), path.read_bytes())


@pytest.mark.parametrize('ds', ['herg_ic50', 'chembl_qsar_fxa'])
def test_only_saved_dnn_blueprint_and_all_untuned_configurations(run, ds):
    cache, data, tr = run
    path = _stored(cache, ds, data, tr)
    before = path.read_bytes(), set(path.parent.iterdir())
    search, meta = _lookup(ds, data, tr)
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
