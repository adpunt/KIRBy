"""Synthetic comparison stores and stubbed loaders. No model fits."""
from contextlib import closing
from importlib import import_module
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import full_budget as fb
from experiments import _shared
from experiments.noise import noise_helpers

SEARCH_ON_FOLD = _shared.search_on_fold


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for k in ('KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_SEARCH_BUDGETS', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'none')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.setattr(fb.audit, '_representations', lambda task: ['a', 'b', 'c'])
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda *a: pytest.fail('unexpected load'))
    monkeypatch.setattr(_shared, 'search_on_fold', lambda *a, **kw: pytest.fail('unexpected search'))


def _inputs(task):
    spec = fb.require(task)
    data = dict(labels=np.arange(6), groups=np.arange(6), task_type=spec.task_type,
                reps={k: np.ones((6, w)) for k, w in zip('abc', [2, 3, 4])})
    suffix = fb.clean_tier(task).partition('__cond-')[2] or None
    record = fb.search_inputs.record(task, data, np.arange(4), np.arange(4, 6),
                                     fold=1, n=5, seed=42, suffix=suffix)
    record['pruning'] = 'calibrated'
    models = record['general']['models']
    source = dict(task=task, fold=1, n_outer_folds=5, metric=spec.metric,
                  lower_is_better=spec.lower_is_better, input_record=record,
                  labels_hash=record['labels_hash'], groups_hash=record['groups_hash'],
                  widths=record['widths'], source_sha256='a' * 64,
                  models={m: dict(top_budgets=[50], score=.5) for m in models})
    return data, (task, 1, models[0], 50, source)


def _store(root, task, fold, model, budget, source):
    path = fb.source_path(root, task, 5, fold)
    grid = dict(fb.standard_grid(task), models=[model], budgets=[budget])
    widths = source['widths']
    best = .25 if source['lower_is_better'] else .75
    entries = []
    for a, b, i, e, c in fb.saved_search._order(grid, widths, model):
        score = best if len(entries) < 2 else .5
        entries.append(dict(fb.audit._constants(task), model=model, budget=b,
                            allocation_method=a, importance_method=i, internal_evaluator=e,
                            rep_count=c, tier=fb.clean_tier(task), objective='predictive',
                            labels_hash=source['labels_hash'], groups_hash=source['groups_hash'],
                            metric=source['metric'], ranking_metric=source['metric'],
                            score_mean=score, score_std=0., fold_scores=[score] * 4,
                            rep_pool=repr(tuple(sorted(widths.items()))), blueprint={'test': True}))
    with fb.result_cache.ResultCache(path.stem, cache_dir=root) as db:
        db.upsert_rows(entries)
    return path, entries


@pytest.mark.parametrize('task', ['logd', 'tz_her2_binary'])
def test_inspect_exact_ties_and_no_writes(task, tmp_path, monkeypatch):
    _, args = _inputs(task)
    path, entries = _store(tmp_path, *args)
    before = path.read_bytes(), path.stat().st_mtime_ns
    monkeypatch.setattr(fb.result_cache, 'ResultCache', lambda *a: pytest.fail('opened for writing'))
    result = fb.inspect_store(*args, tmp_path)
    assert len(result.pop('scores_sha256')) == 64
    fields = ('allocation_method', 'importance_method', 'internal_evaluator', 'rep_count')
    assert json.loads(json.dumps(result)) == dict(
        score=entries[0]['score_mean'], db=str(path), configurations=len(entries),
        winners=[{k: v[k] for k in fields} for v in entries[:2]])
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize('sql', [
    "DELETE FROM results WHERE rowid=1",
    "UPDATE results SET objective='similarity'",
    "UPDATE results SET tier='general_distance'",
    "UPDATE results SET budget='100'",
    "UPDATE results SET model='other'",
    "UPDATE results SET input_kind='S'",
    "UPDATE results SET labels_hash='12'",
    "UPDATE results SET score_mean=.375",
    "UPDATE results SET fold_scores_json='[0.5,0.5]',score_mean=0.5",
    "UPDATE results SET blueprint=NULL",
])
def test_incomplete_or_foreign_search_rejected(sql, tmp_path):
    _, args = _inputs('logd')
    path, _ = _store(tmp_path, *args)
    with closing(sqlite3.connect(path)) as db:
        db.execute(sql)
        db.commit()
    with pytest.raises(ValueError):
        fb.inspect_store(*args, tmp_path)


def test_missing_store_missing_hash_or_wrong_selection(tmp_path):
    _, args = _inputs('logd')
    task, fold, model, budget, source = args
    with pytest.raises(ValueError):
        fb.inspect_store(*args, tmp_path)
    assert not (tmp_path / 'result_db').exists()
    for wrong in [(task, fold, model, 100, source), (task, 0, model, budget, source),
                  (task, fold, 'other', budget, source),
                  (*args[:-1], dict(source, input_record=None))]:
        with pytest.raises(ValueError):
            fb.run_one(*wrong)


@pytest.mark.parametrize('task', ['logd', 'herg_ic50'])
def test_only_one_predictive_search_on_matching_fold(task, tmp_path, monkeypatch):
    data, args = _inputs(task)
    path, _ = _store(tmp_path, *args)
    _, fold, model, budget, source = args
    raw = {} if task == 'herg_ic50' else data
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda task: (raw, []))
    monkeypatch.setattr(noise_helpers, 'molecule_mean_data', lambda raw, name: data)
    monkeypatch.setattr(import_module('kirby.find_best_hybrid'), 'nested_cv_outer_folds',
                        lambda *a, **kw: {fold: (np.arange(4), np.arange(4, 6))})

    class Result(dict):
        failures = []

    calls = []
    failure = []

    def search(reps, labels, groups, **kw):
        assert reps is data['reps']
        assert kw['models'] == [model] and kw['budgets'] == [budget]
        assert kw['tier'] == 'general' and kw['objective'] == 'predictive'
        assert kw['condition_suffix'] == source['input_record']['condition']
        assert kw['fold_i'] == fold and kw['n_outer_folds'] == 5
        assert np.array_equal(kw['train_idx'], np.arange(4))
        calls.append(kw)
        return Result(none=SimpleNamespace(config_failures=failure))

    monkeypatch.setattr(_shared, 'search_on_fold', search)
    result = fb.run_one(*args)
    assert result.pop('seconds') >= 0 and result['db'] == str(path)
    assert result == fb.inspect_store(*args, tmp_path)
    assert len(calls) == 1
    failure.append('failed')
    with pytest.raises(ValueError, match='failed configuration'):
        fb.run_one(*args)
    data['reps']['a'][0, 0] += 1
    with pytest.raises(ValueError, match='views_sha256'):
        fb.run_one(*args)
    assert len(calls) == 2


@pytest.mark.parametrize('task', ['logd', 'herg_ic50'])
def test_shared_search_forwards_only_the_clean_training_fold(task, tmp_path, monkeypatch):
    """Run the real fold and grid selection code, stopping at the engine boundary."""
    data, args = _inputs(task)
    _, fold, model, budget, source = args
    _store(tmp_path, *args)
    for key in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_REDUCED_SEARCH', 'KIRBY_SEARCH_REPS_EXCLUDE'):
        monkeypatch.setenv(key, '')
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda task: (data, []))
    monkeypatch.setattr(noise_helpers, 'molecule_mean_data', lambda raw, name: data)
    monkeypatch.setattr(_shared, 'search_on_fold', SEARCH_ON_FOLD)
    engine = import_module('kirby.find_best_hybrid')
    monkeypatch.setattr(engine, 'nested_cv_outer_folds',
                        lambda *a, **kw: {fold: (np.arange(4), np.arange(4, 6))})
    calls = []

    def stub(**kw):
        calls.append(kw)
        return SimpleNamespace(config_failures=[])

    monkeypatch.setattr(engine, 'find_best_hybrid', stub)
    fb.run_one(*args)
    kw, = calls
    assert kw['dataset_name'] == task and kw['metric'] == source['metric']
    assert kw['models'] == [model] and kw['budgets'] == [budget]
    assert kw['objective'] == 'predictive' and kw['tier'] == 'general'
    assert kw['speed'] == 'full' and kw['adaptive_pruning_schedule'] is None
    assert kw['cache_namespace'] == engine.nested_cv_cache_namespace(fold, 5, 42)
    assert kw.get('condition_suffix') == source['input_record']['condition']
    for axis in ('importance_methods', 'allocation_methods', 'internal_evaluators', 'rep_counts'):
        assert kw[axis] == source['input_record']['general'][axis]
    for key in ('groups', 'labels'):
        assert np.array_equal(kw[key], data[key][:4])
    for name, view in data['reps'].items():
        assert np.array_equal(kw['base_reps'][name], view[:4])


@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
@pytest.mark.parametrize('exists', [True, False])
def test_never_open_immutable_with_side_files(tmp_path, monkeypatch, suffix, exists):
    _, args = _inputs('logd')
    path = fb.source_path(tmp_path, args[0], 5, args[1])
    if exists:
        _store(tmp_path, *args)
    else:
        path.parent.mkdir()
    Path(str(path) + suffix).write_bytes(b'pending')
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('opened database'))
    with pytest.raises(ValueError, match='side file'):
        fb.inspect_store(*args, tmp_path)
    with pytest.raises(ValueError, match='side file'):
        fb.run_one(*args)


def test_full_comparison_uses_every_verified_condition_and_its_donors(tmp_path, monkeypatch):
    data, args = _inputs('logd')
    task, fold, model, budget, source = args
    data['augmentations'] = {k: np.arange(12).reshape(6, 2) for k in fb.aug.donors(task)}
    plain = source['input_record']
    source['conditions'] = {'none': plain}
    for method in fb.aug.METHODS:
        source['conditions'][method] = dict(
            plain, general=fb.aug.grid_for(plain['general'], method),
            distance=fb.aug.grid_for(plain['distance'], method),
            **fb.aug.inputs(task, method, data['augmentations'], len(data['labels'])))
    path, plain_results = _store(tmp_path, *args)
    with pytest.raises(ValueError, match='configurations'):
        fb.inspect_store(*args, tmp_path)
    calls = []

    class Result(dict):
        failures = []

    def search(reps, labels, groups, **kw):
        method = kw['only_augmentation']
        assert kw['models'] == [model] and kw['budgets'] == [budget]
        assert np.array_equal(kw['train_idx'], np.arange(4))
        calls.append(method)
        if method != 'none':
            entries = [dict(r, **fb.aug.constants(task, method), score_mean=.125, fold_scores=[.125] * 4)
                       for r in plain_results]
            with fb.result_cache.ResultCache(path.stem, cache_dir=tmp_path) as db:
                db.upsert_rows(entries)
        return Result({method: SimpleNamespace(config_failures=[])})

    monkeypatch.setattr(fb, 'fold_inputs', lambda *a: (data, np.arange(4), dict(plain, pruning=None)))
    monkeypatch.setattr(_shared, 'search_on_fold', search)
    result = fb.run_one(*args)
    assert calls == ['none', 'capped', 'uncapped']
    assert result['score'] == .125 and result['configurations'] == 3 * len(plain_results)
    assert {w['aug_condition'] for w in result['winners']} == {'capped', 'uncapped'}
    assert fb.inspect_store(*args, tmp_path)['winners'] == result['winners']
    next(iter(data['augmentations'].values()))[0, 0] += 1
    with pytest.raises(ValueError, match='features differ'):
        fb.run_one(*args)
    assert len(calls) == 3


def test_pruning_checkpoint_before_any_full_score(tmp_path):
    import pickle
    from experiments.papers import timeout_progress
    engine = import_module('kirby.find_best_hybrid')
    data, (task, fold, model, _, source) = _inputs('chembl_qsar_fxa')
    record = source['input_record']
    grid = record['general']
    db = fb.source_path(tmp_path, task, 5, fold)
    tier = fb.clean_tier(task)
    path = engine._search_checkpoint_path(db.stem, tier, 'none', record['condition'])
    path.parent.mkdir(exist_ok=True, parents=True)
    meta = engine._make_search_meta(
        db.stem, tier, 'none', {k: x[:4] for k, x in data['reps'].items()}, data['labels'][:4],
        data['groups'][:4], grid['models'], record['metric'], data['task_type'],
        record['inner_folds'], record['seed'], grid['budgets'], objective='predictive')
    meta['condition_suffix'] = record['condition']
    a, b, i, e, n = next(fb.saved_search._order(grid, record['widths'], model))
    key = ('all', a, b, i, model, e, n)
    entry = (key, dict(score_mean=0.42, blueprint=engine.Blueprint(list(data['reps']), a, i, b)))
    votes = [entry]
    saved = dict(_cache_meta=meta, payload=dict(fold0_done=False, fold0_results=votes))
    path.write_bytes(pickle.dumps(saved))
    before = path.read_bytes(), path.stat().st_mtime_ns
    message = timeout_progress.search_progress(db, record, 'none')
    assert 'no pruned database yet' in message and 'general pruning scores saved for 1 of ' in message
    assert before == (path.read_bytes(), path.stat().st_mtime_ns) and not db.exists()
    with pytest.raises(ValueError, match='pruning inputs'):
        timeout_progress.search_progress(db, dict(record, labels_hash='9'), 'none')
    votes.append(entry)
    path.write_bytes(pickle.dumps(saved))
    with pytest.raises(ValueError, match='pruning configurations'):
        timeout_progress.search_progress(db, record, 'none')
    path.write_bytes(pickle.dumps(dict(saved, unexpected=Path)))
    with pytest.raises(ValueError, match='Unexpected saved object'):
        timeout_progress.search_progress(db, record, 'none')
    path.write_bytes(before[0][:20])
    with pytest.raises(ValueError, match='Cannot read pruning'):
        timeout_progress.search_progress(db, record, 'none')


def test_timeout_checks_the_matching_scores_and_preserves_the_database(tmp_path):
    from experiments.papers import timeout_progress

    _, (task, fold, model, budget, source) = _inputs('logd')
    source['models'] = {model: source['models'][model]}
    source['input_record']['general'] = fb.standard_grid(task)
    record = dict(id='0123456789abcdef', lists={})
    root = tmp_path / 'full' / model / record['id']
    path, entries = _store(root, task, fold, model, budget, source)
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM results WHERE rowid > 3')
        db.commit()
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert timeout_progress.pruned_counts(path, source['input_record'], 'none').startswith('3 recorded')
    with pytest.raises(ValueError, match='Changed method'):
        timeout_progress.pruned_counts(path, source['input_record'], 'uncapped')
    full, reduced = timeout_progress.comparison_counts(tmp_path, task, fold, source, record)
    assert full == f'{model} full 3/{len(entries)} checked, {len(entries)-3} left'
    assert reduced.startswith(f'{model} reduced 0/') and not (tmp_path / 'reduced').exists()
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    with closing(sqlite3.connect(path)) as db:
        db.execute('UPDATE results SET score_mean=9.')
        db.commit()
    with pytest.raises(ValueError):
        list(timeout_progress.comparison_counts(tmp_path, task, fold, source, record))
