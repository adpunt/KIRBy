"""Synthetic clean scores only. No model, search or data loader runs."""
from contextlib import closing
import json
import sqlite3

import numpy as np
import pytest

from experiments.papers import ledger, full_search_audit as full, pruned_winners as winners
from kirby.result_cache import ResultCache


def _save(root, task='logd', fold=2):
    settings = ledger.default_settings(root / 'cache', None)
    cache = ledger.search_cache(settings, 'pruned')
    path = winners.source_path(cache, task, 5, fold)
    grid = winners.standard_grid(task)
    names = full._representations(task)
    metric = full.require(task).metric
    common = dict(full._constants(task), tier=winners.clean_tier(task), objective='predictive',
                  metric=metric, ranking_metric=metric, labels_hash=7, groups_hash=8,
                  rep_pool=repr(tuple(sorted((name, 2048) for name in names))),
                  internal_evaluator='rf', rep_count=None, importance_method='deeplift',
                  blueprint={'synthetic': True})
    entries = []
    for i, model in enumerate(grid['models']):
        for budget in grid['budgets']:
            # Two exact ties on the first model, a different best budget on the second.
            good = budget in ((25, 100) if i == 0 else (50,))
            value = .25 if good == full.require(task).lower_is_better else .75
            for allocation in ('performance_weighted', 'power_2'):
                entries.append(dict(common, model=model, budget=budget, allocation_method=allocation,
                                    score_mean=value, score_std=0., fold_scores=[value] * 5))
    with ResultCache(path.stem, cache_dir=cache) as db:
        db.upsert_rows(entries)
    return settings, path, grid


def _change(path, sql, params=()):
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(sql, params).rowcount > 0
        db.commit()


@pytest.mark.parametrize('task', ['herg_ic50', 'tz_her2_multiclass', 'chembl_qsar_fxa'])
def test_one_fold_reports_every_budget_and_tie_without_writes(tmp_path, task, monkeypatch):
    cfg, path, grid = _save(tmp_path, task)
    monkeypatch.setattr(ResultCache, '__init__', lambda *a, **kw: pytest.fail('write path'))
    before = path.read_bytes(), set(tmp_path.rglob('*'))
    data = winners.record(cfg, task, 2)
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert (data['task'], data['fold'], data['n_outer_folds']) == (task, 2, 5)
    assert data['metric'] == full.require(task).metric
    assert data['lower_is_better'] == full.require(task).lower_is_better
    assert data['labels_hash'] == '7' and data['groups_hash'] == '8'
    assert data['widths'] == dict.fromkeys(full._representations(task), 2048)
    assert len(bytes.fromhex(data['source_sha256'])) == 32
    assert set(data['models']) == set(grid['models'])
    for i, model in enumerate(grid['models']):
        entry = data['models'][model]
        assert entry['score'] == (.25 if data['lower_is_better'] else .75)
        assert entry['top_budgets'] == ([25, 100] if i == 0 else [50])
        assert set(entry['budgets']) == set(map(str, grid['budgets']))
        for b in entry['budgets'].values():
            assert b['winners'] == [
                dict(allocation_method=a, importance_method='deeplift', internal_evaluator='rf',
                     rep_count=None) for a in ('performance_weighted', 'power_2')]
    data['models'].clear()
    assert winners.record(cfg, task, 2)['models']
    assert before == (path.read_bytes(), set(tmp_path.rglob('*')))


def test_stored_means_and_changes_to_nonwinning_scores(tmp_path):
    cfg, path, grid = _save(tmp_path)
    model = grid['models'][0]
    original = winners.record(cfg, 'logd', 2)
    for value in (.8, .9):
        _change(path, """UPDATE results SET score_mean=?, score_std=?, fold_scores_json=?
                     WHERE model=? AND budget='10' AND allocation_method='power_2'""",
                (value, float(np.std([value] * 5)), json.dumps([value] * 5), model))
        changed = winners.record(cfg, 'logd', 2)
        assert changed['source_sha256'] != original['source_sha256']
        assert changed['models'][model]['top_budgets'] == [25, 100]
        assert len(changed['models'][model]['budgets']['10']['winners']) == 1
        original = changed
    values = [.1, .2, .3, .4, .1]
    _change(path, """UPDATE results SET score_mean=?, score_std=?, fold_scores_json=?
                     WHERE model=? AND budget='10' AND allocation_method='power_2'""",
            (float(np.mean(values)), float(np.std(values)), json.dumps(values), model))
    best = winners.record(cfg, 'logd', 2)['models'][model]
    assert best['top_budgets'] == [10] and best['score'] == float(np.mean(values))


@pytest.mark.parametrize('sql', [
    "DELETE FROM results WHERE budget='2000'",
    "UPDATE results SET score_mean=0.99 WHERE budget='1000'",
    "UPDATE results SET fold_scores_json='[0.25,null]' WHERE budget='10'",
    "UPDATE results SET input_kind='S'",
    "UPDATE results SET ranking_metric='auc'",
    "UPDATE results SET rep_pool='()'",
    "UPDATE results SET labels_hash='999' WHERE budget='25'",
    "UPDATE results SET blueprint=NULL",
    "UPDATE results SET internal_evaluator='unknown'",
])
def test_reject_invalid_or_incomplete_scores(tmp_path, sql):
    cfg, path, _ = _save(tmp_path)
    _change(path, sql)
    with pytest.raises(ValueError):
        winners.record(cfg, 'logd', 2)


def test_reject_wrong_settings_task_fold_and_linked_cache(tmp_path):
    cfg, path, _ = _save(tmp_path)
    for bad in (dict(cfg, n_outer_folds=4), dict(cfg, aug_conditions=['uncapped']),
                dict(cfg, searches={'pruned': cfg['searches']['full']})):
        with pytest.raises(ValueError):
            winners.record(bad, 'logd', 2)
    for task, fold in [('unknown', 2), ('logd', -1), ('logd', True), ('logd', 5)]:
        with pytest.raises(ValueError):
            winners.record(cfg, task, fold)
    with pytest.raises(FileNotFoundError):
        winners.record(cfg, 'logd', 1)
    path.symlink_to(path.rename(tmp_path / 'other.db'))
    with pytest.raises(ValueError, match='separate'):
        winners.record(cfg, 'logd', 2)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    from _papers_search_fixture import write_scores
    from experiments.papers import search_inputs

    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.delenv('KIRBY_SEARCH_REPS_EXCLUDE', raising=False)
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    data = dict(labels=np.arange(12), groups=np.arange(12),
                reps={name: np.zeros((12, 2048)) for name in full._representations('logd')})
    details = search_inputs.record('logd', data, np.arange(10), np.arange(10, 12),
                                   fold=2, n=5, seed=42, suffix=None)
    db = write_scores(tmp_path, 'logd', 'pruned', 2, input_record=details,
                      labels_hash=details['labels_hash'], groups_hash=details['groups_hash'])
    return cfg, db, details, tmp_path / 'pruned_winners' / 'logd__f2.json'


def test_save_and_load_without_opening_scores_under_lock(tmp_path, inputs, monkeypatch):
    cfg, _, details, report = inputs
    args = tmp_path, cfg, 'logd', 2
    with pytest.raises(FileNotFoundError):
        winners.load(*args)
    expected = dict(winners.record(*args[1:]), input_record=json.loads(json.dumps(details)))
    details['general']['budgets'] = tuple(details['general']['budgets'])
    assert winners.save(*args, details) == expected
    assert list(report.parent.iterdir()) == [report]
    before = report.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('database read'))
        assert winners.load(*args) == expected
    assert winners.load(*args, verify=True) == expected
    assert report.read_bytes() == before
    monkeypatch.setattr(winners, 'standard_search', lambda *a, **kw: pytest.fail('database read'))
    assert winners.load(*args) == expected


def test_worker_grid_is_independent_of_shell_overrides(tmp_path, inputs, monkeypatch):
    from experiments import decided_grid
    from experiments.papers import search_inputs

    cfg, _, details, _ = inputs
    args = tmp_path, cfg, 'logd', 2
    source = winners.save(*args, details)
    expected = {space: search_inputs.expected_grid('logd', space) for space in ('fast', 'full')}
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '2000')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'uncapped')
    for space in expected:
        assert search_inputs.expected_grid('logd', space) == expected[space]
    assert winners.load(*args, verify=True) == source
    for lists in (decided_grid.full_space_lists, decided_grid.fast_space_lists):
        assert lists()['budgets'] == [2000]
        assert lists()['aug_conditions'] == ['none', 'uncapped']


@pytest.mark.parametrize('field,value', [
    ('task', 'herg_ki'), ('fold', 3), ('pruning', None), ('seed', 43),
    ('labels_hash', '123'), ('groups_hash', '12'), ('train_sha256', 'invalid'),
    ('inner_folds', 4), ('general', {}), ('distance', {}), ('views_sha256', {}),
    ('widths', {}), ('excluded', ['a']), ('view_order', []), ('distance_metric', 'wrong'),
])
def test_wrong_search_inputs_never_replace_a_verified_report(tmp_path, inputs, field, value):
    cfg, _, details, report = inputs
    args = tmp_path, cfg, 'logd', 2
    winners.save(*args, details)
    original = report.read_bytes()
    with pytest.raises(ValueError):
        winners.save(*args, dict(details, **{field: value}))
    assert report.read_bytes() == original


def test_load_rejects_changed_inputs_settings_and_stale_scores(tmp_path, inputs):
    cfg, db, details, report = inputs
    args = tmp_path, cfg, 'logd', 2
    winners.save(*args, details)
    with pytest.raises(ValueError):
        winners.load(tmp_path, dict(cfg, aug_conditions=['uncapped']), 'logd', 2)
    original = report.read_bytes()
    edited = json.loads(original)
    edited['source']['input_record']['train_sha256'] = '1' * 64
    report.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match='Changed'):
        winners.load(*args)
    report.write_bytes(original)
    _change(db, "UPDATE results SET labels_hash='999'")
    with pytest.raises(ValueError, match='Changed'):
        winners.load(*args)


def test_explicit_verification_rechecks_database_even_after_save(tmp_path, inputs, monkeypatch):
    cfg, _, details, _ = inputs
    args = tmp_path, cfg, 'logd', 2
    winners.save(*args, details)

    def changed(*args, **kwargs):
        raise ValueError('different clean scores')

    monkeypatch.setattr(winners, 'standard_search', changed)
    with pytest.raises(ValueError, match='different clean scores'):
        winners.load(*args, verify=True)


def test_linked_and_oversized_reports_are_refused(tmp_path, inputs, monkeypatch):
    cfg, _, details, report = inputs
    args = tmp_path, cfg, 'logd', 2
    winners.save(*args, details)
    monkeypatch.setattr(winners, 'MAX_BYTES', report.stat().st_size - 1)
    with pytest.raises(ValueError, match='size'):
        winners.load(*args)
    report.symlink_to(report.rename(tmp_path / 'elsewhere.json'))
    with pytest.raises(ValueError, match='Linked'):
        winners.load(*args)
    with pytest.raises(ValueError, match='Linked'):
        winners.save(*args, details)
