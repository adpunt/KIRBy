"""Synthetic saved scores only. No experiment commands or data loaders."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, full_search_audit as audit
from kirby.result_cache import ResultCache


@pytest.fixture(autouse=True)
def synthetic_names(monkeypatch):
    monkeypatch.setattr(audit, '_representations', lambda name: ['a', 'b'])


def _snapshot(root):
    return {path.relative_to(root): (path.stat().st_mtime_ns, path.stat().st_size)
            for path in root.rglob('*')}


def _write(root, name='logd'):
    settings = ledger.default_settings(root / 'cache', None)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    log = audit.log_path(root, name, 'search_full', 'search_f0')
    log.parent.mkdir()
    units = {'search_f0': dict(status='ok', attempts=1, log=str(log), rc=0),
             'search_f1': dict(status='running')}
    steps = [dict(name='search_full', units=units),
             dict(name='search_pruned', units={'search_f0': dict(status='ok')})]
    state = dict(kind='papers', rows={name: dict(kind='dataset', dataset=name, stages=steps)})
    (root / 'ledger.json').write_text(json.dumps(state))
    cache = ledger.search_cache(settings, 'full')
    path = audit.source_path(cache, name, 5, 0)
    lines = [f'=== 2026-11-21 10:00:00 python -u /tests/experiments/orchestrate/search_unit.py '
             f'{name} --fold 0 --n-folds 5']
    searches = audit._searches(name)
    reps = (('a', 50), ('b', 100))
    with ResultCache(path.stem, cache_dir=cache) as db:
        for (tier, objective), (_, metric, grid) in searches.items():
            models = grid['models']
            entries = [dict(tier=tier, seed=42, cv_splitter_id='', rep_factories_id='',
                            labels_hash=1, groups_hash=2, n_folds=5, metric=metric, ranking_metric=metric,
                            task_type=audit.require(name).task_type, rep_pool=repr(reps), tune='',
                            input_kind='V', objective=objective, distance_metric=audit._distance_identity_token(),
                            rep_subset='all', step_size=5, aug_strategy='none', aug_names='()',
                            aug_budget=20, candidate_ranking='residual_correlation', greedy_tolerance=0.,
                            augmentation_margin=0., model=model, allocation_method=allocation,
                            budget=budget, importance_method=method, internal_evaluator=evaluator,
                            rep_count=count, score_mean=.25, score_std=0., fold_scores=[.25] * 5,
                            blueprint={'synthetic': True})
                       for model in models
                       for allocation, budget, method, evaluator, count in audit.saved_search._order(
                           grid, reps, model)]
            db.upsert_rows(entries)
            lines.extend([f'Models: {models}', f'Searching {len(entries)} unique configurations...',
                          f'Evaluating {len(entries)} configs (all 5 folds)...'])
    expected = sorted(next(iter(searches.values()))[2]['models'])
    lines.append(f'{name} fold 0: searches stored in 1s; models {expected}; failed []')
    log.write_text('\n'.join(lines) + '\n')
    return path, log


@pytest.mark.parametrize('name', ['logd', 'chembl_qsar_fxa', 'tz_her2_multiclass'])
def test_complete_scores_are_evidence_only(tmp_path, name, monkeypatch, capsys):
    _write(tmp_path, name)
    monkeypatch.setattr(ResultCache, '__init__', lambda *a, **k: pytest.fail('write path'))
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path) == 0
    text = capsys.readouterr().out
    assert '1 of 1 completed' in text and 'No reuse approved' in text
    assert '0.25 to 0.25 ' + audit.require(name).metric in text
    assert ('similarity ' in text) == (name != 'tz_her2_multiclass')
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize('sql, reason', [
    ("DELETE FROM results WHERE importance_method='deeplift'", 'missing'),
    ("DELETE FROM results WHERE tier='general_distance' AND budget='500'", 'distance missing'),
    ("DELETE FROM results WHERE objective='similarity' AND budget='2000'", 'similarity missing'),
    ("UPDATE results SET labels_hash='3' WHERE objective='similarity'", 'different labels'),
    ("UPDATE results SET step_size='7'", 'different step_size'),
    ("UPDATE results SET rep_pool=replace(rep_pool, 'a', 'c')", 'different representation names'),
    ("UPDATE results SET score_mean=.125", 'inconsistent metric'),
    ("UPDATE results SET fold_scores_json='[0.25,null]'", 'inner scores'),
    ("UPDATE results SET input_kind='S'", 'different input_kind'),
    ("UPDATE results SET model='other' WHERE model='svm'", 'general models'),
    ("UPDATE results SET rep_subset='__prunedf0__all'", 'different rep_subset'),
])
def test_any_missing_or_changed_trials_withhold_scores(tmp_path, sql, reason, capsys):
    db, _ = _write(tmp_path)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(sql)
        conn.commit()
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path) == 1
    out = capsys.readouterr().out
    assert reason in out and 'best general search scores' not in out
    assert _snapshot(tmp_path) == before


def test_older_scores_report_coverage_without_schema_upgrade(tmp_path, capsys):
    db, _ = _write(tmp_path)
    with closing(sqlite3.connect(db)) as conn:
        fields = [r[1] for r in conn.execute('PRAGMA table_info(results)') if r[1] != 'input_kind']
        conn.execute('ALTER TABLE results RENAME TO old')
        conn.execute('CREATE TABLE results AS SELECT ' + ','.join(fields) + ' FROM old')
        conn.commit()
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path) == 1
    out = capsys.readouterr().out
    assert 'older format missing input_kind' in out and 'matching configurations' in out
    assert 'best general search scores' not in out
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize('change, reason', [
    (lambda text: text.replace(' --n-folds 5', ''), 'missing Papers command'),
    (lambda text: text + text.splitlines()[0], '2 log attempts'),
    (lambda text: text + 'Adaptive pruning: evaluating fold 0', 'log records pruning'),
    (lambda text: text + 'ResultCache: 13 stored configs reused', 'previously stored trials'),
    (lambda text: text.replace('Evaluating', 'Interrupted'), 'logged search counts'),
])
def test_log_evidence_matters(tmp_path, change, reason, capsys):
    _, log = _write(tmp_path)
    log.write_text(change(log.read_text()))
    assert audit.run(tmp_path) == 1
    assert reason in capsys.readouterr().out
