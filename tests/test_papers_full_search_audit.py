"""Synthetic saved scores only. No experiment commands or data loaders."""
from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, full_search_audit as audit
from kirby.result_cache import ResultCache


@pytest.fixture(autouse=True)
def synthetic_names(monkeypatch):
    monkeypatch.setattr(audit, '_representations', lambda name: ['a', 'b'])


@pytest.mark.parametrize('bad', [-.01, 1.01])
def test_auroc_bounds_apply_to_each_inner_fold_only_for_auroc(bad):
    values = [.5, .5, bad, .5, .5]
    scores = dict(score_mean=float(np.mean(values)), score_std=float(np.std(values)))
    for metric in ('auc', 'r2' if bad < 0 else 'rmse'):
        record = dict(scores, metric=metric, ranking_metric=metric)
        if metric == 'auc':
            with pytest.raises(ValueError, match='inner scores'):
                audit._checked_scores(record, metric, values, True)
        else:
            assert audit._checked_scores(record, metric, values, True) == 5


def _snapshot(root):
    return {path.relative_to(root): (path.stat().st_mtime_ns, path.stat().st_size)
            for path in root.rglob('*')}


def _write(root, name='logd'):
    settings = ledger.default_settings(root / 'cache', None)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    log = audit.log_path(root, name, 'search_full', 'search_f0')
    log.parent.mkdir()
    units = {'search_f0': dict(status='ok', attempts=1, log=str(log), rc=0,
                               started='2026-11-21T10:00:00', ended='2026-11-21T10:01:00'),
             'search_f1': dict(status='running')}
    steps = [dict(name='search_full', units=units),
             dict(name='search_pruned', units={'search_f0': dict(status='ok')})]
    units.update({f'search_f{i}': dict(status='pending') for i in range(2, 5)})
    rows = {task: dict(kind='dataset', dataset=task, stages=[
        dict(name='search_full', units={k: dict(status='pending') for k in units})])
            for task in audit.P.PAPER2_DATASETS}
    rows[name]['stages'] = steps
    state = dict(kind='papers', rows=rows)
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
        db.conn.execute('UPDATE results SET created_at=?',
                        (datetime.fromisoformat('2026-11-21T10:01:00.500').timestamp(),))
        db.conn.commit()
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


def test_historical_auroc_keeps_its_original_path_and_withholds_scores(tmp_path, capsys):
    from experiments.reduction_record import source_path as papers_path
    name = 'humanness_therapeutic'
    path, _ = _write(tmp_path, name)
    assert path.name == f'{name}__ocv5f0s42.db'
    assert papers_path(path.parent.parent, name, 5, 0) != path
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path) == 1
    out = capsys.readouterr().out
    assert 'matching configurations' in out and 'unverified AUROC predictions' in out
    assert '0.25 to 0.25' not in out
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize('warning, reason', [
    ("internal_evaluator='dnn' could not fit. Results still RECORD 'dnn'.", 'failed internal evaluator'),
    ('WARNING: ESM3 failed on seq', 'failed neural view'),
    ('WARNING: SaProt CDR failed', 'failed neural view'),
    ('WARNING: ProstT5 failed on seq', 'failed neural view')])
def test_failure_in_historical_log_withholds_scores(tmp_path, warning, reason, capsys):
    _, log = _write(tmp_path)
    with log.open('a') as stream:
        stream.write(warning + '\n')
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path) == 1
    out = capsys.readouterr().out
    assert reason in out and 'best general search scores' not in out
    assert before == _snapshot(tmp_path)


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


def test_archive_only_never_replaces_missing_live_file(tmp_path, capsys, monkeypatch):
    path, _ = _write(tmp_path)
    archive = path.parent / 'archive'
    archive.mkdir()
    saved = path.rename(archive / path.name)
    (archive / path.name.replace('5f0', '5f1')).write_bytes(b'running')
    (archive / 'irrelevant.db').write_bytes(b'not a database')
    before = _snapshot(tmp_path)
    connect = sqlite3.connect
    opened = []

    def record(database, **kwargs):
        opened.append(database)
        return connect(database, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', record)
    assert audit.run(tmp_path) == 1
    assert opened == []
    assert audit.run(tmp_path, archive=archive) == 1
    assert opened == [saved.as_uri() + '?mode=ro&immutable=1']
    text = capsys.readouterr().out
    assert 'Archive | inspected 1 of 1' in text and 'Origin unverified' in text
    assert '0 of 1 completed' in text and 'best general search scores' not in text
    assert _snapshot(tmp_path) == before


def test_live_and_archive_report_different_times_without_merging(tmp_path, capsys):
    path, _ = _write(tmp_path)
    archive = tmp_path / 'archive'
    archive.mkdir()
    saved = shutil.copyfile(path, archive / path.name)
    with closing(sqlite3.connect(saved)) as db:
        db.execute("UPDATE results SET created_at=created_at-120 WHERE tier='general_distance'")
        db.execute("UPDATE results SET created_at=created_at+120 WHERE objective='similarity'")
        db.commit()
    before = _snapshot(tmp_path)
    assert audit.run(tmp_path, archive=str(archive)) == 0
    text = capsys.readouterr().out
    assert 'Live searches | 1 of 1' in text
    assert 'database times before attempt' in text and 'database times after attempt' in text
    assert '2026-11-21 09:59:00.500000' in text and '2026-11-21 10:03:00.500000' in text
    assert text.count('best general search scores') == 1
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal', 'symlink', 'hardlink'])
def test_refuse_unsafe_archive_files(tmp_path, suffix, capsys, monkeypatch):
    path, _ = _write(tmp_path)
    archive = tmp_path / 'archive'
    archive.mkdir()
    saved = path.rename(archive / path.name)
    if suffix == 'symlink':
        saved.symlink_to(saved.rename(tmp_path / 'other'))
    elif suffix == 'hardlink':
        # The external test drive cannot create hard links.
        original = Path.stat

        def linked(p, *args, **kwargs):
            info = original(p, *args, **kwargs)
            if p != saved:
                return info
            values = list(info)
            values[stat.ST_NLINK] = 2
            return os.stat_result(values)

        monkeypatch.setattr(Path, 'stat', linked)
    else:
        Path(str(saved) + suffix).touch()
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('unsafe database opened'))
    assert audit.run(tmp_path, archive=archive) == 1
    assert 'Archive | inspected 0 of 1' in capsys.readouterr().out


def test_no_archive_discovery_or_linked_directories(tmp_path, monkeypatch):
    path, _ = _write(tmp_path)
    archive = tmp_path / 'archive'
    archive.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('unexpected read'))
    for directory in (path.parent, archive, archive / 'logs', tmp_path / 'absent'):
        assert audit.run(tmp_path, archive=directory) == 2


def test_ledger_log_must_be_the_one_named_for_the_unit(tmp_path, monkeypatch, capsys):
    _write(tmp_path)
    ledger_path = tmp_path / 'ledger.json'
    state = json.loads(ledger_path.read_text())
    state['rows']['logd']['stages'][0]['units']['search_f0']['log'] = str(tmp_path / 'other')
    ledger_path.write_text(json.dumps(state))
    monkeypatch.setattr(audit, '_log', lambda *a, **kw: pytest.fail('unassociated log opened'))
    assert audit.run(tmp_path) == 1
    assert 'check ledger exit status or log path' in capsys.readouterr().out


def test_archive_argument_is_explicit_and_read_only(tmp_path, monkeypatch):
    _write(tmp_path)
    folder = tmp_path / 'archive'
    folder.mkdir()
    calls = []
    before = _snapshot(tmp_path)
    monkeypatch.setattr(audit, 'run', lambda root, *, archive=None: calls.append((root, archive)))
    cmd = ['audit', '--run', str(tmp_path), '--full-search-archive', str(folder)]
    with pytest.raises(SystemExit, match='--full-searches'):
        ledger.main(cmd)
    assert not calls
    with pytest.raises(SystemExit):
        ledger.main(cmd + ['--full-searches'])
    assert calls == [(tmp_path, folder)]
    assert before == _snapshot(tmp_path)


@pytest.mark.parametrize('missing', ['task', 'step', 'fold'])
def test_complete_log_cannot_hide_an_incomplete_plan(tmp_path, missing, capsys):
    _write(tmp_path)
    path = tmp_path / 'ledger.json'
    state = json.loads(path.read_text())
    if missing == 'task':
        del state['rows']['caco2']
    elif missing == 'step':
        state['rows']['caco2']['stages'].clear()
    else:
        del state['rows']['logd']['stages'][0]['units']['search_f4']
    path.write_text(json.dumps(state))
    assert audit.run(tmp_path) == 1
    assert ('Missing prediction tasks' if missing == 'task' else 'expected 5 full search folds') in (
        capsys.readouterr().out)


def _record(monkeypatch, *, n_groups=5):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'none')
    monkeypatch.delenv('KIRBY_SEARCH_REPS_EXCLUDE', raising=False)
    data = dict(labels=np.arange(16), groups=np.arange(16) % n_groups,
                reps=dict(a=np.zeros((16, 50)), b=np.zeros((16, 100))))
    args = 'logd', data, np.arange(12), np.arange(12, 16)
    kwargs = dict(fold=0, n=5, seed=42, suffix=None)
    return args, kwargs, audit.search_inputs.record(*args, **kwargs)


def test_input_hashes_follow_values_and_order(monkeypatch):
    args, kw, original = _record(monkeypatch)
    data = args[1]
    data['reps']['a'][0, 4] = 2
    changed = audit.search_inputs.record(*args, **kw)
    assert changed['views_sha256']['a'] != original['views_sha256']['a']
    assert changed['views_sha256']['b'] == original['views_sha256']['b']
    assert original['train_sha256'] != audit.search_inputs.digest(args[2][::-1])
    for values in (np.arange(32).reshape(4, 8)[:, ::2], np.asarray(['group1', 'group2'], dtype=object)):
        assert audit.search_inputs.digest(values) == audit.search_inputs.digest(values.copy())
        assert audit.search_inputs.digest(values) != audit.search_inputs.digest(values[::-1])


@pytest.mark.parametrize('field', ['space', 'general', 'labels_hash', 'fold', 'widths', None])
def test_log_matches_real_grid_and_inner_group_count(tmp_path, monkeypatch, field, capsys):
    db, path = _write(tmp_path)
    _, _, proof = _record(monkeypatch, n_groups=4)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE results SET labels_hash=?, groups_hash=?, "
                     "fold_scores_json='[0.25,0.25,0.25,0.25]'",
                     (proof['labels_hash'], proof['groups_hash']))
        conn.commit()
    if field:
        proof[field] = 'changed'
    text = path.read_text().splitlines()
    text.insert(1, audit.search_inputs.PREFIX + json.dumps(proof))
    text.insert(2, "Representations: ['a', 'b'] (dims: [50, 100])")
    path.write_text('\n'.join(text) + '\n')
    result = audit.run(tmp_path)
    out = capsys.readouterr().out
    assert result == int(field is not None), out
    if field:
        assert 'Logged search differs' in out and field in out
    else:
        path.write_text(path.read_text().replace('dims: [50, 100]', 'dims: [51, 100]'))
        assert audit.run(tmp_path) == 1
        assert 'logged representation names or widths differ' in capsys.readouterr().out
