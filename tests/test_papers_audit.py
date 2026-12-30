"""Synthetic Papers snapshots, search scores and completed result files."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import audit, ledger, plan as P


def make(root, tasks=('logd',), smoke='worker_smoke'):
    settings = ledger.default_settings(root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    if smoke:
        settings[smoke] = True
    rows = {ds: P.build_row(ds, settings=settings) for ds in tasks}
    rows.update(P.comparison_rows(tasks))
    if smoke == 'paper3_smoke':
        for row in rows.values():
            row['stages'] = [s for s in row['stages'] if s['name'] in ('reps', 'search_pruned', 'paper3')]
            for step in row['stages']:
                if step['name'] == 'search_pruned':
                    step['units'] = {'search_f0': step['units']['search_f0']}
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    save(root, rows)
    return rows


def save(root, rows):
    (root / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows=rows)))


def units(rows, name, step):
    return ledger.PapersLedger.stage_of(rows[name], step)['units']


def snapshot(root):
    return {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def test_audit_distinguishes_old_plan_from_missing_reduced_work(tmp_path, capsys):
    rows = make(tmp_path, ('logd', 'herg_ki'))
    path = tmp_path / ledger.SETTINGS_NAME
    settings = ledger.read_settings(tmp_path)
    del settings['open'][P.REDUCED_STEP]
    path.write_text(json.dumps(settings))
    for row in rows.values():
        reduced = ledger.PapersLedger.stage_of(row, P.REDUCED_STEP)
        row['stages'].remove(reduced)
    save(tmp_path, rows)
    before = snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 0
    assert 'absent from this earlier plan' in capsys.readouterr().out
    assert snapshot(tmp_path) == before
    rows['herg_ki']['stages'].append(reduced)
    save(tmp_path, rows)
    assert audit.run(tmp_path, verify=True) == 1
    out = capsys.readouterr().out
    assert 'open.reduced_check' in out and 'logd missing step reduced_check' in out
    settings['open'][P.REDUCED_STEP] = False
    path.write_text(json.dumps(settings))
    assert audit.run(tmp_path, verify=True) == 1
    assert 'logd missing step reduced_check' in capsys.readouterr().out


def test_verification_counts_exclude_incomplete_saved_files(tmp_path, capsys, monkeypatch):
    rows = make(tmp_path, ('logd',))
    for step in (P.PRETRAINING_COMPARISON, 'search_pruned'):
        units(rows, 'logd', step)['search_f0']['status'] = 'ok'
    units(rows, 'logd', 'search_pruned')['search_f1']['status'] = 'ok'
    save(tmp_path, rows)

    def read(current, name, step, key):
        if key == 'search_f1':
            raise ValueError('missing scores')
        return True

    monkeypatch.setattr(audit, '_verify_unit', read)
    assert audit.run(tmp_path, verify=True) == 1
    out = capsys.readouterr().out
    assert 'Verified | pretraining_searches | 1 of 1' in out
    assert 'Verified | search_pruned | 1 of 2' in out
    assert 'Check logd search_pruned search_f1 missing scores' in out


def test_audit_holds_failures_and_running_jobs_are_read_only(tmp_path, monkeypatch, capsys):
    rows = make(tmp_path, ('qm9', 'qm9_mu', 'qm9_alpha'))
    step = units(rows, 'qm9', 'search_fast')
    step['search_f1'].update(status='failed', job='112', log='logs/failed.log', error='missing scores')
    step['search_f2'].update(status='skipped')
    step['search_f3'].update(status='running', job='113')
    step['search_f4'].update(status='ok')
    units(rows, 'qm9', 'reps')['reps'].update(status='running', job='110')
    settings = ledger.read_settings(tmp_path)
    settings['open']['search_reps_excluded'] = True
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    save(tmp_path, rows)
    def forbidden(*args, **kwargs):
        pytest.fail('Should only read the snapshot')
    monkeypatch.setattr(ledger.L_mod, 'job_alive', forbidden)
    for method in ('locked', 'claim', 'save', 'scan_disk', 'read_result'):
        monkeypatch.setattr(ledger.PapersLedger, method, forbidden)
    before = snapshot(tmp_path)
    with pytest.raises(SystemExit) as completed:
        ledger.main(['audit', '--run', str(tmp_path)])
    assert completed.value.code == 0
    out = capsys.readouterr().out
    assert 'search_fast | 1 | 1 | 1 | 1 | 11 | 11' in out
    assert 'step search_fast is not open' in out
    assert 'job 112 | missing scores | log logs/failed.log' in out
    assert 'QM9 | qm9, qm9_mu, qm9_alpha' in out
    assert '3 distinct prediction tasks' in out and '30 prediction tasks for 29 distinct ChEMBL identifiers' in out
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('smoke', ['worker_smoke', 'paper3_smoke'])
def test_smoke_checks_only_its_own_tasks_and_folds(tmp_path, capsys, smoke):
    rows = make(tmp_path, ('flab_binding_adams',), smoke)
    assert audit.main(['--run', str(tmp_path), '--verify']) == 0
    out = capsys.readouterr().out
    assert 'Smoke run' in out and '1 distinct prediction task in this run' in out
    del units(rows, 'flab_binding_adams', 'search_pruned')['search_f0']
    save(tmp_path, rows)
    assert audit.run(tmp_path, verify=True) == 1
    assert 'search_f0' in capsys.readouterr().out


def test_production_coverage_and_missing_comparisons(tmp_path, capsys):
    rows = make(tmp_path, P.PAPER2_DATASETS, smoke=None)
    assert audit.run(tmp_path, verify=True) == 0
    out = capsys.readouterr().out
    assert '39 of 39' in out and '30 of 30' in out and '39 distinct prediction tasks' in out
    assert 'Representative fold 0 results incomplete' in out
    del rows['qm9_alpha'], rows['cross:hybrid_metric_scores']
    save(tmp_path, rows)
    assert audit.run(tmp_path, verify=True) == 1
    out = capsys.readouterr().out
    assert 'Paper 3 missing prediction tasks qm9_alpha' in out
    assert 'Missing comparison cross:hybrid_metric_scores' in out


def test_verify_missing_result_stale_cliff_and_unverified_noise(tmp_path, capsys, monkeypatch):
    rows = make(tmp_path)
    step = units(rows, 'logd', 'paper3')
    step['n44__gaussian']['status'] = 'ok'
    step['cliff_sets']['status'] = 'ok'
    path = P.result_file(tmp_path, 'paper3', 'logd', 'cliff_sets')
    path.parent.mkdir(parents=True)
    ids = {'logd': 'verified'}
    monkeypatch.setattr(audit.Snapshot, 'reduced_search_ids', lambda self, name: ids)
    path.write_text(json.dumps({'meta': {'dataset': 'logd', 'gap_comparison': '>', 'reduced_search_ids': ids},
                                'reduced_search_ids': ids, 'input_fingerprint': {'reduced_search_ids': ids}}))
    save(tmp_path, rows)
    before = snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 1
    out = capsys.readouterr().out
    assert 'unverified fold 0' in out and 'inclusive per-fold cliff' in out
    assert 'logd__gaussian.json' in out
    assert snapshot(tmp_path) == before


def test_completed_comparisons_are_reread(tmp_path, capsys):
    rows = make(tmp_path, P.CHECKPOINT)
    key = 'hybrid_metric_scores'
    units(rows, 'cross:' + key, 'paper3')[key]['status'] = 'ok'
    save(tmp_path, rows)
    assert audit.run(tmp_path, verify=True) == 1
    assert 'scores.jsonl' in capsys.readouterr().out


def test_search_database_read_only_and_no_reuse_of_another_fold(tmp_path, capsys):
    from _papers_search_fixture import write_scores
    from experiments.reduction_record import source_path
    rows = make(tmp_path)
    rows['logd']['stages'].append(P.OP._stage('search_full', [f'search_f{i}' for i in range(5)]))
    step = units(rows, 'logd', 'search_full')
    step['search_f0']['status'] = 'ok'
    save(tmp_path, rows)
    cache = ledger.search_cache(ledger.read_settings(tmp_path), 'full')
    db = source_path(cache, 'logd', 5, 0)
    db.parent.mkdir(parents=True)
    db.write_bytes(b'broken database')
    before = snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 1
    assert 'not a database' in capsys.readouterr().out
    assert snapshot(tmp_path) == before
    db.write_bytes(b'')
    write_scores(tmp_path, 'logd', 'full', 0, complete_general=True)
    before = snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 0
    assert snapshot(tmp_path) == before
    step['search_f1']['status'] = 'ok'
    save(tmp_path, rows)
    journal = Path(str(db) + '-wal')
    journal.write_bytes(b'active')
    before = snapshot(tmp_path)
    assert audit.run(tmp_path, verify=True) == 1
    out = capsys.readouterr().out
    assert 'outstanding SQLite journal' in out and 'search_f1' in out
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('search', ['pruned', 'fast', 'full', 'reps_excluded'])
@pytest.mark.parametrize('name', ['herg_ic50', 'chembl_qsar_mpro'])
def test_all_searches_check_every_model_and_budget(tmp_path, name, search):
    from _papers_search_fixture import write_scores
    from experiments._shared import FULL_BUDGETS
    make(tmp_path, tasks=(name,))
    settings = ledger.read_settings(tmp_path)
    args = settings, name, 'search_' + search, 'search_f3'
    write_scores(tmp_path, name, search, 3, budgets=FULL_BUDGETS[:-1])
    with pytest.raises(ValueError, match=f'Missing general search scores.*{FULL_BUDGETS[-1]}'):
        audit.verify_search_scores(*args)
    write_scores(tmp_path, name, search, 3, budgets=FULL_BUDGETS[-1:])
    before = snapshot(tmp_path)
    audit.verify_search_scores(*args)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('tier,title,count', [
    ('general', 'general', 336),
    ('general_distance', 'distance', 36),
    ('general__obj-similarity', 'similarity', 336),
])
def test_fast_worker_rejects_one_missing_configuration_even_with_every_budget(
        tmp_path, tier, title, count):
    from contextlib import closing
    import sqlite3
    from _papers_search_fixture import write_scores
    from experiments.papers import worker

    make(tmp_path)
    path = write_scores(tmp_path, 'logd', 'fast', 0)
    log = tmp_path / 'worker.log'
    log.write_text("logd fold 0: searches stored in 12s; models ['dnn', 'svm']; failed []\n")
    request = tmp_path, 'logd', 'search_fast', 'search_f0', log
    worker.verify_search(*request)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM results WHERE tier=?', (tier,)).fetchone() == (count,)
        query = 'SELECT DISTINCT model, budget FROM results WHERE tier=? ORDER BY model,budget'
        expected = db.execute(query, (tier,)).fetchall()
        db.execute('DELETE FROM results WHERE rowid=(SELECT min(rowid) FROM results WHERE tier=?)',
                   (tier,))
        db.commit()
        assert db.execute(query, (tier,)).fetchall() == expected
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match=title + ' missing 1 configuration'):
        worker.verify_search(*request)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('field,value', [('score_std', 1.), ('score_mean', 1.),
                                         ('ranking_metric', 'mae'), ('blueprint', None)])
def test_fast_search_does_not_hide_invalid_later_scores(tmp_path, field, value):
    from contextlib import closing
    import sqlite3
    from _papers_search_fixture import write_scores

    make(tmp_path)
    path = write_scores(tmp_path, 'logd', 'fast', 0)
    with closing(sqlite3.connect(path)) as db:
        db.execute(f'UPDATE results SET {field}=? WHERE rowid=(SELECT max(rowid) FROM results)',
                   (value,))
        db.commit()
    with pytest.raises(ValueError, match='inconsistent metric'):
        audit.verify_search_scores(ledger.read_settings(tmp_path), 'logd', 'search_fast', 'search_f0')


def test_fast_search_respects_undefined_similarity_and_unchanged_settings(tmp_path):
    from _papers_search_fixture import write_scores

    name = 'tz_her2_multiclass'
    make(tmp_path, tasks=(name,))
    write_scores(tmp_path, name, 'fast', 0, similarity=False)
    settings = ledger.read_settings(tmp_path)
    audit.verify_search_scores(settings, name, 'search_fast', 'search_f0')
    settings['searches']['fast']['pruning'] = 'calibrated'
    with pytest.raises(ValueError, match='searches.fast'):
        audit.verify_search_scores(settings, name, 'search_fast', 'search_f0')


@pytest.mark.parametrize('search', ['pruned', 'fast', 'reps_excluded'])
def test_completed_search_needs_original_inputs(tmp_path, search):
    from _papers_search_fixture import write_scores
    from experiments.papers import search_inputs
    make(tmp_path, tasks=('logd',))
    settings = ledger.read_settings(tmp_path)
    args = settings, 'logd', 'search_' + search, 'search_f0'
    write_scores(tmp_path, 'logd', search, 0)
    _, marker = search_inputs._paths(settings, 'logd', search, 0)
    audit.verify_search_scores(*args)
    saved = json.loads(marker.read_text())
    saved['labels_hash'] = '910'
    marker.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='disagree'):
        audit.verify_search_scores(*args)
    marker.unlink()
    with pytest.raises(ValueError, match='Unverified earlier search'):
        audit.verify_search_scores(*args)


@pytest.mark.parametrize('change,reason', [
    ({'tier': 'general'}, 'Missing general'),
    ({'input_kind': 'S'}, 'Missing general'),
    ({'metric': 'wrong'}, 'Mismatched search inputs'),
    ({'tune': 'tuned10'}, 'Missing general'),
    ({'fold_scores': [1, None]}, 'Missing general'),
    ({'rep_pool': "(('mordred', 10),)"}, 'Excluded representations'),
    ({'labels_hash': 850}, 'Mixed labels'),
])
def test_invalid_search_cannot_complete_another(tmp_path, change, reason):
    from _papers_search_fixture import write_scores
    from experiments._shared import FULL_BUDGETS
    name = 'herg_ic50'
    make(tmp_path, tasks=(name,))
    settings = ledger.read_settings(tmp_path)
    budgets = FULL_BUDGETS[:-1] if 'labels_hash' in change else FULL_BUDGETS
    write_scores(tmp_path, name, 'reps_excluded', 1, budgets=budgets, **change)
    if 'labels_hash' in change:
        write_scores(tmp_path, name, 'reps_excluded', 1, budgets=FULL_BUDGETS[-1:])
    with pytest.raises(ValueError, match=reason):
        audit.verify_search_scores(settings, name, 'search_reps_excluded', 'search_f1')


def test_correct_input_record_cannot_hide_a_different_search_metric(tmp_path):
    from contextlib import closing
    import sqlite3
    from _papers_search_fixture import write_scores

    make(tmp_path, tasks=('logd',))
    path = write_scores(tmp_path, 'logd', 'reps_excluded', 1)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE results SET metric='wrong' WHERE tier='general'")
        db.commit()
    with pytest.raises(ValueError, match='Missing general'):
        audit.verify_search_scores(ledger.read_settings(tmp_path), 'logd', 'search_reps_excluded', 'search_f1')


@pytest.mark.parametrize('name, distance, similarity, missing', [
    ('logd', False, True, 'kNN'), ('logd', True, False, 'similarity'),
    ('tz_her2_multiclass', True, False, None),
])
def test_other_searches_have_scores_when_applicable(tmp_path, name, distance, similarity, missing):
    from _papers_search_fixture import write_scores
    make(tmp_path, tasks=(name,))
    args = ledger.read_settings(tmp_path), name, 'search_full', 'search_f0'
    write_scores(tmp_path, name, 'full', 0, distance=distance, similarity=similarity)
    if missing:
        with pytest.raises(ValueError, match=f'Missing {missing} search'):
            audit.verify_search_scores(*args)
    else:
        audit.verify_search_scores(*args)


@pytest.mark.parametrize('name, tier', [
    ('logd', 'general__obj-similarity'),
    ('herg_ic50', 'general__obj-similarity__cond-one_row_per_molecule_mean_label'),
])
def test_similarity_objective_precedes_condition(tmp_path, name, tier):
    from contextlib import closing
    import sqlite3
    from _papers_search_fixture import write_scores
    from experiments.papers import full_search_audit
    make(tmp_path, tasks=(name,))
    args = ledger.read_settings(tmp_path), name, 'search_pruned', 'search_f0'
    path = write_scores(tmp_path, name, 'pruned', 0)
    assert (tier, 'similarity') in full_search_audit._searches(name)
    audit.verify_search_scores(*args)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT DISTINCT tier FROM results WHERE objective='similarity'").fetchall() == [(tier,)]
        db.execute("UPDATE results SET tier=replace(tier,'__obj-similarity','') WHERE objective='similarity'")
        db.commit()
    with pytest.raises(ValueError, match='Missing similarity search'):
        audit.verify_search_scores(*args)


def test_registered_vector_tasks_have_independent_search_files(tmp_path):
    from _papers_search_fixture import write_scores
    from experiments.dataset_policy import similarity_objective_undefined
    from kirby.registry import require
    make(tmp_path, tasks=P.PAPER2_DATASETS)
    settings = ledger.read_settings(tmp_path)
    paths = set()
    pruned = set()
    for task in P.PAPER2_DATASETS:
        pruned.add(write_scores(tmp_path, task, 'pruned', 0,
                                similarity=similarity_objective_undefined(task) is None))
        audit.verify_search_scores(settings, task, 'search_pruned', 'search_f0')
        paths.add(write_scores(tmp_path, task, 'full', 0,
                               similarity=similarity_objective_undefined(task) is None))
        if require(task).metric == 'auc':
            with pytest.raises(ValueError, match='historical AUROC'):
                audit.verify_search_scores(settings, task, 'search_full', 'search_f0')
        else:
            audit.verify_search_scores(settings, task, 'search_full', 'search_f0')
    assert len(pruned) == len(paths) == len(P.PAPER2_DATASETS) == 39
    assert pruned.isdisjoint(paths)


def test_worker_can_publish_new_state_during_report(tmp_path, monkeypatch, capsys):
    rows = make(tmp_path)
    original = audit._report
    def publish(*args):
        units(rows, 'logd', 'reps')['reps']['status'] = 'running'
        new = tmp_path / 'new.json'
        new.write_text(json.dumps(dict(kind='papers', rows=rows)))
        new.replace(tmp_path / 'ledger.json')
        original(*args)
    monkeypatch.setattr(audit, '_report', publish)
    assert audit.run(tmp_path, verify=True) == 0
    out = capsys.readouterr().out
    assert 'original snapshot' in out
    assert 'reps | 0 | 0 | 0 | 0 | 1' in out
    assert not (tmp_path / 'ledger.lock').exists()


def test_missing_run_never_creates_folders(tmp_path):
    root = tmp_path / 'missing'
    assert audit.run(root) == 2
    assert not root.exists()


def test_held_counts_include_prerequisites(tmp_path, capsys):
    from _papers_search_fixture import write_views
    rows = make(tmp_path)
    settings = ledger.read_settings(tmp_path)
    settings['open'].update(search_pruned=True, paper2=True, paper3=True)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    assert audit.run(tmp_path) == 0
    out = capsys.readouterr().out
    assert '5 units held. waiting for representations' in out
    reps = ledger.PapersLedger.stage_of(rows['logd'], 'reps')
    reps['status'] = 'done'
    reps['units']['reps']['status'] = 'ok'
    write_views(settings, 'logd')
    save(tmp_path, rows)
    assert audit.run(tmp_path) == 0
    out = capsys.readouterr().out
    assert 'waiting for required search folds' in out
    assert 'search_pruned | 0 | 0 | 0 | 0 | 5 | 0' in out


def test_held_counts_use_unit_dependencies_and_do_not_query_slurm(tmp_path, capsys, monkeypatch):
    rows = make(tmp_path)
    settings = ledger.read_settings(tmp_path)
    settings['open']['paper2'] = True
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    for title in ('reps', 'search_pruned'):
        step = ledger.PapersLedger.stage_of(rows['logd'], title)
        step['status'] = 'done'
        for work in step['units'].values():
            work['status'] = 'ok'
    units(rows, 'logd', 'paper2')['c02']['status'] = 'running'
    save(tmp_path, rows)
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *_: pytest.fail('Slurm check'))
    assert audit.run(tmp_path) == 0
    assert 'Check representations for logd' in capsys.readouterr().out
    from _papers_search_fixture import write_scores, write_views
    write_views(settings, 'logd')
    assert audit.run(tmp_path) == 0
    assert 'waiting for standard pruned scores' in capsys.readouterr().out
    for i in range(5):
        write_scores(tmp_path, 'logd', 'pruned', i, winners=True)
    assert audit.run(tmp_path) == 0
    assert 'waiting on required units' in capsys.readouterr().out
