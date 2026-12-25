"""Completed search scores, pruning votes and retries on synthetic inputs."""
from contextlib import closing
from importlib import import_module
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments.papers import audit, full_search_audit, ledger, pruned_winners, search_inputs, worker


def _fold(root, name='logd', **kwargs):
    settings = ledger.default_settings(root / 'cache', None)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    path = write_scores(root, name, 'pruned', 0, **kwargs)
    return path, (settings, name, 'search_pruned', 'search_f0')


def test_summary_may_precede_final_output_but_never_the_last_attempt(tmp_path):
    log = tmp_path / 'log'
    marker = 'cdr_flexibility_h3 fold 0: searches stored in '
    line = marker + "12s; models ['lightgbm', 'xgboost']; failed []"
    header = '=== 2026-12-25 11:22:33 python search_unit.py cdr_flexibility_h3 --fold 0\n'
    for n in (0, 65536 - len(line) - 1, 65536 - len(line) + 10, 200000):
        # Exercise the start and middle of a marker at a read boundary.
        log.write_text(header + line + '\n' + 'x' * n)
        assert worker._latest_summary(log, marker) == line
    for separator in (header, '=== next attempt\n', 'unfinished' + header):
        for n in (1, 65536 - len(header) + 5, 150000):
            log.write_text(line + '\n' + separator + 'x' * n)
            assert worker._latest_summary(log, marker) is None
    log.write_text(line + '\n' + header + line.replace('[]', "['xgboost']") + '\n')
    assert worker._latest_summary(log, marker).endswith("failed ['xgboost']")
    log.write_text('no newline' + line + '\n')
    assert worker._latest_summary(log, marker) is None


def test_h3_search_checks_the_scores_after_locating_an_earlier_summary(tmp_path):
    name = 'cdr_flexibility_h3'
    db, (_, _, step, key) = _fold(tmp_path, name, winners=True)
    log = tmp_path / 'search.log'
    log.write_text(f"{name} fold 0: searches stored in 1s; models ['lightgbm', 'xgboost']; failed []\n"
                   + "more output\n" * 6000)
    worker.verify_search(tmp_path, name, step, key, log)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE results SET score_std=1.0 WHERE rowid=(SELECT max(rowid) FROM results)")
        conn.commit()
    with pytest.raises(ValueError, match='invalid scores or blueprint'):
        worker.verify_search(tmp_path, name, step, key, log)


@pytest.mark.parametrize('tier', ['general', 'general_distance', 'general__obj-similarity'])
@pytest.mark.parametrize('field,value,reason', [
    ('blueprint', None, 'invalid scores or blueprint'),
    ('score_std', 1., 'invalid scores or blueprint'),
    ('ranking_metric', 'wrong', 'invalid scores or blueprint'),
    ('fold_scores_json', '[0.2,0.2]', 'covers 2 inner folds'),
    ('internal_evaluator', 'match', 'unexpected or duplicate configuration'),
    ('rep_count', '10000', 'unexpected or duplicate configuration'),
    ('labels_hash', '12345', 'disagree with the saved search inputs'),
    # A legal option, but not selected for this vote. Counts still agree.
    ('allocation_method', 'rank_exp_d0.3', 'disagree with the pruning record'),
])
def test_worker_rejects_one_bad_survivor_beside_a_good_score(tmp_path, tier, field, value, reason):
    path, (_, name, step, key) = _fold(tmp_path, winners=True)
    log = tmp_path / 'worker.log'
    log.write_text("logd fold 0: searches stored in 1s; models ['dnn', 'svm']; failed []\n")
    worker.verify_search(tmp_path, name, step, key, log)
    with closing(sqlite3.connect(path)) as db:
        db.execute(f'UPDATE results SET {field}=? WHERE rowid=(SELECT max(rowid) FROM results WHERE tier=?)',
                   (value, tier))
        db.commit()
    with pytest.raises(ValueError, match=reason):
        worker.verify_search(tmp_path, name, step, key, log)


@pytest.mark.parametrize('tier', ['general', 'general_distance', 'general__obj-similarity'])
def test_whole_missing_combination_cannot_look_like_a_cut(tmp_path, tier):
    path, args = _fold(tmp_path)
    with closing(sqlite3.connect(path)) as db:
        pairs = 'SELECT DISTINCT model, budget FROM results WHERE tier=? ORDER BY model, budget'
        expected = db.execute(pairs, (tier,)).fetchall()
        db.execute("DELETE FROM results WHERE tier=? AND allocation_method='power_2'", (tier,))
        db.commit()
        assert db.execute(pairs, (tier,)).fetchall() == expected
    with pytest.raises(ValueError, match='disagree with the pruning record'):
        audit.verify_search_scores(*args)


def test_similarity_needs_each_registered_model(tmp_path):
    path, args = _fold(tmp_path, 'chembl_qsar_fxa')
    with closing(sqlite3.connect(path)) as db:
        db.execute("DELETE FROM results WHERE objective='similarity' AND model='dnn'")
        db.commit()
    with pytest.raises(ValueError, match='Missing similarity search scores.*dnn'):
        audit.verify_search_scores(*args)


def test_undefined_similarity_and_fewer_inner_groups(tmp_path):
    path, args = _fold(tmp_path, 'tz_her2_multiclass', similarity=False)
    _, marker = search_inputs._paths(args[0], args[1], 'pruned', 0)
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), inner_folds=3)))
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE results SET fold_scores_json='[0.25,0.25,0.25]', score_mean=0.25")
        db.commit()
    audit.verify_search_scores(*args)


@pytest.mark.parametrize('field', ['configs_before', 'configs_after', 'schedule', 'survivors_sha256'])
def test_incomplete_pruning_record_cannot_prove_completion(tmp_path, field):
    path, args = _fold(tmp_path)
    report = path.parent.parent / 'searches' / (path.stem + '__general__none.pruning.json')
    info = json.loads(report.read_text())
    del info[field]
    report.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='disagree with the pruning record'):
        audit.verify_search_scores(*args)


def test_cached_winners_require_the_current_pruning_schedule(tmp_path, monkeypatch):
    from experiments.papers import full_check, plan

    _, (settings, name, *_) = _fold(tmp_path, winners=True)
    args = tmp_path, settings, name, 0
    source = pruned_winners.load(*args)
    unit = plan.FULL_CHECK_UNIT.format(model=next(iter(source['models'])), fold=0)
    expected = pruned_winners.bound_inputs(*args)
    assert full_check.hold(tmp_path, settings, name, unit) is None

    def no_scores(*args, **kwargs):
        pytest.fail('A pruning settings check opened the score database')

    monkeypatch.setattr(sqlite3, 'connect', no_scores)
    engine = import_module('kirby.find_best_hybrid')
    rule = engine.DEFAULT_PRUNING_SCHEDULE['axis_vote_rules']['rep_count']
    # Change only a nested value. All saved files and the mode name stay unchanged.
    with monkeypatch.context() as patch:
        patch.setitem(rule, 'threshold', rule['threshold'] + 0.01)
        with pytest.raises(ValueError, match='disagree with the pruning record'):
            pruned_winners.bound_inputs(*args)
        with pytest.raises(ValueError, match='disagree with the pruning record'):
            pruned_winners.load(*args, verify=True)
        assert 'pruning record' in full_check.hold(tmp_path, settings, name, unit)
    assert pruned_winners.bound_inputs(*args) == expected
    assert full_check.hold(tmp_path, settings, name, unit) is None


@pytest.mark.parametrize('tier,field,value', [
    ('general', 'search', 'another_fold'),
    ('general_distance', 'vote_folds', [1, 0]),
    ('general__obj-similarity', 'schedule', {'vote_folds': 2}),
])
def test_pruning_revisions_check_each_search_before_reuse(tmp_path, tier, field, value):
    path, (_, name, *_) = _fold(tmp_path)
    audit.pruning_revisions(path, name)
    report = audit._pruning_path(path, tier, None)
    info = json.loads(report.read_text())
    info[field] = value
    report.write_text(json.dumps(info))
    with pytest.raises(ValueError, match='disagree with the pruning record'):
        audit.pruning_revisions(path, name)


@pytest.mark.parametrize('action', ['missing', 'changed', 'old', 'link'])
def test_saved_budget_cannot_outlive_verified_pruning_files(tmp_path, action):
    path, (settings, name, *_) = _fold(tmp_path, winners=True)
    args = tmp_path, settings, name, 0
    data = pruned_winners.load(*args)
    pruned_winners.bound_inputs(*args)
    budget = pruned_winners._file(tmp_path, name, 0)
    original = budget.read_bytes()
    report = audit._pruning_path(path, 'general_distance', None)
    if action == 'missing':
        report.rename(report.with_suffix('.previous'))
    elif action == 'link':
        report.symlink_to(report.rename(report.with_suffix('.previous')))
    else:
        info = json.loads(report.read_text())
        if action == 'old':
            del info['survivors_sha256']
        else:
            info['configs_after'] -= 1
        report.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        pruned_winners.bound_inputs(*args)
    with pytest.raises(ValueError):
        pruned_winners.load(*args, verify=True)
    with pytest.raises(ValueError):
        pruned_winners.save(*args, data['input_record'])
    assert budget.read_bytes() == original


def test_interruption_preserves_complete_pruning_record(tmp_path, monkeypatch):
    engine = import_module('kirby.find_best_hybrid')
    target = tmp_path / 'fold.pruning.json'
    engine._write_pruning_record(target, 'previous')

    def interrupt(*_):
        raise TimeoutError('interrupted')

    with monkeypatch.context() as patch:
        patch.setattr(engine.os, 'replace', interrupt)
        with pytest.raises(TimeoutError):
            engine._write_pruning_record(target, 'incomplete')
    assert target.read_text() == 'previous'
    assert list(tmp_path.glob('*')) == [target]
    earlier = target.rename(tmp_path / 'older')
    target.symlink_to(earlier)
    with pytest.raises(ValueError, match='private pruning record'):
        engine._write_pruning_record(target, 'changed')
    assert earlier.read_text() == 'previous'


@pytest.mark.parametrize('search', ['distance', 'general', 'similarity'])
@pytest.mark.parametrize('space', ['pruned', 'fast'])
def test_real_writer_and_checkpoint_resume(tmp_path, monkeypatch, search, space):
    """Use all requested settings and the real vote, SQLite writer and resume. Stub only fitting."""
    from kirby import result_cache

    engine = import_module('kirby.find_best_hybrid')
    name = 'herg_ic50' if search == 'distance' else 'logd'
    settings = ledger.default_settings(tmp_path / 'cache', None)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    path = write_scores(tmp_path, name, space, 0)
    args = (settings, name, 'search_' + space, 'search_f0')
    saved, _ = search_inputs._saved(settings, name, space, 0)
    cache = path.parent.parent
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1' if space == 'pruned' else '')
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(cache))
    grids = full_search_audit._searches(name, grids=(saved['general'], saved['distance']))
    (tier, objective), (_, metric, grid) = next(
        (key, value) for key, value in grids.items() if value[0] == search)
    checkpoint = engine._search_checkpoint_path(path.stem, tier, 'none', saved['condition'])
    report = checkpoint.with_name(checkpoint.name.replace('.ckpt.pkl', '.pruning.json'))
    # Replace one synthetic search at a time with the real writer's output.
    if space == 'pruned':
        report.rename(report.with_suffix('.synthetic'))
    with closing(sqlite3.connect(path)) as db:
        db.execute('DELETE FROM results WHERE tier=? AND objective=?', (tier, objective))
        db.commit()
    constants = full_search_audit._constants(name)
    constants.update(tier=tier, objective=objective, metric=metric,
                     labels_hash=saved['labels_hash'], groups_hash=saved['groups_hash'],
                     rep_pool=repr(tuple(sorted(saved['widths'].items()))))
    calls = []

    def evaluate(**kw):
        folds = kw['fold_indices'] or range(kw['n_folds'])
        calls.append(len(folds))
        return dict(model=kw['model_name'], allocation_method=kw['allocation_method'],
                    budget=kw['budget'], importance_method=kw['importance_method'],
                    internal_evaluator=kw['internal_evaluator'], step_size=engine._DEFAULT_STEP_SIZE,
                    score_mean=.25, score_std=0., fold_scores=[.25] * len(folds),
                    blueprint={'synthetic': True})

    monkeypatch.setattr(engine, '_evaluate_hybrid_config', evaluate)
    monkeypatch.setattr(engine, '_model_cache_name', lambda name, *_: name)
    kwargs = dict(
        base_reps={k: np.zeros((10, w)) for k, w in saved['widths'].items()},
        labels=np.arange(10.), groups=np.arange(10), models={m: object() for m in grid['models']},
        objective=objective, metric_fn=None, metric_name=metric, lower_is_better=objective == 'predictive',
        n_folds=saved['inner_folds'], precomputed_folds=[], importance_cache_override={'stub': True},
        require_complete_search=True, verbose=False, augmentation_strategy='none',
        adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE if space == 'pruned' else None,
        checkpoint_path=checkpoint,
        result_db_dataset=path.stem, result_db_cache_dir=cache,
        result_db_identity={k: constants[k] for k in result_cache.IDENTITY_COLS},
        result_db_config_const={k: constants[k] for k in result_cache.CONFIG_COLS
                                if k in constants and k not in ('rep_subset', 'step_size')},
        **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                'internal_evaluators', 'rep_counts')})
    engine._run_search(**kwargs)
    if space == 'fast':
        assert not report.exists() and set(calls) == {saved['inner_folds']}
        audit.verify_search_scores(*args)
        calls.clear()
        engine._run_search(**kwargs)
        assert not calls
        audit.verify_search_scores(*args)
        return
    info = json.loads(report.read_text())
    assert info['configs_before'] > info['configs_after'] == calls.count(saved['inner_folds'])
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM results WHERE tier=? AND rep_subset=? AND blueprint IS NULL',
                          (tier, engine.PRUNED_FOLD0_SUBSET + 'all')).fetchone()[0] > 0
    audit.verify_search_scores(*args)
    calls.clear()
    report.rename(report.with_suffix('.earlier'))
    with pytest.raises(ValueError, match='Missing or linked .* pruning record'):
        audit.verify_search_scores(*args)
    engine._run_search(**kwargs)
    assert not calls
    assert json.loads(report.read_text())['survivors_sha256'] == info['survivors_sha256']
    audit.verify_search_scores(*args)
