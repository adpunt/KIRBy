"""One synthetic pruned fold through the Papers worker, comparison and audit."""
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments.noise import noise_helpers
from experiments.orchestrate import plan as old_plan
from experiments.papers import audit, full_budget, full_check, ledger, plan, search_inputs, worker


TASK = 'logd'
FOLD = 1
SEARCH = 'search_pruned'
KEY = f'search_f{FOLD}'
CHECK = plan.FULL_CHECK_STEP


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'environ', {k: v for k, v in os.environ.items()
                                       if not k.startswith(('KIRBY_', 'KW_'))})
    current = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(current.root / 'cache', None)
    settings['worker_smoke'] = True
    settings['open'].update(search_pruned=True, full_check=True)
    current.init(plan.build_rows([TASK]), settings, pointer=False)
    from _papers_search_fixture import write_views
    write_views(settings, TASK)
    with current.locked():
        reps = current.stage_of(current.row(TASK), 'reps')
        for unit in reps['units'].values():
            unit['status'] = 'ok'
        current.close_stage_if_done(TASK, reps)
    return current


def test_old_all_budget_search_can_never_start(run):
    settings = run.settings()
    settings['open']['search_full'] = True
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    with run.locked():
        row = run.row(TASK)
        assert not run.stage_of(row, 'search_full')
        old = old_plan._stage('search_full', [KEY])
        row['stages'].append(old)
        assert run.runnable_units(row, old, only_unit=KEY) == []
        assert 'inspection only' in run.hold_reason(row, old)
        with pytest.raises(ValueError, match='inspection only'):
            worker.prepared_command(TASK, row, 'search_full', KEY, run.root)
        assert old['units'][KEY]['attempts'] == 0


def _pruned(run, data, engine):
    with run.locked():
        row = run.row(TASK)
        search = run.stage_of(row, SEARCH)
        assert run.runnable_units(row, search, only_unit=KEY) == [KEY]
        assert run.start_unit(TASK, SEARCH, KEY, 'synthetic', 'local')
    command, env, _ = worker.prepared_command(TASK, row, SEARCH, KEY, run.root)
    assert command[3:] == [TASK, '--fold', str(FOLD), '--n-folds', '5']
    os.environ.update(env)
    assert env['KIRBY_STANDARD_PRUNED'] == '1'
    cache = Path(env['KIRBY_CACHE_DIR'])
    assert (cache / 'rep_cache').samefile(run.root / 'cache/rep_cache')
    train, test = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                               5, 42, data['task_type'])[FOLD]
    suffix = full_budget.clean_tier(TASK).partition('__cond-')[2] or None
    details = search_inputs.record(TASK, data, train, test, fold=FOLD, n=5, seed=42, suffix=suffix)
    search_inputs.begin(run.root, details)
    path = write_scores(run.root, TASK, 'pruned', FOLD, winners=True, input_record=details,
                        labels_hash=details['labels_hash'], groups_hash=details['groups_hash'])
    log = run.root / 'logs' / 'synthetic.log'
    models = sorted(details['general']['models'])
    log.write_text(f'{TASK} fold {FOLD}: searches stored in 1s; models {models}; failed []\n')
    worker.verify_search(run.root, TASK, SEARCH, KEY, log)
    with run.locked():
        run.finish_unit(TASK, SEARCH, KEY, 'ok', rc=0, seconds=1, log=str(log))
    return path, details, train


def _scores(details, model, budget):
    """Write every requested configuration with two synthetic tied winners."""
    cache = Path(os.environ['KIRBY_CACHE_DIR'])
    path = full_budget.source_path(cache, TASK, 5, FOLD)
    grid = dict(details['general'], models=[model], budgets=budget if isinstance(budget, list) else [budget])
    common = dict(full_budget.audit._constants(TASK), tier=full_budget.clean_tier(TASK),
                  objective='predictive', model=model, metric=details['metric'],
                  ranking_metric=details['metric'], labels_hash=details['labels_hash'],
                  groups_hash=details['groups_hash'], score_std=0., blueprint={'test': True},
                  rep_pool=repr(tuple(sorted(details['widths'].items()))))
    entries = []
    for a, b, i, e, c in full_budget.saved_search._order(grid, details['widths'], model):
        score = .125 if len(entries) < 2 else .5
        entries.append(dict(common, allocation_method=a, budget=b, importance_method=i,
                            internal_evaluator=e, rep_count=c, score_mean=score, n_features=b,
                            time_seconds=1.25,
                            fold_scores=[score] * details['inner_folds']))
    with full_budget.result_cache.ResultCache(path.stem, cache_dir=cache) as db:
        db.upsert_rows(entries)
    return len(entries)


def test_one_pruned_fold_releases_its_models_then_audits_both_stores(run, monkeypatch, capsys):
    engine = import_module('kirby.find_best_hybrid')
    data = dict(labels=np.arange(20, dtype=float), groups=np.arange(20), task_type='regression',
                reps={k: np.ones((20, w)) for k, w in zip('abc', (19, 31, 51))})
    monkeypatch.setattr(full_budget.audit, '_representations', lambda task: list(data['reps']))
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda name: (data, []))
    with run.locked():
        row = run.row(TASK)
        assert run.runnable_units(row, run.stage_of(row, CHECK)) == []
    db, details, train = _pruned(run, data, engine)
    before = db.read_bytes()
    models = details['general']['models']
    model = models[0]
    budget = min(details['general']['budgets'])
    unit = f'full__{model}__f{FOLD}'
    other = f'full__{model}__f0'
    inputs = db.parent.parent / 'papers_inputs' / (db.stem + '.json')
    with monkeypatch.context() as env:
        env.setenv('KIRBY_SEARCH_BUDGETS', '2000')
        env.setenv('KIRBY_SEARCH_AUG', 'uncapped')
        with run.locked():
            row = run.row(TASK)
            assert run.runnable_units(row, run.stage_of(row, CHECK), only_unit=unit) == [unit]
        assert os.environ['KIRBY_SEARCH_BUDGETS'] == '2000'
    inputs.rename(inputs.with_suffix('.old'))
    for altered in (None, dict(details, train_sha256='0' * 64)):
        if altered:
            inputs.write_text(json.dumps(altered))
        with run.locked():
            row = run.row(TASK)
            step = run.stage_of(row, CHECK)
            assert not run.runnable_units(row, step, only_unit=unit)
            assert step['units'][unit]['attempts'] == 0
    inputs.write_text(json.dumps(details))
    with run.locked():
        row = run.row(TASK)
        step = run.stage_of(row, CHECK)
        assert set(run.runnable_units(row, step)) == {f'full__{m}__f{FOLD}' for m in models}
        assert not run.runnable_units(row, step, only_unit=other)
        assert step['units'][other]['attempts'] == 0
        assert run.start_unit(TASK, CHECK, unit, 'synthetic', 'local')
    with pytest.raises(ValueError, match='fold 0'):
        worker.prepared_command(TASK, row, CHECK, other, run.root)
    command, env, folder = worker.prepared_command(TASK, row, CHECK, unit, run.root)
    assert Path(command[2]).name == 'full_check.py'
    assert env['KIRBY_SEARCH_PRUNING'] == 'none' and not env['KIRBY_REDUCED_SEARCH']
    assert Path(env['KIRBY_CACHE_DIR']).is_relative_to(run.root / 'cache_full_check')
    os.environ.update(env)
    calls = []

    def fit(**kwargs):
        assert kwargs['models'] == [model] and kwargs['budgets'] == [budget]
        assert kwargs['objective'] == 'predictive' and kwargs['tier'] == 'general'
        assert kwargs['adaptive_pruning_schedule'] is None
        np.testing.assert_array_equal(kwargs['labels'], data['labels'][train])
        calls.append(_scores(details, model, budget))
        return SimpleNamespace(config_failures=[])

    monkeypatch.setattr(engine, 'find_best_hybrid', fit)
    assert full_check.main(command[3:]) == 0
    path = plan.result_file(run.root, CHECK, TASK, unit)
    assert path.parent == folder and db.read_bytes() == before
    report = json.loads(path.read_text())
    assert calls == [report['configurations']] and len(report['full_winners']) == 2
    from experiments.papers import timeout_progress
    assert timeout_progress.saved_work(run.root, run.settings(), TASK, CHECK, unit) == (
        f"{calls[0]}/{calls[0]} comparison scores checked, 0 left")
    assert report['model'] == model and report['fold'] == FOLD and report['budget'] == budget
    assert report['top_budgets'] == sorted(details['general']['budgets'])
    assert report['source']['input_record'] == details
    assert report['full_score'] == .125 and report['pruned_score'] == .2
    assert report['full_gain'] == pytest.approx(.075)
    assert full_check.hold(run.root, run.settings(), TASK, unit) is None
    with monkeypatch.context() as env:
        env.setenv('KIRBY_SEARCH_BUDGETS', '2000')
        env.setenv('KIRBY_SEARCH_AUG', 'uncapped')
        full_check.validate(run.root, run.settings(), TASK, unit, report)
    with run.locked():
        run.finish_unit(TASK, CHECK, unit, 'ok', rc=0, seconds=2)
        finished = run.stage_of(run.row(TASK), CHECK)['units'][unit]
        assert finished['status'] == 'ok', finished.get('error')
    assert audit.run(run.root, verify=True) == 0
    capsys.readouterr()
    from experiments.papers import search_report
    assert search_report.run(run.root, TASK, matched=True) == 0
    matched = capsys.readouterr().out
    assert f'full | 0.125 | +0 | {budget} | {calls[0]} | {1.25 * calls[0]:.2f}' in matched
    assert 'pruned | 0.2 | +0.075' in matched
    assert search_report.run(run.root, TASK, summary=True) == 0
    simple = capsys.readouterr().out
    assert 'excluded from the summary' in simple and 'No verified pairs available' in simple
    assert 'pruned | 0.2 | +0.075' not in simple
    path.write_text(json.dumps(dict(report, full_score=.875)))
    assert audit.run(run.root, verify=True) == 1
    assert f'Check {TASK} {CHECK} {unit}' in capsys.readouterr().out
    with run.locked():
        run.finish_unit(TASK, CHECK, unit, 'ok', rc=0)
        failed = run.stage_of(run.row(TASK), CHECK)['units'][unit]
        assert failed['status'] == 'failed' and 'disagrees' in failed['error']
        assert not run.runnable_units(run.row(TASK), run.stage_of(run.row(TASK), CHECK), only_unit=unit)
    assert (TASK, CHECK, unit) not in run.scan_disk()
    previous = {k: v for k, v in report.items() if k != 'report_sha256'}
    path.write_text(json.dumps(previous))
    assert 'without --no-sync' in full_check.hold(run.root, run.settings(), TASK, unit)
    assert run.scan_disk()[(TASK, CHECK, unit)][0] == 'ok'
    assert db.read_bytes() == before and len(calls) == 1


def test_reduced_comparison_waits_for_all_folds_and_checks_every_budget(run, monkeypatch, capsys):
    from experiments.papers import reduced_check
    from experiments.reduction_record import reduced_record
    engine = import_module('kirby.find_best_hybrid')
    settings = run.settings()
    step = plan.REDUCED_STEP
    assert settings['open'][step] is False
    settings['open'][step] = True
    settings['experiments_search'] = 'pruned'
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    data = dict(labels=np.arange(20, dtype=float), groups=np.arange(20), task_type='regression',
                reps={k: np.ones((20, w)) for k, w in zip('abc', (19, 31, 51))})
    monkeypatch.setattr(full_budget.audit, '_representations', lambda task: list(data['reps']))
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda name: (data, []))
    os.environ.update(ledger.settings_env(settings, 'pruned'))
    folds = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                         5, 42, data['task_type'])
    original = {}
    for i, (train, test) in enumerate(folds):
        details = search_inputs.record(TASK, data, train, test, fold=i, n=5, seed=42, suffix=None)
        path = write_scores(run.root, TASK, 'pruned', i, winners=True, input_record=details,
                            labels_hash=details['labels_hash'], groups_hash=details['groups_hash'])
        original[path] = path.read_bytes()
        if i == FOLD:
            selected = details
        model = details['general']['models'][0]
        unit = f'reduced__{model}__f{FOLD}'
        with run.locked():
            row = run.row(TASK)
            main = run.stage_of(row, SEARCH)
            comparison = run.stage_of(row, step)
            assert not run.runnable_units(row, comparison, only_unit=unit)
            main['units'][f'search_f{i}']['status'] = 'ok'
            run.close_stage_if_done(TASK, main)
        if i == 3:
            with pytest.raises(ValueError, match='waiting for all'):
                worker.prepared_command(TASK, row, step, unit, run.root)
    with run.locked():
        row = run.row(TASK)
        comparison = run.stage_of(row, step)
        assert run.runnable_units(row, comparison, only_unit=unit) == [unit]
        assert run.start_unit(TASK, step, unit, 'synthetic', 'local')
    record = reduced_record(TASK, ledger.reduction_request(settings, row), verify_only=True)
    command, env, folder = worker.prepared_command(TASK, row, step, unit, run.root)
    assert Path(env['KIRBY_CACHE_DIR']).is_relative_to(run.root / 'cache_reduced_check')
    os.environ.update(env)
    calls = []

    def fit(**kwargs):
        assert kwargs['models'] == [model] and kwargs['budgets'] == details['general']['budgets']
        assert kwargs['adaptive_pruning_schedule'] is None
        assert all(kwargs[k] == v for k, v in record['lists'].items())
        np.testing.assert_array_equal(kwargs['labels'], data['labels'][folds[FOLD][0]])
        grid = dict(details['general'], **record['lists'])
        calls.append(_scores(dict(selected, general=grid), model, grid['budgets']))
        return SimpleNamespace(config_failures=[])

    monkeypatch.setattr(engine, 'find_best_hybrid', fit)
    assert reduced_check.main(command[3:]) == 0
    output = folder / f'{unit}.json'
    report = run.read_result(output, TASK, step, unit)
    assert report['reduced_search_id'] == record['id']
    from experiments.papers import timeout_progress
    assert timeout_progress.saved_work(run.root, run.settings(), TASK, step, unit) == (
        f"{calls[0]}/{calls[0]} comparison scores checked, 0 left")
    assert len(report['budgets']) == 8
    assert report['loss_against_pruned'] == pytest.approx(-.075)
    assert reduced_check.main(command[3:]) == 0
    assert calls == [report['configurations']]
    assert all(path.read_bytes() == before for path, before in original.items())
    with run.locked():
        run.finish_unit(TASK, step, unit, 'ok', seconds=3, rc=0)
    from experiments.papers import search_report
    assert search_report.run(run.root, TASK) == 0
    assert 'Reduced best 0.125' in capsys.readouterr().out
    assert reduced_check.hold(run, TASK, unit) is None
    report['budgets'].pop('10')
    output.write_text(json.dumps(report))
    with run.locked():
        row = run.row(TASK)
        comparison = run.stage_of(row, step)
        work = comparison['units'][unit]
        work['status'] = 'pending'
        assert 'Stale' in run.unit_hold_reason(row, comparison, unit)
        assert not run.runnable_units(row, comparison, only_unit=unit)
        assert work['attempts'] == 1
    with pytest.raises(ValueError, match='disagrees'):
        run.validate_result(output, TASK, step, unit, report)


def test_reduced_comparison_covers_all_registered_models():
    units = {ds: plan.comparison_units(plan.REDUCED_STEP, ds, 5) for ds in plan.PAPER2_DATASETS}
    assert len(units) == 39 and sum(map(len, units.values())) == 400
    assert sorted(map(len, units.values())) == [10] * 37 + [15] * 2


def test_competing_workers_reserve_each_fold_once_and_recover_a_timeout(run, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    workers = Barrier(6)
    dead = set()
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda job, heartbeat: job not in dead)

    def reserve(number):
        current = ledger.PapersLedger(run.root)
        workers.wait(timeout=15)
        with current.locked():
            row = current.row(TASK)
            step, keys = current.work_stage(row, None, SEARCH, None)
            if not keys:
                return None
            assert current.start_unit(TASK, SEARCH, keys[0], f'worker-{number}', 'local')
            return keys[0]

    with ThreadPoolExecutor(max_workers=6) as pool:
        claimed = list(pool.map(reserve, range(6)))
    assert claimed.count(None) == 1
    assert set(claimed) == {None, *(f'search_f{i}' for i in range(5))}
    with run.locked():
        row = run.row(TASK)
        step = run.stage_of(row, SEARCH)
        lost = step['units'][KEY]
        dead.add(lost['job'])
        assert run.runnable_units(row, step) == [KEY]
        assert run.start_unit(TASK, SEARCH, KEY, 'replacement', 'local')
        assert lost['attempts'] == 2
        assert run.runnable_units(row, step) == []


def test_fast_report_matches_the_pruned_split_and_requires_complete_scores(run, monkeypatch):
    from experiments.papers import search_report
    import sqlite3
    engine = import_module('kirby.find_best_hybrid')
    data = dict(labels=np.arange(20, dtype=float), groups=np.arange(20), task_type='regression',
                reps={k: np.ones((20, w)) for k, w in zip('abc', (19, 31, 51))})
    monkeypatch.setattr(full_budget.audit, '_representations', lambda task: list(data['reps']))
    _, details, _ = _pruned(run, data, engine)
    settings = run.settings()
    os.environ.update(ledger.settings_env(settings, 'fast'))
    general, distance = search_inputs.expected_grid(TASK, 'fast')
    saved = dict(details, space='fast', pruning=None, general=general, distance=distance)
    path = write_scores(run.root, TASK, 'fast', FOLD, input_record=saved,
                        labels_hash=details['labels_hash'], groups_hash=details['groups_hash'])
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM results WHERE tier=? AND objective='predictive'",
                   (full_budget.clean_tier(TASK),))
    db.close()
    for model in general['models']:
        _scores(saved, model, general['budgets'])
    source = full_check.pruned_winners.load(run.root, settings, TASK, FOLD, verify=True)
    results = search_report._fast(settings, TASK, KEY, source)
    assert set(results) == set(general['models'])
    assert all(len(r['budgets']) == 8 and r['score'] == .125 for r in results.values())
    wrong = dict(source, input_record=dict(details, train_sha256='1' * 64))
    with pytest.raises(ValueError, match='different inputs'):
        search_report._fast(settings, TASK, KEY, wrong)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM results WHERE rowid=(SELECT min(rowid) FROM results WHERE tier=?)",
                   (full_budget.clean_tier(TASK),))
    db.close()
    with pytest.raises(ValueError):
        search_report._fast(settings, TASK, KEY, source)
