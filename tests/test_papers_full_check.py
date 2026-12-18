"""Run the comparison command with synthetic stores only."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import full_check as check
from test_papers_full_budget import _inputs, _store


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(check.full_budget.audit, '_representations', lambda task: ['a', 'b', 'c'])
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_AUG', 'none')
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    monkeypatch.delenv('KIRBY_SEARCH_REPS_EXCLUDE', raising=False)
    monkeypatch.delenv('KIRBY_FULL_CHECK_CACHE', raising=False)
    task = 'logd'
    _, (_, fold, model, budget, source) = _inputs(task)
    unit = f'full__{model}__f{fold}'
    shared = tmp_path / 'shared'
    shared.mkdir()
    (shared / 'result_db').mkdir()
    (shared / 'inputs').mkdir()
    predictions = ('structures', 'prostt5_3di', 'cdr_indices')
    for folder in predictions:
        (shared / folder).mkdir()
        (shared / folder / 'earlier').write_text('unchanged')
    settings = check.ledger.default_settings(tmp_path / 'cache', shared)
    settings['open'][check.P.FULL_CHECK_STEP] = True
    reps = Path(check.ledger.search_cache(settings, 'pruned')) / 'rep_cache'
    reps.mkdir(parents=True)
    (tmp_path / check.ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    steps = [dict(name='search_pruned', units={'search_f1': dict(status='ok')}),
             dict(name=check.P.FULL_CHECK_STEP, units={unit: dict(status='running')})]
    row = dict(dataset=task, kind='dataset', stages=steps)
    (tmp_path / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows={task: row})))
    choice = next(check.full_budget.saved_search._order(
        source['input_record']['general'], source['widths'], model))
    a, _, i, e, c = choice
    winner = dict(allocation_method=a, importance_method=i, internal_evaluator=e, rep_count=c)
    selected = source['models'][model]
    selected.update(top_budgets=[budget, 100],
                    budgets={str(k): dict(score=.5, winners=[winner]) for k in (budget, 100)})
    args = (tmp_path, settings, task, unit)
    argv = ['--run', str(tmp_path), '--dataset', task, '--unit', unit]
    calls = []

    def load(root, st, ds, f, *, verify=False):
        assert (root, st, ds, f) == (tmp_path, settings, task, fold)
        calls.append(('load', verify))
        return deepcopy(source)

    def run(ds, f, m, b, current):
        assert (ds, f, m, b, current) == (task, fold, model, budget, source)
        cache = Path(os.environ['KIRBY_CACHE_DIR'])
        assert (cache / 'rep_cache').resolve() == reps
        assert (cache / 'inputs').resolve() == shared / 'inputs'
        for folder in predictions:
            assert not (cache / folder).is_symlink()
            assert not (cache / folder / 'earlier').exists()
            assert (shared / folder / 'earlier').read_text() == 'unchanged'
        assert not (cache / 'result_db').is_symlink()
        calls.append(('run', b))
        _store(cache, ds, f, m, b, current)
        return dict(check.full_budget.inspect_store(ds, f, m, b, current, cache), seconds=3.5)

    monkeypatch.setattr(check.pruned_winners, 'load', load)
    # The real pre-fit input file and report are exercised in test_papers_budget_ledger.
    monkeypatch.setattr(check.pruned_winners, 'bound_inputs', lambda *args: None)
    monkeypatch.setattr(check.full_budget, 'run_one', run)
    # main normally runs in its own process.
    monkeypatch.setattr(os, 'environ', dict(os.environ))
    path = check.P.result_file(tmp_path, check.P.FULL_CHECK_STEP, task, unit)
    return args, argv, path, source, calls


def test_planning_only_reads_index_and_separates_sources(comparison):
    args, _, path, source, calls = comparison
    assert check.hold(*args) is None
    env = check.environment(*args)
    cache = Path(env['KIRBY_CACHE_DIR'])
    assert not cache.exists() and not path.exists()
    assert cache.parent == args[0] / 'cache_full_check' / args[2] / 'f1'
    assert env['KIRBY_TUNE'] == '0' and env['KIRBY_SEARCH_PRUNING'] == 'none'
    assert not env['KIRBY_REDUCED_SEARCH'] and not env['KIRBY_SEARCH_BUDGETS']
    source['input_record']['train_sha256'] = '9' * 64
    second = check.environment(*args)['KIRBY_CACHE_DIR']
    assert second != str(cache)
    source['source_sha256'] = 'b' * 64
    assert check.environment(*args)['KIRBY_CACHE_DIR'] != second
    assert set(calls) == {('load', False)}
    source.pop('input_record')
    assert 'input record' in check.hold(*args)


def test_compare_exact_ties_recheck_without_new_fits(comparison):
    args, argv, path, source, calls = comparison
    assert check.main(argv) == 0
    data = json.loads(path.read_text())
    assert data['result_status'] == 'ok' and data['timestamp']
    assert data['budget'] == 50 and data['top_budgets'] == [50, 100]
    assert data['overlap'] and len(data['full_winners']) == 2
    assert data['full_gain'] == .25 and data['source'] == source
    assert data['full_minus_pruned'] == data['full_score'] - data['pruned_score']
    assert data['seconds'] == 3.5
    before = path.stat().st_mtime_ns
    check.validate(*args, data)
    assert check.main(argv) == 0
    assert path.stat().st_mtime_ns == before and calls.count(('run', 50)) == 1
    assert ('load', False) not in calls
    for key, wrong in [('overlap', False), ('metric', 'other'), ('seconds', float('nan')),
                       ('top_budgets', [50]), ('budget', 100), ('full_score', 0),
                       ('result_status', 'skipped'), ('full_winners', [])]:
        with pytest.raises(ValueError):
            check.validate(*args, dict(data, **{key: wrong}))
    source['source_sha256'] = 'd' * 64
    with pytest.raises(ValueError, match='changed pruned'):
        check.validate(*args, data)


def test_no_comparison_before_fold_finishes(comparison):
    args, argv, path, _, calls = comparison
    state = args[0] / 'ledger.json'
    state.write_text(state.read_text().replace('"ok"', '"skipped"'))
    with pytest.raises(ValueError, match='completed standard pruned'):
        check.main(argv)
    assert not path.exists() and not calls


def test_no_writes_through_linked_cache(comparison):
    args, argv, path, _, _ = comparison
    (args[0] / 'cache_full_check').symlink_to(args[0] / 'shared')
    assert 'Linked' in check.hold(*args)
    with pytest.raises(ValueError, match='Linked'):
        check.main(argv)
    assert not path.exists()


def test_changed_source_during_execution_does_not_publish(comparison, monkeypatch):
    _, argv, path, source, _ = comparison
    run = check.full_budget.run_one

    def change(*args):
        result = run(*args)
        source['source_sha256'] = 'c' * 64
        return result

    monkeypatch.setattr(check.full_budget, 'run_one', change)
    with pytest.raises(ValueError, match='changed pruned'):
        check.main(argv)
    assert not path.exists()


def test_mounted_alias_above_run_is_allowed(comparison):
    args, argv, path, _, _ = comparison
    root = args[0]
    alias = root / 'mount'
    alias.symlink_to(root.parent, target_is_directory=True)
    argv[1] = str(alias / root.name)
    assert check.main(argv) == 0
    data = json.loads(path.read_text())
    assert Path(data['db']).is_relative_to(root.resolve())
    check.validate(*args, data)


def test_linked_output_directory_holds_before_claim(comparison):
    args, argv, path, _, _ = comparison
    path.parent.parent.mkdir()
    path.parent.symlink_to(args[0] / 'shared')
    assert 'Linked' in check.hold(*args)
    with pytest.raises(ValueError, match='Linked'):
        check.main(argv)


def test_stale_result_after_reset_is_held_without_reading_database(comparison, monkeypatch):
    args, argv, path, source, calls = comparison
    check.main(argv)
    calls.clear()
    monkeypatch.setattr(check.full_budget, 'inspect_store', lambda *a: pytest.fail('database read'))
    assert check.hold(*args) is None
    result = json.loads(path.read_text())
    for key in ('seconds', 'timestamp', 'full_score', 'scores_sha256'):
        path.write_text(json.dumps({k: v for k, v in result.items() if k != key}))
        assert 'Stale' in check.hold(*args)
    for key, other in [('prediction_task', 'other'), ('model', 'other'), ('fold', 2),
                       ('budget', 100), ('unit', 'other'), ('full_score', .99), ('seconds', 7)]:
        path.write_text(json.dumps(dict(result, **{key: other})))
        assert 'Stale' in check.hold(*args)
    path.write_text(json.dumps(result))
    source['source_sha256'] = 'f' * 64
    assert 'Stale' in check.hold(*args)
    assert set(calls) == {('load', False)}


def test_previous_report_requires_sync_and_still_verifies(comparison):
    args, argv, path, _, _ = comparison
    check.main(argv)
    result = json.loads(path.read_text())
    del result['report_sha256']
    path.write_text(json.dumps(result))
    assert 'without --no-sync' in check.hold(*args)
    check.validate(*args, result)
    with pytest.raises(ValueError, match='disagrees'):
        check.validate(*args, dict(result, full_score=.875))


@pytest.mark.parametrize('change', ["DELETE FROM results WHERE rowid=3",
                                    "UPDATE results SET fold_scores_json='[0.625,0.625,0.625,0.625]',"
                                    "score_mean=0.625 WHERE rowid=3"])
def test_missing_or_changed_nonwinning_scores_invalidate_report(comparison, change):
    from contextlib import closing
    import sqlite3

    args, argv, path, _, _ = comparison
    check.main(argv)
    report = json.loads(path.read_text())
    with closing(sqlite3.connect(report['db'])) as db:
        db.execute(change)
        db.commit()
    assert 'Stale' in check.hold(*args)
    with pytest.raises(ValueError, match='configurations'):
        check.validate(*args, report)
