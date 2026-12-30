"""Compare saved original Pruned scores across budgets on one training fold at a time."""
from copy import deepcopy
import io
from types import SimpleNamespace

import pytest

from experiments.papers import budget_folds as budgets, master_list


def _source(task, fold, metric, **models):
    choose = min if metric == 'rmse' else max
    results = {}
    for name, values in models.items():
        scores = dict.fromkeys(budgets.BUDGETS, 2.0 if metric == 'rmse' else -0.5)
        scores.update(values)
        best = choose(scores.values())
        results[name] = dict(budgets={str(b): {'score': v} for b, v in scores.items()},
                             score=best, top_budgets=[b for b, v in scores.items() if v == best])
    return dict(task=task, fold=fold, metric=metric, lower_is_better=metric == 'rmse',
                models=results)


def test_one_fold_one_budget_decision_including_exact_ties(tmp_path, monkeypatch, capsys):
    original = [_source('adme_rlm', 0, 'rmse', svm={1000: 0.5, 2000: 0.45}, dnn={500: 0.48}),
                _source('adme_rlm', 1, 'rmse', svm={1000: 0.4}, dnn={2000: 0.41}),
                _source('ginkgo_titer', 0, 'spearman', rf={500: 0.55, 1000: 0.55, 2000: 0.55}),
                _source('auc_task', 0, 'auc', a={100: 0.8}, b={2000: 0.8}),
                _source('third', 0, 'mcc', a={250: 0.35}, b={500: 0.34}, c={2000: 0.37})]
    monkeypatch.setattr(budgets, '_read', lambda _: iter(original))
    path = tmp_path / 'scores.tsv'
    with path.open('x', newline='') as stream:
        budgets.report(None, stream)
    output = capsys.readouterr().out
    assert '5 verified folds' in output and 'won 2 outright | tied 2 | smaller budget won 1' in output
    assert '1,000 0.5 | 2,000 0.45 | best below 2,000 at 500 | RMSE 0.48' in output
    assert 'RMSE reduction at 2,000 +0.03' in output
    assert 'RMSE reduction at 2,000 -0.01' in output
    tasks = {s['task']: {'models': list(s['models'])} for s in original}
    states = {task: ['verified'] * (2 if task == 'adme_rlm' else 1) for task in tasks}
    outcomes = tmp_path / 'outcomes.tsv'
    outcomes.write_text('task\tfold\tat_2000\tmodel_detail\n'
                        'adme_rlm\t0\twin\tyes\n'
                        'adme_rlm\t1\tsmaller\tyes\n'
                        'ginkgo_titer\t0\ttie\tyes\n'
                        'auc_task\t0\ttie\tyes\n'
                        'third\t0\twin\tyes\n')
    winners = master_list.read_budgets(tasks, (None, states), path, outcome_path=outcomes)
    assert winners['ginkgo_titer', 0] == {'rf': (500, 1000, 2000)}
    assert winners['auc_task', 0] == {'a': (100,), 'b': (2000,)}
    assert winners['third', 0] == {'c': (2000,)}
    assert '2 of 5 verified folds' in master_list.budget_count(winners)
    outcomes.write_text(outcomes.read_text().replace('auc_task\t0\ttie', 'auc_task\t0\twin'))
    with pytest.raises(ValueError, match='auc_task fold 0'):
        master_list.read_budgets(tasks, (None, states), path, outcome_path=outcomes)


@pytest.mark.parametrize('fail', [None, 'scores', 'inputs', 'winners', 'budgets'])
def test_only_completed_original_searches_can_be_counted(tmp_path, monkeypatch, capsys, fail):
    calls = []
    settings = dict(n_outer_folds=5)
    units = {name: {'status': status} for name, status in [
        ('search_f0', 'ok'), ('search_f1', 'failed'), ('search_f2', 'running'),
        ('search_f3', 'pending'), ('search_f4', 'ok'),
        ('search_f1__capped', 'ok'), ('search_f0__uncapped', 'ok')]}
    current = SimpleNamespace(root=tmp_path, settings=lambda _: settings,
                              stage_of=lambda entry, step: entry.get(step),
                              state={'rows': {'adme_rlm': {'kind': 'dataset',
                                                           'search_pruned': {'units': units}},
                                              'outside': {'kind': 'other'}}})
    before = deepcopy(current.state)
    monkeypatch.setattr(budgets.main_augmentation, 'methods',
                        lambda *_: ('none', 'capped', 'uncapped'))

    def check(which, task, fold):
        assert task == 'adme_rlm'
        calls.append((which, fold))
        if fold == 4 and fail == which:
            raise ValueError('Unverified search')

    def scores(config, task, step, key):
        assert config is settings and step == 'search_pruned'
        check('scores', task, int(key.removeprefix('search_f')))

    def inputs(root, config, task, fold, *, method):
        assert config is settings and root == tmp_path and method == 'none'
        check('inputs', task, fold)

    def load(root, config, task, fold, *, method, verify):
        assert root == tmp_path and config is settings and verify and method == 'none'
        check('winners', task, fold)
        source = _source(task, fold, 'rmse', svm={2000: 0.4})
        if fail == 'budgets' and fold == 4:
            del source['models']['svm']['budgets']['1000']
        return source

    monkeypatch.setattr(budgets.audit, 'verify_search_scores', scores)
    monkeypatch.setattr(budgets.pruned_winners, 'bound_inputs', inputs)
    monkeypatch.setattr(budgets.pruned_winners, 'load', load)
    detail = io.StringIO()
    if fail:
        with pytest.raises(ValueError, match='Unverified search|eight requested budgets'):
            budgets.report(current, detail)
        assert not detail.getvalue() and not capsys.readouterr().out
    else:
        budgets.report(current, detail)
        assert calls == [(step, f) for f in (0, 4) for step in ('scores', 'inputs', 'winners')]
        assert len(detail.getvalue().splitlines()) == 3
        assert '2 verified folds' in capsys.readouterr().out
    assert current.state == before


def _timed(tmp_path, monkeypatch, metric='rmse'):
    import sqlite3
    from contextlib import closing

    task = 'herg_ic50'
    source = _source(task, 1, metric, svm={1000: 0.9, 2000: 0.8})
    source['widths'] = dict(a=2000, b=4000)
    path = tmp_path / 'test.db'
    with closing(sqlite3.connect(path)) as db:
        db.execute("""CREATE TABLE results (tier, objective, aug_strategy, rep_subset, tune,
                    model, budget TEXT, allocation_method, importance_method, internal_evaluator,
                    rep_count, score_mean REAL, n_features, time_seconds)""")
        for b in budgets.BUDGETS:
            pick = source['models']['svm']['budgets'][str(b)]
            pick['winners'] = [{}]
            fields = ('general__cond-one_row_per_molecule_mean_label', 'predictive', 'none',
                      'all', '', 'svm', str(b), 'power_2', 'deeplift', 'svm', '')
            # These scores have a different objective, condition or model settings.
            for k, value in enumerate(('general', 'similarity', 'uncapped', 'subset', 'grid')):
                excluded = (*fields[:k], value, *fields[k + 1:], -2, b, 500)
                db.execute('INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', excluded)
            prefix = 'INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)'
            db.execute(prefix, (*fields, pick['score'], b - 2, b / 100))
            if b in (1000, 2000):
                pick['winners'].append({})
                db.execute(prefix, (*fields[:-1], '2', pick['score'], b - 9, None if b == 1000 else 5))
                # Pruning left a different third setting at each budget.
                db.execute(prefix, (*fields[:-1], str(b // 100), 1 if metric == 'rmse' else 0, b, 80))
        db.commit()
    unit = dict(status='ok', seconds=185)
    task_info = dict(kind='dataset', search_pruned=dict(units=dict(search_f1=unit)))
    current = SimpleNamespace(root=tmp_path, settings=lambda _: dict(n_outer_folds=5),
                              stage_of=lambda entry, step: entry.get(step),
                              state={'rows': {task: task_info}})
    monkeypatch.setattr(budgets.main_augmentation, 'methods', lambda *_: ('none',))
    monkeypatch.setattr(budgets.audit, 'verify_search_scores', lambda *_: None)
    monkeypatch.setattr(budgets.pruned_winners, 'bound_inputs', lambda *a, **k: None)
    monkeypatch.setattr(budgets.pruned_winners, 'load', lambda *a, **k: source)
    monkeypatch.setattr(budgets.pruned_winners, '_database', lambda *_: path)
    return current, source, path


@pytest.mark.parametrize('metric,wins', [('rmse', 1), ('spearman', 0)])
def test_paired_costs_use_same_settings_and_measured_seconds(tmp_path, monkeypatch, capsys, metric, wins):
    import csv
    current, source, path = _timed(tmp_path, monkeypatch, metric)
    before = path.read_bytes()
    summary, timed = io.StringIO(), io.StringIO()
    budgets.report(current, summary, timings=timed)
    assert path.read_bytes() == before
    assert len(summary.getvalue().splitlines()) == 2
    records = list(csv.DictReader(io.StringIO(timed.getvalue()), delimiter='\t'))
    assert [int(r['budget']) for r in records] == list(budgets.BUDGETS)
    assert records[0]['previous_budget'] == records[0]['previous_seconds'] == ''
    assert records[-2]['scored'] == '3' and records[-2]['timed'] == '2'
    assert float(records[-2]['measured_seconds']) == 90
    last = records[-1]
    assert last['task'] == 'herg_ic50' and last['fold'] == '1' and last['model'] == 'svm'
    assert last['common_settings'] == '2' and last['timed_pairs'] == '1'
    assert last['previous_budget'] == '1000' and last['wider_pairs'] == '1'
    assert float(last['previous_seconds']) == 10 and float(last['current_seconds']) == 20
    assert last['min_features'] == '1991' and last['max_features'] == '1998'
    assert last['tied_settings'] == '2' and last['available_features'] == '6000'
    assert float(last['median_seconds']) == 20 and float(last['measured_seconds']) == 105
    assert float(last['latest_attempt_seconds']) == 185
    out = capsys.readouterr().out
    assert f'2,000 best {wins}/1, tied 0' in out
    assert '1/2 pairs timed | seconds 10.00 to 20.00' in out


@pytest.mark.parametrize('problem', ['journal', 'changed', 'missing', 'different', 'ties'])
def test_no_partial_costs_for_unverified_search(tmp_path, monkeypatch, capsys, problem):
    current, source, path = _timed(tmp_path, monkeypatch)
    if problem == 'journal':
        path.with_name('test.db-wal').write_bytes(b'x')
    elif problem == 'changed':
        stamps = iter((1, 2))
        monkeypatch.setattr(budgets.audit, '_search_stamp', lambda _: next(stamps))
    elif problem == 'missing':
        source['models']['other'] = source['models']['svm']
    elif problem == 'ties':
        source['models']['svm']['budgets']['2000']['winners'].pop()
    else:
        source['models']['svm']['budgets']['1000']['score'] = 0.2
    summary, timed = io.StringIO(), io.StringIO()
    with pytest.raises(ValueError, match='journal|changed|saved score|tied scores'):
        budgets.report(current, summary, timings=timed)
    assert not summary.getvalue() and not timed.getvalue() and not capsys.readouterr().out


def test_unmeasured_times_are_not_zero(tmp_path, monkeypatch, capsys):
    import csv
    current, source, path = _timed(tmp_path, monkeypatch)
    monkeypatch.setattr(budgets, '_seconds', lambda value: None)
    timed = io.StringIO()
    budgets.report(current, io.StringIO(), timings=timed)
    for item in csv.DictReader(io.StringIO(timed.getvalue()), delimiter='\t'):
        assert item['timed_pairs'] == item['timed'] == '0'
        assert item['measured_seconds'] == item['median_seconds'] == ''
        assert item['current_seconds'] == item['previous_seconds'] == ''
    assert '0/2 pairs timed | seconds not measured' in capsys.readouterr().out


@pytest.mark.parametrize('metric,score', [('rmse', '+0.1'), ('spearman', '-0.1')])
def test_compare_matching_times_for_one_unfinished_task(tmp_path, monkeypatch, metric, score):
    current, source, path = _timed(tmp_path, monkeypatch, metric)
    task = source['task']
    current.state['rows']['other'] = dict(kind='dataset', search_pruned=dict(units={'bad': {}}))
    current.state['rows'][task]['search_pruned']['units']['search_f2'] = dict(status='running')
    before = path.read_bytes(), deepcopy(current.state)
    line = budgets.comparison(current, task)
    assert f'{task} | folds 1 | 2,000 won {int(metric == "rmse")}/1, tied 0' in line
    assert f'mean {metric} gain vs smaller {score} vs 1,000 {score}' in line
    assert 'used 1991–1998 | 1/2 pairs timed | seconds 10.00 to 20.00' in line
    assert (path.read_bytes(), current.state) == before
    monkeypatch.setattr(budgets, '_seconds', lambda _: None)
    assert '0/2 pairs timed | seconds not measured' in budgets.comparison(current, task)


def test_best_smaller_budget_can_use_a_different_model_and_tie_on_one_fold(monkeypatch):
    task = 'logd'
    records = [
        _source(task, 1, 'rmse', svm={500: 0.32, 1000: 0.36}, dnn={2000: 0.33}),
        _source(task, 4, 'rmse', svm={1000: 0.32}, dnn={2000: 0.32}),
    ]

    def saved(current, costs, *, only_task):
        assert only_task == task
        for item in records:
            for model in item['models'].values():
                costs.append(dict(budget=2000, fold=item['fold'], score=model['budgets']['2000']['score'],
                                  min_features=1984, max_features=1984, timed_pairs=0, common_settings=2))
            yield item

    monkeypatch.setattr(budgets, '_read', saved)
    line = budgets.comparison(None, task)
    assert 'folds 1,4 | 2,000 won 0/2, tied 1' in line
    assert 'gain vs smaller -0.005 vs 1,000 +0.015 | used 1984 | 0/8 pairs' in line
    records.append(records[0])
    with pytest.raises(ValueError, match='metric and fold'):
        budgets.comparison(None, task)
    records.pop()
    records[0]['models']['svm']['budgets']['1000']['score'] = float('nan')
    with pytest.raises(ValueError, match='score at 1000'):
        budgets.comparison(None, task)


def _save_ledger(current, source):
    import json

    units = dict(search_f0=dict(status='running'), search_f1=dict(status='ok'),
                 search_f1__capped=dict(status='ok'), search_f2=dict(status='failed'))
    data = dict(kind='papers', rows={source['task']: dict(kind='dataset', stages=[
        dict(name='search_pruned', units=units)])})
    path = current.root / 'ledger.json'
    path.write_text(json.dumps(data))
    (current.root / 'RUN_SETTINGS.json').write_text(json.dumps(dict(n_outer_folds=5)))
    return path, data


@pytest.mark.parametrize('change', ['none', 'heartbeat', 'another_fold', 'attempt', 'settings'])
def test_budget_times_detect_changes_that_affect_a_completed_fold(tmp_path, monkeypatch, change):
    import json
    from experiments.papers import preview_c33

    current, source, _ = _timed(tmp_path, monkeypatch)
    path, data = _save_ledger(current, source)
    monkeypatch.setattr(budgets.main_augmentation, 'methods', lambda *_: ('none', 'capped'))
    compare = budgets.comparison
    task = source['task']

    def read_and_change(*args, **kwargs):
        result = compare(*args, **kwargs)
        units = data['rows'][task]['stages'][0]['units']
        if change == 'settings':
            (tmp_path / 'RUN_SETTINGS.json').write_text('{}')
        if change == 'another_fold':
            units['search_f2']['status'] = 'ok'
        if change == 'attempt':
            units['search_f1']['attempts'] = 2
        if change == 'heartbeat':
            units['search_f0']['heartbeat'] = 100
        if change != 'none':
            path.write_text(json.dumps(data))
        return result

    monkeypatch.setattr(budgets, 'comparison', read_and_change)
    if change in ('none', 'heartbeat'):
        assert '2,000 won 1/1' in preview_c33._original_times(tmp_path, task)
        assert json.loads(path.read_text()) == data
    else:
        with pytest.raises(ValueError, match='changed during the check'):
            preview_c33._original_times(tmp_path, task)


def test_budget_times_no_results_or_invalid_task(tmp_path, monkeypatch):
    from experiments.papers import preview_c33
    import json

    current, source, _ = _timed(tmp_path, monkeypatch)
    path, data = _save_ledger(current, source)
    units = data['rows'][source['task']]['stages'][0]['units']
    units['search_f1']['status'] = 'pending'
    units['search_f1__capped']['status'] = 'failed'
    path.write_text(json.dumps(data))
    assert preview_c33._original_times(tmp_path, source['task']) is None
    with pytest.raises(ValueError, match='prediction task'):
        preview_c33._original_times(tmp_path, 'not_a_task')


def test_all_budget_times_report_other_tasks_after_one_verification_error(tmp_path, monkeypatch, capsys):
    from experiments.papers import preview_c33, plan
    from slurm_scripts import papers_first_checks

    calls = []

    def times(root, name):
        calls.append(name)
        if name == 'adme_rlm':
            raise ValueError('No matching scores')
        if name == 'logd':
            return 'logd | 2,000 won'
        return None

    monkeypatch.setattr(preview_c33, '_original_times', times)
    monkeypatch.setattr(papers_first_checks, '_check_session', lambda **kwargs: None)
    monkeypatch.setattr(preview_c33, 'preview', lambda *_: pytest.fail('no C33 dependency on this report'))
    args = ['--run', str(tmp_path), '--budget-times']
    assert preview_c33.main([*args, '--all']) == 1
    out, err = capsys.readouterr()
    assert calls == list(plan.PAPER2_DATASETS) and len(calls) == 39
    assert 'tasks with results 1 | without a completed fold 37 | could not verify 1' in out
    assert 'logd | 2,000 won' in out and 'No matching scores' in err
    calls.clear()
    assert preview_c33.main([*args, '--task', 'logd', 'logd']) == 0
    assert calls == ['logd'] and not list(tmp_path.iterdir())
