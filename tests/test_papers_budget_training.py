"""Exercise the early C33 request with isolated ledgers and synthetic Pruned scores."""
from copy import deepcopy
import importlib
import json

import pytest

from _papers_search_fixture import write_scores, write_views
from experiments import reduction_record
from experiments.papers import (budget_schedule as schedule, budget_training as training,
                                early_experiments, ledger, paper2,
                                plan, reduced_nested, worker)


TASK = 'abagym_EGFR'
OTHER = 'herg_ki'


def choice(task):
    return dict(settings_from='training_fold', folds=paper2.comparison_folds(task, 'c33', 5),
                c33_augmentation=['none'])


@pytest.fixture
def current(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    run = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(run.root / 'cache', None)
    settings['open']['search_pruned'] = True
    settings['experiments_search'] = 'pruned'
    tasks = [TASK, OTHER, 'logd']
    run.init({k: plan.build_row(k, settings=settings) for k in tasks}, settings, pointer=False)
    for task in tasks:
        write_views(settings, task)
    with run.locked():
        for task in tasks:
            step = run.stage_of(run.row(task), 'reps')
            step['units']['reps']['status'] = 'ok'
            run.close_stage_if_done(task, step)
    return run


def install_for_test(run, settings):
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    run.load()
    run.settings()


def test_only_one_task_can_offer_c33_and_only_after_pruned(current, monkeypatch):
    path = current.root / ledger.SETTINGS_NAME
    before = [p.read_bytes() for p in (path, current.path)]
    earlier = current.settings()
    proposed = schedule.proposal(current, choices={TASK: choice(TASK)})
    assert proposed == dict(earlier, **{schedule.FIELD: {TASK: choice(TASK)}})
    assert [p.read_bytes() for p in (path, current.path)] == before
    assert not schedule.allowed(earlier, 'paper2', TASK)
    assert schedule.allowed(proposed, 'paper2', TASK) == ('c33',)
    assert not schedule.allowed(proposed, 'paper2', OTHER)
    assert not schedule.allowed(proposed, 'paper3', TASK)
    assert not proposed['open']['paper2'] and not proposed['open']['paper3']
    install_for_test(current, proposed)
    row = current.row(TASK)
    paper = current.stage_of(row, 'paper2')
    assert current.runnable_units(row, paper) == []
    with pytest.raises(ValueError, match='outside'):
        worker.command_for(OTHER, current.row(OTHER), 'paper2', 'c33', current.root)
    with pytest.raises(ValueError, match='outside'):
        worker.command_for(TASK, row, 'paper2', 'c02', current.root)
    for i in range(5):
        write_scores(current.root, TASK, 'pruned', i, winners=True)
        with current.locked():
            step = current.stage_of(current.row(TASK), 'search_pruned')
            step['units'][f'search_f{i}']['status'] = 'ok'
            current.close_stage_if_done(TASK, step)
        row = current.row(TASK)
        paper = current.stage_of(row, 'paper2')
        assert current.runnable_units(row, paper) == (['c33'] if i == 4 else [])
    assert not current.runnable_units(current.row(OTHER), current.stage_of(current.row(OTHER), 'paper2'))
    _, env, _ = worker.prepared_command(TASK, row, 'paper2', 'c33', current.root)
    request = json.loads(env['KIRBY_REDUCED_SEARCH'])
    assert request[training.FIELD] == dict(task=TASK, folds=list(range(5)))
    assert request['datasets'] == [TASK]
    assert env['KIRBY_SEARCH_PRUNING'] == 'none'
    for name in ('KIRBY_PAPERS_RUN', 'KIRBY_REDUCED_SEARCH'):
        monkeypatch.setenv(name, env[name])
    original = reduction_record.standard_grid(TASK)
    grid = dict(original, budgets=[*original['budgets'], 4000, 8000])
    result = reduced_nested.apply(grid, TASK, 'c33', outer_count=5)
    assert len(result[training.FIELD]) == 5
    assert grid['budgets'] == [*original['budgets'], 4000, 8000]
    assert grid['models'] == original['models']
    settings = grid['inner_settings_by_fold']
    assert len({s['cache_namespace'] for s in settings}) == 5
    assert settings[0]['importance_methods'] != settings[1]['importance_methods']
    assert result['reduced_search_id'] == request['records'][TASK]
    with pytest.raises(ValueError, match='C33'):
        reduced_nested.apply({}, TASK, 'c23')
    assert schedule.hold(current, row, 'paper2', 'c02')
    assert schedule.hold(current, row, 'paper3', 's02')
    assert not schedule.hold(current, row, 'paper2', 'c04')
    assert not schedule.hold(current, row, 'paper3', 's01')
    assert not schedule.hold(current, row, 'paper2', 'c33')


def test_earlier_permissions_and_attempts_are_preserved(current):
    earlier = current.settings()
    earlier[early_experiments.FIELD] = {'paper2': ['c04'], 'paper3': ['s01']}
    install_for_test(current, earlier)
    proposed = schedule.proposal(current, choices={TASK: choice(TASK)})
    assert schedule.allowed(proposed, 'paper2', TASK) == ('c04', 'c33')
    assert schedule.allowed(proposed, 'paper2', OTHER) == ('c04',)
    assert schedule.allowed(proposed, 'paper3', TASK) == ('s01',)
    step = current.stage_of(current.row(TASK), 'paper2')
    step['units']['c02']['attempts'] = 1
    with pytest.raises(ValueError, match='earlier attempts'):
        schedule.proposal(current, choices={TASK: choice(TASK)})
    assert current.settings(False) == earlier


@pytest.mark.parametrize('entry', [None, {}, dict(settings_from='shared'),
                                   dict(choice(TASK), folds=[0, 1, 2]),
                                   dict(choice(TASK), folds=[False, 1, 2, 3, 4]),
                                   dict(choice(TASK), c33_augmentation=['capped'])])
def test_incomplete_or_unsupported_decisions_do_not_open_an_experiment(current, entry):
    with pytest.raises(ValueError, match='C33'):
        schedule.proposal(current, choices={TASK: entry})


def test_a_missing_c33_fold_cannot_choose_a_smaller_budget_silently(current):
    task = 'logd'
    cfg = schedule.proposal(current, choices={task: choice(task)})
    install_for_test(current, cfg)
    row = current.row(task)
    current.stage_of(row, 'paper2')['units']['c33']['status'] = 'ok'
    assert 'folds [3, 4]' in schedule.hold(current, row, 'paper2', 'c02')
    assert 'folds [3, 4]' in schedule.hold(current, row, 'paper3', 's02')
    assert not schedule.hold(current, row, 'paper3', 's01')


@pytest.mark.parametrize('problem', ['count', 'cache', 'new', 'empty', 'budget', 'model',
                                     'boolean', 'reordered', 'duplicate', 'extra', 'namespace'])
def test_only_search_methods_may_change_by_training_fold(problem):
    engine = importlib.import_module('kirby.find_best_hybrid')
    axes = dict(importance_methods=['a', 'b'], allocation_methods=['c'],
                internal_evaluators=['d'], rep_counts=[1, 2, None])
    grid = dict(axes, models=['svm'], budgets=[100, 8000])
    sets = [dict(axes, cache_namespace=f'training_{fold}') for fold in range(2)]
    first = sets[0]
    first['importance_methods'] = ['a']
    before = deepcopy(sets)
    assert engine._inner_settings_by_fold(sets, grid, 2) == before
    if problem == 'count':
        sets.pop()
    elif problem == 'cache':
        grid['cache_namespace'] = 'shared'
    else:
        key, value = {
            'new': ('importance_methods', ['x']), 'empty': ('internal_evaluators', []),
            'budget': ('budgets', [100]), 'model': ('models', ['svm']),
            'boolean': ('rep_counts', [True]), 'reordered': ('rep_counts', [2, 1]),
            'duplicate': ('rep_counts', [1, 1]), 'extra': ('metric', 'auc'),
            'namespace': ('cache_namespace', '../other')}[problem]
        first[key] = value
    with pytest.raises(ValueError):
        engine._inner_settings_by_fold(sets, grid, 2)


def test_task_preview_checks_training_folds_without_changing_the_run(current, capsys):
    from experiments.papers import preview_c33

    def files():
        return {p: (p.stat().st_size, p.stat().st_mtime_ns)
                for p in current.root.rglob('*') if p.is_file()}

    args = ['--run', str(current.root), '--task', TASK, 'logd']
    before = files()
    assert preview_c33.main(args) == 0
    output = capsys.readouterr().out
    assert '0/5 recorded' in output and 'C33 waiting' in output
    assert 'C33 folds 3, 4' in output and 'C33 could start' not in output
    assert files() == before
    for i in range(5):
        write_scores(current.root, TASK, 'pruned', i, winners=True)
    with current.locked():
        step = current.stage_of(current.row(TASK), 'search_pruned')
        for work in step['units'].values():
            work['status'] = 'ok'
        current.close_stage_if_done(TASK, step)
    before = files()
    assert preview_c33.main(args) == 0
    output = capsys.readouterr().out
    assert 'C33 could start | 10 configurations per budget across 5 folds' in output
    assert 'in fold order 2, 2, 2, 2, 2' in output
    assert files() == before
    assert schedule.FIELD not in current.settings()
    assert preview_c33.main([*args[:-1], 'unregistered']) == 1
    assert 'unregistered | Cannot check C33' in capsys.readouterr().err
    assert files() == before


def test_preview_refuses_a_changed_plan(current, monkeypatch):
    from experiments.papers import preview_c33

    def change(*args):
        path = current.root / ledger.SETTINGS_NAME
        path.write_text(path.read_text() + '\n')
        return 'changed'

    monkeypatch.setattr(preview_c33._Preview, 'step_hold', change)
    with pytest.raises(ValueError, match='changed during'):
        preview_c33.preview(current.root, TASK)


def test_two_workers_share_the_ledger_but_only_one_can_start_c33(current, monkeypatch):
    # A second worker can inspect the same task between claim() and start_unit().
    # Both must select their work again under the lock.
    settings = schedule.proposal(current, choices={TASK: choice(TASK)})
    install_for_test(current, settings)
    worker2 = ledger.PapersLedger(current.root)
    current.worker_device = worker2.worker_device = 'cpu'
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda job, heartbeat=None: True)
    scope = dict(dataset=TASK, stage_name='paper2', only_unit='c33', mem_gb=64)
    for fold in range(5):
        with current.locked():
            assert current.claim('first', 'local', **scope) is None
        write_scores(current.root, TASK, 'pruned', fold, winners=True)
        with current.locked():
            step = current.stage_of(current.row(TASK), 'search_pruned')
            step['units'][f'search_f{fold}']['status'] = 'ok'
            current.close_stage_if_done(TASK, step)
    for run, job in ((current, 'first'), (worker2, 'second')):
        with run.locked():
            assert run.claim(job, 'local', **scope) == TASK
    with current.locked():
        paper, units = current.work_stage(current.row(TASK), 64, 'paper2', 'c33')
        assert units == ['c33']
        assert current.start_unit(TASK, paper['name'], units[0], 'first', 'local')
    with worker2.locked():
        assert worker2.claim('second', 'local', **scope) is None
        paper, units = worker2.work_stage(worker2.row(TASK), 64, 'paper2', 'c33')
        assert not units
        assert not worker2.start_unit(TASK, 'paper2', 'c33', 'second', 'local')
        assert paper['units']['c33']['attempts'] == 1
        assert paper['units']['c33']['job'] == 'first'
        assert worker2.claim('second', 'local', dataset=OTHER, stage_name='search_pruned',
                             only_unit='search_f0', mem_gb=64) == OTHER


@pytest.mark.parametrize('with_earlier', [False, True])
def test_queue_and_master_list_name_the_selected_task(current, capsys, with_earlier):
    from experiments.papers import master_run
    from slurm_scripts import queue_ledgers as queue

    settings = schedule.proposal(current, choices={TASK: choice(TASK)})
    if with_earlier:
        settings['early_experiments'] = {'paper2': ['c04'], 'paper3': ['s01']}
    install_for_test(current, settings)
    saved = [file.read_bytes() for file in (current.path, current.root / ledger.SETTINGS_NAME)]
    assert 'paper2' not in queue.closed_steps(current.root)
    assert queue.estimate_group('paper2', settings) == 'partly open'
    assert queue.estimate_group('paper3', settings) == ('partly open' if with_earlier else 'closed')
    assert queue.estimate_group('paper3_noise_rest', settings) == 'closed'
    label = f'c33 on {TASK} (folds 0, 1, 2, 3, 4)'
    queue.print_closed(current.root)
    report = capsys.readouterr().out
    assert label in report and OTHER not in report
    assert ('c04' in report) is with_earlier
    assert ('s01' in report) is with_earlier
    queue.main(['estimate', '--run', str(current.root)])
    estimate = capsys.readouterr().out
    assert label in estimate and 'Partly open totals include all pending' in estimate
    assert any('partly open' in line and 'paper2' in line for line in estimate.splitlines())
    tasks = {name: dict(c33_folds=len(choice(name)['folds']), donors=[], models=['svm'],
                        pretraining='no', paper2=['c33'], paper3=[], comparisons=[])
             for name in current.state['rows']}
    lines = list(master_run.compare(tasks, current.state, settings))
    switches = next(line for line in lines if line.startswith('Open switches'))
    assert f'paper2 {label}' in switches and 'individually none' not in switches
    assert ('paper2 c04' in switches) is with_earlier
    assert not any(OTHER in line for line in lines if label in line)
    broad = early_experiments.update(settings, 'paper2', None, {})
    assert queue.estimate_group('paper2', broad) == 'open'
    assert f'Before prediction | {label}' in list(master_run.compare(tasks, current.state, broad))
    tasks[TASK]['c33_folds'] = 3
    with pytest.raises(ValueError, match='planned folds'):
        list(master_run.compare(tasks, current.state, settings))
    assert saved == [file.read_bytes() for file in (current.path, current.root / ledger.SETTINGS_NAME)]
