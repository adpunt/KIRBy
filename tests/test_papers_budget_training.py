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


def test_live_budget_times_check_current_saved_scores_without_waiting_for_all_folds(current, capsys):
    from experiments.papers import preview_c33

    write_scores(current.root, TASK, 'pruned', 3, winners=True, n_features=7, time_seconds=0.25)
    with current.locked():
        stage = current.stage_of(current.row(TASK), 'search_pruned')
        stage['units']['search_f3']['status'] = 'ok'
        stage['units']['search_f4']['status'] = 'running'

    def snapshot():
        return {p: (p.stat().st_size, p.stat().st_mtime_ns)
                for p in current.root.rglob('*') if p.is_file()}

    before = snapshot()
    args = ['--run', str(current.root), '--budget-times', '--task', TASK, OTHER]
    assert preview_c33.main(args) == 0
    out, err = capsys.readouterr()
    assert 'folds 3 | 2,000 won 0/1, tied 1' in out
    assert 'gain vs smaller +0 vs 1,000 +0 | used 7' in out
    # Two models and two allocations per model were retained at each budget.
    assert '4/4 pairs timed | seconds 1.00 to 1.00' in out
    assert 'Waiting | ' + OTHER in out
    assert snapshot() == before and schedule.FIELD not in current.settings()


def test_preview_refuses_a_changed_plan(current, monkeypatch):
    from experiments.papers import preview_c33

    def change(*args):
        path = current.root / ledger.SETTINGS_NAME
        path.write_text(path.read_text() + '\n')
        return 'changed'

    monkeypatch.setattr(preview_c33._Preview, 'step_hold', change)
    with pytest.raises(ValueError, match='changed during'):
        preview_c33.preview(current.root, TASK)


@pytest.mark.parametrize('hours', [4, 48])
def test_general_cpu_workers_take_c33_alongside_other_pruned_searches(current, monkeypatch, hours):
    settings = schedule.proposal(current, choices={TASK: choice(TASK)})
    install_for_test(current, settings)
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda job, heartbeat=None: True)
    for fold in range(5):
        write_scores(current.root, TASK, 'pruned', fold, winners=True)
    with current.locked():
        stage = current.stage_of(current.row(TASK), 'search_pruned')
        for work in stage['units'].values():
            work.update(status='ok', attempts=1)
        current.close_stage_if_done(TASK, stage)
    # With no matching timings a worker still needs the setup allowance.
    from experiments.papers.worker_queue import SETUP_SECONDS

    ending = ledger.PapersLedger(current.root)
    ending.worker_device = 'cpu'
    ending.set_remaining_wall(SETUP_SECONDS - 1)
    with ending.locked():
        assert ending.claim('ending', 'local', mem_gb=64) is None
    claims = {}
    for job in ('first', 'second', 'third'):
        run = ledger.PapersLedger(current.root)
        run.worker_device = 'cpu'
        run.set_remaining_wall(hours * 3600)
        with run.locked():
            # The general queue supplies no name, experiment or specific fold.
            name = run.claim(job, 'local', mem_gb=64)
            assert name and name not in claims
            step, choices = run.work_stage(run.row(name), 64)
            assert run.start_unit(name, step['name'], choices[0], job, 'local')
            claims[name] = step['name'], choices[0]
    assert claims == {TASK: ('paper2', 'c33'), OTHER: ('search_pruned', 'search_f0'),
                      'logd': ('search_pruned', 'search_f0')}
    with current.locked():
        assert current.stage_of(current.row(TASK), 'paper2')['units']['c33']['attempts'] == 1
        assert current.settings() == settings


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


def test_preview_counts_larger_requests_from_matching_attempts_only(current, capsys):
    from experiments.orchestrate import runner
    from experiments.papers import preview_c33, pruned_winners, search_inputs

    root, settings = current.root, current.settings()
    for i in range(5):
        write_scores(root, TASK, 'pruned', i, winners=True, time_seconds=1. + i)
        record = pruned_winners.load(root, settings, TASK, i, method='none')['input_record']
        log = runner.log_path(root, TASK, 'search_pruned', f'search_f{i}')
        log.parent.mkdir(exist_ok=True)
        heading = f'{TASK}: per-fold searches, fold {i} of 5 '
        # Five validation sets of 1,221 leave 4,884 for training. The size of
        # the older attempt and library output after the summary must not matter.
        log.write_text(f'{heading}(train 9999, held out 1, 1 representations)\n'
                       '=== 2026-12-29 01:02:03 command\n'
                       + search_inputs.PREFIX + ' ' * 4096 + json.dumps(record) + '\n'
                       + heading + f"(train 4884, held out 1221, {len(record['widths'])} representations)\n"
                       + 'library output\n' * 5000)
    with current.locked():
        step = current.stage_of(current.row(TASK), 'search_pruned')
        for work in step['units'].values():
            work['status'] = 'ok'
        current.close_stage_if_done(TASK, step)
    before = [p.read_bytes() for p in (current.path, root / ledger.SETTINGS_NAME, log)]
    assert preview_c33.main(['--run', str(root), '--task', TASK]) == 0
    report = capsys.readouterr().out
    assert '4,884 samples' in report
    assert '2,442, 3,663, 4,000, 4,884, 6,105, 7,326, 8,000, 9,768' in report
    assert '16 budgets | 160 possible configurations including 80 above 2,000' in report
    assert '10 of 10 C33 settings scored at both budgets | 10 pairs timed | 30.00 s to 30.00 s' in report
    assert before == [p.read_bytes() for p in (current.path, root / ledger.SETTINGS_NAME, log)]

    with log.open('a') as stream:
        stream.write('partial=== 2026-12-29 03:45:12 incomplete command\n')
    lines = preview_c33.preview(root, TASK)
    assert any('missing matching Pruned log for folds 4' in s for s in lines)
    assert not any('4,884' in s or '160 possible' in s for s in lines)
    log.write_bytes(before[-1].replace(b'"fold": 4', b'"fold": 1'))
    with pytest.raises(ValueError, match='logged counts and Pruned inputs'):
        preview_c33.preview(root, TASK)


def test_preview_allows_5000_when_the_training_count_generates_it():
    from experiments.papers import preview_c33

    widths = [{'v': 7200}] * 3
    estimates = list(preview_c33._requests([(5000, 1250)] * 3, widths, [2] * 3, 3))
    assert '4,000, 5,000, 6,250, 8,000' in estimates[0]
    assert 'larger requests at or above available features 1' in estimates[1]
    with pytest.raises(ValueError, match='sample counts'):
        list(preview_c33._requests([(5000, 1250), (4999, 1250)], widths[:2], [2, 2], 2))
    estimates = list(preview_c33._requests([(5000, 1250)] * 3, widths[:2] + [{'v': 7400}], [2] * 3, 3))
    assert 'feature counts vary' in estimates[0] and len(estimates) == 1


def test_c33_requests_are_exact_when_fixed_views_already_cover_all_sample_budgets():
    from experiments.papers import preview_c33

    widths = [dict(v=7600, graph_kernel=w) for w in (280, 440, 120, 500, 220)]
    sizes = [(1120, 280)] * 5
    lines = list(preview_c33._requests(sizes, widths, [3] * 5, 3))
    assert '7,720 to 8,040 features after fitting' in lines[0]
    assert '2,240, 4,000, 8,000' in lines[0]
    assert 'by fold 1, 0, 1' in lines[1]
    assert 'same feature requests' in lines[-1]
    # Training widths alone cannot establish the original width C33 uses.
    narrow = [dict(v=1800, graph_kernel=w) for w in (180, 80, 40, 100, 42)]
    unknown = list(preview_c33._requests(sizes, narrow, [2] * 5, 5))
    assert len(unknown) == 1 and 'original feature count for 2,240' in unknown[0]
    changed = widths[:-1] + [dict(v=7550, graph_kernel=270)]
    assert 'fixed view' in list(preview_c33._requests(sizes, changed, [3] * 5, 3))[-1]


def test_preview_does_not_pair_times_from_different_folds_or_models():
    from experiments.papers import preview_c33

    def saved(fold, model, budget, seconds):
        return dict(identity=dict(fold=fold, model=model), budget=budget, time_seconds=seconds)
    entries = [saved(0, 'dnn', 1000, 1), saved(1, 'dnn', 2000, 7), saved(0, 'svm', 2000, 2),
               saved(2, 'dnn', 1000, 6), saved(2, 'dnn', 2000, None)]
    report = preview_c33._timing(entries, 4)
    assert '1 of 4 C33 settings scored at both budgets | 0 pairs timed | time unavailable' in report


def test_optional_folds_report_separate_timings_and_no_unmeasured_cost():
    from experiments.papers import preview_c33

    entries = [dict(identity=dict(fold=fold, model='svm'), budget=budget, time_seconds=seconds)
               for fold, seconds in enumerate((1, 2, 3, 4, 5)) for budget in (1000, 2000)]
    lines = list(preview_c33._times(entries, [1, 1, 1, 1, 1], 3))
    assert len(lines) == 2 and '3 of 3' in lines[0] and '6.00 s to 6.00 s' in lines[0]
    assert 'folds 3 and 4' in lines[1] and '2 of 2' in lines[1] and '9.00 s to 9.00 s' in lines[1]
    assert list(preview_c33._times(entries, [1] * 5, 5)) == [preview_c33._timing(entries, 5)]


def test_review_all_names_checks_each_task_once_and_keeps_failures_visible(current, capsys, monkeypatch):
    from experiments.papers import preview_c33
    from slurm_scripts import papers_first_checks

    ready, waiting, broken = 'abagym_EGFR', 'logd', 'not_available'
    seen = []

    def result(root, task):
        assert root == current.root
        seen.append(task)
        if task == broken:
            raise ValueError('different saved labels')
        if task == waiting:
            return [f'{task} | Pruned 0/5 recorded', 'C33 waiting | folds not ready']
        return [f'{task} | C33 could start']

    monkeypatch.setattr(plan, 'PAPER2_DATASETS', [ready, broken, waiting, ready])
    monkeypatch.setattr(preview_c33, 'preview', result)
    args = ['--run', str(current.root), '--all']
    assert preview_c33.main(args) == 1
    assert seen == [ready, broken, waiting]
    out, err = capsys.readouterr()
    assert '3 tasks checked individually | 1 could start | 1 waiting | 1 could not be checked' in out
    assert 'Waiting | logd' in out and out.count('abagym_EGFR') == 1
    assert 'not_available | Cannot check C33 | different saved labels' in err
    seen.clear()
    monkeypatch.setattr(papers_first_checks.socket, 'gethostname', lambda: 'arc-login01')
    assert preview_c33.main(args) == 1
    assert not seen and 'No check started' in capsys.readouterr().err


def test_first_three_folds_can_get_different_extra_budgets_in_a_five_fold_comparison():
    from experiments.papers import preview_c33

    counts = [2, 2, 2, 3, 4]
    views = [{'view': 10000}] * 5
    sizes = [(406, 94), (400, 100), (404, 96), (390, 110), (400, 100)]
    report = list(preview_c33._requests(sizes, views, counts, 3))
    assert '400 samples' in report[0] and '90 possible' in report[1]
    assert '390 samples' in report[2] and '208 possible configurations including 112' in report[2]
    assert 'only with five folds 195, 292, 390, 488, 585, 780' in report[3]
    assert 'only with three folds 200, 300, 400, 600, 800' in report[3]
    sizes[3] = None
    partial = list(preview_c33._requests(sizes, views, counts, 3))
    assert partial[:2] == report[:2]
    assert partial[2] == 'Five-fold option unavailable | missing matching Pruned log for folds 3'
    equal = list(preview_c33._requests([(400, 100)] * 5, views, counts, 3))
    assert 'same feature requests' in equal[-1]
    assert len(list(preview_c33._requests([(400, 100)] * 5, views, counts, 5))) == 2


def _start_args(run, task=TASK):
    return ['c33-start', '--run', str(run.root), '--task', task, '--folds',
            *map(str, choice(task)['folds']), '--settings-from', 'training_fold', '--augmentation', 'none']


def _review_id(capsys):
    return capsys.readouterr().out.split('--apply ')[1].split()[0]


def test_start_by_name_keeps_existing_choices_and_never_changes_work(current, capsys):
    path = current.root / ledger.SETTINGS_NAME
    before = current.settings()
    before['early_experiments'] = {'paper2': ['c04']}
    install_for_test(current, before)
    files = (path, current.path)
    snapshot = [(p.stat().st_mtime_ns, p.read_bytes()) for p in files]
    args = _start_args(current)
    ledger.main(args)
    review = _review_id(capsys)
    assert [(p.stat().st_mtime_ns, p.read_bytes()) for p in files] == snapshot
    with pytest.raises(SystemExit, match='differ'):
        ledger.main(_start_args(current, OTHER) + ['--apply', review])
    assert [(p.stat().st_mtime_ns, p.read_bytes()) for p in files] == snapshot
    # Progress on Pruned between preview and confirmation is expected.
    with current.locked():
        current.stage_of(current.row(TASK), 'search_pruned')['units']['search_f0']['attempts'] += 1
    saved = current.path.read_bytes()
    ledger.main(args + ['--apply', review])
    assert current.settings() == {**before, schedule.FIELD: {TASK: choice(TASK)}}
    assert current.path.read_bytes() == saved
    assert schedule.allowed(current.settings(), 'paper2', TASK) == ('c04', 'c33')
    assert schedule.allowed(current.settings(), 'paper2', OTHER) == ('c04',)
    assert schedule.allowed(current.settings(), 'paper3', TASK) == ()
    stamp = path.stat().st_mtime_ns
    ledger.main(args + ['--apply', review])
    assert path.stat().st_mtime_ns == stamp
    assert 'already selected' in capsys.readouterr().out
    args = _start_args(current, OTHER)
    ledger.main(args)
    ledger.main(args + ['--apply', _review_id(capsys)])
    assert current.settings() == {**before, schedule.FIELD: {TASK: choice(TASK), OTHER: choice(OTHER)}}
    assert current.path.read_bytes() == saved


def test_start_checks_current_settings_attempts_and_missing_folds(current, capsys):
    path = current.root / ledger.SETTINGS_NAME
    before = path.read_bytes()
    ledger.main(_start_args(current, 'logd'))
    assert 'wait for folds 3, 4' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='C33'):
        ledger.main(_start_args(current, 'logd') + ['--folds', '3', '4'])
    with pytest.raises(SystemExit, match='once'):
        ledger.main(_start_args(current) + ['--task', TASK])
    args = _start_args(current)
    ledger.main(args)
    review = _review_id(capsys)
    path.write_bytes(before + b'\n')
    with pytest.raises(SystemExit, match='differ'):
        ledger.main(args + ['--apply', review])
    assert path.read_bytes() == before + b'\n'
    ledger.main(args)
    review = _review_id(capsys)
    with current.locked():
        current.stage_of(current.row(TASK), 'paper2')['units']['c02']['attempts'] = 1
    with pytest.raises(SystemExit, match='earlier attempts'):
        ledger.main(args + ['--apply', review])
    assert path.read_bytes() == before + b'\n'


def test_start_refuses_a_changed_plan_inside_the_worker_lock(current, capsys, monkeypatch):
    from contextlib import contextmanager

    path = current.root / ledger.SETTINGS_NAME
    before = path.read_bytes()
    args = _start_args(current)
    ledger.main(args)
    review = _review_id(capsys)
    locked = ledger.PapersLedger.locked

    @contextmanager
    def competing_worker(run, write):
        assert not write
        with locked(current):
            current.stage_of(current.row(TASK), 'paper2')['units']['c33']['attempts'] = 1
        with locked(run, write=write) as state:
            yield state

    monkeypatch.setattr(ledger.PapersLedger, 'locked', competing_worker)
    with pytest.raises(SystemExit, match='earlier attempts'):
        ledger.main(args + ['--apply', review])
    assert path.read_bytes() == before


@pytest.mark.parametrize('field', ['--task', '--folds', '--settings-from', '--augmentation'])
def test_start_never_supplies_a_scientific_choice(current, field):
    args = _start_args(current)
    first = args.index(field)
    last = next((n for n in range(first + 1, len(args)) if args[n].startswith('--')), len(args))
    with pytest.raises(SystemExit) as stopped:
        ledger.main(args[:first] + args[last:])
    assert stopped.value.code == 2
    assert schedule.FIELD not in current.settings()


def test_explicit_addition_is_bound_to_the_named_review(current, capsys, monkeypatch):
    from experiments.papers import preview_c33

    path = current.root / ledger.SETTINGS_NAME
    before = path.read_bytes()
    state = deepcopy(current.load())
    args = _start_args(current, 'logd')
    ledger.main(args)
    short = _review_id(capsys)
    extended = [*args, '--add-folds', '3', '4']
    with pytest.raises(SystemExit, match='Preview again'):
        ledger.main([*extended, '--apply', short])
    capsys.readouterr()
    ledger.main(extended)
    output = capsys.readouterr().out
    assert 'Add C33 folds 3 and 4' in output and 'smallest training set' in output
    assert path.read_bytes() == before and current.load() == state
    token = output.split('--apply ')[1].split()[0]
    ledger.main([*extended, '--apply', token])
    cfg = current.settings()
    selection = dict(choice('logd'), planned_folds=[0, 1, 2], folds=list(range(5)))
    assert cfg == {**json.loads(before), schedule.FIELD: {'logd': selection}}
    assert current.load() == state
    assert schedule.comparison_folds(cfg, 'herg', 5) == [0, 1, 2]
    assert schedule.comparison_folds(cfg, 'logd', 5) == list(range(5))
    assert schedule.allowed(cfg, 'paper2', OTHER) == ()
    assert 'C33 5/5 folds planned' in preview_c33.preview(current.root, 'logd')[0]
    with pytest.raises(SystemExit, match='Keep existing'):
        ledger.main(args)
    ledger.main(extended)
    assert 'already selected' in capsys.readouterr().out
    assert current.settings() == cfg
    request = schedule.configure({}, cfg, 'logd', 'paper2', 'c33')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(current.root))
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(request))
    monkeypatch.delenv('KIRBY_FIRST_FOLDS', raising=False)
    assert training.outer_folds('logd', list('abcde')) == list('abcde')
    with pytest.raises(ValueError, match='no C33 comparison'):
        training.outer_folds('herg', list('abcde'))
    for invalid in ([0, 1, 2], [False, 1, 2, 3, 4], [0, 1, 2, 4, 3]):
        request[training.FIELD]['folds'] = invalid
        monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(request))
        with pytest.raises(ValueError, match='saved plan'):
            training.outer_folds('logd', list('abcde'))
    monkeypatch.delenv('KIRBY_REDUCED_SEARCH')
    assert training.outer_folds('logd', list('abcde')) == list('abc')


@pytest.mark.parametrize('task,extra', [('logd', ['4', '3']), ('logd', ['3']),
                                         ('logd', ['2', '3', '4']), (TASK, ['3', '4'])])
def test_add_folds_only_completes_a_three_fold_plan(current, task, extra):
    with pytest.raises(SystemExit, match='planned folds'):
        ledger.main([*_start_args(current, task), '--add-folds', *extra])
    assert schedule.FIELD not in current.settings()
