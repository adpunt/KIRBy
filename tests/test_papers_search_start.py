"""Exercise the standard search switches without changing a real run."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from _papers_search_fixture import write_scores, write_views
from experiments import _shared
from experiments.papers import ledger, plan, representation_cache, search_start, worker


def _make(tmp_path, tasks=('logd', 'herg_ki'), name='new'):
    root = tmp_path / name
    shared = tmp_path / 'shared'
    shared.mkdir(exist_ok=True)
    args = ['init', '--no-pointer', '--shared-cache', str(shared), '--run', str(root)]
    if tasks:
        args.extend(['--datasets', *tasks])
    ledger.main(args)
    current = ledger.PapersLedger(root)
    current.load()
    return current


def test_full_counts_one_budget_per_model_and_fold(tmp_path):
    from experiments.papers import enable_augmentation

    current = _make(tmp_path, plan.PAPER2_DATASETS)
    search_start.start(current.root, ['search_pruned'], apply=True)
    current.load()
    assert search_start._full_size(current, current.settings()) == 80400
    settings, *_ = enable_augmentation._proposal(current, ['capped', 'uncapped'], fast_uncapped=True)
    assert search_start._full_size(current, settings) == 206400


def _done(current, tasks):
    with current.locked():
        for task in tasks:
            names = representation_cache.required_views(task)
            if representation_cache.PRIVATE_BUILDERS.keys() & set(names):
                folder = Path(current.settings()['cache_dir']) / 'rep_cache' / task
                for name in names:
                    components = None
                    if name in representation_cache.COMPONENT_VIEWS:
                        components = representation_cache.component_identity(
                            [{'base': 'A'}, {'base': 'B'}], 2)
                    width = {'cgr_morgan': 2048, 'rxnfp': 256}.get(name, 1)
                    _shared._publish_papers_view(folder / f'{name}.npy', np.ones((2, width)),
                                                 ['A', 'B'], extra_inputs=components)
            else:
                write_views(current.settings(), task)
            step = current.stage_of(current.row(task), 'reps')
            step['units']['reps']['status'] = 'ok'
            current.close_stage_if_done(task, step)


def _settings(current, **changes):
    path = current.root / ledger.SETTINGS_NAME
    path.write_text(json.dumps(dict(current.settings(), **changes)))
    return path.read_bytes()


def _isolated_views(run, task):
    _done(run, [task])
    log = run.root / 'logs' / f'{task}__reps__reps.log'
    log.parent.mkdir(exist_ok=True)
    log.write_text(f'{task} 15/15 COMPLETE\n')
    with run.locked():
        run.stage_of(run.row(task), 'reps')['units']['reps']['log'] = str(log)
    return log


def test_isolated_full_uses_only_the_verified_fold_in_an_older_check(tmp_path, capsys):
    from slurm_scripts import papers_smoke

    task = 'herg_ki'
    source = _make(tmp_path, (task,))
    original = (source.path.read_bytes(), (source.root / ledger.SETTINGS_NAME).read_bytes())
    run = ledger.make_worker_smoke(source.root, tmp_path / 'check', [task],
                                   check_searches=['search_pruned'])
    cfg = run.settings()
    cfg['open'].pop(plan.REDUCED_STEP)
    path = run.root / ledger.SETTINGS_NAME
    path.write_text(json.dumps(cfg))
    log = _isolated_views(run, task)
    db = write_scores(run.root, task, 'pruned', 0, winners=True, labels_hash=1)
    with run.locked():
        row = run.row(task)
        row['stages'].remove(run.stage_of(row, plan.REDUCED_STEP))
        main = run.stage_of(row, 'search_pruned')
        main['units']['search_f0'].update(status='ok', attempts=1)
        run.close_stage_if_done(task, main)
    before = (run.path.read_bytes(), path.read_bytes(), db.read_bytes())
    args = ['--run', str(run.root), '--steps', 'full_check', '--isolated']
    log.write_text('interrupted\n')
    with pytest.raises(ValueError, match='Missing representation build summary'):
        search_start.start(run.root, ['full_check'], apply=True, isolated=True)
    log.write_text(f'{task} 15/15 COMPLETE\n')
    capsys.readouterr()
    search_start.main(args)
    out = capsys.readouterr().out
    assert out.count('Isolated check |') == 2 and 'Preview only' in out
    assert 'full__svm__f0' in out and 'full__dnn__f0' in out and '__f1' not in out
    assert before == (run.path.read_bytes(), path.read_bytes(), db.read_bytes())
    search_start.main(args + ['--apply'])
    cfg['open']['full_check'] = True
    assert run.settings() == cfg
    search_start.main(args + ['--apply'])
    assert run.settings() == cfg
    for model in ('svm', 'dnn'):
        key = plan.FULL_CHECK_UNIT.format(model=model, fold=0)
        assert papers_smoke.preflight(run.root, task, 'full_check', key, 600, 64) == 600
    assert before[0] == run.path.read_bytes() and before[2] == db.read_bytes()
    assert original == (source.path.read_bytes(), (source.root / ledger.SETTINGS_NAME).read_bytes())
    db.rename(db.with_suffix('.missing'))
    with pytest.raises(ValueError, match='completed, matching pruned fold'):
        search_start.start(run.root, ['full_check'], apply=True, isolated=True)
    assert run.settings() == cfg


def test_isolated_full_refuses_production_unfinished_and_active_checks(tmp_path):
    task = 'herg_ki'
    source = _make(tmp_path, (task,))
    with pytest.raises(ValueError, match='isolated pruned check'):
        search_start.start(source.root, ['full_check'], apply=True, isolated=True)
    run = ledger.make_worker_smoke(source.root, tmp_path / 'check', [task],
                                   check_searches=['search_pruned'])
    _isolated_views(run, task)
    before = (run.root / ledger.SETTINGS_NAME).read_bytes()
    with pytest.raises(ValueError, match='completed, matching pruned fold'):
        search_start.start(run.root, ['full_check'], apply=True, isolated=True)
    with run.locked():
        main = run.stage_of(run.row(task), 'search_pruned')
        main['units']['search_f0'].update(status='running', attempts=1)
    with pytest.raises(ValueError, match='no active job'):
        search_start.start(run.root, ['full_check'], apply=True, isolated=True)
    assert before == (run.root / ledger.SETTINGS_NAME).read_bytes()


def test_fresh_plan_preview_is_read_only_and_retains_every_task(tmp_path, capsys):
    current = _make(tmp_path, None)
    path = current.root / ledger.SETTINGS_NAME
    before = (path.read_bytes(), current.path.read_bytes(), set(current.root.iterdir()))
    search_start.main(['--run', str(current.root)])
    out = capsys.readouterr().out
    assert 'reduced-search verification | pruned' in out
    assert current.settings()['experiments_search'] is None
    assert '39 prediction tasks with the required choices' in out
    assert 'QM9 scaffold split' not in out
    assert 'graph kernel feature selection' not in out
    assert 'ESM-2 position selection' not in out
    assert 'reaction component categories' not in out
    assert '195 waiting for views' in out and '400 waiting for views' in out
    assert before == (path.read_bytes(), current.path.read_bytes(), set(current.root.iterdir()))
    assert not any(current.settings()['open'].values())
    for task in plan.PAPER2_DATASETS:
        row = current.row(task)
        step = current.stage_of(row, 'reps')
        assert current.runnable_units(row, step) == ['reps']


def test_pruned_domain_preview_and_release_preserve_other_work(tmp_path, capsys):
    current = _make(tmp_path, None)
    path = current.root / ledger.SETTINGS_NAME
    before = (path.read_bytes(), current.path.read_bytes())
    args = ['--run', str(current.root), '--steps', 'search_pruned',
            '--domains', 'molecular', 'antibody']
    search_start.main(args)
    text = capsys.readouterr().out
    assert 'molecular | 70 pruned folds | 70 waiting for views' in text
    assert 'antibody | 85 pruned folds | 85 waiting for views' in text
    assert '40 waiting for a separate search preview' in text
    assert before == (path.read_bytes(), current.path.read_bytes())
    search_start.main([*args, '--apply'])
    settings = current.settings()
    expected = sorted(t for t in plan.PAPER2_DATASETS if plan.dataset_info(t)[0] in ('antibody', 'molecular'))
    assert len(expected) == 31 and settings[search_start.TASKS] == expected
    assert [s for s, enabled in settings['open'].items() if enabled] == ['search_pruned']
    assert current.path.read_bytes() == before[1]
    for task in plan.PAPER2_DATASETS:
        row = current.row(task)
        step = current.stage_of(row, 'reps')
        assert current.runnable_units(row, step) == ['reps']
    _done(current, ('logd', 'humanness_therapeutic', 'nt_promoter_tata'))

    def searches(task):
        row = current.row(task)
        return current.runnable_units(row, current.stage_of(row, 'search_pruned'))

    assert len(searches('logd')) == len(searches('humanness_therapeutic')) == 5
    assert not searches('nt_promoter_tata')
    assert not searches('ginkgo_titer')
    search_start.start(current.root, ['search_pruned'], domains=['nucleotide'], apply=True)
    assert set(expected).issubset(current.settings()[search_start.TASKS])
    assert len(searches('nt_promoter_tata')) == 5
    assert 'bh_doyle_plates' not in current.settings()[search_start.TASKS]
    accepted = current.settings()[search_start.TASKS]
    search_start.start(current.root, ['full_check'], apply=True)
    assert current.settings()[search_start.TASKS] == accepted


def test_domain_release_cannot_expand_other_open_searches(tmp_path):
    current = _make(tmp_path)
    search_start.start(current.root, search_start.INITIAL, apply=True)
    before = current.settings()
    with pytest.raises(ValueError, match='Other open searches'):
        search_start.start(current.root, ['search_pruned'], domains=['molecular'], apply=True)
    assert current.settings() == before


def test_domain_release_keeps_earlier_attempts_when_pruned_is_closed(tmp_path):
    current = _make(tmp_path, ('logd', 'humanness_therapeutic'))
    with current.locked():
        group = current.stage_of(current.row('humanness_therapeutic'), 'search_pruned')
        group['units']['search_f0'].update(status='failed', attempts=1)
    before = current.settings(), current.path.read_bytes()
    with pytest.raises(ValueError, match='Check existing pruned'):
        search_start.start(current.root, ['search_pruned'], domains=['molecular'], apply=True)
    assert (current.settings(), current.path.read_bytes()) == before


def test_ready_worker_still_needs_views_and_the_same_task_after_allocation(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(search_start.OPEN_VIEWS, 'graph_kernel', 'graph kernel test hold')
    current = _make(tmp_path)
    st = current.settings()
    assert st[search_start.TASKS] == ['logd']
    _settings(current, notes=['keep'], future_work=[])
    expected = current.settings()
    expected['open']['search_pruned'] = True
    expected['experiments_search'] = 'pruned'
    state = current.path.read_bytes()
    args = ['--run', str(current.root), '--apply', '--steps', 'search_pruned']
    search_start.main(args)
    assert current.settings() == expected
    assert current.path.read_bytes() == state
    assert current.claim('test', 'test', stage_name='search_pruned') is None
    _done(current, ['logd', 'herg_ki'])
    search_start.main(args)
    assert 'logd search_pruned 5 units' in capsys.readouterr().out
    assert current.settings() == expected
    eligible = current.row('logd')
    blocked = current.row('herg_ki')
    assert len(current.runnable_units(eligible, current.stage_of(eligible, 'search_pruned'))) == 5
    assert current.runnable_units(blocked, current.stage_of(blocked, 'search_pruned'),
                                  only_unit='search_f0') == []
    with pytest.raises(ValueError, match='graph kernel'):
        worker.command_for('herg_ki', blocked, 'search_pruned', 'search_f0', current.root)
    assert current.claim('test', 'test', dataset='herg_ki', stage_name='search_pruned') is None
    assert current.claim('test', 'test', stage_name='search_pruned') == 'logd'
    assert current.stage_of(blocked, 'search_pruned')['units']['search_f0']['attempts'] == 0


def test_submission_check_counts_only_released_folds_after_builds(tmp_path, monkeypatch, capsys):
    from slurm_scripts import queue_ledgers

    current = _make(tmp_path, None)
    _done(current, plan.PAPER2_DATASETS)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **kw: pytest.fail('No Slurm calls expected'))
    before = current.path.read_bytes()
    assert queue_ledgers.papers_available(current.root) == ([], 0)
    search_start.start(current.root, search_start.INITIAL, apply=True)
    requirements, running = queue_ledgers.papers_available(current.root)
    assert len(requirements) == 195 and running == 0
    assert '195 eligible' in capsys.readouterr().out
    assert before == current.path.read_bytes()
    marker = current.root / 'cache/rep_cache/nt_H3K4me3/dnabert2.inputs.sha256'
    signature = marker.read_bytes()
    marker.write_bytes(b'0' * 64)
    assert len(queue_ledgers.papers_available(current.root)[0]) == 190
    marker.write_bytes(signature)
    eligible = []
    for task in plan.PAPER2_DATASETS:
        row = current.row(task)
        keys = current.runnable_units(row, current.stage_of(row, 'search_pruned'), mem_gb=64)
        if keys:
            assert len(keys) == 5
            eligible.append(task)
        assert not current.runnable_units(row, current.stage_of(row, 'full_check'))
    assert sorted(eligible) == current.settings()[search_start.TASKS]


def test_initial_checks_select_pruned_without_opening_the_papers(tmp_path, monkeypatch):
    monkeypatch.setitem(search_start.OPEN_VIEWS, 'graph_kernel', 'graph kernel test hold')
    current = _make(tmp_path)
    st = current.settings()
    st['future_work'] = ['logd']
    _settings(current, future_work=st['future_work'])
    st['open'].update(search_pruned=True, full_check=True)
    st['experiments_search'] = 'pruned'
    search_start.start(current.root, search_start.INITIAL, apply=True)
    assert current.settings() == st
    assert not any(st['open'][step] for step in ('paper2', 'paper3', 'pretraining'))
    assert ledger.reduction_request(st, current.row('logd'))['folds'] == list(range(5))
    for step in ('search_pruned', 'full_check', 'search_fast', 'reduced_check'):
        assert search_start.hold(st, 'herg_ki', step)
        assert not search_start.hold(st, 'logd', step)
    assert current.hold_reason(current.row('logd'), current.stage_of(current.row('logd'), 'search_pruned'))
    for step in ('search_reps_excluded', 'pretraining', 'reps', 'paper3_noise_rest'):
        assert not search_start.hold(st, 'herg_ki', step)
    assert not search_start.hold(dict(st, worker_smoke=True), 'herg_ki', 'search_pruned')
    assert not search_start.hold(dict(st, paper3_smoke=True), 'herg_ki', 'search_pruned')
    assert not search_start.hold(dict(st, worker_smoke=True), 'herg_ki', 'full_check')


@pytest.mark.parametrize('bad', [None, 'logd', ['other'], ['logd', 'logd'], [1], {'logd': False}])
def test_bad_task_list_cannot_release_a_search(tmp_path, bad):
    current = _make(tmp_path)
    before = _settings(current, open_search_tasks=bad)
    assert search_start.hold(current.settings(), 'logd', 'search_pruned')
    with pytest.raises(ValueError, match='open_search_tasks'):
        search_start.start(current.root, search_start.INITIAL, apply=True)
    assert (current.root / ledger.SETTINGS_NAME).read_bytes() == before


@pytest.mark.parametrize('bad', ['run_2026_11_03', 'worker_smoke', 'paper3_smoke', 'incomplete',
                                 'fake_full', 'missing_units', 'stale', 'no_selected_tasks'])
def test_never_opens_historical_incomplete_or_isolated_runs(tmp_path, bad, monkeypatch):
    current = _make(tmp_path, name=bad)
    cfg = current.settings()
    if bad in ('worker_smoke', 'paper3_smoke'):
        cfg[bad] = True
    if bad == 'incomplete':
        del cfg['open']['pretraining']
    if bad == 'fake_full':
        cfg['searches']['pruned']['space'] = 'decided'
    if bad == 'missing_units':
        with current.locked():
            del current.stage_of(current.row('logd'), 'search_pruned')['units']['search_f0']
    if bad == 'stale':
        cfg['open']['search_pruned'] = True
        del cfg[search_start.TASKS]
    if bad == 'no_selected_tasks':
        monkeypatch.setitem(search_start.OPEN_VIEWS, 'graph_kernel', 'graph kernel test hold')
        current = _make(tmp_path, ('herg_ki',), name='blocked')
        cfg = current.settings()
    path = current.root / ledger.SETTINGS_NAME
    path.write_text(json.dumps(cfg))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        search_start.start(current.root, search_start.INITIAL, apply=True)
    assert path.read_bytes() == before


def test_concurrent_settings_change_is_not_lost(tmp_path, monkeypatch):
    current = _make(tmp_path)
    old = current.settings()
    after = deepcopy(old)
    after['notes'].append('new note')
    path = current.root / ledger.SETTINGS_NAME
    monkeypatch.setattr(search_start, '_report', lambda *a: path.write_text(json.dumps(after)))
    with pytest.raises(ValueError, match='changed'):
        search_start.start(current.root, search_start.INITIAL, apply=True)
    assert current.settings() == after


@pytest.mark.parametrize('source', ['fast', 'full', '', False])
def test_conflicting_search_source_is_preserved(tmp_path, source):
    current = _make(tmp_path)
    before = _settings(current, experiments_search=source)
    with pytest.raises(ValueError, match='existing experiments_search'):
        search_start.start(current.root, ['search_pruned'], apply=True)
    assert (current.root / ledger.SETTINGS_NAME).read_bytes() == before


@pytest.mark.parametrize('paper', ['paper2', 'paper3'])
def test_missing_source_cannot_release_an_open_paper(tmp_path, paper):
    current = _make(tmp_path)
    before = _settings(current, open=dict(current.settings()['open'], **{paper: True}))
    with pytest.raises(ValueError, match='open paper steps'):
        search_start.start(current.root, ['search_pruned'], apply=True)
    assert (current.root / ledger.SETTINGS_NAME).read_bytes() == before


def test_already_started_pruned_run_can_record_the_source_once(tmp_path):
    current = _make(tmp_path)
    _settings(current, open=dict(current.settings()['open'], search_pruned=True))
    search_start.start(current.root, ['search_pruned'], apply=True)
    before = (current.root / ledger.SETTINGS_NAME).read_bytes()
    assert json.loads(before)['experiments_search'] == 'pruned'
    search_start.start(current.root, ['search_pruned'], apply=True)
    assert (current.root / ledger.SETTINGS_NAME).read_bytes() == before


def test_steps_are_explicit_and_full_check_needs_the_pruned_search(tmp_path):
    current = _make(tmp_path)
    before = current.settings()
    with pytest.raises(SystemExit):
        search_start.main(['--run', str(current.root), '--apply'])
    with pytest.raises(ValueError, match='standard pruned search'):
        search_start.start(current.root, ['full_check'], apply=True)
    assert current.settings() == before


def test_december_run_can_compare_a_pruned_fold_before_adding_reduced_work(tmp_path, capsys):
    current = _make(tmp_path, ('herg_ki',))
    search_start.start(current.root, ['search_pruned'], apply=True)
    cfg = current.settings()
    cfg['open'].pop(plan.REDUCED_STEP)
    cfg['open'][plan.PRETRAINING_COMPARISON] = True
    path = current.root / ledger.SETTINGS_NAME
    path.write_text(json.dumps(cfg))
    with current.locked():
        row = current.row('herg_ki')
        row['stages'].remove(current.stage_of(row, plan.REDUCED_STEP))
        current.stage_of(row, 'search_pruned')['units']['search_f0'].update(
            status='running', job='arc:test', attempts=1)
        current.stage_of(row, plan.PRETRAINING_COMPARISON)['units']['search_f1'].update(
            status='ok', attempts=2, seconds=99)
    saved = current.path.read_bytes()
    with pytest.raises(ValueError, match='extend --all --dry-run'):
        search_start.start(current.root, [plan.REDUCED_STEP], apply=True)
    assert current.settings() == cfg
    ledger.main(['--run', str(current.root), 'sections'])
    assert 'reduced_check | no units planned' in capsys.readouterr().out
    search_start.start(current.root, ['full_check'], apply=True)
    cfg['open']['full_check'] = True
    assert current.settings() == cfg
    assert current.path.read_bytes() == saved
    ledger.main(['--run', str(current.root), 'extend', '--all', '--dry-run'])
    out = capsys.readouterr().out
    assert 'reduced_check | 0 | 10 | 0 | 10' in out
    assert 'Before adding reduced_check' in out
    assert 'Across all steps, preserved 1 completed unit and 1 running claim.' in out
    assert current.path.read_bytes() == saved and current.settings() == cfg


def test_reduced_and_fast_comparisons_stay_separate(tmp_path):
    current = _make(tmp_path)
    search_start.start(current.root, ['search_pruned'], apply=True, domains=['molecular'])
    before = current.settings()
    for name in (plan.REDUCED_STEP, 'search_fast'):
        search_start.start(current.root, [name], apply=True)
        before['open'][name] = True
        assert current.settings() == before
    assert before['open']['full_check'] is False
    row = current.row('logd')
    assert 'Unknown Papers step' in current.hold_reason(row, {'name': 'future_comparison'})


def test_tata_extension_keeps_existing_work_and_changes_only_the_requested_model(tmp_path):
    from experiments.papers import search_inputs
    from kirby.registry import require

    task = 'nt_promoter_tata'
    assert require(task).input_kind == 'vector'
    for space in ('fast', 'full'):
        general, distance = search_inputs.expected_grid(task, space)
        assert general['models'] == ['lightgbm', 'dnn']
        assert 'svm' not in general['internal_evaluators']
        assert distance['models'] == distance['internal_evaluators'] == ['knn']
    current = _make(tmp_path, (task,))
    with current.locked():
        row = current.row(task)
        checks = current.stage_of(row, 'full_check')['units']
        for i in range(5):
            checks[f'full__svm__f{i}'] = checks.pop(f'full__dnn__f{i}')
        rep = current.stage_of(row, 'reps')['units']['reps']
        rep['attempts'] = 1
        row['claim'] = {'job': 'arc:123', 'host': 'synthetic'}
        earlier = deepcopy(row)
    _settings(current, **{search_start.TASKS: []})

    def extend(*args):
        ledger.main(['--run', str(current.root), 'extend', '--all', *args])
        current.load()

    extend('--dry-run')
    assert current.row(task) == earlier
    extend()
    row = current.row(task)
    assert row['claim'] == earlier['claim']
    assert current.stage_of(row, 'reps') == current.stage_of(earlier, 'reps')
    checks = current.stage_of(row, 'full_check')['units']
    assert len(checks) == 10
    for i in range(5):
        old = current.stage_of(earlier, 'full_check')['units']
        assert checks[f'full__lightgbm__f{i}'] == old[f'full__lightgbm__f{i}']
        assert row['retired']['full_check'][f'full__svm__f{i}'] == old[f'full__svm__f{i}']
        assert checks[f'full__dnn__f{i}']['attempts'] == 0
    assert not current.settings()['open']['search_pruned']
    search_start.start(current.root, ('search_pruned',), apply=True)
    assert current.settings()[search_start.TASKS] == [task]
    assert not current.settings()['open']['full_check']


def test_qm9_fold_choice_leaves_views_and_normal_search_dependencies(tmp_path):
    current = _make(tmp_path, ('qm9', 'qm9_mu', 'qm9_alpha', 'logd'))
    settings = current.settings()
    for task in ('qm9', 'qm9_mu', 'qm9_alpha'):
        for step in ['reps', 'search_pruned', 'full_check', 'paper2', 'paper3', 'pretraining_searches']:
            assert search_start.hold(settings, task, step) is None
        row = current.row(task)
        assert not current.runnable_units(row, current.stage_of(row, 'search_pruned'))
    assert not any(current.settings()['open'].values())


def test_full_winners_are_explicit_and_independent_results_survive(tmp_path, capsys):
    from experiments.papers import full_winners

    task = 'herg_ki'
    current = _make(tmp_path, (task,))
    search_start.start(current.root, ['search_pruned'], apply=True)
    with current.locked():
        row = current.row(task)
        current.stage_of(row, 'paper2')['units']['c01'].update(status='ok', attempts=1)
    before = current.path.read_bytes()
    command = ['--run', str(current.root), '--steps', 'full_check', '--use-full-winners']
    search_start.main(command)
    assert not full_winners.enabled(current.settings())
    assert 'one budget per model and fold' in capsys.readouterr().out
    search_start.main(command + ['--apply'])
    assert full_winners.enabled(current.settings())
    assert not current.settings()['open']['paper2'] and not current.settings()['open']['paper3']
    assert current.path.read_bytes() == before
    assert '0 of 10' in current.full_winner_hold([task])
    with current.locked():
        row = current.row(task)
        for unit in current.stage_of(row, 'full_check')['units'].values():
            unit['status'] = 'ok'
    assert current.full_winner_hold([task]) is None


def test_existing_paper_predictions_cannot_be_relabelled_as_full(tmp_path):
    current = _make(tmp_path, ('logd',))
    search_start.start(current.root, ['search_pruned'], apply=True)
    before = current.settings()
    with current.locked():
        step = current.stage_of(current.row('logd'), 'paper2')
        step['units']['c02'].update(status='running', attempts=1)
    with pytest.raises(ValueError, match='c02 already started'):
        search_start.start(current.root, ['full_check'], apply=True, use_full_winners=True)
    assert current.settings() == before


def test_full_prediction_identity_excludes_searches_with_other_inputs(tmp_path, monkeypatch):
    from experiments.papers import full_winners, selected_features
    from experiments import reduction_record

    task = 'logd'
    current = _make(tmp_path, (task,))
    row = current.row(task)
    search_start.start(current.root, ['search_pruned', 'full_check'], apply=True, use_full_winners=True)
    st = current.settings()
    assert not ledger.reduction_request(st, row, comparison=True).get(full_winners.SETTING)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(current.root))
    monkeypatch.setattr(full_winners, 'identity', lambda st, ds: 'a' * 64)
    for paper, key in [('paper2', 'c02'), ('paper3', 's02')]:
        env = {}
        selected_features.configure(env, st, task, paper, key)
        monkeypatch.setenv(selected_features.FULL_VARIABLE, env[selected_features.FULL_VARIABLE])
        record = selected_features.identity()
        with selected_features.checking(st, task, paper, key, record):
            assert record == {full_winners.FIELD: 'a' * 64}
        with pytest.raises(ValueError, match='different full search'):
            with selected_features.checking(st, task, paper, key, {}):
                pytest.fail('Accepted an earlier pruned winner')
    for paper, key in [('paper2', 'c01'), ('paper2', 'c04'), ('paper2', 'c21'), ('paper3', 's01')]:
        selected_features.configure(env, st, task, paper, key)
        assert selected_features.FULL_VARIABLE not in env
    for i in range(5):
        write_scores(current.root, task, 'pruned', i, labels_hash=i + 1, winners=True)
    original = reduction_record.reduced_record(task, ledger.reduction_request(st, row, comparison=True),
                                                verify_only=True)
    req = ledger.reduction_request(st, row, paper3=True)
    first = reduction_record.reduced_record(task, req, verify_only=True)
    monkeypatch.setattr(full_winners, 'identity', lambda st, ds: 'b' * 64)
    second = reduction_record.reduced_record(task, req, verify_only=True)
    assert first['lists'] == second['lists'] == original['lists']
    assert first['folds'] == second['folds'] == original['folds']
    assert len({first['id'], second['id'], original['id']}) == 3


def test_full_dependency_is_local_to_the_experiment_and_task(tmp_path, monkeypatch):
    from experiments.papers import full_winners, selected_features

    task = 'herg_ki'
    current = _make(tmp_path)
    search_start.start(current.root, ['search_pruned', 'full_check'], apply=True, use_full_winners=True)
    cfg = current.settings()
    cfg['open'].update(paper2=True, paper3=True)
    _settings(current, **cfg)
    _done(current, [task])
    with current.locked():
        row = current.row(task)
        main = current.stage_of(row, 'search_pruned')
        first = current.stage_of(row, 'paper2')
        second = current.stage_of(row, 'paper3')
        for i in range(5):
            write_scores(current.root, task, 'pruned', i, labels_hash=i+1, winners=True)
            main['units'][f'search_f{i}']['status'] = 'ok'
        current.close_stage_if_done(task, main)
        ready = current.runnable_units(row, first)
        assert {'c01', 'c04', 'c06'} <= set(ready)
        assert 'c02' not in ready
        assert 's01' in current.runnable_units(row, second)
        assert 's02' not in current.runnable_units(row, second, only_unit='s02')
        assert 'n43__gaussian' not in current.runnable_units(row, second)
        assert '0 of 10' in current.unit_hold_reason(row, first, 'c02')
        work = current.stage_of(row, 'full_check')
        for unit in work['units'].values():
            unit['status'] = 'ok'
        current.close_stage_if_done(task, work)
        assert 'c02' in current.runnable_units(row, first)
        assert 's02' in current.runnable_units(row, second, only_unit='s02')
        assert 'n43__gaussian' in current.runnable_units(row, second)
    with pytest.raises(ValueError, match='Waiting for the full search'):
        worker.prepared_command(task, row, 'paper2', 'c02', current.root, verify_only=True)
    monkeypatch.setattr(full_winners, 'identity', lambda st, ds: 'a' * 64)
    for step, key in [('paper2', 'c02'), ('paper3', 's02')]:
        _, env, _ = worker.prepared_command(task, row, step, key, current.root, verify_only=True)
        assert json.loads(env[selected_features.FULL_VARIABLE]) == [task, 'a' * 64]
    _, env, _ = worker.prepared_command(task, row, 'paper3', 'n43__gaussian', current.root, verify_only=True)
    request = json.loads(env['KIRBY_REDUCED_SEARCH'])
    assert request[full_winners.SETTING] is True
    assert current.reduced_search_ids(task) == request['records']
    assert request['records'] != current.reduced_search_ids(task, paper3=False)
    _, env, _ = worker.prepared_command(task, row, 'paper2', 'c06', current.root, verify_only=True)
    assert not json.loads(env['KIRBY_PAPERS_EXTRA_SEARCH']).get(full_winners.SETTING)


def test_isolated_paper3_fold_includes_its_own_full_comparisons(tmp_path):
    source = _make(tmp_path, ('herg_ki',))
    search_start.start(source.root, ['search_pruned', 'full_check'], apply=True, use_full_winners=True)
    before = source.path.read_bytes(), source.settings()
    isolated = ledger.make_smoke(source.root, tmp_path / 'isolated', ['herg_ki'])
    isolated.load()
    row = isolated.row('herg_ki')
    work = isolated.stage_of(row, plan.FULL_CHECK_STEP)
    assert set(work['units']) == {'full__dnn__f0', 'full__svm__f0'}
    assert isolated.settings()['open'][plan.FULL_CHECK_STEP]
    assert isolated.hold_reason(row, work) is None
    assert '0 of 2' in isolated.full_winner_hold(['herg_ki'])
    assert before == (source.path.read_bytes(), source.settings())


def test_pause_keeps_work_and_applies_to_augmented_searches(tmp_path, capsys):
    from experiments.papers import enable_augmentation
    from slurm_scripts import papers_tonight

    task = 'ginkgo_acsins'
    current = _make(tmp_path, [task, 'ginkgo_titer'])
    search_start.start(current.root, ['search_pruned'], apply=True)
    with current.locked():
        stage = current.stage_of(current.row(task), 'search_pruned')
        stage['units']['search_f0'].update(status='failed', attempts=1, error='undefined')
        stage['units']['search_f1'].update(status='failed', attempts=2)
        stage['units']['search_f2'].update(status='running', attempts=1, job='arc:1:h:2')
        stage['units']['search_f3'].update(status='ok', attempts=1)
    before = current.path.read_bytes()
    path = current.root / ledger.SETTINGS_NAME
    original = path.read_bytes()
    args = ['--run', str(current.root), '--pause-task', task]
    search_start.main(args)
    assert path.read_bytes() == original and current.path.read_bytes() == before
    capsys.readouterr()
    papers_tonight._counts(current, [], [(task, stage, 'search_f0')])
    out = capsys.readouterr().out
    assert 'search_f0 (1 of 2 attempts, eligible for retry)' in out
    assert 'search_f1 (2 of 2 attempts, no automatic retry)' in out

    search_start.main([*args, '--apply'])
    cfg = current.settings()
    assert cfg[search_start.TASKS] == ['ginkgo_titer']
    assert cfg[search_start.PAUSED] == [task]
    assert current.path.read_bytes() == before
    assert not search_start.hold(cfg, task, 'reps')
    assert not search_start.hold(cfg, task, 'paper3')
    for step in search_start.STANDARD:
        assert 'paused' in search_start.hold(cfg, task, step)
        assert not search_start.hold(cfg, 'ginkgo_titer', step)
    search_start.main([*args, '--apply'])
    assert current.settings() == cfg
    papers_tonight._counts(current, [], [])
    out = capsys.readouterr().out
    assert 'Paused | ginkgo_acsins' in out and 'search_f0 (1 of 2 attempts, retry waiting)' in out
    search_start.start(current.root, ['search_pruned'], apply=True, domains=['antibody'])
    assert current.settings() == cfg
    methods = ['capped', 'uncapped']
    token = enable_augmentation.change(current.root, methods, fast_uncapped=True)
    enable_augmentation.change(current.root, methods, fast_uncapped=True, apply=token)
    current.load()
    expanded = current.path.read_bytes()
    stage = current.stage_of(current.row(task), 'search_pruned')
    assert len(stage['units']) == 15
    assert 'paused' in current.hold_reason(current.row(task), stage)
    search_start.start(current.root, ['search_pruned'], apply=True)
    assert current.settings()[search_start.TASKS] == ['ginkgo_titer']
    search_start.main(['--run', str(current.root), '--resume-task', task, '--apply'])
    assert current.path.read_bytes() == expanded
    assert current.settings()[search_start.TASKS] == [task, 'ginkgo_titer']
    assert search_start.PAUSED not in current.settings()
    assert not search_start.hold(current.settings(), task, 'search_pruned')


def test_pause_does_not_admit_tasks_or_overwrite_concurrent_changes(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from experiments.papers import audit

    current = _make(tmp_path, ['ginkgo_acsins', 'logd'])
    search_start.start(current.root, ['search_pruned'], apply=True, domains=['molecular'])
    before = current.settings()
    for task in ('ginkgo_acsins', 'herg'):
        with pytest.raises(ValueError, match='previously opened'):
            search_start.start(current.root, resume_task=task, apply=True)
    with pytest.raises(ValueError, match='separately'):
        search_start.start(current.root, ['full_check'], pause_task='logd', apply=True)
    assert current.settings() == before
    original = audit.Snapshot.locked

    @contextmanager
    def concurrent(reader, **kwargs):
        with original(reader, **kwargs) as state:
            _settings(current, independent_change=True)
            yield state
    monkeypatch.setattr(audit.Snapshot, 'locked', concurrent)
    with pytest.raises(ValueError, match='settings changed'):
        search_start.start(current.root, pause_task='logd', apply=True)
    assert current.settings() == dict(before, independent_change=True)


def test_preview_detects_failed_originals_and_pause_preserves_other_searches(tmp_path, capsys):
    from slurm_scripts import papers_tonight as report

    affected = ['ginkgo_acsins', 'ginkgo_hic']
    tasks = [*affected, 'abcov_kd', 'ginkgo_titer']
    current = _make(tmp_path, tasks)
    search_start.start(current.root, ['search_pruned'], apply=True)
    _done(current, tasks)
    with current.locked():
        for name in tasks[:3]:
            step = current.stage_of(current.row(name), 'search_pruned')
            for u in step['units'].values():
                u.update(status='failed', attempts=2)
            current.close_stage_if_done(name, step)
    path = current.root / ledger.SETTINGS_NAME
    before = current.path.read_bytes(), path.read_bytes()
    cfg, additions, token = report._augment(current, 'Preview', True)
    assert set(additions) == set(affected + ['ginkgo_titer'])
    future = report._preview(current, cfg, [], additions)
    ready = list(report.queue.papers_candidates(future, cfg, []))
    assert len(ready) == 35
    capsys.readouterr()
    report._pause_preview(future, ready, [], [], ({}, {}), '')
    text = capsys.readouterr().out
    assert '20 ready searches' in text
    for name in affected:
        assert f'{name} | capped folds 0, 1, 2, 3, 4 | uncapped folds 0, 1, 2, 3, 4' in text
    assert 'abcov_kd' not in text and 'ginkgo_titer' not in text
    assert '15 ready' in text and '--pause-task ginkgo_acsins ginkgo_hic' in text
    assert len(list(report.queue.papers_candidates(future, cfg, []))) == 35
    args = ['--run', str(current.root), '--pause-task', *affected]
    search_start.main(args)
    assert before == (current.path.read_bytes(), path.read_bytes())
    search_start.main([*args, '--apply'])
    assert current.path.read_bytes() == before[0]
    proposed, again, new_token = report._augment(current, 'Preview', True)
    assert again == additions and new_token != token
    paused = report._preview(current, proposed, [], again)
    remaining = list(report.queue.papers_candidates(paused, proposed, []))
    assert len(remaining) == 15
    assert not report._failed_originals(paused, remaining)
    search_start.main(['--run', str(current.root), '--resume-task', *affected, '--apply'])
    assert json.loads(before[1]) == current.settings()
    assert current.path.read_bytes() == before[0]


def test_preview_checks_the_same_fold_and_only_ready_searches(tmp_path, capsys):
    from slurm_scripts import papers_tonight as report

    task = 'ginkgo_hic'
    current = _make(tmp_path, [task])
    search_start.start(current.root, ['search_pruned'], apply=True)
    cfg, additions, _ = report._augment(current, 'Preview', True)
    future = report._preview(current, cfg, [], additions)
    row = future.row(task)
    step = future.stage_of(row, 'search_pruned')
    step['units']['search_f1'].update(status='failed', attempts=2)
    capsys.readouterr()
    assert not report._failed_originals(future, [(row, step, 'search_f2__capped')])
    assert not capsys.readouterr().out
    assert report._failed_originals(future, [(row, step, 'search_f1__uncapped')]) == [task]
    out = capsys.readouterr().out
    assert 'uncapped fold 1' in out and '| capped' not in out


def test_multiple_pauses_are_one_change(tmp_path):
    current = _make(tmp_path)
    search_start.start(current.root, ['search_pruned'], apply=True)
    path = current.root / ledger.SETTINGS_NAME
    before = path.read_bytes()
    for names in ([], ['logd', 'logd'], ['logd', 'herg']):
        with pytest.raises(ValueError):
            search_start.start(current.root, pause_task=names, apply=True)
        assert path.read_bytes() == before


def test_bad_pause_never_opens_a_task(tmp_path):
    current = _make(tmp_path)
    search_start.start(current.root, ['search_pruned'], apply=True)
    for value in (None, ['logd'], ['absent'], 'logd'):
        original = _settings(current, paused_search_tasks=value)
        assert search_start.PAUSED in search_start.hold(current.settings(), 'logd', 'search_pruned')
        with pytest.raises(ValueError, match='paused_search_tasks'):
            search_start.start(current.root, ['search_pruned'], apply=True)
        assert (current.root / ledger.SETTINGS_NAME).read_bytes() == original
