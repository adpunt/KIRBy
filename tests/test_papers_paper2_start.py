"""Opening Paper 2 must leave Paper 3, the search caches and open questions alone."""
import json

import pytest

from _papers_search_fixture import write_scores, write_views
from experiments.papers import ledger, paper_start, plan, worker


@pytest.fixture
def december(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    run = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(run.root / 'cache', None)
    settings['open'].update(search_pruned=True, pretraining_searches=True)
    del settings['open'][plan.REDUCED_STEP]
    rows = plan.build_rows()
    for row in rows.values():
        if row['kind'] == 'dataset':
            row['stages'].remove(run.stage_of(row, plan.REDUCED_STEP))
    run.init(rows, settings, pointer=False)
    return run


def test_paper2_choices_and_ready_work_are_separate(december, capsys):
    run = december
    path = run.root / ledger.SETTINGS_NAME
    settings = run.settings()
    before = {p: p.read_bytes() for p in (path, run.path, run.events, run.md)}
    args = ['--run', str(run.root), 'paper2-start']
    ledger.main(args)
    out = capsys.readouterr().out
    assert '39 prediction tasks | 195 pruned folds' in out
    assert 'Pruned' in out and 'Reduced' in out and 'Full is a comparison' in out
    assert '--use-full-winners' not in out
    assert '528 pending' in out and '349 waiting' in out
    assert 'paper2 | 877 planned' in out and '0 eligible before memory' in out
    assert 'c08 |' not in out and 'c19 | 1 pending' in out
    assert 'c17 | 39 pending' in out and 'opig_shared_vectors_census | 31 pending' in out
    assert all(p.read_bytes() == b for p, b in before.items())
    assert 'needs capped and uncapped Pruned searches on 31' in out
    with pytest.raises(ValueError, match='enable_augmentation'):
        paper_start.start(run.root, paper='paper2', apply=True)
    assert all(p.read_bytes() == b for p, b in before.items())
    from _papers_search_fixture import plan_all_methods
    settings = plan_all_methods(run)
    before = {p: p.read_bytes() for p in before}
    ledger.main(args + ['--apply'])
    settings['experiments_search'] = 'pruned'
    settings['open']['paper2'] = True
    assert run.settings() == settings
    assert all(p.read_bytes() == b for p, b in before.items() if p != path)
    assert not ledger.CURRENT_PAPERS_FILE.exists()
    ds = 'herg_ki'
    write_views(settings, ds)
    with run.locked():
        row = run.row(ds)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(ds, reps)
        main = run.stage_of(row, 'search_pruned')
        paper = run.stage_of(row, 'paper2')
        from experiments.papers import main_augmentation as aug
        for method in aug.methods(settings, ds):
            for fold in range(5):
                assert set(run.runnable_units(row, paper)) == {'c01', 'c04'}
                write_scores(run.root, ds, 'pruned', fold, winners=True, labels_hash=fold + 1, method=method)
                main['units'][aug.key(fold, method)]['status'] = 'ok'
        run.close_stage_if_done(ds, main)
        ready = run.runnable_units(row, paper)
        assert 'c02' in ready
        assert not set(ready).intersection({'c16', 'c17', 'c21', 'meta_f0', 'opig_shared_vectors_remedy'})
        assert not run.runnable_units(row, run.stage_of(row, 'paper3'))
    capsys.readouterr()
    ledger.main(args)
    out = capsys.readouterr().out
    assert f'herg_ki | {len(ready)} eligible' in out and 'c02' in out
    assert 'logd |' not in out and 'opig:opig_moleculeace_cliff_check' not in out
    _, env, _ = worker.prepared_command(ds, row, 'paper2', 'c02', run.root)
    assert env['KIRBY_SEARCH_PRUNING'] == 'calibrated'
    assert env['KIRBY_SEARCH_SPACE'] == 'full'
    stamp = path.stat().st_mtime_ns
    ledger.main(args + ['--apply'])
    assert path.stat().st_mtime_ns == stamp


def test_paper2_does_not_release_other_work_or_change_a_previous_search(december):
    run = december
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    for change in (dict(worker_smoke=True), dict(paper3_smoke=True),
                   dict(open=dict(cfg['open'], paper3=True)), dict(experiments_search='fast'),
                   dict(open=dict(cfg['open'], search_pruned=False))):
        path.write_text(json.dumps(dict(cfg, **change)))
        before = path.read_bytes()
        with pytest.raises(ValueError):
            paper_start.start(run.root, paper='paper2', apply=True)
        assert path.read_bytes() == before
    path.write_text(json.dumps(cfg))
    with run.locked():
        del run.stage_of(run.row('logd'), 'paper2')['units']['c02']
    with pytest.raises(ValueError, match='logd paper2'):
        paper_start.start(run.root, paper='paper2', apply=True)
    assert run.settings() == cfg


def test_paper2_preserves_an_edit_during_preview(december, monkeypatch):
    run = december
    path = run.root / ledger.SETTINGS_NAME
    changed = run.settings()
    changed['notes'].append('Concurrent edit')
    monkeypatch.setattr(paper_start, 'describe', lambda *a: path.write_text(json.dumps(changed)))
    with pytest.raises(ValueError, match='changed'):
        paper_start.start(run.root, paper='paper2', apply=True)
    assert run.settings() == changed


def test_c04_alone_preserves_original_and_later_search_choices(december, capsys):
    from experiments.papers import enable_augmentation, search_start

    run = december
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    cfg['open']['search_pruned'] = False
    path.write_text(json.dumps(cfg))
    search_start.start(run.root, ['search_pruned'], apply=True)
    initial = run.settings()
    assert initial['experiments_search'] == 'pruned'
    task = 'herg_ki'
    write_views(initial, task)
    with run.locked():
        row = run.row(task)
        builds = run.stage_of(row, 'reps')
        builds['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(task, builds)
    before = run.path.read_bytes()
    args = ['--run', str(run.root), 'paper2-start', '--only', 'c04']
    ledger.main(args)
    preview = capsys.readouterr().out
    assert 'only these experiments will be open | c04' in preview
    counts, = (s.split(' | ') for s in preview.splitlines() if s.startswith('c04 |'))
    assert counts[-1] == '1'
    assert run.settings() == initial
    ledger.main([*args, '--apply'])
    assert run.settings() == dict(initial, early_experiments={'paper2': ['c04']})
    assert run.path.read_bytes() == before
    with run.locked():
        row = run.row(task)
        paper = run.stage_of(row, 'paper2')
        assert run.runnable_units(row, paper) == ['c04']
        assert not run.runnable_units(row, run.stage_of(row, 'paper3'))
        worker.prepared_command(task, row, 'paper2', 'c04', run.root)
        with pytest.raises(ValueError, match='outside'):
            worker.prepared_command(task, row, 'paper2', 'c01', run.root)
        paper['units']['c04'].update(status='running', attempts=1)
    before = run.path.read_bytes()
    capsys.readouterr()
    enable_augmentation.change(run.root, ['capped', 'uncapped'])
    assert 'Additional searches | 310 |' in capsys.readouterr().out
    search_start.start(run.root, ['full_check'], use_full_winners=True)
    assert run.path.read_bytes() == before
    assert run.settings() == dict(initial, early_experiments={'paper2': ['c04']})


def test_open_individual_experiments_while_older_jobs_finish(december, capsys):
    from experiments.papers import early_experiments
    from slurm_scripts import queue_ledgers

    run = december
    initial = run.settings()
    source = run.path.read_bytes()
    args = ['--run', str(run.root), 'paper2-start', '--only', 'c01']
    ledger.main(args)
    assert initial == run.settings()
    ledger.main(args + ['--apply'])
    ledger.main(['--run', str(run.root), 'paper3-start', '--only', 'opig_moleculeace_cliff_check',
                 's01', '--apply'])
    settings = run.settings()
    assert run.path.read_bytes() == source
    assert settings['open'] == initial['open']
    assert not settings['open']['paper2'] and not settings['open']['paper3']
    assert settings['experiments_search'] == 'pruned'
    assert early_experiments.chosen(settings, 'paper2') == ('c01',)
    assert set(early_experiments.chosen(settings, 'paper3')) == {'opig_moleculeace_cliff_check', 's01'}
    capsys.readouterr()
    queue_ledgers.print_closed(run.root)
    summary = capsys.readouterr().out
    assert 'only these experiments are open | c01' in summary
    assert 'opig_moleculeace_cliff_check' in summary and 's01' in summary
    assert 'paper2,' not in summary and 'paper3,' not in summary
    ds = 'herg_ki'
    write_views(settings, ds)
    with run.locked():
        row = run.row(ds)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(ds, reps)
        assert run.runnable_units(row, run.stage_of(row, 'paper2')) == ['c01']
        assert run.runnable_units(row, run.stage_of(row, 'paper3')) == ['s01']
        comparison = run.row('opig:opig_moleculeace_cliff_check')
        step = run.stage_of(comparison, 'paper3')
        assert not run.runnable_units(comparison, step)
        assert '30 checked MoleculeACE files' in run.unit_hold_reason(comparison, step, comparison['dataset'])
    with pytest.raises(ValueError, match='outside'):
        worker.prepared_command(ds, row, 'paper2', 'c04', run.root)
    ledger.main(args[:-1] + ['c04', '--apply'])
    assert early_experiments.chosen(run.settings(), 'paper2') == ('c01', 'c04')
    prior = run.settings()
    with pytest.raises(SystemExit, match='enable_augmentation'):
        ledger.main(args[:-2] + ['--apply'])
    assert run.settings() == prior
    from _papers_search_fixture import plan_all_methods
    plan_all_methods(run)
    ledger.main(args[:-2] + ['--apply'])
    complete = run.settings()
    assert complete['open']['paper2'] and not complete['open']['paper3']
    assert not early_experiments.chosen(complete, 'paper2')
    assert early_experiments.chosen(complete, 'paper3') == early_experiments.chosen(settings, 'paper3')
    with pytest.raises(ValueError, match='already open'):
        paper_start.start(run.root, paper='paper2', apply=True, only=['c01'])
    assert complete == run.settings()


def test_first_experiments_and_a_search_pause_are_counted_together(december, monkeypatch, capsys):
    from experiments.papers import enable_augmentation, job_status
    from slurm_scripts import papers_tonight as tonight

    run = december
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    cfg['experiments_search'] = 'pruned'
    cfg['open_search_tasks'] = sorted(plan.PAPER2_DATASETS)
    path.write_text(json.dumps(cfg))
    with run.locked():
        for name in ('ginkgo_acsins', 'ginkgo_hic', 'abcov_kd', 'ginkgo_titer'):
            write_views(cfg, name)
            row = run.row(name)
            reps = run.stage_of(row, 'reps')
            reps['units']['reps']['status'] = 'ok'
            run.close_stage_if_done(name, reps)
            if name != 'ginkgo_titer':
                step = run.stage_of(row, 'search_pruned')
                for work in step['units'].values():
                    work.update(status='failed', attempts=2)
                run.close_stage_if_done(name, step)
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda strict: [])
    monkeypatch.setattr(job_status, '_checked_claims', lambda state: [])
    for applied in (False, True):
        if applied:
            options = ['capped', 'uncapped']
            preview = enable_augmentation.change(run.root, options)
            enable_augmentation.change(run.root, options, apply=preview)
        before = path.read_bytes(), run.path.read_bytes()
        capsys.readouterr()
        tonight.report(run.root)
        out = capsys.readouterr().out.splitlines()
        title = 'First experiments with current searches' if applied else 'Including those experiments'
        forecasts = [line for line in out if line.startswith(title)]
        assert len(forecasts) == 2
        assert forecasts[1].startswith(title + ' with searches paused for ginkgo_acsins, ginkgo_hic | ')
        totals = [int(line.split(' | ')[1].split()[0]) for line in forecasts]
        # Both Ginkgo tasks have donors. AbCoV has none. All four keep their experiments.
        assert totals[0] - totals[1] == 20
        held = next(line for line in out if line.startswith('If new searches for these tasks pause'))
        assert totals[1] > int(held.split(' | ')[1].split()[0])
        tonight.report(run.root, summary=True)
        brief = capsys.readouterr().out
        for name in ('ginkgo_acsins', 'ginkgo_hic', 'abcov_kd'):
            assert f'Failed | {name} | search_pruned | no automatic retry 5' in brief
        assert 'search_f0' not in brief and 'Including those experiments' not in brief
        assert 'With both searches' not in brief and '--pause-task' not in brief
        assert before == (path.read_bytes(), run.path.read_bytes())


def test_tonight_keeps_the_december_run_and_isolated_check_separate(december, monkeypatch, capsys):
    from experiments.papers import enable_augmentation, job_status, worker_queue
    from slurm_scripts import papers_tonight as tonight

    run = december
    settings = run.settings()
    settings['experiments_search'] = 'pruned'
    settings['open_search_tasks'] = sorted(plan.PAPER2_DATASETS)
    path = run.root / ledger.SETTINGS_NAME
    path.write_text(json.dumps(settings))
    task = 'herg_ki'
    check = ledger.PapersLedger(run.root.parent / 'check')
    smoke = ledger.default_settings(check.root / 'cache', None)
    smoke['open']['search_pruned'] = smoke['worker_smoke'] = True
    check.init(plan.build_rows(datasets=[task]), smoke, pointer=False)
    for cfg in [settings, smoke]:
        write_views(cfg, task)
    with run.locked():
        # The December run predates the additional cliff comparisons.
        for entry in run.state['rows'].values():
            if entry['kind'] == 'dataset':
                for key in ('coefficient_overlap', 'substitution_effects', 'prediction_intervals'):
                    run.stage_of(entry, 'paper3')['units'].pop(key, None)
        row = run.row(task)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(task, reps)
        stage = run.stage_of(row, 'search_pruned')
        stage['units']['search_f1'].update(status='running', attempts=1, job='arc:7:a:1')
        stage['units']['search_f2'].update(status='running', attempts=1, job='arc:8:a:1')
        stage['status'] = 'running'

    def checked(state):
        live = state['rows'][task]
        units = run.stage_of(live, 'search_pruned')['units']
        yield 'arc', 'search_pruned', task, 'search_f1', units['search_f1'], 'timeout', 'TIMEOUT', 'short', 40
        yield 'arc', 'search_pruned', task, 'search_f2', units['search_f2'], 'active', 'RUNNING', 'short', None

    monkeypatch.setattr(job_status, '_checked_claims', checked)
    jobs = [dict(cluster='arc', id='45', name=worker_queue.prefix(run.root) + '43200',
                 partition='short', reason='Priority', state='PD', mem_mb=65536)]
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda strict: jobs)
    token = enable_augmentation.change(run.root, ['capped', 'uncapped'])
    sources = [path, run.path, check.path, check.root / ledger.SETTINGS_NAME]
    before = [p.read_bytes() for p in sources]
    capsys.readouterr()
    monkeypatch.setattr(tonight, '_worker_code', lambda repo, run: False)
    tonight.report(run.root, check.root, run.root.parent)
    report = capsys.readouterr().out
    assert 'Estimate after updating the code | With both searches' in report
    assert 'Check the production checkout before adding jobs' in report
    assert '--apply' not in report
    assert 'Paper 2 | absent from this plan | Feature budgets across groups of datasets' in report
    assert 'Paper 3 | absent from this plan | Overlap between coefficients' in report
    assert 'Pruned, original | 0/195 | 1 | 0 | 4' in report
    assert 'Check arc 7 | herg_ki search_pruned search_f1 | TIMEOUT | retry included in ready work' in report
    builds = next(int(line.split(' | ')[-1]) for line in report.splitlines()
                  if line.startswith('Build views | '))
    assert f'Now | {builds + 4} ready' in report
    assert f'First experiments with current searches | {builds + 7} ready' in report
    assert f'With both searches | {builds + 14} ready' in report
    assert f'Including those experiments | {builds + 17} ready' in report
    assert 'four hERG Ki examples still need verification' in report
    assert 'PRODUCTION_PREVIEW=' not in report
    assert f'first attempts {builds + 3} | returned to pending 0 | retries after timeout 1' in report
    assert 'Isolated check | prediction tasks 1 | 10 more' in report
    assert 'Production | prediction tasks 31 | 310 more' in report and token in report
    tonight.main(['--run', str(run.root), '--summary', '--scores', '--track'])
    brief = capsys.readouterr().out
    assert 'Pruned, original | 0/195 | 1 | 0 | 4' in brief
    assert 'Timed out | 1 still marked running | ready again 1' in brief
    assert 'Verified 0 of 0 recorded pruned searches' in brief
    assert f'Now | {builds + 4} ready | waiting ARC jobs 1' in brief
    assert 'Progress | 1 active | 1 needing attention' in brief
    assert 'CHECK JOB | 1 affected | arc:8' in brief
    assert 'First progress check saved' in brief
    assert 'With both searches' not in brief and 'PRODUCTION_PREVIEW' not in brief
    assert '--apply' not in brief and 'First experiments after' not in brief
    assert 'prediction tasks 0/39 | outer folds 0/195 | searches 0/195' in report
    assert 'prediction tasks 0/39 | outer folds 0/195 | searches 0/505' in report
    assert 'c01 1 | c04 1 | s01 1 | opig_moleculeace_cliff_check 0' in report
    assert 'waiting ARC jobs 1' in report
    assert before == [p.read_bytes() for p in sources]
    assert not (run.root / 'cache_pruned_capped').exists()
    assert 'With both searches' in report
    enable_augmentation.change(run.root, ['capped', 'uncapped'], apply=token)
    capsys.readouterr()
    tonight.report(run.root)
    repeat = capsys.readouterr().out
    assert 'both already planned' in repeat and 'With both searches' not in repeat
    assert 'Pruned, capped | 0/155 | 0 | 0 | 5' in repeat
    assert 'Pruned, uncapped | 0/155 | 0 | 0 | 5' in repeat
    fast = enable_augmentation.change(run.root, ['capped', 'uncapped'], fast_uncapped=True)
    assert fast != token
    capsys.readouterr()
    monkeypatch.setattr(tonight, '_worker_code', lambda folder, run: True)
    tonight.report(run.root, worker_repo=run.root.parent, fast_uncapped=True)
    preview = capsys.readouterr().out
    assert f'--methods capped uncapped --fast-uncapped --apply {fast}' in preview
    assert f'PRODUCTION_PREVIEW={fast}' in preview
    assert 'Fast uses uncapped' in preview and '0 more capped' in preview
    assert 'augmentation' not in run.settings()['searches']['fast']
    from experiments.papers import search_start
    search_start.start(run.root, ['search_fast'])
    text = capsys.readouterr().out
    assert 'pruned searches across 70 folds' in text
    assert '505 pruned folds' not in text


def test_first_experiments_remain_visible_when_a_search_preview_fails(december, monkeypatch, capsys):
    from slurm_scripts import papers_tonight as tonight

    run = december
    path = run.root / ledger.SETTINGS_NAME
    cfg = run.settings()
    cfg['experiments_search'] = 'pruned'
    cfg['open_search_tasks'] = sorted(plan.PAPER2_DATASETS)
    path.write_text(json.dumps(cfg))
    write_views(cfg, 'herg_ki')
    with run.locked():
        reps = run.stage_of(run.row('herg_ki'), 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done('herg_ki', reps)
    before = [p.read_bytes() for p in (run.path, path)]
    monkeypatch.setattr(tonight.queue, 'my_jobs', lambda strict: [])
    monkeypatch.setattr(tonight, '_worker_code', lambda repo, run: True)
    with pytest.raises(ValueError, match='incomplete previews'):
        tonight.report(run.root, check=run.root, worker_repo=run.root.parent)
    report = capsys.readouterr().out
    assert 'Isolated check | Expected a separate search check' in report
    assert 'c01 1 | c04 1 | s01 1' in report
    assert 'First experiments with current searches' in report and 'With both searches' in report
    assert '--apply' not in report and 'PRODUCTION_PREVIEW=' not in report
    assert before == [p.read_bytes() for p in (run.path, path)]

    def unavailable(*args, **kwargs):
        raise ValueError('previous fast work')
    monkeypatch.setattr(tonight, '_augment', unavailable)
    with pytest.raises(ValueError, match='incomplete previews'):
        tonight.report(run.root, worker_repo=run.root.parent)
    report = capsys.readouterr().out
    assert 'Production search preview | previous fast work' in report
    assert 'c01 1 | c04 1 | s01 1' in report
    assert '--apply' not in report and 'PRODUCTION_PREVIEW=' not in report
    assert before == [p.read_bytes() for p in (run.path, path)]


def test_fold_totals_need_every_requested_condition(december):
    from experiments.papers import main_augmentation as aug
    run = december
    settings = run.settings()
    settings['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    for name, row in run.state['rows'].items():
        if row['kind'] == 'dataset':
            step = run.stage_of(row, 'search_pruned')
            step['units'] = {k: {'status': 'ok'} for k in aug.keys(settings, name, range(5))}
    units = run.stage_of(run.row('herg_ki'), 'search_pruned')['units']
    units['search_f0__uncapped']['status'] = 'running'
    assert 'prediction tasks 38/39 | outer folds 194/195 | searches 504/505' in aug.progress(
        run.state, settings)
    del units['search_f0__uncapped']
    summary = aug.progress(run.state, settings)
    assert 'outer folds 194/195 | searches 504/505' in summary
    assert 'Check planned searches for herg_ki' in summary


def test_worker_code_compares_both_checkouts_without_running_them(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from slurm_scripts import papers_tonight as tonight

    here = tonight.TESTS.parent
    changes = {tmp_path: '', here: ''}

    def git(args, **kwargs):
        assert args[:2] == ['git', '-C']
        directory = type(tmp_path)(args[2])
        if args[4] == 'rev-parse':
            return SimpleNamespace(stdout=('1' if directory == here else '2') * 40)
        if args[4] == 'ls-files':
            assert args[5:8] == ['--others', '-z', '--']
            assert 'tests/experiments/papers/*.py' in args
            return SimpleNamespace(stdout='')
        assert args[4] == 'diff' and '--name-only' in args
        assert {'tests/precompute_reps.py', 'tests/experiments/decided_grid.json',
                ':(glob)tests/experiments/*.py', 'tests/experiments/pretrain_rep/*.py',
                'tests/slurm_scripts/ledgers_worker.sh'} <= set(args)
        assert args[7] == ('HEAD' if directory == here else '1' * 40)
        return SimpleNamespace(stdout=changes[directory])

    monkeypatch.setattr(tonight.subprocess, 'run', git)
    assert tonight._worker_code(tmp_path)
    for path in ('tests/experiments/papers/ledger.py', 'tests/experiments/decided_grid.json',
                 'tests/experiments/run_dataset.py', 'tests/precompute_reps.py'):
        changes[tmp_path] = path
        assert not tonight._worker_code(tmp_path)
    changes[tmp_path], changes[here] = '', 'tests/experiments/papers/worker.py'
    assert not tonight._worker_code(tmp_path)
    assert 'waiting jobs from' in capsys.readouterr().out

def test_paper_results_distinguish_planned_absent_and_invalid(december, capsys):
    from experiments.papers import paper_results

    run = december
    before = {p: p.read_bytes() for p in (run.root / ledger.SETTINGS_NAME, run.path, run.events, run.md)}
    with pytest.raises(SystemExit) as exc:
        ledger.main(['--run', str(run.root), 'paper-results', '2'])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert 'Total | 0/877' in out and 'c08 Prediction intervals and sets | 0/39' in out
    assert 'c03 Feature budgets' in out.split('Absent from this plan')[1]
    assert 'meta Combining models with their own hybrids | 0/195' in out
    assert paper_results.run(run.root, 3) == 0
    out = capsys.readouterr().out
    assert 'Total | 0/1040' in out and 'Total | 0/800' in out
    assert 'coefficient_overlap' in out.split('Absent from this plan')[1]
    assert 'opig_moleculeace_cliff_check Independent MoleculeACE comparison | 0/1' in out
    assert before == {p: p.read_bytes() for p in before}

    state = json.loads(run.path.read_text())
    units = run.stage_of(state['rows']['logd'], 'paper2')['units']
    units['c01']['status'] = 'ok'
    units['c04']['status'] = 'running'
    units.pop('c02')
    run.path.write_text(json.dumps(state))
    assert paper_results.run(run.root, 2, verify=True) == 1
    out = capsys.readouterr().out
    assert 'Invalid | logd paper2 c01' in out
    assert 'Missing | logd paper2 c02' in out
    assert 'Total | 0/876 | 1 | 0 | 0 | 874 | 1 missing | 1 invalid' in out
    assert 'marked running' in out and 'Use audit --jobs' in out
