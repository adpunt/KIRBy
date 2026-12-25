"""The Papers 2 and 3 ledger: plan, the gate in RUN_SETTINGS.json, the hold
on datasets whose models are not recorded, the run's own cache, the full
search space switch, and worker processes draining a run.

Run: python -m pytest tests/test_papers_ledger.py -q
No experiment runs. Unit commands report synthetic search summaries.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO / 'src', HERE, HERE / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.papers import ledger as PL   # noqa: E402
from experiments.papers import plan as P      # noqa: E402
from experiments.papers import pretraining_inputs as PI  # noqa: E402

DS = ('herg_ki', 'logd')
SEARCH_STEPS_WITH_VALUES = P.ACTIVE_SEARCH_STEPS


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    shared = tmp_path / 'thesis_cache'
    for d in ('rep_cache', 'result_db', 'baselines', 'QM9', 'tcga', 'pdv_stale_20260918'):
        (shared / d).mkdir(parents=True)
    (shared / 'result_db' / 'herg_ki.db').write_text('thesis')
    return tmp_path


def make(env, names=DS):
    from experiments.papers.representation_cache import link_verified

    root = env / 'run'
    cache = root / 'cache'
    # Both init and worker-smoke establish private view folders before
    # linking other shared files. A symlink to the whole folder is unsafe.
    link_verified(cache, env / 'thesis_cache', names)
    PL.prepare_cache(cache, env / 'thesis_cache')
    L = PL.PapersLedger(root)
    L.init(P.build_rows(names), PL.default_settings(cache, env / 'thesis_cache'))
    return L


def set_open(L, **steps):
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s['open'].update(steps)
    p.write_text(json.dumps(s))


def stage(L, ds, name):
    return L.stage_of(L.state['rows'][ds], name)


def test_plan_steps(env):
    L = make(env)
    r = L.state['rows']['herg_ki']
    assert [s['name'] for s in r['stages']] == list(P.STEPS)
    assert stage(L, 'herg_ki', P.LEGACY_FULL_STEP) is None
    for st in P.ACTIVE_SEARCH_STEPS:
        assert list(stage(L, 'herg_ki', st)['units']) == [f'search_f{i}' for i in range(5)]
    p2 = stage(L, 'herg_ki', 'paper2')['units']
    assert 'c02' in p2 and 's03' in p2 and 'c03' not in p2
    assert r['papers'] == [2, 3]


def test_show_can_print_one_search_step_without_changing_the_run(env, capsys):
    run = make(env)
    before = run.path.read_bytes()
    args = ['--run', str(run.root), 'show', 'logd', '--step']
    PL.main([*args, 'search_pruned'])
    out = capsys.readouterr().out
    assert '== search_pruned:' in out and 'search_fast' not in out
    assert out.count('search_f') == 5
    with pytest.raises(SystemExit, match='has no step'):
        PL.main([*args, 'unknown'])
    assert run.path.read_bytes() == before


def test_show_allows_a_reader_to_close_the_pipe_early(env):
    run = make(env)
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, 'wb') as pipe:
        result = subprocess.run([sys.executable, '-u', PL.__file__, '--run', str(run.root),
                                 'show', 'logd'], stdout=pipe, stderr=subprocess.PIPE,
                                timeout=60)
    assert result.returncode == 0, result.stderr
    assert b'BrokenPipeError' not in result.stderr


def test_full_comparison_wall_uses_only_completed_folds_of_this_task_and_model(env, monkeypatch):
    from experiments import worker
    monkeypatch.setattr(worker, 'unit_estimate', lambda *a: pytest.fail('unrelated timing'))
    L = make(env)
    row = L.row('logd')
    units = stage(L, 'logd', 'full_check')['units']
    key = next(iter(units))
    other = next(k for k in units if k.endswith('__f0') and k != key)
    units[other].update(status='ok', seconds=2000)
    match = units[key.replace('__f0', '__f1')]
    match.update(status='failed', seconds=2000)
    L.set_remaining_wall(1000)
    assert L.fits_wall('full_check', key, row=row)
    match.update(status='ok', seconds=900)
    assert not L.fits_wall('full_check', key, row=row)
    match.update(seconds=500)
    assert L.fits_wall('full_check', key, row=row)


def test_paper2_only_dataset_has_no_paper3(env):
    L = make(env, ('humanness_therapeutic',))
    assert stage(L, 'humanness_therapeutic', 'paper3')['status'] == 'empty'


def test_cache_links_reps_and_leaves_searches_empty(env):
    cache = env / 'run' / 'cache'
    PL.prepare_cache(cache, env / 'thesis_cache')
    assert (cache / 'rep_cache').is_symlink() and (cache / 'QM9').is_symlink()
    assert not (cache / 'result_db').exists() and not (cache / 'baselines').exists()
    assert not (cache / 'tcga').exists() and not (cache / 'pdv_stale_20260918').exists()
    # the thesis cache is untouched
    assert (env / 'thesis_cache' / 'result_db' / 'herg_ki.db').read_text() == 'thesis'


def set_field(L, **kw):
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s.update(kw)
    p.write_text(json.dumps(s))


def close_step(L, ds, name):
    if name == 'reps':
        from _papers_search_fixture import write_views
        write_views(L.settings(), ds)
    for u in stage(L, ds, name)['units'].values():
        u['status'] = 'ok'
    L.close_stage_if_done(ds, stage(L, ds, name))


def test_only_reps_runs_until_steps_are_opened(env):
    L = make(env)
    with L.locked():
        row = L.row('herg_ki')
        assert [s['name'] for s in L.open_stages(row)] == ['reps']
        close_step(L, 'herg_ki', 'reps')
        assert L.open_stages(row) == []
        # named by hand: still held
        assert L.runnable_units(row, stage(L, 'herg_ki', 'paper2'), only_unit='c02') == []
    set_open(L, search_pruned=True, search_fast=True, search_full=True,
             search_reps_excluded=True)
    with L.locked():
        row = L.row('herg_ki')
        # search_reps_excluded is at the back of the queue (plan.BACK_OF_QUEUE),
        # so opening it does not put it beside the other three searches while
        # any dataset still has work a job could start.
        front = [st for st in SEARCH_STEPS_WITH_VALUES if st not in P.BACK_OF_QUEUE]
        assert [s['name'] for s in L.open_stages(row)] == front
        assert 'back of the queue' in L.hold_reason(
            row, stage(L, 'herg_ki', f'search_{P.REPS_EXCLUDED_SEARCH}'))
        for st in SEARCH_STEPS_WITH_VALUES:
            close_step(L, 'herg_ki', st)
        assert L.open_stages(row) == []
    set_open(L, paper2=True)
    with L.locked():     # open, but no search chosen
        assert L.open_stages(L.row('herg_ki')) == []
        assert 'experiments_search' in L.hold_reason(L.row('herg_ki'), stage(L, 'herg_ki', 'paper2'))
    set_field(L, experiments_search='fast')
    with L.locked():
        assert L.open_stages(L.row('herg_ki')) == []
        assert 'experiments_search=pruned' in L.hold_reason(L.row('herg_ki'), stage(L, 'herg_ki', 'paper2'))
    set_field(L, experiments_search='pruned')
    with L.locked():
        assert [s['name'] for s in L.open_stages(L.row('herg_ki'))] == ['paper2']


def test_experiments_wait_for_the_chosen_search_only(env):
    L = make(env)
    set_open(L, paper2=True)
    set_field(L, experiments_search='pruned')
    with L.locked():
        close_step(L, 'herg_ki', 'reps')
        row = L.row('herg_ki')
        assert [s['name'] for s in L.open_stages(row)] == ['paper2']
        assert set(L.runnable_units(row, stage(L, 'herg_ki', 'paper2'))) == {'c01', 'c04'}
        close_step(L, 'herg_ki', 'search_pruned')
        assert [s['name'] for s in L.open_stages(L.row('herg_ki'))] == ['paper2']


def test_each_search_has_its_own_cache_and_settings(env):
    L = make(env)
    from experiments.papers import worker as W
    seen = {}
    row = L.state['rows']['herg_ki']
    for st in SEARCH_STEPS_WITH_VALUES:
        argv, e, _ = W.command_for('herg_ki', row, st, 'search_f3', L.root)
        assert argv[-3:] == ['3', '--n-folds', '5'] and 'KIRBY_RUN' not in e
        seen[st] = e
    assert len({e['KIRBY_CACHE_DIR'] for e in seen.values()}) == 3
    assert seen['search_pruned']['KIRBY_SEARCH_PRUNING'] == 'calibrated'
    assert seen['search_reps_excluded']['KIRBY_SEARCH_PRUNING'] == 'none'
    assert seen['search_fast']['KIRBY_SEARCH_SPACE'] == 'fast'
    assert seen['search_reps_excluded']['KIRBY_SEARCH_SPACE'] == 'full'
    with pytest.raises(ValueError, match='inspection only'):
        W.command_for('herg_ki', row, 'search_full', 'search_f3', L.root)


def test_replan_keeps_finished_units(env):
    L = make(env)
    with L.locked():
        L.state['rows']['herg_ki']['stages'].insert(1, {'name': 'check', 'status': 'empty', 'units': {}})
        close_step(L, 'herg_ki', 'reps')
        L.replan()
        names = [s['name'] for s in L.row('herg_ki')['stages']]
        assert names == list(P.STEPS)
        assert stage(L, 'herg_ki', 'reps')['units']['reps']['status'] == 'ok'


def test_failed_reps_hold_the_searches(env):
    L = make(env)
    set_open(L, search_pruned=True)
    with L.locked():
        u = stage(L, 'logd', 'reps')['units']['reps']
        u.update(status='failed', attempts=2)
        L.close_stage_if_done('logd', stage(L, 'logd', 'reps'))
        assert stage(L, 'logd', 'reps')['status'] == 'done_with_failures'
        assert L.open_stages(L.row('logd')) == []
        assert 'failed to build' in L.hold_reason(L.row('logd'), stage(L, 'logd', 'search_pruned'))


def test_future_work_holds_a_dataset(env):
    L = make(env)
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s['future_work'] = ['logd']
    p.write_text(json.dumps(s))
    with L.locked():
        assert L.open_stages(L.row('logd')) == []
        assert L.open_stages(L.row('herg_ki'))


def test_unrecorded_models_hold_every_step_but_reps(env, monkeypatch):
    L = make(env)
    set_open(L, search_pruned=True)
    monkeypatch.setattr(P, 'models_recorded', lambda ds: ds != 'logd')
    with L.locked():
        row = L.row('logd')
        close_step(L, 'logd', 'reps')
        assert L.open_stages(row) == []
        assert 'not recorded' in L.hold_reason(row, stage(L, 'logd', 'search_pruned'))


def _herg_grid_from_search(ledger, sizes=None):
    from test_paper2_vector import c02
    from experiments.papers import pruned_winners
    inputs = [pruned_winners.load(ledger.root, ledger.settings(), 'herg_ki', i)['input_record']
              for i in range(5)]
    result = c02('herg_ki', sizes, widths=inputs[0]['widths'])
    for data, saved in zip(result['per_fold'], inputs):
        data['training_views'] = saved['training_views']
        data['training_view_widths'] = {k: saved['widths'][k] for k in saved['training_views']}
    return result


def test_ok_needs_a_result_file(env):
    L = make(env)
    with L.locked():
        L.finish_unit('herg_ki', 'paper2', 'c02', 'ok', seconds=1, rc=0)
        assert stage(L, 'herg_ki', 'paper2')['units']['c02']['status'] == 'failed'
    d = L.root / 'complexity' / 'c02_complexity_matching_grid'
    d.mkdir(parents=True)
    from _papers_search_fixture import write_scores
    for i in range(5):
        write_scores(L.root, 'herg_ki', 'pruned', i, winners=True)
    complete = _herg_grid_from_search(L)
    folds = complete['per_fold']
    for result, status in [({'result_status': 'ok'}, 'failed'),
                           (dict(complete, dataset='logd'), 'failed'),
                           (dict(complete, per_fold=folds[:-1]), 'failed'),
                           (complete, 'ok')]:
        (d / 'herg_ki.json').write_text(json.dumps(result))
        with L.locked():
            L.reset_unit('herg_ki', 'c02')
            L.finish_unit('herg_ki', 'paper2', 'c02', 'ok', seconds=1, rc=0)
            assert stage(L, 'herg_ki', 'paper2')['units']['c02']['status'] == status


def test_progress_table(env):
    L = make(env)
    with L.locked():
        stage(L, 'herg_ki', 'reps')['units']['reps'].update(status='ok', seconds=7200)
        stage(L, 'herg_ki', 'search_pruned')['units']['search_f0'].update(status='running')
        stage(L, 'herg_ki', 'search_fast')['units']['search_f1'].update(status='failed')
    lines = PL.render_progress(L.state).splitlines()
    assert lines[0].split() == ['dataset', 'reps', 'search_pruned', 'search_fast', 'full_check', 'reduced_check',
                                'pretraining_searches', 'search_reps_excluded', 'paper2', 'pretraining',
                                'paper3', 'paper3_noise_rest', 'running', 'failed', 'skipped',
                                'hours']
    row = next(x.split() for x in lines if x.startswith('herg_ki'))
    n2, npt, n3, nr = (len(stage(L, 'herg_ki', s)['units'])
                       for s in ('paper2', P.PRETRAINING_STEP, 'paper3',
                                 P.NOISE_REST_STEP))
    # One pretraining unit per outer fold per objective, so the step plans 20.
    assert npt == len(P.PRETRAINING_OBJECTIVES) * 5 == 20
    assert row == ['herg_ki', '1/1', '0/5', '0/5', '0/10', '0/10', '0/5', '0/5', f'0/{n2}', f'0/{npt}',
                   f'0/{n3}', f'0/{nr}', '1', '1', '0', '2.0']


def test_full_search_space(monkeypatch):
    from experiments import decided_grid as g
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    gen = g.decided_search('herg_ki', 'general')
    dist = g.decided_search('herg', 'general_distance')
    assert gen['budgets'] == [10, 25, 50, 100, 250, 500, 1000, 2000]
    assert gen['importance_methods'] == ['deeplift', 'lightgbm_gain', 'treeshap']
    assert gen['rep_counts'] == [2, 3, 5, None]
    assert gen['models'] == g._table()['herg_ki']['general']['models']
    assert dist['models'][-1] == 'knn' and 'knn' in dist['internal_evaluators']
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    assert g.search_pruning_mode() == 'calibrated'
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'decided')
    assert g.search_pruning_mode() is None
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'fast')
    f = g.decided_search('herg_ki', 'general')
    assert f['importance_methods'] == ['lightgbm_gain'] and f['rep_counts'] == [3, None]
    assert f['models'] == gen['models'] and f['speed'] == 'fast'
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'decided')
    assert g.decided_search('herg_ki', 'general') == g._table()['herg_ki']['general']


def test_three_workers_drain_reps_and_searches(env):
    """Three worker processes, commands stubbed: every reps and search unit
    ends ok once; nothing behind the gate starts."""
    L = make(env)
    set_open(L, search_pruned=True, search_fast=True, search_full=True,
             search_reps_excluded=True)
    from _papers_search_fixture import search_stub, write_scores, write_views
    for ds in DS:
        write_views(L.settings(), ds)
        for step in SEARCH_STEPS_WITH_VALUES:
            for i in range(5):
                write_scores(L.root, ds, step.removeprefix('search_'), i,
                             complete_general=step == 'search_reps_excluded',
                             winners=step == 'search_pruned')
    e = dict(os.environ, KW_RUNNER_CMD=search_stub(L.root, DS), KIRBY_PAPERS_RUN=str(L.root))
    cmd = [sys.executable, str(REPO / 'tests/experiments/papers/worker.py'), '--no-sync']
    procs = [subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for _ in range(3)]
    outs = [p.communicate(timeout=900)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), outs
    L.load()
    for ds in DS:
        for name in ('reps',) + SEARCH_STEPS_WITH_VALUES:
            us = stage(L, ds, name)['units'].values()
            assert all(u['status'] == 'ok' and u['attempts'] == 1 for u in us), (ds, name)
        assert all(u['status'] == 'pending' for u in stage(L, ds, 'paper2')['units'].values())


# ── The meta-learner, a Paper 2 experiment (2026-11-05) ────────────────────

def set_meta(L, **kw):
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s['meta_learner'].update(kw)
    p.write_text(json.dumps(s))


def _ready_for_paper2(L, ds='herg_ki'):
    """The paper2 step open, the search chosen and done, reps done."""
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s['open']['paper2'] = True
    s['experiments_search'] = 'pruned'
    p.write_text(json.dumps(s))
    with L.locked():
        stage(L, ds, 'reps')['status'] = 'done'
        for u in stage(L, ds, 'search_pruned')['units'].values():
            u['status'] = 'ok'


META_KEYS = [f'meta_f{i}' for i in range(5)]


def test_meta_learner_is_in_the_paper2_step_and_no_step_of_its_own(env):
    L = make(env)
    assert P.STEPS == ('reps', 'search_pruned', 'search_fast', 'full_check', 'reduced_check',
                       'pretraining_searches', 'search_reps_excluded', 'paper2', 'pretraining', 'paper3',
                       'paper3_noise_rest')
    units = list(stage(L, 'herg_ki', 'paper2')['units'])
    assert units[-5:] == META_KEYS
    assert not set(META_KEYS) & set(stage(L, 'herg_ki', 'paper3')['units'])
    assert P.unit_category('meta_f0') == 'meta_learner'


def test_meta_learner_settings_are_only_what_she_has_written(env):
    L = make(env)
    m = L.settings()['meta_learner']
    assert m['datasets'] == []
    assert m['inner_folds'] == 5 and m['min_rows'] == 500
    assert m['net_sizes'] == ['dnn_small', 'dnn_wide']


def test_opening_paper2_runs_the_others_and_holds_it_until_named(env, monkeypatch):
    monkeypatch.setattr(P, 'models_recorded', lambda ds: True)
    L = make(env)
    _ready_for_paper2(L)
    r = L.state['rows']['herg_ki']
    s = stage(L, 'herg_ki', 'paper2')
    L.settings()
    units = L.runnable_units(r, s)
    # These two experiments use the original views. Neither needs a hybrid winner.
    assert set(units) == {'c01', 'c04'}
    assert 'not named' in L.unit_hold_reason(r, s, 'meta_f0')
    assert not set(META_KEYS) & set(L.runnable_units(r, s))
    set_meta(L, datasets=['herg_ki'])
    L.settings()
    assert 'paper2.meta_learners' in L.unit_hold_reason(r, s, 'meta_f0')
    assert not set(META_KEYS) & set(L.runnable_units(r, s))
    set_field(L, paper2=dict(L.settings()['paper2'], meta_learners=['ridge_a1']))
    L.settings()
    assert 'waiting for standard pruned scores' in L.unit_hold_reason(r, s, 'meta_f0')
    from _papers_search_fixture import write_scores
    for i in range(5):
        write_scores(L.root, 'herg_ki', 'pruned', i, winners=True)
    assert 'waiting for c02' in L.unit_hold_reason(r, s, 'meta_f0')
    assert 'c02' in L.runnable_units(r, s)
    assert not set(META_KEYS) & set(L.runnable_units(r, s))
    s['units']['c02']['status'] = 'ok'
    path = P.result_file(L.root, 'paper2', 'herg_ki', 'c02')
    path.parent.mkdir(parents=True, exist_ok=True)
    assert 'Cannot verify c02' in L.unit_hold_reason(r, s, 'meta_f0')
    from test_paper2_vector import c02
    check = c02('herg_ki')
    del check['per_fold'][0]['n_train']
    path.write_text(json.dumps(check))
    assert 'Cannot verify c02' in L.unit_hold_reason(r, s, 'meta_f0')
    check = _herg_grid_from_search(L, [249, 251, 250, 250, 250])
    path.write_text(json.dumps(check))
    assert 'gp accepts at most 1000 training samples' in L.unit_hold_reason(r, s, 'meta_f0')
    assert 'meta_f0' not in L.runnable_units(r, s)
    assert 'meta_f1' in L.runnable_units(r, s)
    assert 'meta_f2' in L.runnable_units(r, s)
    check = _herg_grid_from_search(L, [250] * 5)
    path.write_text(json.dumps(check))
    assert L.unit_hold_reason(r, s, 'meta_f0') is None
    assert 'meta_f0' in L.runnable_units(r, s)
    path.write_text(json.dumps(c02('logd')))
    assert 'Cannot verify c02' in L.unit_hold_reason(r, s, 'meta_f0')
    assert not set(META_KEYS) & set(L.runnable_units(r, s))
    assert not any(s['units'][key]['attempts'] for key in META_KEYS)
    other = L.state['rows']['logd']
    assert 'not named' in L.unit_hold_reason(other, stage(L, 'logd', 'paper2'), 'meta_f0')


def test_meta_learner_command_carries_every_setting(env):
    from experiments.papers import worker as W
    L = make(env)
    _ready_for_paper2(L)
    args = ('herg_ki', L.row('herg_ki'), 'paper2', 'meta_f2', L.root)
    before = sorted((L.root / P.META_DIR).glob('*'))
    with pytest.raises(ValueError, match='not named'):
        W.command_for(*args)
    argv, variables, _ = W.command_for(*args, verify_only=True)
    assert 'KIRBY_PAPERS_EXTRA_SEARCH' in variables
    assert 'meta_learner_own_hybrids.py' in argv[2]
    assert L.settings()['meta_learner']['datasets'] == []
    assert sorted((L.root / P.META_DIR).glob('*')) == before
    set_meta(L, net_sizes=['dnn_small'], datasets=['herg_ki'])
    with pytest.raises(ValueError, match='net_sizes'):
        W.command_for(*args, verify_only=True)
    set_field(L, paper2=dict(L.settings()['paper2'], meta_learners=['ridge_a1']))
    assert 'net_sizes' in PL.meta_learner_hold(L.settings(), 'herg_ki')
    with pytest.raises(ValueError, match='net_sizes'):
        W.command_for('herg_ki', L.state['rows']['herg_ki'], 'paper2', 'meta_f2', L.root)
    set_meta(L, net_sizes=['dnn_small', 'dnn_wide'])
    argv, e, out = W.command_for('herg_ki', L.state['rows']['herg_ki'], 'paper2',
                                 'meta_f2', L.root)
    assert argv[1:3] == ['-u', str(HERE / 'experiments' / 'papers' / 'meta_learner_own_hybrids.py')]
    assert argv[argv.index('--fold') + 1] == '2'
    assert argv[argv.index('--inner-folds') + 1] == '5'
    assert argv[argv.index('--min-rows') + 1] == '500'
    assert argv[argv.index('--candidates') + 1].endswith('ngboost,dnn_small,dnn_wide')
    assert json.loads(e['KIRBY_PAPER2_META_LEARNERS']) == ['ridge_a1']
    assert e['KIRBY_SEARCH_SPACE'] == 'full'
    assert e['KIRBY_CACHE_DIR'].endswith('_pruned')


def test_other_paper2_units_keep_their_command(env):
    from experiments.papers import worker as W
    L = make(env)
    _ready_for_paper2(L)
    argv, _, _ = W.command_for('herg_ki', L.state['rows']['herg_ki'], 'paper2', 'c02', L.root)
    assert 'run_dataset.py' in argv[2] and argv[argv.index('--experiments') + 1] == 'c02'


def test_meta_learner_ok_needs_its_result_file(env):
    from _papers_search_fixture import write_scores
    L = make(env)
    _ready_for_paper2(L)
    for i in range(5):
        write_scores(L.root, 'herg_ki', 'pruned', i, winners=True)
    set_meta(L, datasets=['herg_ki'])
    set_field(L, paper2=dict(L.settings()['paper2'], meta_learners=['ridge_a1']))
    cfg = L.settings()['meta_learner']
    with L.locked():
        L.finish_unit('herg_ki', 'paper2', 'meta_f0', 'ok', seconds=1, rc=0)
        assert stage(L, 'herg_ki', 'paper2')['units']['meta_f0']['status'] == 'failed'
    f = L.root / P.META_DIR / 'herg_ki__meta_f0.json'
    skipped = dict(result_status='skipped', reason='below min_rows')
    candidates = cfg['candidate_models'] + cfg['net_sizes']
    from test_paper2_vector import meta_result
    complete = dict(meta_result('herg_ki', candidates),
                    reduced_search_id=L.reduced_search_ids('herg_ki')['herg_ki'])
    for result, status in [(skipped, 'failed'),
                           (dict(skipped, dataset='herg_ki', fold=1), 'failed'),
                           (dict(skipped, dataset='herg_ki', fold=0), 'skipped'),
                           (dict(complete, reduced_search_id='old'), 'failed'),
                           (dict(complete, learners_requested=['equal_weights']), 'failed'),
                           (dict(complete, top_models=candidates[:4]), 'failed'),
                           (complete, 'ok')]:
        f.write_text(json.dumps(result))
        with L.locked():
            L.reset_unit('herg_ki', 'meta_f0')
            L.finish_unit('herg_ki', 'paper2', 'meta_f0', 'ok', seconds=1, rc=0)
            assert stage(L, 'herg_ki', 'paper2')['units']['meta_f0']['status'] == status


def test_extend_all_adds_the_units_to_an_older_run_and_keeps_settings(env):
    L = make(env)
    set_open(L, search_full=True)
    with L.locked():
        for k in META_KEYS:
            for ds in DS:
                del stage(L, ds, 'paper2')['units'][k]
        stage(L, 'herg_ki', 'reps')['units']['reps'].update(status='ok')
    PL.main(['--run', str(L.root), 'extend', '--all'])
    L2 = PL.PapersLedger(L.root)
    L2.load()
    assert set(META_KEYS) <= set(stage(L2, 'herg_ki', 'paper2')['units'])
    assert stage(L2, 'herg_ki', 'reps')['units']['reps']['status'] == 'ok'
    assert L2.settings()['open']['search_full'] is True


def test_init_can_leave_the_live_run_pointer_alone(env, tmp_path):
    # A run made to try the new steps out must not become the live run.
    pointer = PL.CURRENT_PAPERS_FILE
    before = pointer.read_text() if pointer.exists() else None
    root = tmp_path / 'try_it_out'
    PL.main(['--run', str(root), 'init', '--datasets', 'herg_ki', '--no-pointer'])
    assert (root / 'ledger.json').exists()
    after = pointer.read_text() if pointer.exists() else None
    assert after == before


def test_extend_writes_the_blocks_an_older_settings_file_has_no_entry_for(env):
    # A run started before the fourth search and the pretraining step existed:
    # its settings file has neither block, and extend adds the units of both.
    # Without the blocks a unit of the fourth search reaches settings_env and
    # fails on a missing key instead of being held by its own name.
    L = make(env)
    sp = L.root / PL.SETTINGS_NAME
    st = json.loads(sp.read_text())
    del st['searches'][P.REPS_EXCLUDED_SEARCH]
    del st['open'][f'search_{P.REPS_EXCLUDED_SEARCH}']
    del st['open'][P.PRETRAINING_STEP]
    del st['pretraining']
    sp.write_text(json.dumps(st, indent=1) + '\n')

    PL.main(['--run', str(L.root), 'extend', '--all'])

    back = json.loads(sp.read_text())
    assert back['searches'][P.REPS_EXCLUDED_SEARCH][P.REPS_EXCLUDED_KEY] == list(
        P.REPS_EXCLUDED_REPS)
    assert back['open'][f'search_{P.REPS_EXCLUDED_SEARCH}'] is False
    assert back['open'][P.PRETRAINING_STEP] is False
    for key, value in PI.defaults().items():
        assert back['pretraining'][key] == value
    # The fourth search's units can now build an environment.
    PL.settings_env(back, P.REPS_EXCLUDED_SEARCH)


def test_extend_never_changes_a_value_the_settings_file_already_holds(env):
    L = make(env)
    sp = L.root / PL.SETTINGS_NAME
    st = json.loads(sp.read_text())
    del st['pretraining']['molecule_lists']
    st['pretraining']['molecule_list'] = '/data/somewhere/her_list.smi'
    st['open'][P.PRETRAINING_STEP] = True
    st['searches'][P.REPS_EXCLUDED_SEARCH]['space'] = 'fast'
    sp.write_text(json.dumps(st, indent=1) + '\n')

    PL.main(['--run', str(L.root), 'extend', '--all'])

    back = json.loads(sp.read_text())
    assert back['pretraining']['molecule_list'] == '/data/somewhere/her_list.smi'
    assert back['pretraining']['molecule_lists'] == {'chembl': None, 'chembl_zinc15': None}
    assert 'molecule_lists.chembl' in PI.hold(back['pretraining'], 'chembl_activity')
    assert back['open'][P.PRETRAINING_STEP] is True
    assert back['searches'][P.REPS_EXCLUDED_SEARCH]['space'] == 'fast'


def _meta_data(task, seed=0, n=120):
    rng = np.random.default_rng(seed)
    if task == 'regression':
        y = rng.normal(size=n)
        X = np.column_stack([y + rng.normal(scale=s, size=n) for s in (0.2, 0.5, 2.0)])
        return X, y
    y = rng.integers(0, 2, size=n)
    p = np.clip(y[:, None] + rng.normal(scale=0.3, size=(n, 3)), 0.01, 0.99)
    X = np.empty((n, 6))
    X[:, 0::2], X[:, 1::2] = 1 - p, p
    return X, y


def test_every_meta_learner_runs_on_both_tasks_without_a_choice_being_made():
    from sklearn.metrics import mean_squared_error, roc_auc_score
    from experiments.papers import meta_learner_own_hybrids as M
    splits = [(np.where(np.arange(100) % 4 != i)[0], np.where(np.arange(100) % 4 == i)[0])
              for i in range(4)]
    X, y = _meta_data('regression')
    r = M.score_meta_learners(X[:100], y[:100], X[100:], y[100:], splits, metric_fn=mean_squared_error)
    assert set(r) == set(M.META_LEARNERS)
    assert not [k for k, v in r.items() if v['error']], r
    assert all(v['train_rows_cv_score'] is not None for v in r.values())
    # The informative model dominates, so constrained weights beat equal ones.
    assert r['simplex_weights']['heldout_score'] < r['equal_weights']['heldout_score']
    X, y = _meta_data('classification')
    r = M.score_meta_learners(X[:100], y[:100], X[100:], y[100:], splits, metric_fn=roc_auc_score,
                              classes=np.array([0, 1]), needs_proba=True)
    assert not [k for k, v in r.items() if v['error']], r


def test_simplex_weights_are_nonnegative_and_sum_to_one():
    from experiments.papers import meta_learner_own_hybrids as M
    X, y = _meta_data('regression')
    w = M.SimplexWeights().fit(X, y).w
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-6 and w[0] > w[2]


def test_top_models_follows_the_metric_direction():
    from experiments.papers import meta_learner_own_hybrids as M
    s = {m: {'entry': {}, 'score': v, 'lower_is_better': True}
         for m, v in zip('abcdefg', (7, 6, 5, 4, 3, 2, 1))}
    s['z'] = {'entry': None, 'score': None}
    assert M.top_models(s) == ['g', 'f', 'e', 'd', 'c']
    for r in s.values():
        r['lower_is_better'] = False
    assert M.top_models(s) == ['a', 'b', 'c', 'd', 'e']


def test_a_candidates_search_never_shares_a_file_with_the_ledgers():
    from experiments.papers import meta_learner_own_hybrids as M
    assert M.candidate_suffix('xgboost') == 'meta_xgboost'
    assert M.candidate_suffix('xgboost', 'molmean') == 'molmean__meta_xgboost'


def test_every_fit_of_a_model_uses_one_fixed_feature_set(monkeypatch):
    """The recipe runs once. Inner fits and the final fit take columns of that one
    matrix, so the feature count cannot differ between them."""
    from experiments.papers import meta_learner_own_hybrids as M
    widths = []

    class Rec:
        def fit(self, X, y):
            widths.append(X.shape[1])
            return self

        def predict(self, X):
            widths.append(X.shape[1])
            return np.zeros(len(X))

    X = np.random.default_rng(0).normal(size=(50, 7))
    X_te = np.random.default_rng(1).normal(size=(10, 7))
    y = np.arange(50.0)
    for itr, iva in [(np.arange(40), np.arange(40, 50)), (np.arange(10, 50), np.arange(10))]:
        M.fit_predict_fixed(X[itr], y[itr], X[iva], Rec, None)
    M.fit_predict_fixed(X, y, X_te, Rec, None)
    assert set(widths) == {7}


def test_the_meta_learner_that_counts_ignores_the_test_score():
    from experiments.papers import meta_learner_own_hybrids as M
    meta = {'a': {'train_rows_cv_score': 0.5, 'heldout_score': 0.99},
            'b': {'train_rows_cv_score': 0.7, 'heldout_score': 0.10},
            'c': {'train_rows_cv_score': None, 'heldout_score': 0.99}}
    assert M.meta_learner_that_counts(meta, lower=False) == 'b'
    assert M.meta_learner_that_counts(meta, lower=True) == 'a'


def test_best_base_pair_is_over_every_candidate():
    from experiments.papers import meta_learner_own_hybrids as M
    s = {'rf': {'base_rep': 'ecfp4', 'base_score': 0.6},
         'svm': {'base_rep': 'pdv', 'base_score': 0.4},
         'gp': {'base_rep': None, 'base_score': None}}
    assert M.best_base_pair(s, lower=True)['model'] == 'svm'
    assert M.best_base_pair(s, lower=False)['representation'] == 'ecfp4'


def test_summary_joins_c11_on_the_same_fold(tmp_path):
    from experiments.papers import meta_learner_summary as S
    (tmp_path / 'meta_learner').mkdir()
    (tmp_path / 'meta_learner' / 'logd__meta_f1.json').write_text(json.dumps({
        'result_status': 'ok', 'dataset': 'logd', 'fold': 1, 'metric': 'rmse',
        'comparison': {'meta_learner_that_counts': {'name': 'ridge_a1', 'heldout_score': 0.4},
                       'best_model_hybrid': {'heldout_score': 0.5},
                       'plain_average_of_5': {'heldout_score': 0.45},
                       'best_model_base_pair': {'heldout_score': 0.6}}}))
    d = tmp_path / 'complexity' / 'c11_ensemble_vs_hybrid'
    d.mkdir(parents=True)
    (d / 'logd.json').write_text(json.dumps({'results': [
        {'model': 'svm', 'method': 'ensemble_s1_auto', 'fold_scores': [9, 0.41]},
        {'model': 'optimal', 'method': 'ensemble_s2_auto', 'fold_scores': [9, 0.42]},
        {'model': 'svm', 'method': 'hybrid_top1', 'fold_scores': [9, 9]}]}))
    r = S.table(tmp_path)[0]
    assert r['meta_learner'] == 'ridge_a1' and r['ensemble_svm'] == 0.41
    assert r['ensemble_best_model_per_representation'] == 0.42


def test_a_saved_prediction_is_tied_to_its_recipe():
    from experiments.papers import meta_learner_own_hybrids as M
    assert M.recipe_tag('rf', 'a') == M.recipe_tag('rf', 'a')
    assert M.recipe_tag('rf', 'a') != M.recipe_tag('rf', 'b')


def test_paper3_noise_runs_her_grid_not_the_screen(env, monkeypatch):
    """n43 to n47 in the paper3 step: each unit is promoted by its own name so
    it runs five folds and the decided levels, and the cut kinds get no unit.
    hetero_seen is one of them since 2026-12-16 (Adelaide: "so then don't run
    it"), where it was a unit of n43 and n44 before.
    PAPER_3_NOISE_EXPERIMENTS.md section 1."""
    from experiments.papers import worker as W
    monkeypatch.delenv('KIRBY_NOISE_PROMOTE', raising=False)
    L = make(env)
    units = list(stage(L, 'logd', 'paper3')['units'])
    for e in P.PAPER3_FULL_GRID_NOISE:
        assert f'{e}__sparse_dprime_up_p10' not in units
        assert f'{e}__hetero_seen' not in units
        assert f'{e}__shift_only_p10' in units
    assert 'n46' in units
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s.update(experiments_search='pruned', reduced_search_cutoff=0.1)
    p.write_text(json.dumps(s))
    row = L.state['rows']['logd']
    _, e, _ = W.command_for('logd', row, 'paper3', 'n44__gaussian', L.root)
    assert e['KIRBY_NOISE_PROMOTE'] == 'n44'
    _, e, _ = W.command_for('logd', row, 'paper3', 'n20__gaussian', L.root)
    assert 'KIRBY_NOISE_PROMOTE' not in e


def test_noise_grid_pauses_after_fold_0(env, monkeypatch):
    """Adelaide, 2026-12-14: "just after fold 0 the queue gets shifted". paper3
    runs n43-n47 on fold 0 only; folds 1-4 are units of paper3_noise_rest, which
    start only when no other work is queued, written to <run>/noise_rest so fold
    0's files are never overwritten."""
    from experiments.papers import worker as W
    monkeypatch.delenv('KIRBY_NOISE_ONLY_FOLDS', raising=False)
    L = make(env)
    p3 = list(stage(L, 'logd', 'paper3')['units'])
    rest = list(stage(L, 'logd', P.NOISE_REST_STEP)['units'])
    assert rest and set(rest) == {k for k in p3 if k.split('__')[0] in P.PAPER3_FULL_GRID_NOISE}
    # Since 2026-12-16 every Paper 3 noise unit is one of the five, so there is
    # no unpromoted noise unit left to contrast with (n15, n20 and n36 were
    # deleted from the ledger: PAPER3_EXPERIMENTS).
    assert {k.split('__')[0] for k in p3 if k.startswith('n')} == set(P.PAPER3_FULL_GRID_NOISE)
    s = json.loads((L.root / PL.SETTINGS_NAME).read_text())
    assert P.NOISE_REST_STEP not in s['open']      # no gate: a queue order
    s.update(experiments_search='pruned', reduced_search_cutoff=0.1)
    s['open'].update({k: True for k in s['open']})
    (L.root / PL.SETTINGS_NAME).write_text(json.dumps(s))
    L.settings()
    row = L.state['rows']['logd']
    # Other work queued anywhere: folds 1-4 wait at the back of the queue.
    assert 'back of the queue' in L.hold_reason(row, stage(L, 'logd', P.NOISE_REST_STEP))
    # Everything else ok: folds 1-4 may start.
    with L.locked():
        for r in L.state['rows'].values():
            for st in r['stages']:
                if st['name'] != P.NOISE_REST_STEP:
                    for u in st['units'].values():
                        u['status'] = 'ok'
    assert L.hold_reason(row, stage(L, 'logd', P.NOISE_REST_STEP)) is None
    _, e, out = W.command_for('logd', row, 'paper3', 'n44__gaussian', L.root)
    assert e['KIRBY_NOISE_ONLY_FOLDS'] == '0' and out == L.root / 'noise'
    _, e, out = W.command_for('logd', row, P.NOISE_REST_STEP, 'n44__gaussian', L.root)
    assert e['KIRBY_NOISE_ONLY_FOLDS'] == '1,2,3,4' and e['KIRBY_NOISE_PROMOTE'] == 'n44'
    assert out == L.root / 'noise_rest'
    f = P.result_file(L.root, P.NOISE_REST_STEP, 'logd', 'n44__gaussian')
    assert 'noise_rest' in str(f)


# ── The fourth search and the pretraining step that reads it ───────────────
# The step and the experiment are called "pretraining" (Adelaide, 2026-12-16).

def test_the_fourth_search_runs_one_unit_per_fold_and_carries_the_three_names(env):
    """search_reps_excluded: one unit per outer fold like the other three
    search steps, no result file, and the three names left out of its
    candidate list reaching the unit as KIRBY_SEARCH_REPS_EXCLUDE."""
    from experiments.papers import worker as W
    L = make(env)
    st = f'search_{P.REPS_EXCLUDED_SEARCH}'
    assert st in P.STEPS and st in P.SEARCH_STEPS
    assert list(stage(L, 'herg_ki', st)['units']) == [f'search_f{i}' for i in range(5)]
    assert P.result_file(L.root, st, 'herg_ki', 'search_f0') is None
    cfg = L.settings()['searches'][P.REPS_EXCLUDED_SEARCH]
    assert cfg[P.REPS_EXCLUDED_KEY] == ['mordred', 'graph_kernel', 'dimenetpp']
    row = L.state['rows']['herg_ki']
    argv, e, out = W.command_for('herg_ki', row, st, 'search_f3', L.root)
    assert 'search_unit.py' in argv[2] and argv[-3:] == ['3', '--n-folds', '5']
    assert out is None
    assert e['KIRBY_SEARCH_REPS_EXCLUDE'] == 'mordred,graph_kernel,dimenetpp'
    assert e['KIRBY_CACHE_DIR'].endswith('_reps_excluded')
    _, main, _ = W.command_for('herg_ki', row, 'search_pruned', 'search_f3', L.root)
    assert 'KIRBY_SEARCH_REPS_EXCLUDE' not in main


def test_the_pretraining_search_still_covers_the_full_space_without_pruning(env):
    from experiments.papers import worker as W
    L = make(env)
    cfg = L.settings()['searches'][P.REPS_EXCLUDED_SEARCH]
    assert cfg['space'] == 'full' and cfg['pruning'] is None
    row = L.state['rows']['herg_ki']
    _, e, _ = W.command_for('herg_ki', row, f'search_{P.REPS_EXCLUDED_SEARCH}',
                            'search_f0', L.root)
    assert e['KIRBY_SEARCH_SPACE'] == 'full'
    assert e['KIRBY_SEARCH_PRUNING'] == 'none'
    assert 'KIRBY_SEARCH_BUDGETS' not in e and 'KIRBY_REDUCED_SEARCH' not in e
    assert e['KIRBY_CACHE_DIR'].endswith('_reps_excluded')


def test_a_search_setting_with_no_value_still_stops_a_unit(env, monkeypatch):
    """No search has a null setting now. The raise stays for a search added
    later whose settings she has not written, so it is tested on a stand-in."""
    from experiments.papers import worker as W
    L = make(env)
    monkeypatch.setattr(P, 'SEARCH_SETTINGS_UNDECIDED',
                        {P.REPS_EXCLUDED_SEARCH: ('space',)})
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s['searches'][P.REPS_EXCLUDED_SEARCH]['space'] = None
    p.write_text(json.dumps(s))
    with pytest.raises(ValueError) as exc:
        W.command_for('herg_ki', L.state['rows']['herg_ki'],
                      f'search_{P.REPS_EXCLUDED_SEARCH}', 'search_f0', L.root)
    assert f'searches.{P.REPS_EXCLUDED_SEARCH}.space' in str(exc.value)


def finish_every_step_in_front_of_the_queue(L):
    """Every unit of every step that is not in plan.BACK_OF_QUEUE ends ok on
    every dataset, and the reps step is closed, so no dataset has work a job
    could start in front and a back-of-the-queue step may start. The pattern
    test_noise_grid_pauses_after_fold_0 uses for paper3_noise_rest, over all
    three steps at the back of the queue."""
    with L.locked():
        for name, r in L.state['rows'].items():
            for st in r['stages']:
                if st['name'] in P.BACK_OF_QUEUE:
                    continue
                for u in st['units'].values():
                    u['status'] = 'ok'
            close_step(L, name, 'reps')


def test_the_gate_holds_the_pretraining_step_beside_paper2(env):
    """pretraining is in the open block and closed until she opens it. Once she
    opens it, it is still held at the back of the queue (plan.BACK_OF_QUEUE)
    while any dataset has work a job could start in another step."""
    L = make(env)
    assert P.PRETRAINING_STEP == 'pretraining'
    assert P.PRETRAINING_STEP in P.GATED_STEPS and P.PRETRAINING_STEP in P.RESULT_STEPS
    s = stage(L, 'herg_ki', P.PRETRAINING_STEP)
    assert L.settings()['open'][P.PRETRAINING_STEP] is False
    assert f'step {P.PRETRAINING_STEP} is not open' in L.hold_reason(L.row('herg_ki'), s)
    set_open(L, **{P.PRETRAINING_STEP: True})
    L.settings()
    assert 'back of the queue' in L.hold_reason(L.row('herg_ki'), s)
    finish_every_step_in_front_of_the_queue(L)
    assert L.hold_reason(L.row('herg_ki'), stage(L, 'herg_ki', P.PRETRAINING_STEP)) is None


def test_the_new_search_and_the_pretraining_wait_at_the_back_of_the_queue(env, monkeypatch):
    """The noise and pretraining steps wait for other runnable work."""
    monkeypatch.setattr(P, 'models_recorded', lambda ds: True)
    L = make(env)
    assert P.BACK_OF_QUEUE == (P.NOISE_REST_STEP, P.PRETRAINING_COMPARISON, f'search_{P.REPS_EXCLUDED_SEARCH}',
                               P.PRETRAINING_STEP)
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s['open'].update({k: True for k in s['open']})
    s['experiments_search'] = 'pruned'
    s['pretraining']['blueprint_search'] = 'reduced'
    p.write_text(json.dumps(s))
    L.settings()
    # Every step open and the reps units still pending: work a job could start.
    assert L.front_of_queue_left() is True
    for name in P.BACK_OF_QUEUE:
        st = stage(L, 'herg_ki', name)
        assert 'back of the queue' in L.hold_reason(L.row('herg_ki'), st)
        assert L.runnable_units(L.row('herg_ki'), st) == []
    finish_every_step_in_front_of_the_queue(L)
    assert L.front_of_queue_left() is False
    for name in P.BACK_OF_QUEUE:
        assert L.hold_reason(L.row('herg_ki'), stage(L, 'herg_ki', name)) is None


def test_one_unit_per_outer_fold_and_objective(env):
    """Her decision of 2026-12-15: each outer fold keeps its own blueprint and
    pretrains its own network, so nothing chooses between the five folds. All
    four objectives run (Adelaide, 2026-12-16), so the step plans one unit per
    outer fold per objective, named '<objective>__f<fold>'. The units and the
    result folder carry her name for the step (2026-12-16)."""
    L = make(env)
    units = stage(L, 'herg_ki', P.PRETRAINING_STEP)['units']
    assert P.PRETRAINING_OBJECTIVES == ('chembl_activity', 'rdkit_descriptors',
                                        'rdkit_functional_groups', 'hidden_features')
    assert len(units) == 4 * 5 == 20
    assert sorted(units) == sorted(f'{o}__f{i}' for o in P.PRETRAINING_OBJECTIVES
                                   for i in range(5))
    assert list(units) == P.pretraining_units('herg_ki')
    for objective in P.PRETRAINING_OBJECTIVES:
        folds = sorted(k.rsplit('__f', 1)[1] for k in units
                       if k.rsplit('__f', 1)[0] == objective)
        assert folds == ['0', '1', '2', '3', '4']
    for key in units:
        assert P.result_file(L.root, P.PRETRAINING_STEP, 'herg_ki', key) == (
            L.root / 'pretraining' / f'herg_ki__{key}.json')
    assert (L.root / 'pretraining').is_dir()
    # The old name of a unit is not a unit of the step any more.
    assert 'pretraining_f0' not in units


def test_only_her_eleven_datasets_are_pretrained():
    """Adelaide named eleven datasets on 2026-12-15. A Paper 2 dataset outside
    that list gets no pretraining unit at all, and its step is empty rather than
    held."""
    assert len(P.PRETRAINING_DATASETS) == 11
    assert set(P.PRETRAINING_DATASETS) <= set(P.PAPER2_DATASETS)
    assert 'herg_ki' in P.PRETRAINING_DATASETS and 'qm9' in P.PRETRAINING_DATASETS
    outside = 'humanness_therapeutic'
    assert outside not in P.PRETRAINING_DATASETS
    assert P.pretraining_units(outside) == []
    row = P.build_row(outside)
    assert 2 in row['papers']
    s = [s for s in row['stages'] if s['name'] == P.PRETRAINING_STEP][0]
    assert s['units'] == {} and s['status'] == 'empty'
    assert len(P.pretraining_units('qm9')) == 20


def set_pretraining(L, **kw):
    p = L.root / PL.SETTINGS_NAME
    s = json.loads(p.read_text())
    s['pretraining'].update(**kw)
    p.write_text(json.dumps(s))


@pytest.fixture
def synthetic_pretraining(env):
    """Temporary inputs for command and hold checks only."""
    paths = {}
    for code in ('chembl', 'chembl_zinc15'):
        path = env / f'{code}.smi'
        path.write_text('C\n')
        paths[code] = str(path)
    return dict(molecule_lists=paths, standardize_features=True,
                further_training=PI.defaults()['further_training'],
                losses=dict(chembl_activity='mean_squared_error',
                            rdkit_descriptors='mean_squared_error',
                            rdkit_functional_groups='binary_cross_entropy'))


def test_a_pretraining_unit_waits_for_the_molecule_list(env, monkeypatch, synthetic_pretraining):
    """Only verified inputs and complete training settings release the units."""
    monkeypatch.setattr(P, 'models_recorded', lambda ds: True)
    L = make(env)
    pt = L.settings()['pretraining']
    assert set(P.PRETRAINING_SETTINGS_UNDECIDED) == {'molecule_lists'}
    assert pt['molecule_lists'] == {'chembl': None, 'chembl_zinc15': None}
    assert pt['losses'] == dict(chembl_activity='mean_squared_error', rdkit_descriptors='mean_squared_error',
                                rdkit_functional_groups='binary_cross_entropy')
    assert pt['standardize_features'] is True
    assert pt['further_training'] == dict(learning_rates=[0.001, 0.0001], batch_size=256, patience=20,
                                         frozen_layers=0, compare_from_scratch=True)
    assert 'objective' not in pt
    assert pt['fractions_hidden'] == [0.15, 0.30, 0.60]
    assert pt['model'] == 'dnn' and pt['hidden_sizes'] == [256, 128, 64]
    set_open(L, **{P.PRETRAINING_STEP: True})
    finish_every_step_in_front_of_the_queue(L)
    with L.locked():
        close_step(L, 'herg_ki', f'search_{P.REPS_EXCLUDED_SEARCH}')
        L.settings()
        row, s = L.row('herg_ki'), stage(L, 'herg_ki', P.PRETRAINING_STEP)
        assert L.hold_reason(row, s) is None
        for objective, corpus in PI.CORPUS.items():
            assert f'pretraining.molecule_lists.{corpus}' in L.unit_hold_reason(
                row, s, f'{objective}__f0')
        assert L.runnable_units(row, s) == []
    set_pretraining(L, molecule_lists=synthetic_pretraining['molecule_lists'], further_training=None)
    L.settings()
    assert 'further_training' in L.unit_hold_reason(row, s, 'hidden_features__f4')
    set_pretraining(L, **synthetic_pretraining)
    L.settings()
    assert 'chembl.smi.build.json' in L.unit_hold_reason(row, s, 'chembl_activity__f0')
    assert L.runnable_units(row, s) == []

    def synthetic_manifest(path, objective):
        assert str(path) == synthetic_pretraining['molecule_lists'][PI.CORPUS[objective]]
        assert path.read_text() == 'C\n'
        return dict(corpus=PI.CORPUS[objective])

    monkeypatch.setattr(PI, 'manifest', synthetic_manifest)
    # Input-file and full-grid checks have separate tests using real on-disk fixtures.
    from experiments.papers import pretraining_files, pretraining_ready
    monkeypatch.setattr(pretraining_files, 'hold', PI.hold)
    monkeypatch.setattr(pretraining_ready, 'inspect_fold', lambda *_: (None, None))
    with L.locked():
        L.settings()
        row, s = L.row('herg_ki'), stage(L, 'herg_ki', P.PRETRAINING_STEP)
        assert L.unit_hold_reason(row, s, 'chembl_activity__f0') is None
        assert sorted(L.runnable_units(row, s)) == sorted(P.pretraining_units('herg_ki'))
        assert len(L.runnable_units(row, s)) == 20


def test_the_command_a_pretraining_unit_runs(env, synthetic_pretraining):
    """One dataset, one outer fold, the objective off the unit's own name, her
    molecule list and the three fractions of features hidden, in the fourth
    search's own cache. The script's own parser accepts exactly that argv."""
    from experiments.papers import worker as W
    from experiments.papers import pretraining as PT
    L = make(env)
    set_pretraining(L, **synthetic_pretraining)
    row = L.state['rows']['herg_ki']
    argv, e, out = W.command_for('herg_ki', row, P.PRETRAINING_STEP,
                                 'hidden_features__f2', L.root)
    assert argv[2].endswith('papers/pretraining.py') and argv[3] == 'herg_ki'
    assert out == L.root / 'pretraining'
    assert e['KIRBY_CACHE_DIR'].endswith('_reps_excluded')
    assert e['KIRBY_SEARCH_REPS_EXCLUDE'] == 'mordred,graph_kernel,dimenetpp'
    a = PT.build_parser().parse_args(argv[3:])
    assert a.dataset == 'herg_ki' and a.fold == 2 and a.n_folds == 5
    assert a.objective == 'hidden_features' and a.model_name == 'dnn'
    assert a.pretraining_molecules == synthetic_pretraining['molecule_lists']['chembl']
    assert a.training_options == dict(loss='hidden_entries_only', standardize_features=True,
                                      further_training=synthetic_pretraining['further_training'])
    assert a.fractions_hidden == [0.15, 0.30, 0.60]
    assert a.hidden_sizes == [256, 128, 64]
    assert a.output == str(L.root / 'pretraining')


def test_the_command_takes_the_objective_from_the_unit_name(env, synthetic_pretraining):
    """Each of the four objectives reaches the script as --objective, read off
    the unit's own name, with the fold of that same name. RUN_SETTINGS.json
    holds no objective for the step to read."""
    from experiments.papers import worker as W
    from experiments.papers import pretraining as PT
    L = make(env)
    set_pretraining(L, **synthetic_pretraining)
    assert 'objective' not in L.settings()['pretraining']
    row = L.state['rows']['herg_ki']
    for objective in P.PRETRAINING_OBJECTIVES:
        argv, _, _ = W.command_for('herg_ki', row, P.PRETRAINING_STEP,
                                   f'{objective}__f3', L.root)
        assert argv[argv.index('--objective') + 1] == objective
        a = PT.build_parser().parse_args(argv[3:])
        assert a.objective == objective and a.fold == 3
        corpus = ('chembl' if objective in ('chembl_activity', 'hidden_features')
                  else 'chembl_zinc15')
        assert a.pretraining_molecules == synthetic_pretraining['molecule_lists'][corpus]
        assert a.training_options['loss'] == synthetic_pretraining['losses'].get(
            objective, 'hidden_entries_only')


def test_pretraining_requires_its_own_completed_fold_before_launch(env, synthetic_pretraining):
    from _papers_search_fixture import write_scores
    from experiments.papers import worker as W
    L = make(env)
    set_pretraining(L, **synthetic_pretraining)
    args = 'logd', L.row('logd'), P.PRETRAINING_STEP, 'hidden_features__f2', L.root
    write_scores(L.root, 'logd', 'full', 2)
    write_scores(L.root, 'logd', 'reps_excluded', 1)
    with pytest.raises(FileNotFoundError):
        W.prepared_command(*args)
    write_scores(L.root, 'logd', 'reps_excluded', 2)
    # A single score per budget is not a complete general search.
    with pytest.raises(ValueError, match='settings outside|Unexpected search|incomplete unpruned'):
        W.prepared_command(*args)


def test_a_pretraining_unit_naming_an_unknown_objective_raises(env):
    """A unit whose name carries an objective outside her four cannot run: the
    command is not built at all. Nor can a unit named the way the step named
    them before the objective moved into the name."""
    from experiments.papers import worker as W
    L = make(env)
    row = L.state['rows']['herg_ki']
    with pytest.raises(ValueError) as exc:
        W.command_for('herg_ki', row, P.PRETRAINING_STEP, 'graphmvp__f0', L.root)
    assert 'graphmvp' in str(exc.value)
    with pytest.raises(ValueError) as exc:
        W.command_for('herg_ki', row, P.PRETRAINING_STEP, 'pretraining_f0', L.root)
    assert 'not a unit' in str(exc.value)


def test_the_pretraining_script_has_four_objectives_and_no_default(env):
    """The four values are a measured ChEMBL activity, the descriptor block,
    the functional groups and the hidden features. GraphMVP was dropped
    (Adelaide, 2026-12-16), so there is no fifth. Neither the objective nor the
    molecule list has a default."""
    from experiments.papers import pretraining as PT
    assert sorted(PT.OBJECTIVES) == ['chembl_activity', 'hidden_features',
                                     'rdkit_descriptors', 'rdkit_functional_groups']
    assert 'graphmvp' not in ' '.join(PT.OBJECTIVES).lower()
    ap = PT.build_parser()
    for missing in ('--objective', '--pretraining-molecules'):
        argv = ['herg_ki', '--fold', '0', '--objective', 'hidden_features',
                '--pretraining-molecules', 'x.smi', '--output', str(env)]
        at = argv.index(missing)
        with pytest.raises(SystemExit):
            ap.parse_args(argv[:at] + argv[at + 2:])
    # her two decided target settings, and the hiding objective's loss
    assert PT.DESCRIPTOR_LIST == 'rdkit_desclist_minus_ipc'
    assert PT.DESCRIPTOR_STANDARDIZE == 'training_part_only'
    assert PT.HIDING_LOSS_OVER == 'hidden_entries_only'
    assert PT.HIDING_BINARY_HANDLING == 'one_term_for_every_feature'


def test_the_pretraining_step_waits_for_its_own_search_not_the_chosen_one(env, monkeypatch):
    """paper2 waits for the folds of the search experiments_search names;
    pretraining waits for search_reps_excluded's folds on the same dataset,
    whatever experiments_search says."""
    monkeypatch.setattr(P, 'models_recorded', lambda ds: True)
    L = make(env)
    set_open(L, paper2=True, **{P.PRETRAINING_STEP: True})
    set_field(L, experiments_search='pruned')
    # search_reps_excluded is at the back of the queue, so its own hold has to be
    # out of the way before this step can show what search it waits for.
    finish_every_step_in_front_of_the_queue(L)
    with L.locked():
        L.settings()
        row = L.row('herg_ki')
        assert L.searches_ready(row, 'paper2') is True
        assert L.searches_ready(row) is True
        assert L.searches_ready(row, P.PRETRAINING_STEP) is False
        assert P.PRETRAINING_STEP not in [x['name'] for x in L.open_stages(row)]
        close_step(L, 'herg_ki', f'search_{P.REPS_EXCLUDED_SEARCH}')
        assert L.searches_ready(row, P.PRETRAINING_STEP) is True
        assert P.PRETRAINING_STEP in [x['name'] for x in L.open_stages(row)]
        # paper2 does not read that search: it was open all along.
        assert 'paper2' in [x['name'] for x in L.open_stages(row)]


def test_the_pretraining_step_needs_no_chosen_search(env, monkeypatch):
    """experiments_search unset holds paper2 and paper3; it does not hold
    pretraining, which reads a search of its own. The only hold left on
    pretraining is the back of the queue, and it goes when nothing in front is
    runnable, experiments_search still unset."""
    monkeypatch.setattr(P, 'models_recorded', lambda ds: True)
    L = make(env)
    set_open(L, paper2=True, **{P.PRETRAINING_STEP: True})
    L.settings()
    row = L.row('herg_ki')
    assert 'experiments_search' in L.hold_reason(row, stage(L, 'herg_ki', 'paper2'))
    assert 'experiments_search' not in L.hold_reason(
        row, stage(L, 'herg_ki', P.PRETRAINING_STEP))
    finish_every_step_in_front_of_the_queue(L)
    assert L.settings()['experiments_search'] is None
    assert L.hold_reason(L.row('herg_ki'), stage(L, 'herg_ki', P.PRETRAINING_STEP)) is None


def test_extend_puts_an_added_step_at_its_place_in_the_plan(env):
    """A run made before these two steps existed: extend adds each at its
    index in plan.STEPS, so neither is worked in after paper2 and paper3."""
    L = make(env)
    gone = (f'search_{P.REPS_EXCLUDED_SEARCH}', P.PRETRAINING_STEP)
    with L.locked():
        row = L.row('herg_ki')
        row['stages'] = [s for s in row['stages'] if s['name'] not in gone]
        stage(L, 'herg_ki', 'reps')['units']['reps'].update(status='ok')
    PL.main(['--run', str(L.root), 'extend', '--all'])
    L2 = PL.PapersLedger(L.root)
    L2.load()
    assert [s['name'] for s in L2.state['rows']['herg_ki']['stages']] == list(P.STEPS)
    assert list(stage(L2, 'herg_ki', gone[0])['units']) == [f'search_f{i}' for i in range(5)]
    assert stage(L2, 'herg_ki', 'reps')['units']['reps']['status'] == 'ok'


def test_paper3_coverage_and_dispatch(env):
    from experiments.papers.worker import command_for
    from kirby.noise_spec import ALL_CLASSIFICATION_STRATEGIES
    L = make(env, P.PAPER3_DATASETS)
    assert len(P.PAPER3_DATASETS) == 30
    set_field(L, reduced_search_cutoff=0.1, experiments_search='pruned')
    for ds in P.PAPER3_DATASETS:
        r = L.row(ds)
        work = stage(L, ds, 'paper3')['units']
        assert set(P.PAPER3_EXPERIMENTS['similarity']) <= work.keys()
        assert ('cliff_sets' in work) == (r['domain'] == 'molecular')
        classification = r['task_type'] == 'classification'
        conditions = set(ALL_CLASSIFICATION_STRATEGIES if classification else P.PAPER3_KIND_ORDER)
        assert ('grouped_flip' if classification else 'outlier_only_p05') in conditions
        if r['domain'] == 'antibody':
            conditions -= {'grouped_shifted', 'grouped_flip'}
        for exp in P.PAPER3_FULL_GRID_NOISE:
            expected = set() if classification and exp in ('n46', 'n47') else conditions
            assert {key.split('__', 1)[1] for key in work
                    if key.startswith(exp + '__')} == expected
        assert ('n46' in work) == (not classification)
        argv, _, out = command_for(ds, r, 'paper3', 's09', L.root)
        assert Path(argv[2]).exists() and out == L.root / 'similarity'
        assert L.deps_state(r, stage(L, ds, 'paper3'), 's09') == 'waiting'
    for name, row in P.comparison_rows(P.PAPER3_DATASETS):
        key = row['dataset']
        assert L.row(name)['dataset'] == key
        from experiments.papers import moleculeace_check, paper3_results
        if key == moleculeace_check.UNIT:
            with pytest.raises(ValueError, match='30 checked MoleculeACE files'):
                command_for(name, row, 'paper3', key, L.root)
            folder = L.root / 'comparisons' / 'moleculeace_benchmark'
            folder.mkdir(parents=True, exist_ok=True)
            for target in paper3_results.MOLECULEACE_TARGETS:
                (folder / f'{target}.csv').write_text('smiles,y [pEC50/pKi],cliff_mol\nC,1,0\n')
            (folder / '_checked_sources.json').write_text(
                json.dumps(moleculeace_check.source_hashes(folder)))
        argv, env_vars, out = command_for(name, row, 'paper3', key, L.root)
        if key == moleculeace_check.UNIT:
            assert '--no-fetch' in argv and str(folder) in argv
        assert Path(argv[2]).exists()
        assert env_vars['KIRBY_SEARCH_PRUNING'] == (
            'none' if key in P.METRIC_UNITS else 'calibrated')
        assert out == L.root / 'comparisons'
        assert P.result_file(L.root, 'paper3', name, key).is_relative_to(out)


def test_paper3_checkpoint_and_smoke(env, monkeypatch):
    from experiments.papers.worker import command_for
    names = (*P.CHECKPOINT, 'herg')
    L = make(env, names)
    set_field(L, reduced_search_cutoff=0.1, experiments_search='pruned')
    smoke = PL.make_smoke(L.root, env / 'smoke', names)
    assert PL.CURRENT_PAPERS_FILE.read_text().strip() == str(L.root)
    for ds in names:
        assert list(stage(smoke, ds, 'search_pruned')['units']) == ['search_f0']
        assert stage(smoke, ds, P.NOISE_REST_STEP) is None
        close_step(smoke, ds, 'reps')
        close_step(smoke, ds, 'search_pruned')
        from _papers_search_fixture import write_scores
        write_scores(smoke.root, ds, 'pruned', 0, winners=True)
    smoke.row('herg')['priority'] = -10
    first = smoke.claim('test', 'host')
    assert first in P.CHECKPOINT
    s, keys = smoke.work_stage(smoke.row(first))
    assert all(k.startswith('n') for k in keys)
    argv, variables, _ = command_for(first, smoke.row(first), s['name'], keys[0], smoke.root)
    assert variables['KIRBY_PAPER3_SMOKE'] == '1'
    assert variables['KIRBY_NOISE_ONLY_FOLDS'] == '0'
    from experiments.decided_grid import decided_models
    assert json.loads(variables['KIRBY_NOISE_HYBRID_ROLES']) == dict.fromkeys(
        ['hybrid_bits', *['hybrid_counts__' + m for m in decided_models(first)]], 'neighbors')
    assert not smoke.checkpoint_ready()
    for ds in P.CHECKPOINT:
        for k, u in stage(smoke, ds, 'paper3')['units'].items():
            if k.startswith('n'):
                u.update(status='ok')
    assert not smoke.checkpoint_ready()
    for ds in P.CHECKPOINT:
        identity = smoke.reduced_search_ids(ds)[ds]
        for k, u in stage(smoke, ds, 'paper3')['units'].items():
            if k.split('__')[0] in P.PAPER3_FULL_GRID_NOISE:
                u.update(verified_fold0=True, reduced_search_id=identity, noise_training=[13, 19, 5],
                         noise_hybrid_roles=PL.hybrid_roles(ds, {}))
    assert not smoke.checkpoint_ready()
    # File verification has separate tests with real temporary score files.
    monkeypatch.setattr(smoke, 'first_files_current', lambda *a: True)
    assert smoke.checkpoint_ready()
    changed = stage(smoke, ds, 'paper3')['units']['n44__gaussian']
    changed['noise_training'] = [13, 123, 5]
    assert not smoke.checkpoint_ready()
    changed['noise_training'] = [13, 19, 5]
    changed['reduced_search_id'] = 'old'
    assert not smoke.checkpoint_ready()
    changed['reduced_search_id'] = identity
    assert smoke.claim('test2', 'host') == 'herg'


def test_reverified_pruned_fold_restores_only_the_same_noise_checkpoint(env, monkeypatch):
    monkeypatch.setattr(P, 'CHECKPOINT', ('logd',))
    ledger = make(env, ('logd',))
    first = stage(ledger, 'logd', 'paper3')['units']
    for key in P.noise_rest_units('logd'):
        first[key].update(status='ok', verified_fold0=True, reduced_search_id='original', noise_training=[13, 19, 5],
                          noise_hybrid_roles=PL.hybrid_roles('logd', {}))
    close_step(ledger, 'logd', 'search_pruned')
    work = stage(ledger, 'logd', 'search_pruned')['units']['search_f0']
    ids = {'logd': 'original'}

    def verified(ds):
        if stage(ledger, ds, 'search_pruned')['units']['search_f0']['status'] != 'ok':
            raise ValueError('Waiting for the reset fold')
        return ids

    monkeypatch.setattr(ledger, 'reduced_search_ids', verified)
    monkeypatch.setattr(ledger, 'first_files_current', lambda *a: True)
    assert work['status'] == 'ok' and ledger.checkpoint_ready()
    ledger.state['checkpoint'] = PL.now()
    for restored in ('changed', 'original'):
        ledger.reset_unit('logd', 'search_f0', 'search_pruned')
        assert 'checkpoint' not in ledger.state
        ids['logd'] = restored
        ledger.finish_unit('logd', 'search_pruned', 'search_f0', 'ok')
        assert ledger.checkpoint_ready() == (restored == 'original')
        assert bool(ledger.state.get('checkpoint')) == ledger.checkpoint_ready()


def test_fold0_review_keeps_settings_and_uses_top_untreated():
    from experiments.papers.review_fold0 import scores
    common = dict(dataset='logd', experiment='n44', level=1., noise_condition='gaussian',
                  metric='rmse', lower_is_better=True, model='svm', fold=0, draw=0,
                  method='a/b', method_setting='x', similarity_setting='plain',
                  model_input='hybrid', score_D=2., score_Dprime=1.5)
    records = [common, dict(common, model='dnn', score_D=1., score_Dprime=1.6),
               dict(common, method_setting='y', score_Dprime=.9),
               dict(common, fold=1, score_D=.1)]
    x, y = scores(records, {'logd': {'svm': {'rmse': .2}}})
    assert x['untreated'] == 1. and not x['ever_raised_top']
    assert y['ever_raised_top'] and y['repetitions'][0]['smaller_than_refit']


def test_comparison_refuses_incomplete_outputs(env, monkeypatch):
    from experiments.decided_grid import decided_models
    L = make(env, P.CHECKPOINT)
    name = 'cross:hybrid_metric_scores'
    exp = 'hybrid_metric_scores'
    ids = {ds: f'checked-{ds}' for ds in P.CHECKPOINT}
    monkeypatch.setattr(L, 'reduced_search_ids', lambda name: ids)
    config = env / 'coefficients.json'
    config.write_text(json.dumps(dict(coefficients=['cosine'])))
    set_field(L, paper3=dict(metric_folds=5, metric_repetitions=1, cliff_settings=str(config)))
    L.settings()
    output = P.result_file(L.root, 'paper3', name, exp)
    output.parent.mkdir()
    records = []
    for ds in P.CHECKPOINT:
        models = [m for m in decided_models(ds) if m != 'knn']
        hybrids = ['hybrid_bits', 'hybrid__distance1', 'hybrid__' + models[0],
                   *('hybrid_counts__' + m for m in models)]
        assert len(hybrids) == 5
        singles = ['ecfp4', *('base__' + model for model in models)]
        output.with_name(ds + '__counts.json').write_text(json.dumps(
            {'reduced_search_ids': ids, **{str(i): dict(hybrids=5, single=len(singles)) for i in range(5)}}))
        for i in range(5):
            base = dict(dataset=ds, fold=i, hybrid='hybrid', coefficient='cosine', reduced_search_ids=ids,
                        n_molecules=100, n_training_molecules=80, n_features=4, feature_kind='continuous',
                        comparison_inputs='a' * 64, metrics_that_raised=None, provenance_single=False)
            scores = [dict(base, noise_condition=None, noise_level=None, repetition=None,
                           knn_rho=.5, knn_neg_rmse=-1., modi=.5, patterson=-1.,
                           cliff_auroc=.7, n_cliffs=8, violation_neg=-.2, bedroc=.8,
                           diag_ecfp_agreement=.6)]
            for condition in ('gaussian', 'outliers'):
                full = condition == 'gaussian'
                scores.append(dict(base, noise_condition=condition, noise_level=1., repetition=0,
                                    comparison_inputs='a' * 64,
                                    noise_detect_auroc=float('nan') if full else .7,
                                    noise_detect_defined=not full, corrupted_molecules=80 if full else 4,
                                    noise_recovery=.2, noise_recovery_defined=True))
            records.extend(dict(s, hybrid=h, provenance_single=h in singles, provenance_space=h,
                                gap_comparison='>=', provenance_budget_features=25,
                                provenance_downstream_model='knn' if h == 'hybrid__distance1' else None)
                           for h in hybrids + singles for s in scores)
    changed = [dict(s, hybrid='hybrid_similarity') if s['hybrid'] == 'hybrid_bits' else s
               for s in records]
    with L.locked():
        work = stage(L, name, 'paper3')['units'][exp]
        for subset, expected in [(records[:1], 'failed'), (records[:-1], 'failed'),
                                 (changed, 'failed'), (records, 'ok')]:
            output.write_text(''.join(json.dumps(s) + '\n' for s in subset))
            L.finish_unit(name, 'paper3', exp, 'ok')
            assert work['status'] == expected, work['error']
            if expected == 'failed':
                assert 'missing scores' in work['error']


def test_review_ignores_older_work_and_other_folds(env):
    from experiments.papers.review_fold0 import current_scores
    L = make(env)
    with L.locked():
        L.state['checkpoint'] = PL.now()
        stage(L, 'logd', 'paper3')['units']['n44__gaussian']['status'] = 'ok'
    d = L.root / 'noise' / 'n44_detect_and_clean'
    d.mkdir()
    (d / 'logd__gaussian.json').write_text('{"result_layout":"x__paper3_20261216_v2"}')
    old = dict(dataset='logd', fold=0, level=0)
    (d / 'logd__gaussian__old.rows.jsonl').write_text(json.dumps(old))
    (d / 'logd__gaussian__stale__paper3_20261216_v2.rows.jsonl').write_text(json.dumps(old))
    current = dict(old, level=1)
    (d / 'logd__gaussian__x__paper3_20261216_v2.rows.jsonl').write_text(
        json.dumps(current) + '\n' + json.dumps(dict(current, fold=1)))
    with pytest.raises(ValueError, match='incomplete'):
        list(current_scores(L.root))
    assert list(current_scores(L.root, strict=False)) == [current]


def test_requested_cleanup_runs_have_independent_outputs(env, monkeypatch):
    from experiments.papers.worker import command_for
    from experiments.noise.n44_detect_and_clean import sweep_output
    L = make(env)
    variants = env / 'choices.json'
    variants.write_text(json.dumps(dict(cliff_definitions='all',
        results=[dict(method='neighbor_residual/remove', dataset='logd', condition='gaussian')])))
    set_field(L, reduced_search_cutoff=0.1, experiments_search='pruned', paper3=dict(
        variant_cleanups=str(variants), cutoff_sweep=dict(
            fold=3, conditions=['gaussian'], levels=[.5], cleanups=['remove'])))
    with L.locked():
        L.extend(DS)
        assert not L.extend(DS)
    selected = P.cleanup_requests('logd', L.settings())
    assert len(selected) == 2
    for key, (name, cond, digest) in selected.items():
        assert key in stage(L, 'logd', 'paper3')['units']
        assert (key in stage(L, 'logd', P.NOISE_REST_STEP)['units']) == (name == 'variant_cleanups')
        argv, variables, directory = command_for('logd', L.row('logd'), 'paper3', key, L.root)
        assert argv[-1] == cond and 'n44' in argv
        assert variables['KIRBY_NOISE_ONLY_FOLDS'] == ('3' if name == 'cutoff_sweep' else '0')
        with monkeypatch.context() as mp:
            for var in ('KIRBY_N44_SECOND_RUN', 'KIRBY_N44_CUTOFF_SWEEP', 'KIRBY_PAPERS_RUN',
                        'KIRBY_CLIFF_SETTINGS', 'KIRBY_N44_REQUEST_ID'):
                if var in variables:
                    mp.setenv(var, variables[var])
                else:
                    mp.delenv(var, raising=False)
            dest = Path(sweep_output(directory))
            assert dest.name == digest
            assert P.result_file(L.root, 'paper3', 'logd', key).parent.parent == dest


def test_smoke_report_uses_original_metric(env):
    from experiments.papers.smoke_report import report
    L = make(env)
    set_field(L, experiments_search='pruned')
    S = PL.make_smoke(L.root, env / 'smoke', DS)
    d = S.root / 'noise' / 'n44_detect_and_clean'
    d.mkdir()
    (d / 'logd__gaussian.json').write_text('{"result_layout":"test","result_status":"ok"}')
    (d / 'logd__gaussian__test.rows.jsonl').write_text(
        '{"fold":0,"metric":"rmse","score_D":1.2,"score_Dprime":1.4}')
    with S.locked():
        stage(S, 'logd', 'paper3')['units']['n44__gaussian'].update(
            status='ok', seconds=2., verified_fold0=True)
    result = next(r for r in report(S.root) if r[0] == 'logd' and r[2] == 'n44__gaussian')
    assert result[3:] == ('ok', 2., 'rmse', 1.2, 1.4)


def test_moleculeace_checks_wait_for_files_and_model_pair(env):
    from experiments.papers.worker import command_for
    L = make(env)
    set_field(L, experiments_search='pruned')
    S = PL.make_smoke(L.root, env / 'smoke')
    for key in P.MOLECULEACE_CHECKS:
        name = 'cross:' + key
        row = S.row(name)
        step = stage(S, name, 'paper3')
        assert S.hold_reason(row, step)
        argv, variables, out = command_for(name, row, 'paper3', key, S.root)
        assert Path(argv[2]).is_file()
        assert variables['KIRBY_PAPER3_SMOKE'] == '1'
        assert Path(variables['KIRBY_MOLECULEACE_REPS']).parent == out
        if key == 'moleculeace_cliff_model':
            assert 'coefficients' in S.unit_hold_reason(row, step, key)
            assert 'moleculeace_models' not in S.unit_hold_reason(row, step, key)


def test_cliff_selection_keeps_producer_and_smoke_checks_every_script(env):
    L = make(env)
    set_field(L, experiments_search='pruned', paper3=dict(
        cliff_experiments=['definition_agreement', 'error_by_cliff_status']))
    with L.locked():
        L.extend(DS)
    assert set(P.CLIFF_EXPERIMENTS).intersection(stage(L, 'logd', 'paper3')['units']) == {
        'cliff_sets', 'definition_agreement', 'error_by_cliff_status'}
    S = PL.make_smoke(L.root, env / 'smoke', DS)
    assert set(P.CLIFF_EXPERIMENTS) <= stage(S, 'logd', 'paper3')['units'].keys()


def test_moleculeace_build_restarts_after_incomplete_file(env, monkeypatch):
    import numpy as np
    from experiments.papers import check_moleculeace_files as check
    from experiments.papers import paper3_results
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(env))
    from experiments.similarity_metrics import build_moleculeace as builder
    root = env / 'check'
    data = root / 'comparisons' / 'moleculeace_benchmark'
    data.mkdir(parents=True)
    reps = root / 'comparisons' / 'moleculeace_reps'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    monkeypatch.setenv('MOLECULEACE_DATA', str(data))
    monkeypatch.setenv('KIRBY_MOLECULEACE_REPS', str(reps))
    (root / 'RUN_SETTINGS.json').write_text('{"paper3_smoke": true}')
    names = sorted(check.MOLECULEACE_TARGETS)
    for name in names:
        (data / f'{name}.csv').write_text('smiles,y [pEC50/pKi],cliff_mol\nC,1,0\n')
    calls = []
    views = builder.featurize([builder.Chem.MolFromSmiles('C')])
    def build(path):
        calls.append(Path(path).stem)
        np.savez(Path(builder.OUT) / f'sim_{calls[-1]}.npz',
                 y=[1], smiles=['C'], groups=[0], tanimoto=[[1.]], **views)
    monkeypatch.setattr(builder, 'build', build)
    check.main()
    assert calls == names
    path = root / 'comparisons/build_moleculeace.json'
    def audit():
        paper3_results.validate_result(path, 'cross:build_moleculeace', 'build_moleculeace',
                                       json.loads(path.read_text()), {'paper3_smoke': True})
    audit()
    (reps / f'sim_{names[5]}.npz').write_bytes(b'PK\x03\x04')
    with pytest.raises(ValueError, match='changed'):
        audit()
    check.main()
    assert calls[30:] == [names[5]]
    audit()
    (reps / f'sim_{names[4]}.verified.sha256').unlink()
    with pytest.raises(ValueError, match='verification'):
        audit()
    check.main()
    assert calls[31:] == [names[4]]
    audit()
    (data / f'{names[6]}.csv').write_text('smiles,y [pEC50/pKi],cliff_mol\nC,2,0\n')
    with pytest.raises(ValueError, match='changed'):
        audit()
    with pytest.raises(ValueError, match='Incorrect y'):
        check.main()
    assert calls[32:] == [names[6]]


def test_smoke_detects_refused_moleculeace_hybrids(env, monkeypatch):
    from experiments.cliffs import settings as cliff
    from experiments.papers import check_moleculeace_files
    from experiments.papers.paper3_results import MOLECULEACE_TARGETS, moleculeace_views
    views = sorted(moleculeace_views(cliff.read()))
    inputs = {name: name for name in MOLECULEACE_TARGETS}
    monkeypatch.setattr(check_moleculeace_files, 'verify_build', lambda directory: inputs)
    L = make(env)
    set_field(L, experiments_search='pruned')
    S = PL.make_smoke(L.root, env / 'smoke')
    key = 'moleculeace_agreement'
    name = 'cross:' + key
    out = P.result_file(S.root, 'paper3', name, key)
    out.parent.mkdir(exist_ok=True)
    targets = [dict(target=target, _moleculeace_input=target,
                    rows=[dict(fold=0, definition_scope='per_fold')],
                    per_fold=[dict(fold=0, definition_scope='per_fold',
                                   representations=views, n_definitions=1)])
               for target in sorted(MOLECULEACE_TARGETS)]
    result = dict(n_targets=30, per_target=targets, gap_comparison='>=',
                  definition_scopes_run=['per_fold'])
    targets[-1]['per_fold'][0]['hybrids_refused'] = {'bits': 'no search'}
    with S.locked():
        for expected in ('failed', 'ok'):
            out.write_text(json.dumps(result))
            S.finish_unit(name, 'paper3', key, 'ok')
            unit = stage(S, name, 'paper3')['units'][key]
            assert unit['status'] == expected, unit['error']
            if expected == 'failed':
                assert 'Incomplete MoleculeACE agreement' in unit['error']
            targets[-1]['per_fold'][0]['hybrids_refused'] = {}


def test_smoke_structure_index_reads_child_layout(env):
    from experiments.papers.smoke_report import first_pair
    index = env / 'logd.json'
    index.write_text(json.dumps(dict(result_layout='__paper3_20261216_v2',
                                     conditions_written={'sources': 'logd__sources.json'})))
    (env / 'logd__sources.json').write_text('{"result_layout":"structure__paper3_20261216_v2"}')
    (env / 'logd__sources__structure__paper3_20261216_v2.rows.jsonl').write_text(
        '{"fold":0,"metric":"rmse","score_D":1.2,"score_Dprime":1.4}')
    assert first_pair(env, index, 'n46') == ('rmse', 1.2, 1.4)


def test_reduced_waits_for_clean_pruned_folds(env, monkeypatch):
    from experiments.papers.worker import command_for
    L = make(env)
    roles = dict(PL.hybrid_roles('logd', {}), hybrid_bits='both')
    set_field(L, experiments_search='pruned', paper3={'hybrid_roles': roles})
    L.settings()
    row = L.row('logd')
    key = 'n44__gaussian'
    def reason():
        return L.unit_hold_reason(row, stage(L, 'logd', 'paper3'), key)
    assert 'waiting' in reason()
    close_step(L, 'logd', 'search_fast')
    assert 'waiting' in reason()
    close_step(L, 'logd', 'search_pruned')
    assert 'waiting for standard pruned scores' in reason()
    from _papers_search_fixture import write_scores
    from experiments.papers.worker import prepared_command
    cache = Path(PL.search_cache(L.settings(), 'pruned'))
    monkeypatch.setenv('KIRBY_SEARCH_SPACE','full')
    for i in range(5):
        write_scores(L.root, 'logd', 'pruned', i, winners=True)
    assert reason() is None
    with L.locked():
        close_step(L, 'logd', 'search_pruned')
    _, prepared, _ = prepared_command('logd', L.row('logd'), 'paper3', key, L.root)
    record_id = json.loads(prepared['KIRBY_REDUCED_SEARCH'])['records']['logd']
    saved, = (cache / 'reduced_search').glob('logd__*.json')
    record = json.loads(saved.read_text())
    assert record['id'] == record_id and len(record['folds']) == 5
    assert record['lists']['importance_methods'] == ['deeplift','treeshap']
    stage(L, 'logd', 'search_pruned')['units']['search_f2']['status'] = 'skipped'
    assert 'waiting' in reason()
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', 'stale')
    _, clean, _ = command_for('logd', row, 'search_pruned', 'search_f0', L.root)
    assert 'KIRBY_REDUCED_SEARCH' not in clean
    assert clean['KIRBY_SEARCH_PRUNING'] == 'calibrated'
    _, reduced, _ = command_for('logd', row, 'paper3', key, L.root)
    request = json.loads(reduced['KIRBY_REDUCED_SEARCH'])
    assert request['cache'] == clean['KIRBY_CACHE_DIR']
    assert request['rule'] == 'conditional_3_v1' and 'cutoff' not in request
    assert request['folds'] == list(range(5))
    assert reduced['KIRBY_SEARCH_PRUNING'] == 'none'
