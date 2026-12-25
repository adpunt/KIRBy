"""Synthetic Papers runs. No prediction task is loaded or fitted."""
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent / 'src', HERE, HERE / 'experiments'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from experiments.papers import ledger as L, plan as P, worker as W
from _papers_search_fixture import search_stub, write_scores


TASKS = ('qm9', 'qm9_mu', 'qm9_alpha', 'flab_expression_adams', 'flab_binding_adams')
FOLDS = [P.SEARCH_UNIT.format(fold=i) for i in range(5)]


def row(name, priority):
    return dict(kind='dataset', dataset=name, mem='small', priority=priority,
                claim=None, papers=[2, 3], stages=[
                    P.OP._stage('reps', ['reps']),
                    P.OP._stage('search_fast', FOLDS),
                    P.OP._stage('search_full', FOLDS),
                    P.OP._stage('paper3', ['s01', 's02', 's05', 's08', 's10', 's09'])])


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / 'worker'
    monkeypatch.setattr(L, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    monkeypatch.setattr(L, 'render_md', lambda *a: '')
    monkeypatch.setattr(P, 'models_recorded', lambda name: True)
    monkeypatch.setattr(L.L_mod, 'refresh_live_jobs', lambda **kw: None)
    monkeypatch.setattr(L.L_mod, 'job_alive', lambda job, *a: job == 'live')
    monkeypatch.setattr(W.exp_worker, 'remaining_wall_s', lambda: None)
    monkeypatch.setattr(W.exp_worker, '_DONE', [0])
    settings = L.default_settings(root / 'cache', None)
    settings.update(worker_smoke=True, experiments_search='fast')
    settings['open'].update(search_fast=True, paper3=True)
    ledger = L.PapersLedger(root)
    ledger.init({name: row(name, i) for i, name in enumerate(TASKS)}, settings, pointer=False)
    monkeypatch.setenv('KW_RUNNER_CMD', search_stub(root, TASKS))
    return ledger


def stage(ledger, name, step):
    return ledger.stage_of(ledger.row(name), step)


def work(ledger, name, step, unit):
    return stage(ledger, name, step)['units'][unit]


def close(ledger, name, *steps):
    if 'reps' in steps:
        from _papers_search_fixture import write_views
        write_views(ledger.settings(), name)
    for step in steps:
        s = stage(ledger, name, step)
        s['status'] = 'done'
        for unit in s['units'].values():
            unit.update(status='ok', attempts=1, rc=0)


def worker(ledger, name, step, unit, memory=128):
    ledger.save()
    args = ['--run', str(ledger.root), '--dataset', name, '--no-sync',
            '--max-units', '1', '--mem-gb', str(memory)]
    if step:
        args.extend(['--stage', step])
    if unit:
        args.extend(['--unit', unit])
    code = W.main(args)
    ledger.load()
    return code


def test_blank_smoke_run_cannot_start_the_live_worker(run, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run.root))
    assert L.resolve_run() == run.root
    before = run.path.read_bytes()
    for value in ('', '   '):
        with pytest.raises(SystemExit, match='path is empty'):
            W.main(['--run', value, '--dataset', 'qm9', '--stage', 'reps', '--max-units', '1'])
        with pytest.raises(SystemExit, match='path is empty'):
            L.main(['--run', value, 'show', 'qm9'])
    assert run.path.read_bytes() == before


def test_standalone_comparisons_only_recover_after_checking_fold_inputs(run, monkeypatch):
    from experiments.papers import paper2

    for task, key in [('flab_expression_koenig', paper2.SCAFFOLD),
                      ('logd', paper2.REMEDY), ('qm9', paper2.CENSUS)]:
        dataset = run.state['rows'].setdefault(task, row(task, 1))
        dataset['stages'].append(P.OP._stage('paper2', [key]))
        path = paper2.result_file(run.root, task, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(result_status='ok')))
    monkeypatch.setattr(run, 'read_result', lambda *args: pytest.fail('Recovered unverified comparison'))
    assert not run.scan_disk()


def test_tasks_keep_distinct_search_folds_on_restart(run):
    logs = set()
    for i, name in enumerate(TASKS):
        close(run, name, 'reps')
        write_scores(run.root, name, 'fast', i)
        worker(run, name, 'search_fast', FOLDS[i])
        saved = work(run, name, 'search_fast', FOLDS[i])
        assert (saved['status'], saved['attempts']) == ('ok', 1)
        assert f'{name} --fold {i} --n-folds 5' in Path(saved['log']).read_text()
        logs.add(saved['log'])
    assert len(logs) == len(TASKS)
    restart = L.PapersLedger(run.root)
    restart.load()
    for i, name in enumerate(TASKS):
        worker(restart, name, 'search_fast', FOLDS[i])
        for j, key in enumerate(FOLDS):
            assert work(restart, name, 'search_fast', key)['attempts'] == int(i == j)
            assert work(restart, name, 'search_full', key)['attempts'] == 0
        assert not restart.searches_ready(restart.row(name), 'paper3')
    close(restart, 'qm9', 'search_fast')
    assert [name for name in TASKS if restart.searches_ready(restart.row(name), 'paper3')] == ['qm9']


def test_restart_accepts_only_the_correct_task_and_folds(run, monkeypatch):
    import numpy as np
    from experiments import _shared
    from experiments.similarity import similarity_helpers as helpers
    from experiments.similarity import s01_similarity_baseline as s01

    # Use the writer so the valid examples include distances, scores and
    # spread across folds. Damage just one field in each invalid example.
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run.root))
    monkeypatch.setenv('KIRBY_PAPERS_CLEAN_READ', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '0')
    ids = np.arange(40)
    x = np.random.default_rng(42).normal(size=(len(ids), 3))
    splits = [(ids[ids % 5 != i], ids[ids % 5 == i]) for i in range(5)]
    monkeypatch.setattr(s01, 'sim_outer_folds', lambda *a: splits)
    monkeypatch.setattr(helpers, 'sim_outer_folds', lambda *a: splits)
    monkeypatch.setattr(helpers, '_import_experiment', lambda *a: s01)
    directory = run.root / 'similarity'
    for i, name in enumerate(TASKS):
        monkeypatch.setitem(helpers.DATASET_REPS, name, {'general': ['a']})
        sample = dict(reps={'a': x}, labels=x[:, 0], groups=ids, dataset_name=name,
                      task_type='regression')
        monkeypatch.setattr(_shared, 'load_experiment_views', lambda *a, **kw: (sample, {}))
        result = helpers.run_all(name, str(directory), experiments=['s01'])['s01']
        assert 'error' not in result, result.get('traceback')
        path = directory / 's01_similarity_baseline' / f'{name}.json'
        run.read_result(path, name, 'paper3', 's01')
        data = json.loads(path.read_text())
        if i == 1:
            data['prediction_task'] = TASKS[0]
        if i == 2:
            data['folds'][-1]['fold'] = 0
        if i == 4:
            data['folds'][0]['reps']['a'] = {}
        path.write_text(json.dumps(data))
    restart = L.PapersLedger(run.root)
    restart.load()
    assert restart.apply_scan(restart.scan_disk()) == 2
    restart.save()
    run.load()
    assert {ds for ds in TASKS if work(run, ds, 'paper3', 's01')['status'] == 'ok'} == {
        'qm9', 'flab_expression_adams'}
    assert not run.scan_disk()


@pytest.mark.parametrize('unit', [None, 'search_f0'])
def test_naming_search_cannot_bypass_reps_gate_or_memory(run, unit):
    name = 'qm9_alpha'
    worker(run, name, 'search_fast', unit)
    close(run, name, 'reps')
    worker(run, name, 'search_full', unit)
    run.row(name)['mem'] = 'big'
    worker(run, name, 'search_fast', unit, memory=16)
    assert all(not u['attempts'] for step in ('search_fast', 'search_full')
               for u in stage(run, name, step)['units'].values())


def test_inherited_local_settings_do_not_shrink_a_run(run, monkeypatch):
    for variable in ('KIRBY_LOCAL_GRID', 'KIRBY_SMOKE_N', 'KIRBY_LOCAL_BUDGETS',
                     'KIRBY_LOCAL_FOLDS', 'KIRBY_LOCAL_IMPORTANCE', 'KIRBY_SEARCH_REPS_EXCLUDE',
                     'KIRBY_NOISE_ONLY_FOLDS', 'KIRBY_SEARCH_BUDGETS'):
        monkeypatch.setenv(variable, '1')
    for step, name in [('reps', 'reps'), ('search_fast', 'search_f0'), ('paper3', 's01')]:
        _, env, _ = W.command_for('qm9_mu', run.row('qm9_mu'), step, name, run.root)
        assert not any(k.startswith(('KIRBY_LOCAL_', 'KIRBY_SMOKE_')) for k in env)
        assert not {'KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_NOISE_ONLY_FOLDS',
                    'KIRBY_SEARCH_BUDGETS'}.intersection(env)


def test_explicit_unit_needs_chosen_search_and_dependencies(run):
    name = 'flab_binding_adams'
    worker(run, name, 'paper3', 's01')
    close(run, name, 'reps', 'search_full')
    # S01 uses each representation independently. S02 needs the chosen hybrid.
    assert run.work_stage(run.row(name), 128, 'paper3', 's01')[1] == ['s01']
    assert run.work_stage(run.row(name), 128, 'paper3', 's02')[1] == []
    worker(run, name, 'paper3', 's02')
    close(run, name, 'search_fast')
    worker(run, name, 'paper3', 's09')
    worker(run, name, 'paper3', 's05')
    assert all(not u['attempts'] for u in stage(run, name, 'paper3')['units'].values())
    assert run.work_stage(run.row(name), 128, 'paper3', 's01')[1] == ['s01']


@pytest.mark.parametrize(('step', 'key'), [(None, 'search_f0'), ('paper3', 'search_f0'),
                                            ('search_fast', 'search_f5')])
def test_cli_rejects_ambiguous_or_unknown_unit(run, step, key):
    with pytest.raises(SystemExit) as exc:
        worker(run, 'qm9', step, key)
    assert exc.value.code == 2
    run.load()
    assert all(not u['attempts'] for s in run.row('qm9')['stages'] for u in s['units'].values())


@pytest.mark.parametrize('status,job,expected,attempts', [
    ('failed', 'dead', 'failed', 2), ('running', 'dead', 'failed', 4),
    ('running', 'live', 'running', 4), ('running', 'dead', 'ok', 3)])
def test_attempts_survive_explicit_worker_restart(run, status, job, expected, attempts):
    name, step, key = 'qm9_mu', 'search_fast', 'search_f2'
    write_scores(run.root, name, 'fast', 2)
    close(run, name, 'reps')
    work(run, name, step, key).update(status=status, job=job, attempts=attempts)
    worker(run, name, step, key)
    worker(run, name, step, key)
    saved = work(run, name, step, key)
    assert saved['status'] == expected
    assert saved['attempts'] == (4 if expected == 'ok' else attempts)
    if job == 'dead' and status == 'running' and attempts == 4:
        assert 'exhausted' in saved['error']


@pytest.mark.parametrize('problem', ['partial', 'failed', 'wrong_search', 'missing'])
def test_exit_zero_cannot_hide_missing_models(run, monkeypatch, problem):
    from experiments.decided_grid import decided_models
    name = 'qm9'
    close(run, name, 'reps')
    if problem == 'partial':
        write_scores(run.root, name, 'fast', 0, models=decided_models(name)[:1])
    elif problem == 'failed':
        write_scores(run.root, name, 'fast', 0)
        monkeypatch.setenv('KW_RUNNER_CMD', search_stub(run.root, [name], failed=True))
    elif problem == 'wrong_search':
        write_scores(run.root, name, 'full', 0)
    worker(run, name, 'search_fast', FOLDS[0])
    unit = work(run, name, 'search_fast', FOLDS[0])
    assert unit['status'] == 'failed' and unit['attempts'] == 1 and unit['rc'] == 0
    assert unit['seconds'] is not None and unit['error'] in Path(unit['log']).read_text()
    assert stage(run, name, 'search_fast')['status'] != 'done'


def test_wall_guard_leaves_attempt_for_later_worker(run, monkeypatch):
    write_scores(run.root, 'qm9_mu', 'fast', 1)
    close(run, 'qm9', 'reps', 'search_fast')
    close(run, 'qm9_mu', 'reps')
    work(run, 'qm9', 'search_fast', 'search_f1')['seconds'] = 10000
    job = ('qm9_mu', 'search_fast', 'search_f1')
    run.set_remaining_wall(110)
    assert run.fits_wall(*job[1:], row=run.row(job[0]))
    work(run, 'qm9_mu', 'search_fast', 'search_f0').update(status='ok', seconds=100)
    monkeypatch.setattr(W.exp_worker, 'remaining_wall_s', lambda: 110)
    worker(run, *job)
    assert work(run, *job)['attempts'] == 0
    monkeypatch.setattr(W.exp_worker, 'remaining_wall_s', lambda: 150)
    worker(run, *job)
    assert work(run, *job)['attempts'] == 1
    assert work(run, *job)['status'] == 'ok'


def test_checkpoint_task_precedes_ordinary_priority(run):
    run.row('qm9')['priority'] = 100
    stage(run, 'qm9', 'paper3')['units']['n43__flip'] = P.OP._unit()
    assert run.claim('one', 'host') == 'qm9'
    run.release('qm9', 'one')
    work(run, 'qm9', 'paper3', 'n43__flip')['status'] = 'ok'
    assert run.claim('two', 'host') == 'qm9_mu'


def test_command_error_records_one_attempt_and_releases_claim(run, monkeypatch):
    close(run, 'flab_expression_adams', 'reps')
    def fail(*args, n43_checks=None):
        raise ValueError('synthetic command error')
    monkeypatch.setattr(W, 'prepared_command', fail)
    job = ('flab_expression_adams', 'search_fast', 'search_f1')
    assert worker(run, *job) == 1
    saved = work(run, *job)
    assert (saved['status'], saved['attempts']) == ('failed', 1)
    assert 'synthetic command error' in Path(saved['log']).read_text()
    assert run.row(job[0])['claim'] is None


def test_shared_representation_cache_excludes_unfinished_arrays(run, monkeypatch):
    import numpy as np
    from experiments.papers import qm9_structures
    monkeypatch.setattr(qm9_structures, 'ORDER', (2, 'a' * 40))
    root = run.root.parent / 'isolated'
    shared = run.root.parent / 'shared'
    directory = shared / 'rep_cache/qm9'
    directory.mkdir(parents=True)
    (directory / '_identity.json').write_text(json.dumps(dict(
        n_rows=2, sha1='a' * 40, stamped_by='the run that built the arrays')))
    np.save(directory / 'ready.npy', np.ones((2, 1)))
    (directory / 'building.tmp.npy').write_bytes(b'partial')
    st = L.default_settings(root / 'cache', shared)
    L._smoke_caches(st, root, TASKS, P.SEARCHES)
    for path in [root / 'cache', *(Path(L.search_cache(st, k)) for k in P.SEARCHES)]:
        target = path / 'rep_cache/qm9'
        assert (target / 'ready.npy').samefile(directory / 'ready.npy')
        assert not (target / 'building.tmp.npy').is_symlink()
    (root / 'cache/rep_cache/qm9/building.tmp.npy').write_bytes(b'new')
    assert (directory / 'building.tmp.npy').read_bytes() == b'partial'


def test_missing_build_order_holds_all_qm9_tasks_before_attempt(run):
    directory = run.root / 'cache/rep_cache/qm9'
    directory.mkdir(parents=True)
    (directory / 'view.npy').write_bytes(b'earlier')
    for task in TASKS[:3]:
        why = run.hold_reason(run.row(task), stage(run, task, 'reps'))
        assert 'Unverified representation' in why
        assert not work(run, task, 'reps', 'reps')['attempts']
    assert not (directory / '_identity.json').exists()
