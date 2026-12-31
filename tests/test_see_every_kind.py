"""Isolated checks with synthetic ledgers and no worker processes."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent / 'slurm_scripts'))
import see_every_kind as K
from experiments.papers import ledger as L, plan as P


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def change(root, key, **values):
    state = json.loads((root / 'ledger.json').read_text())
    stage = next(s for s in state['rows']['logd']['stages'] if key in s['units'])
    stage['units'][key].update(values)
    put(root / 'ledger.json', state)


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / 'smoke'
    monkeypatch.setattr(L, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    monkeypatch.setenv('SLURM_JOB_ID', 'synthetic')
    monkeypatch.delenv('KW_RUNNER_CMD', raising=False)
    monkeypatch.setattr(P, 'models_recorded', lambda ds: True)
    monkeypatch.setattr(K, 'subprocess', SimpleNamespace(
        run=lambda *a, **kw: pytest.fail('Unexpected worker'), STDOUT=-2))
    settings = L.default_settings(str(root / 'cache'), None)
    settings.update(worker_smoke=True, experiments_search='fast')
    settings['open'].update(search_fast=True, paper3=True, paper2=False)
    put(root / L.SETTINGS_NAME, settings)
    stages = [P.OP._stage('reps', ['reps']),
              P.OP._stage('search_fast', ['search_f0', 'search_f1']),
              P.OP._stage('paper2', ['meta_f0']),
              P.OP._stage('paper3', ['s01']),
              P.OP._stage(P.NOISE_REST_STEP, ['n43__flip'])]
    rows = {'logd': dict(dataset='logd', mem='small', kind='dataset', stages=stages),
            'cross:check': dict(dataset='check', datasets=['logd'], kind='cross', mem='small',
                                stages=[P.OP._stage('paper3', ['check'], [['logd', 'reps']])])}
    put(root / 'ledger.json', dict(kind='papers', root=str(root), rows=rows))
    return root


def test_local_checks_require_an_isolated_run_and_one_task(run, monkeypatch):
    args = ['reps', '--run', str(run), '--local', '--dataset', 'logd']
    with pytest.raises(SystemExit):
        K.main(args)
    monkeypatch.delenv('SLURM_JOB_ID')
    monkeypatch.setattr(K.sys, 'platform', 'darwin')
    with pytest.raises(SystemExit):
        K.main(args[:-2])
    with pytest.raises(SystemExit):
        K.main([*args, '--parallel', '2'])
    if not run.resolve().is_relative_to(Path('/Volumes/seagate').resolve()):
        with pytest.raises(SystemExit):
            K.main(args)
    else:
        seen = []
        monkeypatch.setattr(K, 'cmd_papers', lambda a: seen.append(a.seconds) or 0)
        assert K.main(args) == 0
        assert seen == [180]


@pytest.mark.parametrize('case', ['missing', 'ordinary', 'current', 'alias', 'shared', 'override'])
def test_isolation(run, case, monkeypatch):
    args = ['reps', '--run', str(run)]
    st = L.read_settings(run)
    if case == 'missing':
        args = ['reps']
    if case == 'ordinary':
        st['worker_smoke'] = 'false'
    if case in ('current', 'alias'):
        L.CURRENT_PAPERS_FILE.write_text(str(run))
        if case == 'alias':
            alias = run.parent / 'alias'
            alias.symlink_to(run)
            args[-1] = str(alias)
    if case == 'shared':
        st['cache_dir'] = str(run.parent / 'other')
    if case == 'override':
        monkeypatch.setenv('KW_RUNNER_CMD', 'true')
    put(run / L.SETTINGS_NAME, st)
    with pytest.raises(SystemExit) as exc:
        K.main(args)
    assert exc.value.code == 2


def records(run, step):
    return [json.loads(line) for line in (run / f'seen_{step}.jsonl').read_text().splitlines()]


def test_steps_report_holds_and_dependencies(run):
    for step, words in [('searches', ['WAITING', 'WAITING']), ('paper2', ['HELD']),
                        ('paper3', ['WAITING', 'HELD']), ('comparisons', ['HELD'])]:
        assert K.main([step, '--run', str(run)]) == 1
        assert [r['word'] for r in records(run, step)] == words
    assert records(run, 'paper2')[0]['kind'] == 'logd paper2 meta_f0'
    assert records(run, 'paper3')[-1]['kind'] == 'cross:check paper3 check'
    assert 'waiting for required search folds' in records(run, 'comparisons')[-1]['detail']

    # Only S01 can proceed without the searches. A missing build still stops it.
    state = json.loads((run / 'ledger.json').read_text())
    step = next(s for s in state['rows']['logd']['stages'] if s['name'] == 'paper3')
    step['after'] = [['logd', 'reps']]
    put(run / 'ledger.json', state)
    assert K.main(['paper3', '--run', str(run), '--dataset', 'logd']) == 1
    waiting = records(run, 'paper3')[-1]
    assert waiting['word'] == 'WAITING' and 'Needs logd reps' in waiting['detail']
    assert not waiting['worker_called']


@pytest.mark.parametrize(('status', 'rc', 'word'), [('running', None, 'RUNNING'),
                                                   ('skipped', 0, 'SKIPPED'),
                                                   ('failed', 1, 'FAILED'),
                                                   ('failed', 124, 'FAILED')])
def test_incomplete_keeps_attempts(run, status, rc, word):
    change(run, 'reps', status=status, rc=rc, attempts=1)
    before = (run / 'ledger.json').read_bytes()
    assert K.main(['reps', '--run', str(run)]) == 1
    report, = records(run, 'reps')
    assert report['word'] == word
    assert str(run / 'logs/logd__reps__reps.log') in report['detail']
    assert (run / 'ledger.json').read_bytes() == before


def test_worker_command_and_recheck_on_restart(run, monkeypatch):
    import numpy as np
    from experiments.papers import representation_cache
    rep = run / 'cache/rep_cache/logd/view.npy'
    log = run / 'logs/logd__reps__reps.log'
    calls = []
    def stub(argv, **kw):
        calls.append(argv)
        assert 'timeout' not in kw
        assert kw['env']['KIRBY_PAPERS_RUN'] == str(run)
        rep.parent.mkdir(parents=True)
        np.save(rep, np.ones((2, 3)))
        put(rep.parent / '_identity.json', dict(n_rows=2, sha1='d' * 40,
                                               stamped_by='the run that built the arrays'))
        log.write_text('  logd    1/ 1  COMPLETE\n')
        change(run, 'reps', status='ok', attempts=1, log=str(log))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(K.subprocess, 'run', stub)
    monkeypatch.setattr(representation_cache, 'required_views', lambda task: ['view'])
    args = ['reps', '--run', str(run), '--box', '2']
    assert K.main(args) == 0
    assert K.main(args) == 0
    rep.write_bytes(b'')
    assert K.main(args) == 1
    argv, = calls
    assert Path(argv[2]) == K.TESTS / 'experiments/papers/worker.py'
    assert argv[3:] == ['--run', str(run), '--dataset', 'logd', '--stage', 'reps',
                        '--unit', 'reps', '--no-sync', '--max-units', '1',
                        '--unit-timeout', '120.0']
    checks = records(run, 'reps')
    assert [r['word'] for r in checks] == ['FINISHED', 'FINISHED', 'FAILED']
    assert [r['worker_called'] for r in checks] == [True, False, False]


def test_actual_result_required_even_after_success(run, monkeypatch):
    from experiments.noise.noise_helpers import DATASET_REPS
    import numpy as np
    from experiments._shared import input_fingerprint
    from experiments.similarity import s01_similarity_baseline as s01

    monkeypatch.setitem(DATASET_REPS, 'logd', {'general': ['view']})
    st = L.read_settings(run)
    st.update(worker_smoke=False, paper3_smoke=True)
    put(run / L.SETTINGS_NAME, st)
    change(run, 's01', status='ok', rc=0)
    path = P.result_file(run, 'paper3', 'logd', 's01')
    args = ['paper3', '--run', str(run), '--dataset', 'logd']
    assert K.main(args) == 1
    put(path, dict(prediction_task='logd', folds=[dict(fold=0, reps={'other': {}})]))
    assert K.main(args) == 1
    # Use a current S01 measurement with its training split and pair counts.
    samples = np.arange(15)
    values = np.random.default_rng(42).normal(size=(len(samples), 3))
    data = dict(dataset_name='logd', task_type='regression', labels=values[:, 0],
                groups=samples, reps={'view': values})
    splits = [(samples[samples % 5 != i], samples[samples % 5 == i]) for i in range(5)]
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run))
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    monkeypatch.setattr(s01, 'sim_outer_folds', lambda *_: splits)
    config = dict(n_splits=len(splits))
    result = s01.run(data, config, str(run / 'similarity'), 'logd')
    result['prediction_task'] = 'logd'
    assert [f['fold'] for f in result['folds']] == [0]
    put(path, result)
    assert K.main(args) == 1
    result['input_fingerprint'] = input_fingerprint(data, config)
    put(path, result)
    assert K.main(args) == 0
    put(path, dict(prediction_task='logd', folds=[]))
    assert K.main(args) == 1
    put(path, dict(prediction_task='logd', result_status='skipped'))
    assert K.main(args) == 1
    assert [r['word'] for r in records(run, 'paper3')] == [
        'FAILED', 'FAILED', 'FAILED', 'FINISHED', 'FAILED', 'SKIPPED']


def test_search_checks_database_and_last_attempt(run):
    log = run / 'search.log'
    change(run, 'search_f0', status='ok', rc=0, log=str(log))
    args = ['searches', '--run', str(run), '--search', 'fast', '--unit', 'search_f0']
    from _papers_search_fixture import write_scores
    from experiments.decided_grid import decided_models
    models = sorted(decided_models('logd'))
    summary = f"logd fold 0: searches stored in 1s; models {models}; failed []\n"
    log.write_text(summary)
    assert K.main(args) == 1
    write_scores(run, 'logd', 'fast', 0, models=models[:1])
    assert K.main(args) == 1
    write_scores(run, 'logd', 'fast', 0, models=models[1:])
    assert K.main(args) == 0
    log.write_text(summary + '=== next attempt\n' + summary.replace('failed []', "failed ['x']"))
    assert K.main(args) == 1
    log.write_text(summary + '=== next attempt\n')
    assert K.main(args) == 1
    log.write_text(summary.replace(str(models), str(models[:1])))
    assert K.main(args) == 1


def test_screen_failure_is_not_restarted(run, monkeypatch):
    change(run, 'reps', status='failed', attempts=1)
    monkeypatch.setattr(K, 'pointer', lambda _: run)
    monkeypatch.setattr(K, 'screen_kinds', lambda _: [('build', 'logd', 'reps', 'reps', 'failed')])
    assert K.main(['screen']) == 1
    assert K.unit_of(run, 'logd', 'reps', 'reps')['attempts'] == 1


@pytest.mark.parametrize('paper3', [True, False])
def test_smoke_builder_cache_and_fold_contract(run, monkeypatch, paper3):
    import numpy as np
    new = run.parent / 'isolated'
    shared = run.parent / 'shared'
    task = shared / 'rep_cache/logd'
    put(task / '_identity.json', dict(n_rows=3, sha1='1' * 40,
                                      stamped_by='the run that built the arrays'))
    np.save(task / 'view.npy', np.ones((3, 1)))
    put(shared / 'result_db/unrelated.db', {})
    st = L.read_settings(run)
    st.pop('worker_smoke')
    st.update(shared_cache=str(shared), n_outer_folds=5)
    put(run / L.SETTINGS_NAME, st)
    source = K.rows_of(run)['logd']
    source.update(priority=50, papers=[2, 3])
    source['stages'][1] = P.OP._stage('search_fast', [f'search_f{i}' for i in range(5)])
    put(run / 'ledger.json', dict(kind='papers', root=str(run), rows={'logd': source}))
    monkeypatch.setattr(P, 'build_row', lambda ds, settings: K.rows_of(run)[ds])
    monkeypatch.setattr(L, 'render_md', lambda *a: '')
    monkeypatch.setitem(sys.modules, 'experiments._shared', SimpleNamespace(_rep_cache_name=lambda ds: ds))
    L.CURRENT_PAPERS_FILE.write_text(str(run))
    builder = L.make_smoke if paper3 else L.make_worker_smoke
    builder(run, new, ['logd'])
    current = K.papers_ledger(new)
    assert L.CURRENT_PAPERS_FILE.read_text() == str(run)
    args = SimpleNamespace(what='searches', dataset=None, unit=None, search=None)
    assert K.paper_groups(current, args) == [[[
        ('logd', 'search_fast', f'search_f{i}') for i in range(1 if paper3 else 5)]]]
    settings = current.settings()
    directory = new / 'cache/rep_cache/logd'
    assert (directory / 'view.npy').samefile(task / 'view.npy')
    assert not (directory / '_identity.json').samefile(task / '_identity.json')
    for search in (['fast'] if paper3 else P.SEARCHES):
        cache = Path(L.settings_env(settings, search)['KIRBY_CACHE_DIR']) if (
            search == 'fast') else Path(L.search_cache(settings, search))
        assert cache.parent == new
        assert (cache / 'rep_cache/logd').samefile(directory)
        assert not (cache / 'result_db/unrelated.db').exists()


@pytest.mark.parametrize('rc', [0, 124])
def test_worker_without_a_result_never_passes(run, monkeypatch, rc):
    def stub(argv, **kw):
        assert argv[-2:] == ['--unit-timeout', '25.0']
        if rc:
            log = run / 'logs/logd__reps__reps.log'
            message = 'Timed check ended after 25 seconds'
            log.write_text(message + '\n')
            change(run, 'reps', status='failed', rc=rc, attempts=1, log=str(log), error=message)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(K.subprocess, 'run', stub)
    assert K.main(['reps', '--run', str(run), '--unit-timeout', '25']) == 1
    assert records(run, 'reps')[0]['word'] == ('TIMEOUT' if rc else 'WAITING')
