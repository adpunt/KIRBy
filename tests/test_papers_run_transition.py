"""No data loads, fits, jobs, or edits to a live Papers run."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.papers import audit, ledger as L, model_sweep, plan as P, preview_extend, worker
from test_papers_model_sweep import result, settings  # noqa: F401


def earlier(root):
    run = L.PapersLedger(root)
    cfg = L.default_settings(root / 'cache', None)
    for name in ('pretraining', 'model_sweep'):
        del cfg[name]
        del cfg['open'][name]
    del cfg['searches']['reps_excluded']
    del cfg['open']['search_reps_excluded']
    del cfg['open'][P.FULL_CHECK_STEP]
    cfg['open'].update(search_pruned=True, search_full=True, search_fast=True)
    run._settings = cfg
    run.state = dict(kind='papers', run='test', root=str(root), created='earlier',
                     rows=P.build_rows(['logd', 'flab_binding_adams']))
    for row in run.state['rows'].values():
        row['stages'] = [s for s in row['stages']
                         if s['name'] not in ('search_reps_excluded', 'pretraining', P.FULL_CHECK_STEP)]
        if row['kind'] == 'dataset':
            row['stages'].insert(3, P.OP._stage('search_full', [f'search_f{i}' for i in range(5)]))
        if row['dataset'] == 'flab_binding_adams':
            row['papers'] = [2]
            for name in ('paper3', 'paper3_noise_rest'):
                run.stage_of(row, name).update(units={}, status='empty')
    sample = run.row('logd')
    sample.update(priority=417, claim={'job': 'test', 'host': 'node'})
    work = run.stage_of(sample, 'search_full')['units']
    work['search_f0'].update(status='ok', attempts=1, seconds=5., ended='yesterday')
    work['search_f1'].update(status='running', attempts=2, job='test', log='attempt.log')
    run.stage_of(sample, 'paper2')['units']['earlier'] = dict(status='ok', seconds=12.)
    return run


def test_project_keeps_claims_attempts_results_priorities_and_gates():
    run = earlier(Path('unused'))
    before = deepcopy(run.state)
    settings_before = deepcopy(run._settings)
    new, written = preview_extend.project(run)
    assert run.state == before and run._settings == settings_before
    assert 'searches.reps_excluded' in written
    assert set(k for k, v in new._settings['open'].items() if v) == {
        'search_pruned', 'search_fast', 'search_full'}
    assert new._settings['experiments_search'] is None
    assert new.row('logd')['retired']['paper2']['earlier']['seconds'] == 12.
    assert new.row('logd')['claim'] == run.row('logd')['claim']
    assert new.row('logd')['priority'] == 417
    assert new.stage_of(new.row('logd'), 'search_full') == run.stage_of(run.row('logd'), 'search_full')
    assert not new._settings['open'][P.FULL_CHECK_STEP]
    assert 'inspection only' in new.hold_reason(new.row('logd'), new.stage_of(new.row('logd'), 'search_full'))
    assert len(new.stage_of(new.row('logd'), 'pretraining')['units']) == 20
    assert new.row('flab_binding_adams')['papers'] == [2, 3]
    assert new.stage_of(new.row('flab_binding_adams'), 'paper3')['units']
    repeated, written = preview_extend.project(new)
    assert repeated.state == new.state and not written


def test_preview_creates_no_files_or_links(tmp_path, capsys):
    run = earlier(tmp_path)
    run.path.write_text(json.dumps(run.state))
    (tmp_path / L.SETTINGS_NAME).write_text(json.dumps(run._settings))
    def snapshot():
        return {f.name: (f.stat().st_mtime_ns, f.read_bytes()) for f in tmp_path.iterdir()}
    before = snapshot()
    L.main(['--run', str(tmp_path), 'extend', '--all', '--dry-run'])
    out = capsys.readouterr().out
    assert 'search_reps_excluded | 0 | 5 | 0 | 5' in out
    assert 'pretraining | 0 | 20 | 0 | 20' in out
    assert snapshot() == before


def test_audit_jobs_is_read_only(tmp_path, monkeypatch):
    from experiments.papers import job_status
    run = earlier(tmp_path)
    run.path.write_text(json.dumps(run.state))
    called = []
    monkeypatch.setattr(job_status, 'report', lambda state: called.append(state) or 1)
    with pytest.raises(SystemExit) as error:
        L.main(['audit', '--jobs', '--run', str(tmp_path)])
    assert error.value.code == 1
    assert called == [run.state] and list(tmp_path.iterdir()) == [run.path]


def test_sweep_requires_own_approval_and_own_results(settings, tmp_path, capsys):
    run = earlier(tmp_path)
    run._settings.update(settings)
    run._settings['model_sweep']['example'].update(priority=137, mem='small')
    new, _ = preview_extend.project(run)
    name = 'sweep:example'
    row = new.row(name)
    step = row['stages'][0]
    assert row['priority'] == 137 and len(row['stages']) == 1 and len(step['units']) == 2
    assert 'example' not in new.state['rows']
    assert 'model_sweep' in L.render_progress(new.state)
    assert new.hold_reason(row, step)
    cfg = new._settings
    cfg['open'][model_sweep.STEP] = True
    (tmp_path / L.SETTINGS_NAME).write_text(json.dumps(cfg))
    assert new.hold_reason(row, step) is None
    assert not cfg['open']['paper2'] and cfg['experiments_search'] is None
    key = next(iter(step['units']))
    assert key in new.runnable_units(row, step, mem_gb=64)
    path = P.result_file(tmp_path, 'model_sweep', name, key)
    argv, _, folder = worker.prepared_command(name, row, 'model_sweep', key, tmp_path,
                                              verify_only=True)
    assert Path(argv[-1]) == path and folder == path.parent and not folder.exists()
    assert not any('f41' in arg for arg in argv)
    fits = model_sweep.units('example', cfg)
    folder.mkdir(parents=True)
    path.write_text(json.dumps(result(key, fits[key])))
    new.finish_unit(name, step['name'], key, 'ok', seconds=3.5)
    assert step['units'][key]['status'] == 'ok'
    assert audit._verify_unit(new, name, step['name'], key)
    new.path.write_text(json.dumps(new.state))
    capsys.readouterr()
    L.main(['--run', str(tmp_path), 'sweep-report', 'example'])
    report = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {item['status'] for item in report} == {'ok', 'missing'}
    assert name in new.state['rows'] and 'example' not in new.state['rows']
    assert cfg['experiments_search'] is None
    cfg['model_sweep']['example']['fits'][0]['model'] = 'different'
    (tmp_path / L.SETTINGS_NAME).write_text(json.dumps(cfg))
    assert not new.runnable_units(row, step, mem_gb=64)
    assert new.hold_reason(row, step)
    with pytest.raises(ValueError):
        new.read_result(path, name, step['name'], key)


def test_no_sweep_in_an_isolated_run(settings, tmp_path):
    run = earlier(tmp_path)
    run._settings.update(settings, worker_smoke=True)
    assert not list(P.sweep_rows(run._settings))
    with pytest.raises(ValueError, match='production'):
        preview_extend.project(run)


@pytest.mark.parametrize('name,change', [
    ('full', dict(space='decided')), ('full', dict(pruning='calibrated')),
    ('full', dict(reps_excluded=['mordred'])), ('fast', dict(space='full')),
    ('pruned', dict(pruning=None)),
])
def test_search_label_must_match_settings_before_a_claim(tmp_path, name, change):
    run = earlier(tmp_path)
    st = run.settings(False)
    st['searches'][name].update(change)
    st['open']['paper2'] = True
    st['experiments_search'] = name
    (tmp_path / L.SETTINGS_NAME).write_text(json.dumps(st))
    row = run.row('logd')
    step = run.stage_of(row, f'search_{name}')
    reason = 'searches.' + name
    assert reason in run.hold_reason(row, step)
    assert reason in run.hold_reason(row, run.stage_of(row, 'paper2'))
    assert not run.runnable_units(row, step)
    with pytest.raises(ValueError, match=reason):
        L.settings_env(st, name)


def test_checks_the_whole_timed_attempt_and_same_task_folds():
    run = earlier(Path('unused'))
    row = run.row('logd')
    step = run.stage_of(row, 'search_full')
    step['units']['search_f0']['seconds'] = 120
    run.set_remaining_wall(140)
    assert not run.fits_wall('search_full', 'search_f2', row=row)
    run.set_remaining_wall(180)
    assert run.fits_wall('search_full', 'search_f2', row=row)
    run.unit_timeout = 200
    assert not run.fits_wall('reps', 'reps', row=row)


def test_excluded_model_does_not_cost_a_search_attempt(monkeypatch):
    run = earlier(Path('unused'))
    cfg = run._settings
    monkeypatch.setattr(run, 'settings', lambda reload=True: cfg)
    task = 'nt_promoter_tata'
    # Build the example with the deliberately excluded model too, so the
    # model-list consistency check cannot mask the sample-limit check.
    monkeypatch.setattr(P, 'models_recorded', lambda name: True)
    monkeypatch.setitem(P._GRID_SEEN, 'models', {task: ('lightgbm', 'svm')})
    row = P.build_row(task)
    run.state['rows'][task] = row
    run.stage_of(row, 'reps')['status'] = 'done'
    cfg['open'][P.FULL_CHECK_STEP] = True
    for name in ('search_pruned', P.FULL_CHECK_STEP, 'search_fast'):
        step = run.stage_of(row, name)
        assert 'svm' in run.hold_reason(row, step)
        assert not run.runnable_units(row, step)
        assert not any(u['attempts'] for u in step['units'].values())
