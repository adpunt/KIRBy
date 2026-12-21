"""A sweep releases only its own task, after Adelaide selects two tested models."""
import json

import pytest

from experiments.papers import ledger, model_sweep as sweep, plan, search_start, worker
from test_papers_model_sweep import Synthetic
from test_papers_search_start import _make


@pytest.fixture
def scheduled(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, 'ADAPTERS', {'logd': Synthetic})
    current = _make(tmp_path, tasks=('logd', 'ginkgo_acsins'))
    settings = current.settings()
    spec = dict(configuration={'value': 1}, view='made_up', split='grouped',
                preprocessing='none', source='fixture', metric='rmse', lower_is_better=True,
                fit_limit_seconds=10, comparison={'published_score': .5})
    settings[sweep.STEP]['logd'] = dict(
        fits=[dict(spec, model=m, fold=f) for m in ('dnn', 'svm', 'rf') for f in (0, 1)])
    settings['open'].update(dict.fromkeys((*plan.GATED_STEPS, sweep.STEP), True))
    # Simulate adding a new sweep to a task with an earlier model list.
    assert settings[search_start.TASKS] == ['ginkgo_acsins']
    settings[search_start.TASKS].append('logd')
    settings['experiments_search'] = 'pruned'
    current.state['rows'].update(plan.sweep_rows(settings))
    current._settings = settings
    _save(current)
    return current


def _save(current):
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(current._settings))
    current.path.write_text(json.dumps(current.state))


def _finish(current):
    step = current.stage_of(current.row('sweep:logd'), sweep.STEP)
    for key, spec in sweep.units('logd', current._settings).items():
        data = dict(result_schema=sweep.SCHEMA, result_status='ok', task='logd', spec=spec,
                    unit=key, heldout_score=.25 if spec['model'] == 'rf' else .5, seconds=2.)
        path = sweep.result_file(current.root, 'logd', key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        step['units'][key].update(status='ok', rc=0)
    step.update(status='done')
    _save(current)
    return step


def _choice(current, step):
    fits = sweep.comparison(current.root, 'logd', current._settings)
    review = sweep.review_id('logd', step, fits)
    assert review and sweep.review_id('logd', step, list(reversed(fits))) == review
    current._settings[sweep.STEP]['logd']['selection'] = dict(
        models=list(plan._registered_models('logd')), review_id=review)
    _save(current)
    return review


def _hold(current, step='search_pruned', task='logd'):
    row = current.row(task)
    return current.hold_reason(row, current.stage_of(row, step))


def test_review_report_requires_every_fit_and_never_selects_models(scheduled, capsys):
    current = scheduled
    cmd = ['--run', str(current.root), 'sweep-report', 'logd']

    def report():
        capsys.readouterr()
        ledger.main(cmd)
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert len(report()) == 6
    assert all(item['review_id'] is None for item in report())
    step = _finish(current)
    assert 'select 2 models' in _hold(current)
    settings = (current.root / ledger.SETTINGS_NAME).read_bytes()
    output = report()
    assert settings == (current.root / ledger.SETTINGS_NAME).read_bytes()
    assert 'selection' not in current.settings()[sweep.STEP]['logd']
    assert {item['review_id'] for item in output} == {_choice(current, step)}
    assert _hold(current) is None
    assert 'initial model' not in (_hold(current, task='ginkgo_acsins') or '')
    assert set(sweep.units('logd', current.settings())) == step['units'].keys()
    next(iter(step['units'].values()))['status'] = 'pending'
    _save(current)
    assert all(item['review_id'] is None for item in report())
    assert 'initial model sweep' in _hold(current)


@pytest.mark.parametrize('step', ['search_pruned', 'search_fast', 'full_check',
                                  'search_reps_excluded', 'paper2', 'paper3', 'pretraining',
                                  plan.NOISE_REST_STEP])
def test_previous_pair_cannot_bypass_a_new_sweep(scheduled, step):
    run = scheduled
    assert 'initial model sweep' in _hold(run, step)
    _finish(run)
    assert 'select 2 models' in _hold(run, step)
    with pytest.raises(ValueError, match='select 2 models'):
        worker.command_for('logd', run.row('logd'), step, 'unused', run.root)
    assert not _hold(run, 'reps')
    cross = dict(kind='cross', datasets=['ginkgo_acsins', 'logd'], dataset='comparison', stages=[])
    assert 'select 2 models' in run.hold_reason(cross, {'name': 'paper3'})
    with pytest.raises(ValueError, match='select 2 models'):
        sweep.check_dispatch(run.root, cross, 'paper3', run.settings())


@pytest.mark.parametrize('change', ['score', 'seconds', 'missing', 'link', 'fit', 'spec', 'task',
                                    'wrong_id', 'untested', 'different', 'duplicate', 'only_one'])
def test_stale_selection_does_not_release_the_worker(scheduled, change):
    current = scheduled
    step = _finish(current)
    _choice(current, step)
    settings = current._settings
    options = settings[sweep.STEP]['logd']
    selection = options['selection']
    path = sweep.result_file(current.root, 'logd', next(iter(step['units'])))
    record = json.loads(path.read_text())
    if change in ('score', 'seconds', 'spec', 'task'):
        record.update({'score': {'heldout_score': .1}, 'seconds': {'seconds': 3.},
                       'spec': {'spec': {}}, 'task': {'task': 'ginkgo_acsins'}}[change])
        path.write_text(json.dumps(record))
    elif change == 'missing':
        path.unlink()
    elif change == 'link':
        target = path.rename(path.with_suffix('.earlier'))
        path.symlink_to(target)
    elif change == 'fit':
        options['fits'][0]['model'] = 'new'
    elif change == 'wrong_id':
        selection['review_id'] = '0' * 64
    else:
        selection['models'] = {'untested': ['dnn', 'different'], 'different': ['dnn', 'rf'],
                               'duplicate': ['svm', 'svm'], 'only_one': ['svm']}[change]
    _save(current)
    assert _hold(current)
    with pytest.raises(ValueError):
        worker.command_for('logd', current.row('logd'), 'search_pruned', 'search_f0', current.root)
    assert not current.stage_of(current.row('logd'), 'search_pruned')['units']['search_f0']['attempts']


def test_search_preview_only_releases_the_reviewed_task_and_preserves_priority(scheduled):
    current = scheduled
    settings = current._settings
    settings['open'] = dict.fromkeys(settings['open'], False)
    settings[search_start.TASKS] = search_start.eligible(current.state['rows'], new_run=True)
    assert settings[search_start.TASKS] == ['ginkgo_acsins']
    original = current.row('logd')['priority']
    proposal = search_start._proposal(current, settings, search_start.INITIAL)
    assert proposal[search_start.TASKS] == ['ginkgo_acsins']
    step = _finish(current)
    assert search_start._proposal(current, settings, search_start.INITIAL) == proposal
    _choice(current, step)
    planned = search_start._proposal(current, settings, search_start.INITIAL)
    assert planned[search_start.TASKS] == ['ginkgo_acsins', 'logd']
    del planned[sweep.STEP]['logd']['selection']
    assert search_start._proposal(current, planned, search_start.INITIAL) == planned
    assert sweep.selection_hold(current, 'logd', planned)
    assert current.row('logd')['priority'] == original


def test_disappearing_fit_cannot_promote_an_unreviewed_result(scheduled, monkeypatch):
    run = scheduled
    step = _finish(run)
    _choice(run, step)
    path = sweep.result_file(run.root, 'logd', next(iter(step['units'])))
    path.unlink()
    run.finish_unit('logd', 'search_pruned', 'search_f0', 'ok', seconds=10.)
    work = run.stage_of(run.row('logd'), 'search_pruned')['units']['search_f0']
    assert work['status'] == 'failed' and 'sweep-report' in work['error']

    reads = []

    def no_read(path, name, step, key, **kwargs):
        reads.append((name, step, key))
        return {'result_status': 'ok'}

    monkeypatch.setattr(run, 'read_result', no_read)
    key = next(iter(run.stage_of(run.row('logd'), 'pretraining')['units']))
    result = plan.result_file(run.root, 'pretraining', 'logd', key)
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text('{}')
    assert ('logd', 'pretraining', key) not in run.scan_disk()
    assert ('logd', 'pretraining', key) not in reads
