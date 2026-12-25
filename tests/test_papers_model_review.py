"""A sweep releases only its own task, after Adelaide selects two tested models."""
import json

import pytest

from experiments.papers import (augmentation, ledger, model_sweep as sweep, plan, search_start,
                                 sweep_selection, worker)
from test_papers_model_sweep import Synthetic
from test_papers_search_start import _make


@pytest.fixture
def scheduled(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, 'ADAPTERS', {'logd': Synthetic})
    current = _make(tmp_path, tasks=('logd', 'ginkgo_acsins'))
    registry = augmentation.views_for
    monkeypatch.setattr(augmentation, 'views_for', lambda task:
                        {'general': ['made_up']} if task == 'logd' else registry(task))

    def search_fits(task, models, views, donors):
        assert task == 'logd'
        for model in models:
            yield dict(model=model, view='made_up', configuration={'value': 1}, split='grouped',
                       preprocessing='none', source='fixture', metric='rmse', lower_is_better=True,
                       comparison={'published_score': .5})

    monkeypatch.setattr(Synthetic, 'search_fits', staticmethod(search_fits), raising=False)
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
    current._settings[sweep.STEP]['logd']['selection'] = sweep_selection.proposal(
        'logd', step, fits, current._settings)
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


def test_model_names_and_scores_alone_cannot_release_other_views(scheduled):
    run = scheduled
    step = _finish(run)
    records = sweep.comparison(run.root, 'logd', run._settings)
    run._settings[sweep.STEP]['logd']['selection'] = dict(
        models=list(plan._registered_models('logd')), review_id=sweep.review_id('logd', step, records))
    _save(run)
    assert _hold(run)
    assert not _hold(run, task='ginkgo_acsins')


def test_proposed_selection_names_the_exact_reviewed_measurements(scheduled, capsys):
    run = scheduled
    step = _finish(run)
    before = run.path.read_bytes(), (run.root / ledger.SETTINGS_NAME).read_bytes()
    capsys.readouterr()
    ledger.main(['--run', str(run.root), 'sweep-report', 'logd', '--selection'])
    selected = json.loads(capsys.readouterr().out)['selection']
    assert (run.path.read_bytes(), (run.root / ledger.SETTINGS_NAME).read_bytes()) == before
    assert selected['views'] == ['made_up'] and not selected['donors']
    assert selected['fit_keys'] == sorted(k for k, spec in sweep.units('logd', run.settings()).items()
                                         if spec['model'] in selected['models'])
    assert len(selected['fit_keys']) == 4 and selected['review_id'] == _choice(run, step)
    assert selected == run.settings()[sweep.STEP]['logd']['selection']


@pytest.mark.parametrize('change', ['model', 'view', 'donor', 'configuration', 'preprocessing',
                                    'unavailable', 'incompatible', 'not_implemented', 'source_only', 'fit_key'])
def test_search_inputs_must_match_reviewed_fits(scheduled, monkeypatch, change):
    run = scheduled
    step = _finish(run)
    _choice(run, step)
    assert not _hold(run)
    if change == 'view':
        monkeypatch.setattr(augmentation, 'views_for', lambda task: {'general': ['other']})
    elif change == 'donor':
        monkeypatch.setattr(augmentation, 'views_for',
                            lambda task: {'general': ['made_up'], 'augmentation': ['other']})
    elif change == 'unavailable':
        monkeypatch.delattr(Synthetic, 'search_fits')
    elif change == 'fit_key':
        run._settings[sweep.STEP]['logd']['selection']['fit_keys'].pop()
        _save(run)
    else:
        original = Synthetic.search_fits

        def changed(*args):
            for spec in original(*args):
                if change == 'model':
                    spec['model'] = 'rf'
                elif change == 'configuration':
                    spec['configuration']['value'] = 2
                elif change == 'preprocessing':
                    spec['preprocessing'] = 'different'
                elif change == 'source_only':
                    spec['comparison']['source_only'] = True
                elif change == 'not_implemented':
                    raise NotImplementedError('No combined input for this model')
                else:
                    raise ValueError('A vector cannot be concatenated with a sequence')
                yield spec
        monkeypatch.setattr(Synthetic, 'search_fits', staticmethod(changed))
    assert _hold(run)
    with pytest.raises(ValueError):
        sweep.check_dispatch(run.root, run.row('logd'), 'search_pruned', run.settings())
    assert not _hold(run, task='ginkgo_acsins')


def test_reviewed_donor_and_general_views_are_separate(scheduled, monkeypatch):
    run = scheduled
    options = run._settings[sweep.STEP]['logd']
    options['fits'].extend([dict(fit, view='donor') for fit in options['fits']])
    run.state['rows'].update(plan.sweep_rows(run._settings))
    step = _finish(run)
    original = Synthetic.search_fits

    def with_donor(*args):
        for spec in original(*args):
            yield spec
            yield dict(spec, view='donor')

    monkeypatch.setattr(Synthetic, 'search_fits', staticmethod(with_donor))
    monkeypatch.setattr(augmentation, 'views_for',
                        lambda task: {'general': ['made_up'], 'augmentation': ['donor']})
    _choice(run, step)
    assert _hold(run) is None
    selected = run.settings()[sweep.STEP]['logd']['selection']
    assert len(selected['fit_keys']) == 8
    assert selected['views'] == ['made_up'] and selected['donors'] == ['donor']
    assert sweep_selection.search_identity(run.settings(), 'logd', ['made_up'], {'order': ['donor']}, []) == {
        'sweep_selection': selected['selection_id']}
    with pytest.raises(ValueError, match='search views'):
        sweep_selection.search_identity(run.settings(), 'logd', ['made_up', 'donor'], None, [])


def test_reviewed_search_cannot_resume_on_other_evidence(scheduled, monkeypatch):
    import numpy as np
    from experiments.papers import full_search_audit, search_inputs
    from experiments.reduced_search import clean_tier

    run = scheduled
    requests = run._settings[sweep.STEP]['logd']['fits']
    requests.extend([dict(f, configuration={'value': 2}) for f in requests])
    run.state['rows'].update(plan.sweep_rows(run._settings))
    step = _finish(run)
    _choice(run, step)
    cfg = run.settings()
    choice = cfg[sweep.STEP]['logd']['selection']
    monkeypatch.setattr(full_search_audit, '_representations', lambda task: ['made_up'])
    for name, value in ledger.settings_env(cfg, 'pruned').items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(run.root))
    data = dict(labels=np.arange(30, dtype=float), groups=np.arange(30),
                reps={'made_up': np.arange(60).reshape(30, 2)})
    suffix = clean_tier('logd').partition('__cond-')[2] or None
    recorded = search_inputs.record('logd', data, np.arange(24), np.arange(24, 30),
                                    fold=0, n=5, seed=42, suffix=suffix)
    assert recorded['sweep_selection'] == choice['selection_id']
    search_inputs.begin(run.root, recorded)
    saved, path = search_inputs._saved(cfg, 'logd', 'pruned', 0)
    assert saved == recorded
    from _papers_search_fixture import write_scores
    from experiments.papers import pruned_winners
    write_scores(run.root, 'logd', 'pruned', 0, input_record=recorded,
                 labels_hash=recorded['labels_hash'], groups_hash=recorded['groups_hash'])
    assert json.loads(path.read_text()) == recorded
    before = path.read_bytes()
    source = pruned_winners.save(run.root, cfg, 'logd', 0, recorded)
    assert source == pruned_winners.load(run.root, cfg, 'logd', 0, verify=True)
    assert choice['selection_id'] in pruned_winners.bound_inputs(run.root, cfg, 'logd', 0)
    with pytest.raises(ValueError, match='search views'):
        sweep_selection.search_identity(cfg, 'logd', ['unselected'], None, [])
    with pytest.raises(ValueError, match='donors'):
        sweep_selection.search_identity(cfg, 'logd', ['made_up'], {'order': ['unselected']}, [])
    # A change to a score requires review before an identical choice can reuse the search.
    key = choice['fit_keys'][0]
    measured = sweep.result_file(run.root, 'logd', key)
    raw = json.loads(measured.read_text())
    measured.write_text(json.dumps(dict(raw, heldout_score=.75)))
    assert 'sweep-report' in _hold(run)
    assert _choice(run, step) != choice['review_id']
    assert _hold(run) is None
    assert not search_inputs.resume_hold(run.settings(), 'logd', 'pruned', 0)
    assert choice['selection_id'] in pruned_winners.bound_inputs(run.root, run.settings(), 'logd', 0)

    # The same model names with different settings require a separate search.
    original = Synthetic.search_fits

    def alternate(*args):
        for spec in original(*args):
            yield dict(spec, configuration={'value': 2})

    monkeypatch.setattr(Synthetic, 'search_fits', staticmethod(alternate))
    assert _hold(run)
    _choice(run, step)
    assert _hold(run) is None
    assert 'Changed initial model selection' in search_inputs.resume_hold(run.settings(), 'logd', 'pruned', 0)
    with pytest.raises(ValueError):
        pruned_winners.bound_inputs(run.root, run.settings(), 'logd', 0)
    assert path.read_bytes() == before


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
