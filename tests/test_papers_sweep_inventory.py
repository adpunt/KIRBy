"""The approved list is independent of what happened to reach the sweep."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, model_sweep as sweep, plan, sweep_inventory as inv, worker
from test_papers_model_sweep import Synthetic
from test_papers_sweep_smoke import snapshot


def alone(view, model='a', fold=0, seed=3):
    config = dict(model={'name': model, 'trees': 10}, view={'name': view, 'settings': {}},
                  view_id=view, view_inputs={}, view_seed=6)
    return dict(model=model, view=view, configuration=config, seed=seed,
                split='grouped', fold=fold, preprocessing='training', source='example',
                lower_is_better=False, metric='accuracy', fit_limit_seconds=12,
                comparison=dict(input_kind='per_series', source_only=False,
                                membership=dict(fold=fold, sha256=str(fold))))


def augment(base, donor):
    new = deepcopy(base)
    source = alone(donor)['configuration']
    request = dict(id=source['view_id'], inputs=source['view_inputs'], seed=source['view_seed'])
    new['configuration']['augmentation'] = dict(
        donors=[dict(view=source['view'], request=request, shared=[])],
        admission=dict(method='all', augmentation_budget=2))
    new['comparison'].update(unaugmented_sha256=inv._digest(base), augmentation='kirby_c21_admission_1')
    return new


def options():
    fits = []
    views = {inv.view_id(alone(name)): dict(name=name, width=width, narrow=width in (1, 2))
             for name, width in [('base', 7), ('first', 1), ('second', 2)]}
    cases = {}
    for model in ('a', 'b'):
        for fold in (0, 1):
            base = alone('base', model, fold)
            fits.append(base)
            cases[inv.case_id(base)] = dict(incompatible={}, additions={
                inv.view_id(alone(name)): [inv.view_id(base)] for name in ('first', 'second')})
            for donor in ('first', 'second'):
                fits.append(alone(donor, model, fold))
                fits.append(augment(base, donor))
    return fits, dict(views=views, cases=cases)


def keys(fits):
    return {'fit__' + inv._digest(spec): spec for spec in fits}


@pytest.mark.parametrize('fault,reason', [
    ('whole_case', 'standalone'), ('both', 'standalone'), ('alone', 'standalone'),
    ('source_only', 'standalone'), ('one_fold', 'whole additions'), ('one_model', 'whole additions'),
    ('bundled', 'whole additions'), ('clipped', 'whole additions'), ('partial', 'whole additions'),
    ('different_seed', 'whole additions'), ('shared', 'whole additions'),
    ('self', 'starting views'), ('repeated', 'starting views'), ('missing_role', 'both roles'),
    ('width_one', 'Both roles'), ('width_two', 'Both roles'), ('extra_seed', 'unexpected'),
    ('changed_membership', 'exact starting fit'), ('changed_model', 'exact starting fit'),
    ('changed_preprocessing', 'exact starting fit'), ('changed_seed', 'exact starting fit'),
    ('extra_setting', 'fit keys differ'), ('wrong_case', 'standalone'),
])
def test_missing_and_mismatched_inputs_even_when_the_plan_matches_itself(fault, reason):
    fits, review = options()
    first = inv.view_id(alone('first'))
    second = inv.view_id(alone('second'))
    original = inv.fit_digest(keys(fits))
    addition = fits[4]['configuration']['augmentation']
    choices = next(iter(review['cases'].values()))
    if fault == 'whole_case':
        fits = fits[5:]
    elif fault == 'both':
        # A comparison of existing pairs sees nothing wrong when both fits disappear.
        fits = fits[:3] + fits[5:]
    elif fault == 'alone':
        del fits[3]
    elif fault == 'source_only':
        fits[3]['comparison']['source_only'] = True
    elif fault == 'one_fold':
        del fits[9]
    elif fault == 'one_model':
        del fits[14]
    elif fault == 'bundled':
        addition['donors'].extend(fits[2]['configuration']['augmentation']['donors'])
    elif fault == 'clipped':
        addition['admission']['augmentation_budget'] = 1
    elif fault == 'partial':
        addition['admission']['method'] = 'capped'
    elif fault == 'different_seed':
        addition['donors'][0]['request']['seed'] += 1
    elif fault == 'shared':
        addition['donors'][0]['shared'] = [0]
    elif fault == 'self':
        choices['additions'][first] = [first]
    elif fault == 'repeated':
        choices['additions'][first] *= 2
    elif fault == 'missing_role':
        review['views'][inv.view_id(alone('base'))]['narrow'] = None
    elif fault == 'width_one':
        review['views'][first]['narrow'] = False
    elif fault == 'width_two':
        review['views'][second]['narrow'] = False
    elif fault == 'extra_seed':
        fits.append(alone('base', seed=19))
    elif fault == 'changed_membership':
        fits[4]['comparison']['membership']['sha256'] = 'other'
    elif fault == 'changed_model':
        fits[4]['configuration']['model']['trees'] += 1
    elif fault == 'changed_preprocessing':
        fits[4]['preprocessing'] = 'other'
    elif fault == 'changed_seed':
        fits[4]['seed'] += 1
    elif fault == 'extra_setting':
        fits[3]['source'] = 'alternative'
    else:
        review['cases'][inv.case_id(alone('base', seed=7))] = choices
    planned = keys(fits)
    review['fit_keys_sha256'] = original if fault == 'extra_setting' else inv.fit_digest(planned)
    with pytest.raises(ValueError, match=reason):
        inv.verify_task('example', review, planned)


def test_one_starting_fit_for_two_whole_additions_and_an_explicit_incompatibility():
    fits, review = options()
    item = next(iter(review['cases'].values()))
    first = inv.view_id(alone('first'))
    item['incompatible'][first] = 'Model needs more than one feature'
    del item['additions'][first]
    planned = keys(fits[:1] + fits[3:])
    review['fit_keys_sha256'] = inv.fit_digest(planned)
    assert inv.verify_task('example', review, planned) == (11, 7)
    item['incompatible'][first] = ''
    with pytest.raises(ValueError, match='incompatible'):
        inv.verify_task('example', review, planned)


def prepare(root, monkeypatch, *, tasks=('example',), reviewed=True):
    monkeypatch.setattr(sweep, 'ADAPTERS', dict.fromkeys(tasks, Synthetic))
    monkeypatch.setattr(inv, 'TASKS', frozenset(tasks))
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', root.parent / 'pointer')
    st = ledger.default_settings(root / 'cache', None)
    st['open'] = {k: False for k in st['open']}
    st['open'][sweep.STEP] = reviewed
    reviews = {}
    for name in tasks:
        fits, record = options()
        st[sweep.STEP][name] = dict(fits=fits)
        record['fit_keys_sha256'] = inv.fit_digest(sweep.units(name, st))
        reviews[name] = record
    report = json.dumps(dict(schema=inv.SCHEMA, tasks=reviews)).encode()
    if reviewed:
        st[inv.PIN] = hashlib.sha256(report).hexdigest()
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(st)), st, pointer=False)
    current.load()
    current.settings()
    path = root / inv.FILE
    path.write_bytes(report)
    return current, path


def example(current):
    name = sweep.PREFIX + 'example'
    row = current.row(name)
    step = current.stage_of(row, sweep.STEP)
    return row, step, next(iter(step['units']))


def test_preview_checks_independent_inventory_without_approving_it(monkeypatch, tmp_path, capsys):
    current, path = prepare(tmp_path / 'closed', monkeypatch, reviewed=False)
    root = current.root
    before = snapshot(root)
    ledger.main(['--run', str(root), 'sweep-preview', '--inventory', str(path)])
    out = capsys.readouterr().out
    assert '12 standalone fits | 8 separate whole additions | planned fits only' in out
    assert 'CPU fits if open 0' in out and 'Waiting for the independent list' in out
    assert snapshot(root) == before
    data = json.loads(path.read_bytes())
    data['tasks']['example']['fit_keys_sha256'] = '0' * 64
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match='fit keys differ'):
        ledger.main(['--run', str(root), 'sweep-preview', '--inventory', str(path)])


def test_open_switch_and_an_identical_report_cannot_replace_review(monkeypatch, tmp_path):
    current, _ = prepare(tmp_path / 'closed', monkeypatch, reviewed=False)
    st = current.settings()
    st['open'][sweep.STEP] = True
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(st))
    row, step, key = example(current)
    assert not current.runnable_units(row, step, 64, key)
    with pytest.raises(ValueError, match='independent list'):
        worker.command_for('sweep:example', row, sweep.STEP, key, current.root)


def test_worker_rechecks_all_tasks_after_claim_and_allows_readback(monkeypatch, tmp_path):
    current, path = prepare(tmp_path / 'open', monkeypatch, tasks=('example', 'other'))
    row, step, key = example(current)
    args = ('sweep:example', row, sweep.STEP, key, current.root)
    assert current.runnable_units(row, step, 64, key) == [key]
    assert worker.command_for(*args)[0][2] == str(Synthetic.SCRIPT)
    data = json.loads(path.read_bytes())
    del data['tasks']['other']
    path.write_text(json.dumps(data))
    assert not current.runnable_units(row, step, 64, key)
    with pytest.raises(ValueError, match='changed since review'):
        worker.command_for(*args)
    worker.command_for(*args, verify_only=True)
    st = current.settings()
    st[inv.PIN] = hashlib.sha256(path.read_bytes()).hexdigest()
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(st))
    assert not current.runnable_units(row, step, 64, key)
    with pytest.raises(ValueError, match='every new prediction task'):
        worker.command_for(*args)


def test_lsst_registered_fit_and_unmodified_archive_keys():
    from experiments.lsst.test_augment import _paired
    from test_papers_lsst_sweep import options as archive

    old = {sweep.STEP: {'lsst': archive()}}
    assert not inv.required(old)
    assert len(sweep.units('lsst', old)) == 1
    # Use the wider known diagnostic pair to test explicit inclusion above width two.
    # This is not a width choice for the dataset.
    task = 'lsst'
    private = _paired(task, 'raw', 'excursions', 'all')
    private['views'].extend(private['augmentation_tests'][0]['donors'])
    st = {sweep.STEP: {task: private}}
    assert inv.required(st) == {task}
    fits = sweep.units(task, st)
    base, extra, donor = fits.values()
    assert extra['comparison']['augmentation'] == 'kirby_c21_admission_1'
    assert (base['view'], donor['view']) == ('raw', 'excursions')
    raw, added = inv.view_id(base), inv.view_id(donor)
    record = dict(views={raw: dict(name='raw', width=6, narrow=False),
                         added: dict(name='excursions', width=18, narrow=True)},
                  cases={inv.case_id(base): dict(incompatible={}, additions={added: [raw]})},
                  fit_keys_sha256=inv.fit_digest(fits))
    assert inv.verify_task(task, record, fits) == (2, 1)
    private['views'].pop()
    with pytest.raises(ValueError, match='standalone.*excursions'):
        inv.verify_task(task, record, sweep.units(task, st))
    record['views'][added]['width'] = 2
    with pytest.raises(ValueError, match='width of excursions'):
        inv.verify_task(task, record, fits)


@pytest.mark.parametrize('task', ['ucr_crop', 'robo6'])
def test_width_one_cannot_be_declared_wide_to_allow_a_standalone_only_sweep(task):
    from test_papers_crop_sweep import fixtures
    from test_papers_robo6_sweep import options as robo6_options

    opt = dict(fits=[fixtures()['direct'][1]]) if task == 'ucr_crop' else robo6_options(task)
    st = {sweep.STEP: {task: opt}}
    assert inv.required(st) == {task}
    fits = sweep.units(task, st)
    spec, = fits.values()
    view = inv.view_id(spec)
    record = dict(views={view: dict(name=spec['view'], width=3, narrow=False)},
                  cases={inv.case_id(spec): dict(incompatible={}, additions={})},
                  fit_keys_sha256=inv.fit_digest(fits))
    with pytest.raises(ValueError, match='name and width'):
        inv.verify_task(task, record, fits)
    record['views'][view].update(width=1, narrow=True)
    with pytest.raises(ValueError, match='intended additions'):
        inv.verify_task(task, record, fits)


def test_crop_addition_matches_the_registered_standalone_view_without_changing_its_key():
    from test_papers_crop_sweep import QUANT, request

    task = 'ucr_crop'
    raw = request('quant', QUANT)
    normal = request('quant', QUANT, 'z_normalized', dict(ddof=0, constant='zero'))
    settings = {sweep.STEP: {task: dict(fits=[raw, normal])}}
    fits = sweep.units(task, settings)
    before = deepcopy(fits)
    by_name = {s['view']: s for s in fits.values()}
    base, added = by_name['raw'], by_name['z_normalized']
    spec = deepcopy(base)
    spec['comparison'].update(unaugmented_sha256=inv._digest(base),
                              augmentation='kirby_c21_admission_1')
    donor = dict(view=dict(name='z_normalized', settings=deepcopy(added['configuration']['view'])),
                 request=dict(id=None, inputs=None, seed=added['view_seed']), shared=[])
    spec['configuration']['augmentation'] = dict(
        donors=[donor], admission=dict(method='all', augmentation_budget=1))
    standalone = inv.view_id(added)
    views = {standalone: dict(name='z_normalized', width=1, narrow=True)}
    assert inv._addition(spec, views) == standalone
    assert fits == before == sweep.units(task, settings)
    for change in ('name', 'settings', 'id', 'inputs', 'seed', 'shared', 'extra', 'task'):
        other = deepcopy(spec)
        item, = other['configuration']['augmentation']['donors']
        if change == 'name':
            item['view']['name'] = 'raw'
        elif change == 'settings':
            item['view']['settings']['ddof'] = 1
        elif change == 'seed':
            item['request']['seed'] += 1
        elif change in ('id', 'inputs'):
            item['request'][change] = 'different'
        elif change == 'shared':
            item['shared'] = [0]
        elif change == 'extra':
            item['view']['extra'] = 2
        else:
            other['task'] = 'lsst'
        assert inv._addition(other, views) is None


def _crop_trajectory(task, model):
    from experiments.papers import crop_classifiers, crop_difftw
    from test_papers_crop_sweep import QUANT, request
    if model == 'quant':
        params = QUANT
    elif model == 'knn1_difftw':
        params = next(crop_difftw.candidates())[1]
    else:
        params = next(p for name, p in crop_classifiers.candidates('sequence') if name == model)
    fit = request(model, params, split='unique_sequence')
    opts = {sweep.STEP: {task: {'fits': [fit]}}}
    fits = sweep.units(task, opts)
    spec, = fits.values()
    case, view = inv.case_id(spec), inv.view_id(spec)
    reason = f'{model} accepts only one trajectory.'
    record = dict(views={view: dict(name='raw', width=1, narrow=True)},
                  cases={case: dict(incompatible={}, additions={view: {'incompatible': reason}})},
                  requested=dict(full_defaults=[case], research_models=[], research_views=[],
                                 additional_views={}), fit_keys_sha256=inv.fit_digest(fits))
    return fits, opts, record, case, view, reason


@pytest.mark.parametrize('model', ['knn1_difftw', 'boss_classifier', 'cboss_classifier', 'weasel_classifier'])
def test_crop_one_trajectory_still_requires_standalone(model):
    task = 'ucr_crop'
    fits, opts, record, case, view, reason = _crop_trajectory(task, model)
    before = deepcopy(record)
    incompatible, coverage = {}, {}
    assert inv.verify_task(task, record, fits, selection=True, coverage=coverage,
                           incompatible=incompatible) == (1, 0)
    assert coverage == {task: ([], [], False)}
    assert incompatible == {task: [(case, view, model, 'raw', reason)]}
    assert record == before and sweep.units(task, opts) == fits
    with pytest.raises(ValueError, match='standalone'):
        inv.verify_task(task, record, {}, selection=True)
    for wrong in ({'incompatible': ''}, {'incompatible': 1}, {'incompatible': '   '},
                  {'incompatible': reason, 'base': 'raw'}, {'reason': reason}, []):
        record['cases'][case]['additions'][view] = wrong
        with pytest.raises(ValueError):
            inv.verify_task(task, record, fits, selection=True)
    record['cases'][case]['additions'][view] = None
    with pytest.raises(ValueError, match='waiting for starting views'):
        inv.verify_task(task, record, fits, selection=True)
    del record['cases'][case]['additions'][view]
    with pytest.raises(ValueError, match='every requested narrow view'):
        inv.verify_task(task, record, fits, selection=True)


def test_a_compatible_model_cannot_claim_a_single_trajectory_exception():
    fits, _, record, _, _, _ = _crop_trajectory('ucr_crop', 'quant')
    with pytest.raises(ValueError, match='quant can accept more than one trajectory'):
        inv.verify_task('ucr_crop', record, fits)
    for other in ('ucr_crop_tabular', 'lsst', 'robo6'):
        with pytest.raises(ValueError, match='incompatible addition'):
            inv.verify_task(other, record, fits)


def test_disclose_incompatible_addition_without_changing_ledger(tmp_path, capsys, monkeypatch):
    task = 'ucr_crop'
    _, opts, record, case, view, reason = _crop_trajectory(task, 'boss_classifier')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    state = ledger.default_settings(tmp_path / 'cache', None)
    state.update(opts)
    root = tmp_path / 'trial'
    path = tmp_path / 'request.json'
    path.write_text(json.dumps(dict(schema=inv.REQUESTS, tasks={task: record})))
    ledger.PapersLedger(root).init(dict(plan.sweep_rows(state)), state, pointer=False)
    capsys.readouterr()
    before = snapshot(root)
    ledger.main(['--run', str(root), 'sweep-preview', '--inventory', str(path), '--details'])
    out = capsys.readouterr().out
    assert '1 standalone fits | 0 separate whole additions' in out
    assert 'incompatible additions 1' in out
    assert all(word in out for word in (case, view, reason))
    assert before == snapshot(root)
