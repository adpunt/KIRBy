"""Keep available inputs separate from the comparisons approved for this sweep."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from experiments.papers import (augmentation, ledger, model_sweep as sweep, plan, sweep_selection,
                                 sweep_inventory as inv, worker)
from test_papers_model_sweep import Synthetic, result
from test_papers_sweep_inventory import alone, example, keys, options, snapshot


BASE, FIRST, SECOND = (inv.view_id(alone(v)) for v in ('base', 'first', 'second'))
DEFAULTS, RESEARCH = ([inv.case_id(alone('base', model, fold)) for fold in (0, 1)]
                      for model in ('a', 'b'))


def request(*, subset=None, pending=False, extra=None):
    fits, record = options()
    extra = extra or {}
    record['requested'] = dict(full_defaults=list(DEFAULTS), research_models=list(RESEARCH),
                               research_views=subset, additional_views=extra)
    for case in RESEARCH:
        item = record['cases'][case]
        chosen = (subset or []) + extra.get(case, [])
        item['additions'] = {k: [BASE] for k in (FIRST, SECOND) if k in chosen}
    if pending:
        for case in DEFAULTS:
            record['cases'][case]['additions'] = {FIRST: None, SECOND: None}
    selected = []
    for spec in fits:
        case = inv.case_id(spec)
        if 'augmentation' in spec['configuration']:
            donor = inv._addition(spec, record['views'])
            if not record['cases'][case]['additions'].get(donor):
                continue
        elif case in RESEARCH and inv.view_id(spec) not in (subset or []) + extra.get(case, []):
            continue
        selected.append(spec)
    record['fit_keys_sha256'] = inv.fit_digest(keys(selected))
    return selected, record


def test_defaults_then_each_pair_then_research_with_unchanged_fit_keys():
    initial, first = request(pending=True)
    pairs, added = request()
    reduced, subset = request(subset=[BASE])
    extended, final = request(subset=[BASE], extra={k: [FIRST] for k in RESEARCH})
    assert keys(initial).keys() < keys(pairs).keys() < keys(reduced).keys() < keys(extended).keys()
    for fits, record, expected, outstanding, available, waiting in [
            (initial, first, (6, 0), 4, 6, True),
            (pairs, added, (6, 4), 0, 6, True),
            (reduced, subset, (8, 4), 0, 4, False),
            (extended, final, (10, 6), 0, 2, False)]:
        saved = deepcopy((fits, record))
        coverage = {}
        assert inv.verify_task('example', record, keys(fits), coverage=coverage) == expected
        pending, optional, held = coverage['example']
        assert (len(pending), len(optional), held) == (outstanding, available, waiting)
        assert all(not case['incompatible'] for case in record['cases'].values())
        assert saved == (fits, record)
        if held or outstanding:
            with pytest.raises(ValueError, match='Keep hybrid searches closed'):
                inv.verify_task('example', record, keys(fits), selection=True)
        else:
            assert inv.verify_task('example', record, keys(fits), selection=True) == expected


@pytest.mark.parametrize('fault,reason', [
    ('omitted_default', 'standalone'), ('omitted_research', 'standalone'),
    ('omitted_pair', 'whole additions'), ('unexpected', 'unexpected'), ('duplicate', 'research views'),
    ('outside', 'research views'), ('empty', 'research views'), ('missing_case', 'each model'),
    ('overlap', 'each model'), ('unrequested_base', 'starting views'), ('too_early', 'after the common'),
    ('extra_default', 'additional views'), ('repeat_extra', 'additional views'),
    ('silent_skip', 'intended additions'), ('base_only', 'intended additions'),
    ('early_addition', 'unexpected'), ('unknown', 'requested fits'),
])
def test_requested_coverage_is_independent_of_planned_keys(fault, reason):
    fits, record = request(subset=[BASE])
    asked = record['requested']
    if fault == 'omitted_default':
        fits.pop(1)
    elif fault == 'omitted_research':
        fits.pop()
    elif fault == 'omitted_pair':
        fits.pop(2)
    elif fault == 'unexpected':
        fits.append(alone('first', 'b'))
    elif fault == 'duplicate':
        asked['research_views'].append(BASE)
    elif fault == 'outside':
        asked['research_views'].append('invented')
    elif fault == 'empty':
        asked['research_views'] = []
    elif fault == 'missing_case':
        asked['research_models'].pop()
    elif fault == 'overlap':
        asked['research_models'].append(DEFAULTS[0])
    elif fault == 'unrequested_base':
        record['cases'][DEFAULTS[0]]['additions'][FIRST] = ['missing']
    elif fault == 'too_early':
        asked.update(research_views=None, additional_views={RESEARCH[0]: [FIRST]})
    elif fault == 'extra_default':
        asked['additional_views'][DEFAULTS[0]] = [FIRST]
    elif fault == 'repeat_extra':
        asked['additional_views'][RESEARCH[0]] = [BASE]
    elif fault == 'silent_skip':
        del record['cases'][DEFAULTS[0]]['additions'][SECOND]
    elif fault == 'base_only':
        asked['research_views'].append(SECOND)
    elif fault == 'early_addition':
        record['cases'][DEFAULTS[1]]['additions'][FIRST] = None
    elif fault == 'unknown':
        asked['use_test_scores'] = True
    planned = keys(fits)
    record['fit_keys_sha256'] = inv.fit_digest(planned)
    with pytest.raises(ValueError, match=reason):
        inv.verify_task('example', record, planned)


def test_compatible_pair_outside_subset_still_needed_if_chosen_for_a_hybrid():
    specs, record = request(subset=[BASE])
    fits = keys(specs)
    selected = [k for k, s in fits.items() if s['view'] in ('base', 'first')
                and 'augmentation' not in s['configuration']]
    with pytest.raises(ValueError, match='compatible fit for b on first'):
        inv.check_selected_pairs('example', record, fits, selected, ['a', 'b'], ['base', 'first'])
    # The independent record explicitly excludes this pairing for both splits.
    for case in RESEARCH:
        record['cases'][case]['incompatible'][FIRST] = 'Model requires two trajectories'
    assert inv.verify_task('example', record, fits) == (8, 4)
    inv.check_selected_pairs('example', record, fits, selected, ['a', 'b'], ['base', 'first'])


def initial(root, monkeypatch, *, pending=False, subset=None):
    monkeypatch.setattr(sweep, 'ADAPTERS', {'example': Synthetic})
    monkeypatch.setattr(inv, 'TASKS', frozenset({'example'}))
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', root.parent / 'pointer')
    st = ledger.default_settings(root / 'cache', None)
    st['open'] = {key: key == sweep.STEP for key in st['open']}
    specs, record = request(pending=pending, subset=subset)
    st[sweep.STEP]['example'] = dict(fits=specs)
    record['fit_keys_sha256'] = inv.fit_digest(sweep.units('example', st))
    content = json.dumps(dict(schema=inv.REQUESTS, tasks={'example': record})).encode()
    st[inv.PIN] = hashlib.sha256(content).hexdigest()
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(st)), st, pointer=False)
    current.load()
    current.settings()
    (root / inv.FILE).write_bytes(content)
    return current


def test_opening_defaults_preserves_other_roles_and_cannot_approve_a_hybrid(tmp_path, monkeypatch, capsys):
    current = initial(tmp_path / 'defaults', monkeypatch, pending=True)
    root = current.root
    row, step, key = example(current)
    before = snapshot(root)
    ledger.main(['--run', str(root), 'sweep-preview', '--details'])
    out = capsys.readouterr().out
    assert '6 standalone fits | 0 separate whole additions' in out
    assert 'additions waiting for a starting view 4' in out
    assert 'compatible standalone fits outside this request 6' in out
    assert 'waiting for the common research views' in out
    assert 'CPU fits if open 6' in out
    assert out.count(' | available later | ') == 6
    assert out.count(' | starting view needed | ') == 4
    assert current.runnable_units(row, step, 64, key) == [key]
    assert worker.command_for('sweep:example', row, sweep.STEP, key, root)[0][2] == str(Synthetic.SCRIPT)
    assert snapshot(root) == before

    for k, spec in sweep.units('example', current.settings()).items():
        path = sweep.result_file(root, 'example', k)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(result(k, spec)))
        step['units'][k]['status'] = 'ok'
    step['status'] = 'done'
    current.path.write_text(json.dumps(current.state))
    before = snapshot(root)
    ledger.main(['--run', str(root), 'sweep-report', 'example', '--needs'])
    report = capsys.readouterr().out
    assert '6 verified' in report and '4 separate additions' in report
    assert 'research views' in report and 'Keep hybrid searches closed' in report
    ledger.main(['--run', str(root), 'sweep-report', 'example'])
    out, err = capsys.readouterr()
    assert 'Keep hybrid searches closed' in err
    assert all(json.loads(row)['review_id'] is None for row in out.splitlines())
    assert 'separate additions' in sweep.selection_hold(current, 'example', current.settings())
    with pytest.raises(SystemExit, match='Keep hybrid searches closed'):
        ledger.main(['--run', str(root), 'sweep-report', 'example', '--selection'])
    assert snapshot(root) == before


def test_selection_rechecks_the_pinned_inventory_and_every_split(tmp_path, monkeypatch):
    current = initial(tmp_path / 'approved', monkeypatch, subset=[BASE])
    root = current.root
    settings = current.settings()
    _, step, _ = example(current)
    fits = sweep.units('example', settings)
    for key, spec in fits.items():
        path = sweep.result_file(root, 'example', key)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(result(key, spec)))
        step['units'][key]['status'] = 'ok'
    step['status'] = 'done'
    current.path.write_text(json.dumps(current.state))
    records = sweep.comparison(root, 'example', settings)
    monkeypatch.setattr(plan, '_registered_models', lambda _: ['a', 'b'])
    monkeypatch.setattr(augmentation, 'views_for', lambda _: {'general': ['base']})
    monkeypatch.setattr('kirby.registry.require', lambda _: SimpleNamespace(
        metric='accuracy', lower_is_better=False))
    chosen = [s for s in fits.values() if s['view'] == 'base' and 'augmentation' not in s['configuration']]
    monkeypatch.setattr(Synthetic, 'search_fits', staticmethod(lambda *args: chosen), raising=False)
    setting = settings[sweep.STEP]['example']
    before = snapshot(root)
    setting['selection'] = sweep_selection.proposal('example', step, records, settings, root=root)
    assert len(setting['selection']['fit_keys']) == 4
    assert not sweep.selection_hold(current, 'example', settings)
    omitted = chosen.pop()
    assert 'compatible fit' in sweep.selection_hold(current, 'example', settings)
    chosen.append(omitted)
    assert not sweep.selection_hold(current, 'example', settings)
    assert snapshot(root) == before
    path = root / inv.FILE
    path.write_bytes(path.read_bytes() + b'\n')
    assert 'changed since review' in sweep.selection_hold(current, 'example', settings)


def test_old_file_cannot_silently_use_a_smaller_request(tmp_path, monkeypatch):
    current = initial(tmp_path / 'archive', monkeypatch, pending=True)
    path = current.root / inv.FILE
    content = json.loads(path.read_bytes())
    content['schema'] = inv.SCHEMA
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=inv.REQUESTS):
        inv.check(current, current.settings(), candidate=path)


@pytest.mark.parametrize('task', ['ucr_crop', 'robo6'])
def test_real_one_trajectory_standalone_can_be_checked_before_choosing_a_starting_view(task):
    from test_papers_crop_sweep import fixtures
    from test_papers_robo6_sweep import options as robo6

    opt = dict(fits=[fixtures()['direct'][1]]) if task == 'ucr_crop' else robo6(task)
    st = {sweep.STEP: {task: opt}}
    fits = sweep.units(task, st)
    spec, = fits.values()
    case, view = inv.case_id(spec), inv.view_id(spec)
    record = dict(views={view: dict(name=spec['view'], width=1, narrow=True)},
                  cases={case: dict(incompatible={}, additions={view: None})},
                  requested=dict(full_defaults=[case], research_models=[], research_views=[],
                                 additional_views={}), fit_keys_sha256=inv.fit_digest(fits))
    assert inv.verify_task(task, record, fits) == (1, 0)
    with pytest.raises(ValueError, match='starting views for 1 separate'):
        inv.verify_task(task, record, fits, selection=True)
    record['cases'][case]['additions'][view] = [view]
    with pytest.raises(ValueError, match='starting views'):
        inv.verify_task(task, record, fits)


def test_real_lsst_addition_keeps_the_two_standalone_keys():
    from experiments.lsst.test_augment import _paired

    # Same artificial request as the earlier LSST test. No width choice or real data.
    task = 'lsst'
    opt = _paired(task, 'raw', 'excursions', 'all')
    opt['views'].extend(opt['augmentation_tests'][0]['donors'])
    paired = sweep.units(task, {sweep.STEP: {task: opt}})
    del opt['augmentation_tests']
    initial = sweep.units(task, {sweep.STEP: {task: opt}})
    assert initial.keys() < paired.keys()
    base, donor = initial.values()
    case = inv.case_id(base)
    raw, added = inv.view_id(base), inv.view_id(donor)
    record = dict(views={raw: dict(name='raw', width=6, narrow=False),
                         added: dict(name='excursions', width=18, narrow=True)},
                  cases={case: dict(incompatible={}, additions={added: None})},
                  requested=dict(full_defaults=[case], research_models=[], research_views=[],
                                 additional_views={}), fit_keys_sha256=inv.fit_digest(initial))
    assert inv.verify_task(task, record, initial) == (2, 0)
    record['fit_keys_sha256'] = inv.fit_digest(paired)
    with pytest.raises(ValueError, match='unexpected.*addition'):
        inv.verify_task(task, record, paired)
    record['cases'][case]['additions'][added] = [raw]
    assert inv.verify_task(task, record, paired, selection=True) == (2, 1)


@pytest.mark.parametrize('change', ['clipped', 'grouped', 'ranking', 'self', 'unknown', 'other_setting'])
def test_no_unrequested_additions_with_a_matching_digest(change):
    specs, record = request(pending=True)
    extra = options()[0][2]
    cfg = extra['configuration']['augmentation']
    if change == 'clipped':
        cfg['admission']['augmentation_budget'] = 0
    elif change == 'grouped':
        cfg['donors'].extend(options()[0][4]['configuration']['augmentation']['donors'])
    elif change == 'ranking':
        cfg['admission']['method'] = 'capped'
    elif change in ('self', 'unknown'):
        cfg['donors'][0]['view']['name'] = 'base' if change == 'self' else 'unknown'
    elif change == 'other_setting':
        cfg['donors'][0]['request']['id'] = 'different'
    fits = keys(specs + [extra])
    record['fit_keys_sha256'] = inv.fit_digest(fits)
    with pytest.raises(ValueError, match='unexpected additional fit'):
        inv.verify_task('example', record, fits)


def test_grouped_comparison_does_not_satisfy_any_individual_role():
    specs, record = request(pending=True, subset=[BASE])
    extra = options()[0][2]
    cfg = extra['configuration']['augmentation']
    cfg['donors'].extend(options()[0][4]['configuration']['augmentation']['donors'])
    cfg['admission']['augmentation_budget'] = 3
    fits = keys(specs + [extra])
    record['fit_keys_sha256'] = inv.fit_digest(fits)
    record['requested']['other_additions'] = list(keys([extra]))
    assert inv.verify_task('example', record, fits) == (8, 0)
    with pytest.raises(ValueError, match='4 separate additions'):
        inv.verify_task('example', record, fits, selection=True)
    record['cases'][DEFAULTS[0]]['additions'][FIRST] = [BASE]
    with pytest.raises(ValueError, match='missing 1 separate whole'):
        inv.verify_task('example', record, fits)
