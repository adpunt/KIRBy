"""Check the reviewed RoBo6 inventory and output on artificial validation folds."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]
from experiments.papers import audit, ledger, model_sweep as sweep, plan, sweep_inventory as inv, sweep_pairs
from experiments.papers import robo6_fit, robo6_inventory as checks, robo6_models as models
from experiments.papers import robo6_pairs as offers, robo6_sweep as adapter, robo6_views as views


TASK = 'robo6_tabular'


def classifier(kind, name, family, **inputs):
    key, = [key for key, m in models.catalogue().items()
            if (m['kind'], m['name'], m['family']) == (kind, name, family)]
    return dict(id=key, inputs=inputs, device='cpu', seeds=[42])


def view(name, conversion=None):
    return adapter.view_request(name, 'raw', next(iter(views.variants(name))), conversion)


def requests(case):
    return dict(full_defaults=[case], research_models=[], research_views=[], additional_views={})


def evidence(spec, names):
    return dict(split=spec['comparison']['membership'], view=spec['view'], features=len(names),
                feature_names=names, feature_units=['unitless'] * len(names))


def proposed(*, release=False):
    model = classifier('vector', 'rf', 'kirby')
    base, supplied = view('context'), view('mean_100', 'tsfresh_selected_pca42')
    b, d = map(checks.input_id, (base, supplied))
    records, observed, members, additions = {}, {}, [], []
    for i, width in enumerate((2,) if release else (2, 3)):
        member = dict(name='release') if release else dict(name='validation', fold=i, sha256=str(i+1) * 64)
        members.append(member)
        case = checks.case(model, member, 42, 'raw')
        keys = []

        def identify(spec, data):
            key = 'fit__' + models.identity([sweep.SCHEMA, TASK, adapter.VERSION, spec])
            keys.append(key)
            observed[key] = data

        first, alone = [adapter._make_spec(TASK, model, models.resolve(model['id'], model['inputs']),
                        adapter.view_info(x), member, 42, 10800) for x in (base, supplied)]
        original = evidence(first, ['count', 'duration', 'padding'])
        given = evidence(alone, [f'PC{j + 1}' for j in range(width)])
        identify(first, original)
        identify(alone, given)
        if width == 2:
            offer = offers.addition(offers.request(model, base, member, 42), supplied, width)
            additions.append(offer)
            combined = evidence(first, original['feature_names'] + given['feature_names'])
            combined['augmentation'] = dict(original_names=original['feature_names'],
                original_units=original['feature_units'], donor=deepcopy(given),
                selected_indices=[0, 1], intact=True)
            identify(offers.augmented(first, offer), combined)
        cases = {case: dict(incompatible={}, additions={d: [b]} if width == 2 else {})}
        records[models.identity(member)] = checks.declaration(
            TASK, [(base, 3), (supplied, width)], cases, keys, requests(case))
    options = dict(models=[model], views=[base, supplied], splits=members, fit_limit_seconds=10800,
                   augmentations=additions)
    settings = {sweep.STEP: {TASK: options}}
    assert set(sweep.units(TASK, settings)) == observed.keys()
    return settings, dict(folds=records), observed


def publish(tmp_path, settings, record, observed):
    state = ledger.default_settings(tmp_path / 'cache', None)
    content = json.dumps(dict(schema=inv.REQUESTS, tasks={TASK: record})).encode()
    state.update(settings)
    state[inv.PIN] = hashlib.sha256(content).hexdigest()
    root = tmp_path / 'trial'
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(state)), state, pointer=False)
    current.load()
    (root / inv.FILE).write_bytes(content)
    fits = sweep.units(TASK, state)
    for key in observed:
        path = sweep.result_file(root, TASK, key)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(robo6_fit._result(TASK, key, fits[key], .75, 2)))
    return current, state, fits


def test_review_and_report_require_each_fold(tmp_path):
    settings, record, observed = proposed()
    current, state, fits = publish(tmp_path, settings, record, observed)
    coverage, excluded = {}, {}
    assert inv.check(current, state, coverage=coverage, incompatible=excluded) == {TASK: (4, 1)}
    assert coverage == {TASK: ([], [], False)} and not excluded
    assert inv.selection_hold(current.root, state, TASK, fits) is None
    counts = checks.verify_fold_inputs(TASK, record['folds'], fits, observed.__getitem__)
    assert sorted(v['whole_additions'] for v in counts.values()) == [0, 1]
    bad = deepcopy(record)
    bad['folds'].popitem()
    with pytest.raises(ValueError, match='fold declarations'):
        inv.verify_task(TASK, bad, fits)
    bad = deepcopy(record)
    next(iter(bad['folds'].values()))['fit_keys_sha256'] = inv.fit_digest(fits)
    with pytest.raises(ValueError, match='fit keys'):
        inv.verify_task(TASK, bad, fits)
    bad = deepcopy(record)
    entry = next(iter(bad['folds'].values()))
    donor = next(k for k, v in entry['views'].items() if v['narrow'])
    entry['views'][donor]['width'] = 43
    entry['views'][donor]['narrow'] = False
    next(iter(entry['cases'].values()))['additions'] = {}
    with pytest.raises(ValueError, match='width|unexpected'):
        inv.verify_task(TASK, bad, fits)


def test_preview_names_the_folds_and_recognises_the_reviewed_fit_list(tmp_path, capsys):
    settings, record, _ = proposed()
    current, _, _ = publish(tmp_path, settings, record, {})
    ledger.main(['--run', str(current.root), 'sweep-preview', '--details'])
    report = capsys.readouterr().out
    assert 'independent list matched | 4 standalone fits | 1 separate whole addition' in report
    assert 'No independent fit list' not in report
    assert report.count('validation fold 0') == 3 and report.count('validation fold 1') == 2


def test_consistent_keys_alone_do_not_meet_the_addition_requirement():
    settings, record, _ = proposed()
    first = next(iter(record['folds'].values()))
    settings[sweep.STEP][TASK].pop('augmentations')
    fits = sweep.units(TASK, settings)
    first['fit_keys_sha256'] = inv.fit_digest(k for k, s in fits.items() if s['fold'] == 0)
    with pytest.raises(ValueError, match='missing 1 separate whole'):
        inv.verify_task(TASK, record, fits)
    additions = next(iter(first['cases'].values()))['additions']
    donor, = additions
    additions[donor] = None
    pending = {}
    assert inv.verify_task(TASK, record, fits, coverage=pending) == (4, 0)
    assert pending[TASK][0] == [(next(iter(first['cases'])), donor)]
    with pytest.raises(ValueError, match='waiting for starting'):
        inv.verify_task(TASK, record, fits, selection=True)
    additions[donor] = dict(incompatible='Only one input allowed')
    with pytest.raises(ValueError, match='incompatible addition'):
        inv.verify_task(TASK, record, fits)


def test_fixed_classifier_still_needs_its_whole_standalone_input():
    model = classifier('sequence', 'kerr_cnn', 'network_source', encoder_epochs=1,
                       encoder_batch=1, encoder_learning_rate=.001)
    member = dict(name='validation', fold=0, sha256='a'*64)
    raw = view('minmax')
    settings = {sweep.STEP: {'robo6': dict(models=[model], views=[raw], splits=[member],
                                            fit_limit_seconds=10800)}}
    fits = sweep.units('robo6', settings)
    case, donor = checks.case(model, member, 42, 'raw'), checks.input_id(raw)
    reason = 'Kerr needs exactly the magnitude and mask.'
    cases = {case: dict(incompatible={}, additions={donor: dict(incompatible=reason)})}
    record = checks.declaration('robo6', [(raw, 2)], cases, fits, requests(case))
    excluded = {}
    assert inv.verify_task('robo6', record, fits, selection=True, incompatible=excluded) == (1, 0)
    assert excluded['robo6'] == [(case, donor, 'kerr_cnn', 'minmax', reason)]
    with pytest.raises(ValueError, match='standalone fits'):
        inv.verify_task('robo6', record, {})
    cases[case]['additions'][donor]['incompatible'] = '   '
    with pytest.raises(ValueError, match='reason'):
        inv.verify_task('robo6', record, fits)


def simulate(monkeypatch, observed):
    calls = []

    class Inputs:
        def finish(self):
            calls.append('finish')

    def completed(folder, task, spec, *, verification):
        assert folder.parent.name == 'evidence' and isinstance(verification, Inputs)
        key = folder.name
        calls.append(key)
        return robo6_fit._result(task, key, spec, .75, 2), {'features': observed[key]}

    monkeypatch.setattr(robo6_fit, '_InputVerification', Inputs)
    monkeypatch.setattr(robo6_fit, '_completed', completed)
    return calls


@pytest.mark.parametrize('reverse', [False, True])
def test_compare_names_in_both_orders_and_never_mix_folds(tmp_path, monkeypatch, reverse):
    settings, record, observed = proposed()
    current, state, fits = publish(tmp_path, settings, record, observed)
    if reverse:
        fits = dict(reversed(fits.items()))
        monkeypatch.setattr(sweep, 'units', lambda *args: fits)
    calls = simulate(monkeypatch, observed)
    records = sweep.comparison(current.root, TASK, state)
    assert all(item['status'] == 'ok' for item in records)
    assert sorted(item['features_used'] for item in records) == [2, 3, 3, 3, 5]
    assert calls == [*fits, 'finish']
    combined, = sweep_pairs.pairs(fits)
    alone, = [key for key, value in observed.items() if value['features'] == 2]
    step = dict(units={key: {'status': 'ok'} for key in fits})
    lines = list(sweep_pairs.report(TASK, step, records))
    assert any('Added view alone' in line and alone in line for line in lines)
    observed[alone]['feature_names'].reverse()
    records = sweep.comparison(current.root, TASK, state)
    invalid = [r for r in records if r['status'] != 'ok']
    assert {r['unit'] for r in invalid} == {combined, alone}
    assert all('order' in r['error'] and r['heldout_score'] is None for r in invalid)


def test_missing_evidence_and_changes_between_reads(tmp_path, monkeypatch):
    monkeypatch.delenv('KIRBY_ROBO6_DIR', raising=False)
    current, settings, fits = publish(tmp_path, *proposed())
    records = sweep.comparison(current.root, TASK, settings)
    assert all(r['status'] == 'invalid' for r in records)
    _, _, observed = proposed()
    simulate(monkeypatch, observed)
    key = next(iter(fits))
    path = sweep.result_file(current.root, TASK, key)
    changed = dict(json.loads(path.read_text()), heldout_score=.7)
    with pytest.raises(ValueError, match='saved predictions'):
        sweep.validate(changed, TASK, key, settings, root=current.root)
    path.write_text(json.dumps(changed))
    invalid, = [r for r in sweep.comparison(current.root, TASK, settings) if r['status'] != 'ok']
    assert invalid['unit'] == key and 'saved predictions' in invalid['error']

    path.write_text(json.dumps(dict(changed, heldout_score=.75)))
    name = sweep.PREFIX + TASK
    step = current.stage_of(current.row(name), sweep.STEP)
    for item in step['units'].values():
        item.update(status='ok', attempts=1, seconds=2.)

    def audit_results():
        errors = []
        audit._report(current, True, errors)
        return [e for e in errors if e.startswith(name + ' ')]

    assert not audit_results()

    def changed_data(self):
        raise ValueError('release changed')

    monkeypatch.setattr(robo6_fit._InputVerification, 'finish', changed_data)
    records = sweep.comparison(current.root, TASK, settings)
    assert all(r['status'] == 'invalid' and r['heldout_score'] is None for r in records)
    errors = audit_results()
    assert len(errors) == len(fits) and all('release changed' in e for e in errors)
    with pytest.raises(ValueError, match='release changed'):
        audit.checked_result(current, name, sweep.STEP, key, sweep_fits=fits)
    path.unlink()
    after = {r['unit']: r for r in sweep.comparison(current.root, TASK, settings)}
    assert after[key]['status'] == 'missing'


def test_published_test_results_remain_diagnostic(tmp_path, monkeypatch):
    settings, record, observed = proposed(release=True)
    current, state, fits = publish(tmp_path, settings, record, observed)
    simulate(monkeypatch, observed)
    records = sweep.comparison(current.root, TASK, state)
    assert all(r['status'] == 'ok' and 'validation' in r['selection_hold'] for r in records)
    assert 'validation' in inv.selection_hold(current.root, state, TASK, fits)
