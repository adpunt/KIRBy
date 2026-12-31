"""Check saved Crop comparisons in a closed ledger, with no model training."""
import hashlib
import json

import numpy as np
import pytest

from test_papers_crop_inventory import DIRECT, direct
from test_papers_sweep_smoke import snapshot
from experiments.papers import audit, crop_data, crop_fit, crop_inventory, crop_sweep, ledger, plan
from experiments.papers import model_sweep as sweep, sweep_inventory as inv, sweep_pairs


def publish(root, key, spec, data, fault=None):
    train, test = crop_data.indices(data, spec['split'], spec['configuration']['partition'])
    _, _, scaling = crop_fit._prepare(spec, data, train, test)
    path = sweep.result_file(root, DIRECT, key)
    path.parent.mkdir(exist_ok=True, parents=True)

    def names_for(name, count):
        return [f'{name}_{i}' for i in range(count)]

    def values(names):
        # Keep each trajectory identical when the same input appears in another fit.
        a = np.stack([data.X[..., 0] + sum(name.encode()) for name in names], axis=2)
        return crop_fit.input_digests(a[train], a[test])

    names = names_for(spec['view'], inv._width(DIRECT, spec))
    view = {}
    extra = spec['configuration'].get('augmentation')
    if extra:
        name = extra['donors'][0]['view']['name']
        n = extra['admission']['augmentation_budget']
        added = names_for(name, n)
        first, last = values(names), values(added)
        info = dict(name=name, method='all', width=n, starting_width=len(names),
                    selected_indices=list(range(n)), names=added)
        for part in ('training', 'heldout'):
            info[part] = dict(starting=first[part], added=last[part])
        if fault in ('starting', 'added'):
            info['training'][fault] = 'a' * 64
        if fault == 'validation':
            info['heldout']['starting'] = 'b' * 64
        if fault == 'first_names':
            names[0] = 'other'
        if fault == 'added_names':
            added.reverse()
        if fault == 'subset':
            info['selected_indices'] = [0]
        view['augmentation'] = info
        names = names + added
    if fault == 'width':
        names.append('other')
    if fault != 'missing_inputs':
        view['input_sha256'] = values(names)
    arrays = dict(train_ids=data.ids[train], test_ids=data.ids[test],
                  y_true=data.y[test], y_pred=data.y[test], feature_names=np.asarray(names))
    script = hashlib.sha256(crop_sweep.ADAPTERS[DIRECT].SCRIPT.read_bytes()).hexdigest()
    runtime = dict(files={'experiments.papers.crop_fit': dict(sha256=script)})
    meta = dict(spec=spec, model=dict(fit_seconds=1., predict_seconds=.5), view=view, runtime=runtime,
                train_shape=[len(train), 46, len(names)], test_shape=[len(test), 46, len(names)],
                preprocessing=scaling, adapter=crop_sweep.ADAPTERS[DIRECT].VERSION,
                rep_factories_id=crop_fit.view_identity(spec), classes=list(range(1, 25)),
                correct=len(test), repeats_in_training=0, prepare_seconds=.5, extraction_seconds=1.,
                evidence_sha256=crop_fit.evidence_digests(arrays))
    if fault == 'checksum':
        arrays['y_pred'] = np.roll(arrays['y_pred'], 1)
    if fault == 'script':
        runtime['files']['experiments.papers.crop_fit']['sha256'] = 'f' * 64
    np.savez(path.with_suffix('.npz'), **arrays, metadata=json.dumps(meta))
    result = dict(result_schema=sweep.SCHEMA, result_status='ok', spec=spec, task=DIRECT,
                  unit=key, heldout_score=1., seconds=3.)
    path.write_text(json.dumps(result))
    return result


@pytest.fixture
def prepared(tmp_path, monkeypatch, request):
    root = tmp_path / 'review'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    proposed = direct()
    training_only = getattr(request, 'param', None) == 'training'
    if training_only:
        for case in proposed['cases'].values():
            case.update(split=crop_data.TRAIN_SPLIT, fit_limit_seconds=10800)
    options, record = crop_inventory.build(DIRECT, **proposed)
    data = json.dumps(dict(schema=inv.REQUESTS, tasks={DIRECT: record})).encode()
    st = ledger.default_settings(root / 'cache', None)
    st[sweep.STEP] = {DIRECT: options}
    st[inv.PIN] = hashlib.sha256(data).hexdigest()
    assert not any(st['open'].values())
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(st)), st, pointer=False)
    current.load()
    current.settings()
    (root / inv.FILE).write_bytes(data)
    step = current.stage_of(current.row(sweep.PREFIX + DIRECT), sweep.STEP)
    ids = np.arange(120)
    y = ids % 24
    x = np.random.default_rng(17).normal(size=(len(ids), 46, 1))
    samples = crop_data.Crop(x.astype('float32'), x, y, y + 1, ids, ids < 72, ids, crop_data.ARCHIVE_DIGEST)
    calls = []
    if training_only:
        samples = crop_data.Crop(x.astype('float32'), x, y, y + 1, ids, ids >= 0, ids, crop_data.TRAIN_DIGEST)
        monkeypatch.setattr(crop_data, 'load', lambda: pytest.fail('Opened Crop_TEST.txt'))
        monkeypatch.setattr(crop_data, 'load_training', lambda: calls.append(1) or samples)
    else:
        monkeypatch.setattr(crop_data, 'load', lambda: calls.append(1) or samples)
    fits = sweep.units(DIRECT, st)
    for key, spec in fits.items():
        publish(root, key, spec, samples)
        step['units'][key].update(status='ok', attempts=1, seconds=3.)
    links = sweep_pairs.pairs(fits)
    donors = inv.crop_donors(fits, links)
    whole, = (k for k in donors if fits[donors[k]]['view'] == 'diff2')
    conditional, = links.keys() - donors.keys()
    return current, step, st, fits, samples, calls, whole, conditional


def errors(current):
    issues = []
    audit._report(current, True, issues)
    return [e for e in issues if e.startswith(sweep.PREFIX + DIRECT + ' ')]


@pytest.mark.parametrize('prepared', ['training', 'archive'], indirect=True)
def test_whole_and_conditional_comparisons_are_separate(prepared):
    current, step, settings, fits, _, calls, whole, conditional = prepared
    before = snapshot(current.root)
    results = sweep.comparison(current.root, DIRECT, settings)
    assert [r['error'] for r in results] == [None] * 9
    assert all(r['features_used'] == 3 for r in results if r['unit'] in (whole, conditional))
    assert sweep.review_id(DIRECT, step, results)
    assert calls == [1]
    report = '\n'.join(sweep_pairs.report(DIRECT, step, results))
    assert report.count('Added view alone') == 3
    assert report.count('Conditional features') == 1
    assert not errors(current)
    assert calls == [1, 1]
    assert snapshot(current.root) == before


@pytest.mark.parametrize('prepared', ['training'], indirect=True)
def test_training_only_review_rejects_changed_validation_inputs(prepared):
    current, _, settings, fits, samples, calls, whole, _ = prepared
    assert {spec['fit_limit_seconds'] for spec in fits.values()} == {10800}
    publish(current.root, whole, fits[whole], samples, 'validation')
    results = sweep.comparison(current.root, DIRECT, settings)
    assert [r['unit'] for r in results if r['error']] == [whole]
    assert calls == [1]
    assert errors(current)


@pytest.mark.parametrize('fault', ['starting', 'added', 'validation', 'first_names', 'added_names',
                                   'conditional', 'subset', 'missing_inputs', 'script', 'checksum'])
def test_changed_addition_cannot_support_selection_in_either_order(prepared, fault):
    current, step, settings, fits, samples, _, whole, conditional = prepared
    key = conditional if fault == 'conditional' else whole
    publish(current.root, key, fits[key], samples, 'validation' if fault == 'conditional' else fault)
    before = snapshot(current.root)
    for _ in range(2):
        records = sweep.comparison(current.root, DIRECT, settings)
        assert [item['unit'] for item in records if item['status'] != 'ok'] == [key]
        assert sweep.review_id(DIRECT, step, records) is None
        settings[sweep.STEP][DIRECT]['fits'].reverse()
    problems = errors(current)
    assert len(problems) == 1 and key in problems[0]
    assert snapshot(current.root) == before


@pytest.mark.parametrize('fault', ['width', 'missing', 'predictions'])
def test_missing_or_inconsistent_separate_fit_remains_visible(prepared, fault):
    current, step, settings, fits, samples, _, whole, _ = prepared
    key = inv.crop_donors(fits, sweep_pairs.pairs(fits))[whole]
    path = sweep.result_file(current.root, DIRECT, key)
    if fault == 'width':
        publish(current.root, key, fits[key], samples, fault)
    else:
        path.with_suffix('.json' if fault == 'missing' else '.npz').unlink()
    state = 'missing' if fault == 'missing' else 'invalid'
    for _ in range(2):
        records = sweep.comparison(current.root, DIRECT, settings)
        assert [(r['unit'], r['status']) for r in records if r['status'] != 'ok'] == [(key, state)]
        assert sweep.review_id(DIRECT, step, records) is None
        report = '\n'.join(sweep_pairs.report(DIRECT, step, records))
        assert f'Added view alone | ledger ok, file {state} | {key}' in report
        settings[sweep.STEP][DIRECT]['fits'].reverse()


def test_whole_addition_cannot_be_hidden_as_conditional_or_matched_to_another_device(prepared):
    current, _, settings, fits, _, _, whole, _ = prepared
    record = inv.reviewed_task(current.root, settings, DIRECT, fits)
    donor = inv.crop_donors(fits, sweep_pairs.pairs(fits))[whole]
    fits[donor]['configuration']['view_device'] = 'cuda'
    with pytest.raises(ValueError, match='standalone Crop'):
        inv.verify_task(DIRECT, record, fits)
    del fits[donor]['configuration']['view_device']
    record['requested']['other_additions'].append(whole)
    with pytest.raises(ValueError, match='whole addition'):
        inv.verify_task(DIRECT, record, fits)
