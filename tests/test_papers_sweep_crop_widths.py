"""Small Crop vectors. Confirm each fold's feature count without fitting a classifier."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from test_papers_crop_inventory import DIRECT, VECTOR, direct, vector, view
from experiments.papers import crop_data, crop_fit, crop_inventory, crop_sweep
from experiments.papers import model_sweep as sweep, sweep_inventory as inv


def example():
    options = vector()
    options['views'] = {'computed': view('tsfresh_selected', 'fitted', parameters='efficient')}
    options['cases']['second'] = deepcopy(options['cases']['default'])
    options['cases']['second']['partition']['fold'] = 1
    options['full_defaults'].append('second')
    return options


def test_width_can_vary_only_when_fitted_on_training_samples():
    for task, settings in ((DIRECT, direct()), (VECTOR, vector()), (VECTOR, example())):
        requests, record = crop_inventory.build(task, **settings)
        st = {sweep.STEP: {task: requests}}
        crop_inventory.verify(task, record, st, selection=True)
        item = next(iter(record['views'].values()))
        if item['width'] == 'fitted':
            item['narrow'] = True
        else:
            item.update(width='fitted', narrow=False)
        with pytest.raises(ValueError, match='width'):
            crop_inventory.verify(task, record, st)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    requests, record = crop_inventory.build(VECTOR, **example())
    content = json.dumps(dict(schema=inv.REQUESTS, tasks={VECTOR: record})).encode()
    (tmp_path / inv.FILE).write_bytes(content)
    settings = {sweep.STEP: {VECTOR: requests}, inv.PIN: hashlib.sha256(content).hexdigest()}
    fits = sweep.units(VECTOR, settings)
    ids = np.arange(120)
    y = ids % 24
    x = np.random.default_rng(17).normal(size=(len(ids), 46, 1))
    data = crop_data.Crop(x.astype('float32'), x, y, y + 1, ids, ids < 72, ids, crop_data.ARCHIVE_DIGEST)
    monkeypatch.setattr(crop_data, 'load', lambda: data)
    step = dict(name=sweep.STEP, units={k: dict(status='ok') for k in fits})
    return settings, fits, data, step


def publish(root, key, spec, data, width, fault=None):
    train, test = crop_data.indices(data, spec['split'], spec['configuration']['partition'])
    _, _, scaling = crop_fit._prepare(spec, data, train, test)
    output = sweep.result_file(root, VECTOR, key)
    output.parent.mkdir(exist_ok=True, parents=True)
    arrays = dict(train_ids=data.ids[train], test_ids=data.ids[test],
                  y_true=data.y[test], y_pred=data.y[test],
                  feature_names=np.array([f'x{i}' for i in range(width)]))
    script = hashlib.sha256(crop_sweep.ADAPTERS[VECTOR].SCRIPT.read_bytes()).hexdigest()
    runtime = dict(files={'experiments.papers.crop_fit': dict(sha256=script)})
    meta = dict(spec=spec, runtime=runtime, model=dict(fit_seconds=1., predict_seconds=.5), view={},
                train_shape=[len(train), width], test_shape=[len(test), width],
                preprocessing=scaling, adapter=crop_sweep.ADAPTERS[VECTOR].VERSION,
                rep_factories_id=crop_fit.view_identity(spec), classes=list(range(1, 25)),
                correct=len(test), repeats_in_training=0, prepare_seconds=.5, extraction_seconds=1.,
                evidence_sha256=crop_fit.evidence_digests(arrays))
    if fault == 'checksum':
        del meta['evidence_sha256']
    elif fault == 'script':
        del meta['runtime']
    elif fault == 'names':
        arrays['feature_names'] = arrays['feature_names'][::-1]
    elif fault in ('train_shape', 'test_shape'):
        meta[fault][1] += 1
    if fault != 'missing':
        np.savez(output.with_suffix('.npz'), **arrays, metadata=json.dumps(meta))
    result = dict(result_schema=sweep.SCHEMA, result_status='ok', spec=spec, task=VECTOR,
                  unit=key, heldout_score=1., seconds=3.)
    output.write_text(json.dumps(result))
    return result


@pytest.mark.parametrize('width', [1, 2, 7])
def test_realised_width_by_fold_keeps_the_score_and_holds_only_selection(tmp_path, prepared, width):
    settings, fits, data, step = prepared
    for key, spec in fits.items():
        result = publish(tmp_path, key, spec, data, width if spec['fold'] else 11)
        sweep.validate(result, VECTOR, key, settings, root=tmp_path)
    records = sweep.comparison(tmp_path, VECTOR, settings)
    assert all(r['status'] == 'ok' and r['heldout_score'] == 1. for r in records)
    assert {r['spec']['fold']: r['features_used'] for r in records} == {0: 11, 1: width}
    review = sweep.review_id(VECTOR, step, records)
    if width in (1, 2):
        assert review is None
        assert 'separate whole-view addition' in '\n'.join(sweep.remaining(VECTOR, step, records))
    else:
        assert review
        records[0]['features_used'] += 1
        assert sweep.review_id(VECTOR, step, records) != review


@pytest.mark.parametrize('fault', ['train_shape', 'test_shape', 'checksum', 'names', 'missing', 'script'])
def test_wrong_or_absent_evidence_cannot_support_a_crop_selection(tmp_path, prepared, fault):
    settings, fits, data, step = prepared
    key, spec = next(iter(fits.items()))
    result = publish(tmp_path, key, spec, data, 7, fault)
    with pytest.raises(ValueError, match='published ucr_crop_tabular'):
        sweep.validate(result, VECTOR, key, settings, root=tmp_path)
    records = sweep.comparison(tmp_path, VECTOR, settings)
    assert {r['status'] for r in records} == {'invalid', 'missing'}
    assert sweep.review_id(VECTOR, step, records) is None


def test_an_exact_width_is_still_checked_on_every_fold(tmp_path, prepared):
    settings, fits, data, step = prepared
    path = tmp_path / inv.FILE
    record = json.loads(path.read_text())
    declared, = record['tasks'][VECTOR]['views'].values()
    declared['width'] = 7
    path.write_text(json.dumps(record))
    settings[inv.PIN] = hashlib.sha256(path.read_bytes()).hexdigest()
    for key, spec in fits.items():
        publish(tmp_path, key, spec, data, 8 if spec['fold'] else 7)
    records = sweep.comparison(tmp_path, VECTOR, settings)
    by_fold = {r['spec']['fold']: r for r in records}
    assert by_fold[0]['features_used'] == 7
    assert by_fold[1]['status'] == 'invalid'
    assert 'Expected 7 features' in by_fold[1]['error']
    assert sweep.review_id(VECTOR, step, records) is None
