"""Constructed LSST validation folds. No model fits or production records."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from test_papers_sweep_measurements import feature_record, publish, small_curves
from experiments.lsst import adapter, data, fold, initial, intake, views
from experiments.lsst.test_adapter import options
from experiments.papers import model_sweep as sweep, sweep_inventory as inv


TASK = 'lsst_tabular'


def prepare(root, monkeypatch, widths):
    values = small_curves()
    values['ids'] = np.asarray([str(n) for n in values['ids']])
    monkeypatch.setenv('KIRBY_LSST_DIR', str(root))
    monkeypatch.setenv('KIRBY_LSST_FOLDS', str(root))
    monkeypatch.setattr(data, 'load', lambda folder: values)
    opt = options(TASK)
    opt['models'] = intake.full_defaults(TASK, seeds=[42])
    opt['splits'] = []
    ids = values['ids'][values['is_train']].tolist()
    for n in range(len(widths)):
        start, end = n * 14, (n + 1) * 14
        opt['splits'].append(fold.validation_membership(
            values, root, n, ids[:start] + ids[end:], ids[start:end]))
    opt['views'][0]['id'], = (k for k, v in adapter.catalogue()[1].items()
                              if v['name'] == 'tsfresh_selected')
    settings = {sweep.STEP: {TASK: opt}}
    fits = sweep.units(TASK, settings)
    step = dict(name=sweep.STEP, units={k: dict(status='ok') for k in fits})
    evidence = []
    for key, spec in fits.items():
        tr, te = fold.indices(values, spec['comparison']['membership'])
        details = feature_record(values, spec, widths[spec['fold']])
        target = values['y'][te].tolist()
        details.update(train_ids=values['ids'][tr].tolist(), heldout_ids=values['ids'][te].tolist(),
                       prediction=target, target=target, accuracy=1., balanced_accuracy=1.,
                       correct=len(te), predicted_counts=[1] * len(target), constant_prediction=False,
                       classes=list(data.LABELS), extraction_seconds=1., matrix_bytes=128,
                       model=dict(fit_seconds=1., predict_seconds=1.), peak_rss_bytes=1024)
        evidence.append((spec, details))
        publish(root, TASK, key, spec, details)
    known = initial.fitted_inputs(values, evidence)
    record, expected = initial.reviewed(TASK, opt, fitted_features=known)
    assert expected == fits.keys()
    assert inv.verify_task(TASK, record, fits) == (len(fits), 0)
    payload = json.dumps(dict(schema=inv.REQUESTS, tasks={TASK: record})).encode()
    (root / inv.FILE).write_bytes(payload)
    settings[inv.PIN] = hashlib.sha256(payload).hexdigest()
    return settings, step, record, fits, evidence


@pytest.mark.parametrize('widths', [(5, 6), (6, 6), (2, 5), (1, 1)])
def test_measured_width_and_unexpected_narrow_input(tmp_path, monkeypatch, widths):
    settings, step, record, fits, _ = prepare(tmp_path, monkeypatch, widths)
    items = sweep.comparison(tmp_path, TASK, settings)
    assert {x['unit'] for x in items} == set(fits)
    assert all(x['status'] == 'ok' for x in items)
    for item in items:
        width = widths[item['spec']['fold']]
        assert item['features_used'] == width
        assert bool(item.get('selection_hold')) == (width <= 2)
    assert bool(sweep.review_id(TASK, step, items)) == (min(widths) > 2)
    assert all(x['heldout_score'] == 1 for x in items)


@pytest.mark.parametrize('fault', ['names', 'width', 'train', 'test', 'non_integer', 'digest'])
def test_publication_disagrees_with_independent_fold(tmp_path, monkeypatch, fault):
    settings, step, _, fits, evidence = prepare(tmp_path, monkeypatch, (5, 6))
    key = next(iter(fits))
    spec, item = evidence[0]
    if fault == 'names':
        item['feature_names'].reverse()
    elif fault == 'width':
        item['feature_names'].append('tsfresh_selected__new')
        item['train_shape'][1] += 1
        item['heldout_shape'][1] += 1
        item['view']['features'] += 1
    elif fault == 'train':
        item['train_shape'][1] += 1
    elif fault == 'test':
        item['heldout_shape'][1] += 1
    elif fault == 'non_integer':
        item['train_shape'][1] = float(item['train_shape'][1])
    elif fault == 'digest':
        item['rep_factories_id'] = next(details['rep_factories_id'] for other, details in evidence
                                        if other['fold'] != spec['fold'])
        assert item['rep_factories_id'] != inv._lsst_id(spec)
    publish(tmp_path, TASK, key, spec, item)
    items = sweep.comparison(tmp_path, TASK, settings)
    assert [i['unit'] for i in items if i['status'] == 'invalid'] == [key]
    assert sweep.review_id(TASK, step, items) is None


def test_independent_width_cannot_hide_unknown_or_fixed_view(tmp_path, monkeypatch):
    _, _, record, fits, _ = prepare(tmp_path, monkeypatch, (5, 6))
    for change in ('absent', 'extra', 'negative', 'bad_hash', 'wrong_count', 'narrow'):
        broken = deepcopy(record)
        view, = broken['views'].values()
        measured = view['fitted_inputs']
        example = next(iter(measured.values()))
        if change == 'absent':
            del view['fitted_inputs']
        elif change == 'extra':
            measured['0' * 64] = example
        elif change == 'negative':
            example['width'] = -2
        elif change == 'bad_hash':
            example['names_sha256'] = '0'
        elif change == 'wrong_count':
            view['width'] = 5
        else:
            view['narrow'] = True
        with pytest.raises(ValueError):
            inv.verify_task(TASK, broken, fits)
    for task in ('lsst', TASK):
        opt = options(task)
        opt['models'] = intake.full_defaults(task, seeds=[42])
        fixed, keys = initial.reviewed(task, opt)
        planned = sweep.units(task, {sweep.STEP: {task: opt}})
        assert planned.keys() == keys
        view, = fixed['views'].values()
        view.update(width='fitted', fitted_inputs=deepcopy(next(iter(record['views'].values()))['fitted_inputs']))
        with pytest.raises(ValueError):
            inv.verify_task(task, fixed, planned)


def test_width_policy_covers_registered_training_dependent_transforms():
    for view in adapter.catalogue()[1].values():
        if view.get('requires'):
            continue
        transform = view.get('transformation', view['name'])
        if transform == 'tsfresh_all':
            assert not initial.variable_width(view)
        elif views.estimated_width(view) is None:
            assert view['kind'] == 'vector' and initial.variable_width(view), view['name']
        else:
            assert not initial.variable_width(view), view['name']
