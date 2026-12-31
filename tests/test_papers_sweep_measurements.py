"""Artificial curves and scores. No source archive, model training or submission."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.lsst import augment, data, fold, views
from experiments.lsst.test_augment import _paired
from experiments.papers import audit, ledger, model_sweep as sweep, plan, sweep_inventory as inv
from test_papers_sweep_smoke import snapshot


def small_curves():
    labels = np.tile(np.arange(len(data.LABELS)), 11)
    ids = np.arange(len(labels))
    return dict(y=labels, groups=ids, ids=ids, labels=data.LABELS,
                is_train=ids < 10 * len(data.LABELS), digest=data.DIGEST)


def feature_record(values, spec, width):
    tr, te = fold.indices(values, spec['comparison']['membership'])
    config = spec['configuration']
    view = config['view']
    shape = [36, width] if view['kind'] == 'grid' else [width]
    return dict(feature_names=[f"{spec['view']}__{i}" for i in range(width)],
                requested_view=spec['view'], view_seed=config['view_seed'],
                view=dict(features=width, coordinates=list(views.coordinates(view))),
                rep_factories_id=fold.FoldView(values, spec).rep_factories_id,
                train_shape=[len(tr), *shape], heldout_shape=[len(te), *shape])


def publication(values, spec, *, offered=18, changed_name=False):
    tr, te = fold.indices(values, spec['comparison']['membership'])
    result = feature_record(values, spec, 6 if spec['view'] == 'raw' else 18)
    target = values['y'][te].tolist()
    result.update(prediction=target, target=target, accuracy=1., balanced_accuracy=1.,
                  correct=len(te), predicted_counts=[1] * len(target), constant_prediction=False,
                  classes=list(data.LABELS), train_ids=tr.tolist(), heldout_ids=te.tolist(),
                  extraction_seconds=1., model=dict(fit_seconds=1., predict_seconds=1.),
                  matrix_bytes=128, peak_rss_bytes=1024)
    extra = spec['configuration'].get('augmentation')
    if extra:
        fit, valid = augment.internal(values, tr, extra['admission'], 'grid')
        added = augment.donor_spec(spec, extra['donors'][0])
        donor = feature_record(values, added, offered)
        if changed_name:
            donor['feature_names'].reverse()
        names = result['feature_names'] + donor['feature_names']
        indices = list(range(offered))
        result['augmentation'] = dict(
            donors={added['view']: dict(input=donor, offered=indices)}, method='all',
            fit_ids=tr[fit].tolist(), validation_ids=tr[valid].tolist(), seconds=1.,
            selected={added['view']: indices}, selection_order=[added['view']], removed=[],
            whole_sets=True, feature_names=names, matrix_bytes=192,
            train_shape=[len(tr), 36, len(names)], heldout_shape=[len(te), 36, len(names)])
    return result


def publish(root, task, key, spec, details):
    path = sweep.result_file(root, task, key)
    path.parent.mkdir(exist_ok=True, parents=True)
    out = dict(task=task, unit=key, spec=spec, seconds=4.)
    result = dict(out, result_schema=sweep.SCHEMA, result_status='ok', heldout_score=1.)
    attempt = path.parent / 'evidence' / key / 'trial'
    attempt.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(details).encode()
    (attempt / 'details.json').write_bytes(payload)
    record = dict(out, status='ok', details_sha256=hashlib.sha256(payload).hexdigest())
    (attempt / 'attempt.json').write_text(json.dumps(record))
    path.write_text(json.dumps(result))
    return path, attempt


@pytest.fixture
def initial(tmp_path, monkeypatch):
    root = tmp_path / 'trial'
    values = small_curves()
    loads = []
    monkeypatch.setenv('KIRBY_LSST_DIR', str(tmp_path))
    monkeypatch.setattr(data, 'load', lambda folder: loads.append(folder) or values)
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    st = ledger.default_settings(root / 'cache', None)
    st['open'] = {key: False for key in st['open']}
    task = 'lsst'
    options = _paired(task, 'raw', 'excursions', 'all')
    options['views'].extend(options['augmentation_tests'][0]['donors'])
    st[sweep.STEP][task] = options
    fits = sweep.units(task, st)
    start, extra, donor = fits.values()
    assert 'augmentation' in extra['configuration'] and donor['view'] == 'excursions'
    left, right = inv.view_id(start), inv.view_id(donor)
    # This wider example exercises the whole-view check without selecting any settings.
    record = dict(views={left: dict(name='raw', width=6, narrow=False),
                         right: dict(name='excursions', width=18, narrow=True)},
                  cases={inv.case_id(start): dict(incompatible={}, additions={right: [left]})},
                  fit_keys_sha256=inv.fit_digest(fits))
    content = json.dumps(dict(schema=inv.SCHEMA, tasks={task: record})).encode()
    st[inv.PIN] = hashlib.sha256(content).hexdigest()
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(st)), st, pointer=False)
    current.load()
    current.settings()
    (root / inv.FILE).write_bytes(content)
    step = current.stage_of(current.row(sweep.PREFIX + task), sweep.STEP)
    for key, spec in fits.items():
        publish(root, task, key, spec, publication(values, spec))
        step['units'][key].update(status='ok', attempts=1, seconds=4.)
    return current, st, task, step, fits, values, loads


def verified(current):
    errors = []
    audit._report(current, True, errors)
    return [e for e in errors if e.startswith(sweep.PREFIX + 'lsst ')]


def test_ledger_and_report_check_every_published_fit_once_per_report(initial):
    current, st, task, step, fits, _, loads = initial
    before = snapshot(current.root)
    items = sweep.comparison(current.root, task, st)
    assert [i['error'] for i in items] == [None] * 3
    assert sweep.review_id(task, step, items)
    assert len(loads) == 1
    assert verified(current) == []
    assert len(loads) == 2
    assert snapshot(current.root) == before


@pytest.mark.parametrize('fault', ['missing', 'clipped', 'names', 'samples', 'predictions',
                                    'checksum', 'attempt', 'unpublished', 'different_time',
                                    'inventory', 'missing_approval', 'link', 'no_archive'])
def test_wrong_input_or_publication_does_not_supply_a_review(initial, fault, monkeypatch):
    current, st, task, step, fits, values, _ = initial
    _, key, other = fits
    spec = fits[key]
    details = publication(values, spec, offered=17 if fault == 'clipped' else 18,
                          changed_name=fault == 'names')
    if fault == 'samples':
        details['heldout_ids'].reverse()
    if fault == 'predictions':
        details['prediction'][0] = 1
    path, attempt = publish(current.root, task, key, spec, details)
    if fault == 'missing':
        (attempt / 'details.json').unlink()
    elif fault == 'checksum':
        (attempt / 'details.json').write_text(json.dumps(details, indent=1))
    elif fault == 'attempt':
        (attempt / 'attempt.json').unlink()
    elif fault == 'unpublished':
        (attempt / 'result.json').write_bytes(path.read_bytes())
    elif fault == 'different_time':
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), seconds=3.9)))
    elif fault == 'inventory':
        inv_path = current.root / inv.FILE
        inv_path.write_bytes(inv_path.read_bytes() + b'\n')
    elif fault == 'missing_approval':
        st.pop(inv.PIN)
        current.settings(False).pop(inv.PIN, None)
    elif fault == 'link':
        target = attempt / 'details.json'
        outside = target.with_name('another.json')
        target.rename(outside)
        target.symlink_to(outside)
    elif fault == 'no_archive':
        monkeypatch.delenv('KIRBY_LSST_DIR')
    before = snapshot(current.root)
    items = sweep.comparison(current.root, task, st)
    assert sweep.review_id(task, step, items) is None
    assert any(i['status'] == 'invalid' for i in items)
    assert verified(current)
    # A change in order is visible only when comparing to the standalone fit.
    if fault == 'names':
        failed = {i['unit'] for i in items if i['error'] and 'feature order' in i['error']}
        assert failed == {key, other}
        assert len(verified(current)) == 2
        original = sweep.units
        monkeypatch.setattr(sweep, 'units', lambda *a: dict(reversed(list(original(*a).items()))))
        again = sweep.comparison(current.root, task, st)
        assert {i['unit'] for i in again if i['status'] == 'invalid'} == failed
    else:
        with pytest.raises(ValueError, match='published lsst fit'):
            current.read_result(path, sweep.PREFIX + task, sweep.STEP, key)
    assert snapshot(current.root) == before
