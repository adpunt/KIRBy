"""The two BEANS inputs use the shared ledger with the same ordered calls and exact features."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.beans import catalog, data, views
from experiments.beans.test_worker import options
from experiments.papers import beans_sweep, model_sweep as sweep, sweep_beans
from experiments.papers import sweep_inventory as inventory, sweep_pairs, sweep_resources as resources


SEQ = 'beans_bats'
VEC = 'beans_bats_tabular'


def settings(task, *, diagnostic=False, conversion=None):
    requested = options(task)
    if not diagnostic:
        requested['partitions'] = [{'name': 'released_validation'}]
        for item in requested['fits']:
            item['fit_limit_seconds'] = 10800
    if task == VEC:
        if conversion:
            requested['fits'][-1]['view']['transform'] = conversion
        else:
            requested['fits'].pop()
    return {sweep.STEP: {task: requested}, 'open': {sweep.STEP: False}}


def review(task, fits, *, converted=None):
    widths = {'mfcc': 20, 'rms': 1} if task == SEQ else {'mfcc_stats': 80, 'duration_count': 2}
    if converted is not None:
        widths['mfcc__' + converted] = 420 if converted == 'tsf_set' else 'fitted'
    names = {spec['view']: inventory.view_id(spec) for spec in fits.values()}
    assert names.keys() == widths.keys()
    case, = {inventory.case_id(spec) for spec in fits.values()}
    receiver, donor = ('mfcc', 'rms') if task == SEQ else ('mfcc_stats', 'duration_count')
    return dict(views={names[n]: dict(name=n, width=w, narrow=w in (1, 2)) for n, w in widths.items()},
                cases={case: dict(incompatible={}, additions={names[donor]: [names[receiver]]})},
                requested=dict(full_defaults=[case], research_models=[], research_views=[], additional_views={}),
                fit_keys_sha256=inventory.fit_digest(fits))


@pytest.mark.parametrize('task', [SEQ, VEC])
def test_real_registration_and_direct_cpu_only(task):
    assert sweep.BEANS == beans_sweep.ADAPTERS.keys() == {SEQ, VEC}
    assert sweep.ADAPTERS[task] is beans_sweep.ADAPTERS[task]
    cfg = settings(task)
    fits = sweep.units(task, cfg)
    assert inventory.required(cfg) == {task}
    assert set(resources.requirements(fits, task=task).values()) == {'cpu'}
    assert inventory.verify_task(task, review(task, fits), fits) == (2, 1)
    diagnostics = settings(task, diagnostic=True)
    checks = sweep.units(task, diagnostics)
    assert all('isolated' in why for why in resources.requirements(checks, task=task).values())
    assert set(resources.requirements(checks, task=task, isolated=True).values()) == {'cpu'}
    with pytest.raises(ValueError, match='diagnostic'):
        inventory.verify_task(task, review(task, checks), checks, selection=True)
    first = next(iter(cfg[sweep.STEP][task]['fits']))
    first['fit_limit_seconds'] = 110
    with pytest.raises(ValueError, match='Missing standalone'):
        sweep.units(task, cfg)
    for setting in cfg[sweep.STEP][task]['fits']:
        setting['fit_limit_seconds'] = 110
    assert any('10,800' in why for why in resources.requirements(sweep.units(task, cfg), task=task).values())


@pytest.mark.parametrize('task', [SEQ, VEC])
def test_match_each_addition_to_both_fits(task):
    fits = sweep.units(task, settings(task))
    links = sweep_pairs.pairs(fits)
    key, = links
    donor = sweep_beans.donor_keys(fits, links)[key]
    assert {key, links[key], donor} == fits.keys()
    plan = review(task, fits)
    case, = plan['cases'].values()
    narrow, = case['additions']
    case['additions'][narrow] = {'incompatible': 'One trajectory only'}
    alone = {k: v for k, v in fits.items() if k != key}
    plan['fit_keys_sha256'] = inventory.fit_digest(alone)
    with pytest.raises(ValueError, match='incompatible|standalone fixed'):
        inventory.verify_task(task, plan, alone)
    with pytest.raises(ValueError, match='standalone BEANS'):
        inventory.verify_task(task, review(task, fits), {k: v for k, v in fits.items() if k != donor})
    changed = deepcopy(fits)
    changed[donor]['configuration']['view_seed'] += 1
    assert sweep_beans.donor_keys(changed, links)[key] is None
    step = dict(units={k: dict(status='pending') for k in fits})
    missing = [dict(unit=k, spec=s, status='missing') for k, s in fits.items()]
    lines = list(sweep_pairs.report(task, step, missing))
    assert any('Added view alone' in line and donor in line for line in lines)


@pytest.mark.parametrize('method', ['quant', 'tsfresh_selected', 'tsfresh_all', 'tsf_set'])
def test_fit_dependent_vector_widths(method):
    fits = sweep.units(VEC, settings(VEC, conversion=method))
    plan = review(VEC, fits, converted=method)
    assert inventory.verify_task(VEC, plan, fits) == (3, 1)
    assert set(inventory._width(VEC, spec) for spec in fits.values()) == {
        80, 2, 420 if method == 'tsf_set' else 'fitted'}
    view, = [v for v in plan['views'].values() if v['name'].startswith('mfcc__')]
    view['width'] = 2
    with pytest.raises(ValueError, match='Both roles'):
        inventory.verify_task(VEC, plan, fits)


def test_only_a_fixed_waveform_gets_the_exception():
    requested = settings(SEQ, diagnostic=True)
    spec = requested[sweep.STEP][SEQ]
    one = dict(spec['fits'][0], view=catalog.request('wave', '5s', {}), additions=[])
    spec['fits'] = [dict(one, model=dict(name='aves_tune', family='audio',
                          settings=dict(lr=.001, optimizer='adam', epochs=1, batch=10)))]
    fits = sweep.units(SEQ, requested)
    entry, = fits.values()
    name, case = inventory.view_id(entry), inventory.case_id(entry)
    plan = dict(views={name: dict(name='wave', width=1, narrow=True)}, fit_keys_sha256=inventory.fit_digest(fits),
                cases={case: dict(incompatible={}, additions={name: {'incompatible': 'Only one waveform'}})})
    excluded = {}
    assert inventory.verify_task(SEQ, plan, fits, incompatible=excluded) == (1, 0)
    assert excluded[SEQ][0][2] == 'aves_tune'


def test_membership_separates_released_and_recording_validation():
    cfg = settings(VEC)
    parts = cfg[sweep.STEP][VEC]['partitions']
    parts.append(dict(name='grouped_validation', group='group_60s', fold=0, sha256='1' * 64))
    fits = sweep.units(VEC, cfg)
    groups = sweep_beans.split_fits(fits)
    assert groups.keys() == {data.digest(p) for p in parts}
    record = dict(folds={part: review(VEC, vals) for part, vals in groups.items()})
    assert inventory.verify_task(VEC, record, fits) == (4, 2)
    record['folds'].pop(data.digest(parts[0]))
    with pytest.raises(ValueError, match='fold declarations'):
        inventory.verify_task(VEC, record, fits)


def _batch(calls, request, *, width=None):
    raw = dict(request, transform=None)
    seq = catalog.describe(raw)['kind'] == 'sequence'
    names = list(catalog.names_for(request['name'], request['settings']))
    shape = (30, 12, len(names)) if seq else (30, len(names))
    features = np.arange(np.prod(shape), dtype='f4').reshape(shape)
    batch = views.Batch(calls.ids, features, tuple(names), np.arange(12) if seq else None,
                        np.ones(shape[:2], bool) if seq else None, {}).check().report(20)
    if request['transform'] is None:
        return batch
    x = np.zeros((30, width), dtype='f4')
    return views.Batch(calls.ids, x, tuple(map(str, range(width))), None, None,
                       dict(source=batch, transformation=request['transform'])).check().report(20)


def _save(root, task, key, spec, calls, *, fitted=4, change=None):
    cfg = spec['configuration']
    batch = _batch(calls, cfg['view']['request'], width=fitted)
    if 'augmentation' in cfg:
        donor, = cfg['augmentation']['donors']
        extra = _batch(calls, donor['view']['request'])
        n = len(extra['names'])
        addition = dict(starting=deepcopy(batch), donor=extra, offered_width=n, selected=list(range(n)),
                        added=extra['names'], intact=True, train_sha256=extra['train_sha256'],
                        heldout_sha256=extra['heldout_sha256'])
        batch.update(augmentation=addition, names=batch['names'] + extra['names'])
        for name in ('train_shape', 'heldout_shape'):
            batch[name][-1] += n
    y = calls.labels[20:].tolist()
    detail = dict(train_ids=calls.ids[:20].tolist(), heldout_ids=calls.ids[20:].tolist(),
                  emitters=list(data.LABELS), spec_sha256=data.digest(spec), model=dict(class_order=list(range(10))),
                  membership=data.membership(calls, slice(20), slice(20, None)), input=batch,
                  accuracy=1.0, prediction=y, target=y)
    if change:
        change(detail)
    result = dict(result_schema=sweep.SCHEMA, result_status='ok', spec=spec, unit=key,
                  seconds=3, task=task, heldout_score=1)
    path = sweep.result_file(root, task, key)
    folder = path.parent / 'evidence' / key / 'attempt_1'
    folder.mkdir(parents=True)
    (folder / 'details.json').write_text(data.encode(detail))
    note = dict(status='ok', seconds=3, task=task, unit=key, spec_sha256=data.digest(spec),
                details_sha256=data.checksum(folder / 'details.json'))
    (folder / 'attempt.json').write_text(data.encode(note))
    path.write_text(data.encode(result))
    return path


def _saved_plan(root, task, monkeypatch, conversion=None):
    calls = SimpleNamespace(ids=np.array([f'bat{i}' for i in range(30)]), groups=np.arange(30),
                            labels=np.tile(np.arange(10), 3), split=np.array(['train'] * 20 + ['valid'] * 10))
    monkeypatch.setattr(data, 'load', lambda: calls)
    cfg = settings(task, conversion=conversion)
    fits = sweep.units(task, cfg)
    record = review(task, fits, converted=conversion)
    raw = data.encode(dict(schema=inventory.REQUESTS, tasks={task: record})).encode()
    (root / inventory.FILE).write_bytes(raw)
    cfg[inventory.PIN] = hashlib.sha256(raw).hexdigest()
    return calls, cfg, fits


@pytest.mark.parametrize('task', [SEQ, VEC])
@pytest.mark.parametrize('wrong', [None, 'starting', 'donor', 'retained', 'class_order', 'sample', 'shape'])
def test_check_saved_inputs_and_scores_in_both_orders(tmp_path, monkeypatch, task, wrong):
    calls, cfg, fits = _saved_plan(tmp_path, task, monkeypatch)
    links = sweep_pairs.pairs(fits)
    key, = links
    donor = sweep_beans.donor_keys(fits, links)[key]

    def changed(detail):
        batch = detail['input']
        extra = batch['augmentation']
        if wrong in ('starting', 'donor'):
            extra[wrong]['train_sha256'] = '0' * 64
            if wrong == 'donor':
                extra['train_sha256'] = '0' * 64
        if wrong == 'retained':
            extra['heldout_sha256'] = '1' * 64
        if wrong == 'class_order':
            detail['model']['class_order'].reverse()
        if wrong == 'sample':
            detail['train_ids'].reverse()
        if wrong == 'shape':
            batch['heldout_shape'][-1] += 1

    for name, spec in fits.items():
        _save(tmp_path, task, name, spec, calls, change=changed if name == key else None)
    failed = {key} if wrong else set()
    if wrong == 'starting':
        failed.add(links[key])
    elif wrong == 'donor':
        failed.add(donor)
    for reverse in (False, True):
        if reverse:
            cfg[sweep.STEP][task]['fits'].reverse()
        records = sweep.comparison(tmp_path, task, cfg)
        assert {r['unit'] for r in records if r['status'] == 'invalid'} == failed, records
        assert all((r['status'] == 'ok' and r['heldout_score'] == 1) or
                   (r['status'] == 'invalid' and r['heldout_score'] is None) for r in records)
        if not failed:
            extra, = (r for r in records if r['unit'] == key)
            assert extra['features_used'] == (21 if task == SEQ else 82)


@pytest.mark.parametrize('width', [1, 2, 3])
def test_fitted_narrow_inputs_require_an_intact_addition(tmp_path, monkeypatch, width):
    calls, cfg, fits = _saved_plan(tmp_path, VEC, monkeypatch, 'quant')
    key, = (name for name, spec in fits.items() if spec['view'] == 'mfcc__quant')
    path = _save(tmp_path, VEC, key, fits[key], calls, fitted=width)
    result, = (r for r in sweep.comparison(tmp_path, VEC, cfg) if r['unit'] == key)
    assert result['status'] == 'ok' and result['features_used'] == width, result
    assert ('selection_hold' in result) == (width <= 2)
    note = path.parent / 'evidence' / key / 'attempt_1' / 'details.json'
    note.write_text(note.read_text() + ' ')
    result, = (r for r in sweep.comparison(tmp_path, VEC, cfg) if r['unit'] == key)
    assert result['status'] == 'invalid' and 'evidence changed' in result['error']


@pytest.mark.parametrize('method', ['node', 'cpu', 'explicit'])
def test_memory_from_the_actual_fit_process(method, monkeypatch):
    from experiments.beans import fit
    for var in ('SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU', 'SLURM_CPUS_ON_NODE'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv('SLURM_JOB_ID', '987654')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('KIRBY_JOB_MEMORY_GB', '16')
    if method == 'node':
        monkeypatch.setenv('SLURM_MEM_PER_NODE', '16384')
    if method == 'cpu':
        monkeypatch.setenv('SLURM_MEM_PER_CPU', '4096')
        monkeypatch.setenv('SLURM_CPUS_ON_NODE', '4')
    snapshot = fit.allocation()
    result = {'allocation': snapshot}
    host, env = snapshot['host'], snapshot['environment']
    src = sweep_beans.check_job(result, '987654', 16, host)
    assert src == {'cpu': 'SLURM_MEM_PER_CPU', 'node': 'SLURM_MEM_PER_NODE',
                   'explicit': 'KIRBY_JOB_MEMORY_GB'}[method]
    with pytest.raises(ValueError, match='job and host'):
        sweep_beans.check_job(result, '999999', 16, host)
    with pytest.raises(ValueError, match='job and host'):
        sweep_beans.check_job(result, '987654', 16, 'different-' + host)
    with pytest.raises(ValueError, match='memory'):
        sweep_beans.check_job(result, '987654', 64, host)
    env['KIRBY_JOB_MEMORY_GB'] = '32'
    with pytest.raises(ValueError, match='memory'):
        sweep_beans.check_job(result, '987654', 16, host)
    env.update(SLURM_MEM_PER_NODE=None, SLURM_MEM_PER_CPU=None, KIRBY_JOB_MEMORY_GB=None)
    with pytest.raises(ValueError, match='memory'):
        sweep_beans.check_job(result, '987654', 16, host)


def test_refuse_changed_published_result_and_linked_evidence(tmp_path, monkeypatch):
    from experiments.beans import evidence
    calls, cfg, fits = _saved_plan(tmp_path, SEQ, monkeypatch)
    key, spec = next(iter(fits.items()))
    path = _save(tmp_path, SEQ, key, spec, calls)
    published = json.loads(path.read_text())
    assert evidence.read(path, calls, spec, published=published) == {'features_used': 20}
    with pytest.raises(ValueError, match='result changed'):
        evidence.read(path, calls, spec, published=dict(published, seconds=9))
    item = path.parent / 'evidence' / key / 'attempt_1' / 'details.json'
    saved = item.rename(tmp_path / 'copied.json')
    item.symlink_to(saved)
    with pytest.raises(ValueError, match='local BEANS prediction'):
        evidence.read(path, calls, spec)
