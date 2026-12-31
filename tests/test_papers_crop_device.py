"""Device and fit identity checks on closed settings. No CUDA work is launched."""
from copy import deepcopy

import pytest

from test_papers_crop_sweep import DIRECT, VECTOR, RF, request, settings_for
from experiments.papers import (crop_activations, crop_additions, crop_embeddings,
                                crop_fit, crop_inventory, crop_models, crop_sweep,
                                model_sweep as sweep, sweep_resources)


def test_device_isolation(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    fit = request('gru_84', dict(crop_models.full('sequence')['gru_84'], epochs=1),
                  split='unique_sequence')
    original, = sweep.units(DIRECT, settings_for(DIRECT, fit))
    cuda = deepcopy(fit)
    cuda['configuration']['device'] = 'cuda'
    st = settings_for(DIRECT, fit, cuda)
    units = sweep.units(DIRECT, st)
    key, = units.keys() - {original}
    assert sweep_resources.for_fit(st, DIRECT, original) == 'cpu'
    assert sweep_resources.for_fit(st, DIRECT, key) == 'gpu'
    with pytest.raises(ValueError, match='HTC'):
        sweep_resources.check(st, DIRECT, key, 'cpu')
    with pytest.raises(ValueError, match='requires an HTC GPU'):
        sweep_resources.check({sweep.SMOKE: True}, DIRECT, key, 'cpu', wanted='gpu')
    with pytest.raises(RuntimeError, match='visible GPU'):
        crop_fit._check_device(units[key])
    bad = request('rf', RF)
    for device, view in [('cuda', 'cpu'), ('cpu', 'cuda'), ('unknown', 'cpu')]:
        bad['configuration'].update(device=device, view_device=view)
        with pytest.raises(ValueError):
            crop_sweep.specification(VECTOR, bad)


def test_encoder_routes_the_job():
    ts2vec = dict(crop_embeddings.candidates('sequence'))['ts2vec']
    base = request('quant_386', crop_models.full('sequence')['quant_386'], 'ts2vec', ts2vec,
                   split='unique_sequence')
    cpu = crop_sweep.specification(DIRECT, base)
    base['configuration']['view_device'] = 'cuda'
    gpu = crop_sweep.specification(DIRECT, base)
    assert crop_fit.view_identity(cpu) != crop_fit.view_identity(gpu)
    assert sweep_resources.device(cpu) == 'cpu' and sweep_resources.device(gpu) == 'gpu'
    raw = request('quant_386', crop_models.full('sequence')['quant_386'], split='unique_sequence')
    name = 'tempcnn_pca_2'
    s = crop_activations.settings(name, 'tempcnn', inner_folds=2, inner_seed=12)
    augmented = crop_additions.request(raw, name, s, budget=2, donor_device='cuda')
    settings = settings_for(DIRECT, raw, augmented)
    assert [sweep_resources.device(f) for f in sweep.units(DIRECT, settings).values()] == ['cpu', 'gpu']
    from test_papers_crop_inventory import direct
    example = direct()
    example['cases']['default']['model'] = 'gru_84'
    example['cases']['default']['settings'] = dict(crop_models.full('sequence')['gru_84'], epochs=1)
    example['cases']['default']['device'] = 'cuda'
    options, record = crop_inventory.build(DIRECT, **example)
    assert crop_inventory.verify(DIRECT, record, {sweep.STEP: {DIRECT: options}}) == (5, 3)


def test_cuda_evidence():
    for placement in ('cuda', 'cuda:0', ['/job:localhost/replica:0/task:0/device:GPU:0']):
        crop_fit._confirm_cuda('classifier', dict(device=placement))
    for invalid in (None, 'cpu', [], ['cuda:0', 'cpu'], ['/device:CPU:0']):
        with pytest.raises(ValueError, match='did not confirm'):
            crop_fit._confirm_cuda('classifier', dict(device=invalid))


def test_distance_and_logistic_requests():
    from experiments.papers import crop_transfer
    for name, settings in crop_transfer.candidates('sequence'):
        if name not in ('knn1_difftw', 'multirocket_source'):
            continue
        fit = request(name, settings)
        fit['configuration']['device'] = 'cuda'
        if name == 'multirocket_source' and settings['classifier'] == 'ridge':
            with pytest.raises(ValueError, match='CUDA classifier'):
                crop_sweep.specification(DIRECT, fit)
        else:
            assert sweep_resources.device(crop_sweep.specification(DIRECT, fit)) == 'gpu'
