"""UCR embedding comparisons from the TS2Vec appendix, trained within a Crop split."""
from copy import deepcopy
import math

import numpy as np

from . import crop_sources


_TL = 'UnsupervisedScalableRepresentationLearningTimeSeries'
_TL_FILES = ('networks/causal_cnn.py', 'losses/triplet_loss.py', 'default_hyperparameters.json')
_TC_FILES = ('config_files/HAR_Configs.py', 'models/attention.py', 'models/model.py',
             'models/TC.py', 'models/loss.py', 'dataloader/augmentations.py')
_TST_FILES = ('src/models/ts_transformer.py', 'src/datasets/dataset.py')
SETTINGS = {
    't_loss': dict(revision='4aff59229113368ace606ad76e149a7916daa6f9',
                   code_sha256='93556b96087ae51a91f1135cea24e6afca5c4cfe15327de0bd3b7859c7a8cd54',
                   batch_size=10, depth=10, channels=40, kernel_size=3, reduced_size=160,
                   output_dims=320, iterations=1500, lr=0.001, negatives=10, negative_penalty=1,
                   compared_length=None, scaling='train_mean_sd', reduction='temporal_max_linear'),
    'ts_tcc': dict(revision='15bdfd6eced6aeb6c638839828effe1b4b2ea391',
                   code_sha256='af532532bf75534fb6e649fe937fa847f25dc386ff3955eeca0c504f5fa567cb',
                   settings='HAR', output_dims=320, epochs=40, batch_size=128, lr=0.0003,
                   betas=[0.9, 0.99], weight_decay=0.0003, temporal_weight=1,
                   context_weight=0.7, reduction='temporal_max'),
    'tst': dict(revision='823935f1657d04503cd412e1f30d58a20f37e0f5',
                code_sha256='f999b93398c7923b6651822d036611fd5a20f9cbd3b84c3e352eb91e9ba52b4c',
                output_dims=320, layers=3, heads=8, inner=256, dropout=0.1, mask_ratio=0.15,
                mean_mask_length=3, mask_distribution='geometric', mask_mode='separate',
                activation='gelu', normalization='BatchNorm', position='fixed', subsample=1,
                epochs=400, batch_size=64, lr=0.001, validation_fraction=0.2, val_interval=2,
                scaling='inner_train_mean_sample_sd', gradient_limit=4.0, inference_batch=1),
    'tnc': dict(revision='6ede058e6b4092a3daea7ef99d0107fb69b6ee6e',
                encoder='b0088e14a99706c05451316dc6db8d3da9351163', output_dims=320,
                epochs=151, batch_size=5, lr=1e-5, weight_decay=1e-4, validation_fraction=0.2,
                samples_per_window=10, augmentation=7, weight=0.05, window_size=None),
}


def candidates(kind):
    if kind == 'vector':
        yield from ((n, deepcopy(SETTINGS[n])) for n in ('t_loss', 'ts_tcc'))
    else:
        yield 't_loss', dict(SETTINGS['t_loss'], reduction='none')
    yield 'tst', dict(SETTINGS['tst'], reduction='temporal_max' if kind == 'vector' else 'none')


def tnc_settings(kind):
    return dict(SETTINGS['tnc'], reduction='temporal_max' if kind == 'vector' else 'none')


def standardize(train, test, sample_sd=0):
    mean = float(train.mean(dtype=np.float64))
    sd = float(train.std(ddof=sample_sd, dtype=np.float64))
    denominator = sd if sd > 0 else 1.
    return (train-mean)/denominator, (test-mean)/denominator, dict(mean=mean, sd=sd)


def _update(loss, optimizer, clip=None):
    import torch

    if not torch.isfinite(loss):
        raise ValueError('Nonfinite Crop pretraining loss')
    optimizer.zero_grad()
    loss.backward()
    if clip:
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]['params'], clip)
    optimizer.step()


def _extract(net, data, device, extract, *, dtype=None, batch_size=64):
    import torch

    net.eval()
    with torch.no_grad():
        return torch.cat([extract(torch.as_tensor(data[i:i+batch_size], dtype=dtype or torch.float32,
                                                  device=device)).cpu()
                          for i in range(0, len(data), batch_size)]).numpy()


def _t_loss(x, z, s, device, *, iterations):
    import torch

    with crop_sources.modules(_TL, _TL_FILES, s['code_sha256']) as src:
        net = src['networks.causal_cnn'].CausalCNNEncoder(
            1, s['channels'], s['depth'], s['reduced_size'], s['output_dims'], s['kernel_size']
        ).double().to(device)
        criterion = src['losses.triplet_loss'].TripletLoss(
            s['compared_length'], s['negatives'], s['negative_penalty'])
    a, b, scale = standardize(x.astype('float64'), z.astype('float64'))
    train = torch.as_tensor(a.transpose(0, 2, 1), device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=s['lr'])
    step = 0
    while step < iterations:
        for ix in torch.randperm(len(train)).split(s['batch_size']):
            _update(criterion(train[ix], net, train), optimizer)
            step += 1
            if step == iterations:
                break
    # The first module is the causal CNN before temporal maximum and projection.
    encode = net if s['reduction'] == 'temporal_max_linear' else (
        lambda batch: net.network[0](batch).transpose(1, 2))
    values = [_extract(net, data.transpose(0, 2, 1), device, encode, dtype=torch.float64)
              for data in (a, b)]
    return *values, dict(iterations=step, scaling=scale)


def _permutation(x, maximum):
    # NumPy no longer permutes a ragged list. Shuffle the segment indices.
    output = np.empty_like(x)
    positions = np.arange(x.shape[2])
    for i, count in enumerate(np.random.randint(1, maximum, size=len(x))):
        cuts = np.sort(np.random.choice(len(positions)-2, count-1, replace=False))
        parts = np.split(positions, cuts)
        order = np.concatenate([parts[j] for j in np.random.permutation(count)])
        output[i] = x[i][:, order]
    return output


def _ts_tcc(x, z, s, device, *, epochs):
    import torch
    import torch.nn.functional as F

    if len(x) < s['batch_size']:
        raise ValueError('TS-TCC needs at least one full training batch')
    with crop_sources.modules('TS-TCC', _TC_FILES, s['code_sha256']) as src:
        cfg = src['config_files.HAR_Configs'].Config()
        cfg.input_channels, cfg.num_classes, cfg.final_out_channels = 1, 24, s['output_dims']
        cfg.features_len = 8  # 46 -> 24 -> 13 -> 8 with the HAR padding
        net = src['models.model'].base_Model(cfg).to(device)
        temporal = src['models.TC'].TC(cfg, device).to(device)
        contrast = src['models.loss'].NTXentLoss(
            device, s['batch_size'], cfg.Context_Cont.temperature, cfg.Context_Cont.use_cosine_similarity)
        aug = src['dataloader.augmentations']
    optimizer = torch.optim.Adam([*net.parameters(), *temporal.parameters()], lr=s['lr'],
                                 betas=tuple(s['betas']), weight_decay=s['weight_decay'])
    seq = x.transpose(0, 2, 1)
    weak = aug.scaling(seq, cfg.augmentation.jitter_scale_ratio)
    strong = aug.jitter(_permutation(seq, cfg.augmentation.max_seg), cfg.augmentation.jitter_ratio)
    for _ in range(epochs):
        for ix in torch.randperm(len(x)).split(s['batch_size']):
            if len(ix) != s['batch_size']:  # drop_last in the published training loader
                continue
            u, v = [F.normalize(net(torch.as_tensor(t[ix.numpy()], device=device,
                                                    dtype=torch.float32))[1], dim=1)
                    for t in (weak, strong)]
            p, i = temporal(u, v)
            q, j = temporal(v, u)
            loss = (p+q)*s['temporal_weight'] + contrast(i, j)*s['context_weight']
            _update(loss, optimizer)
    values = [_extract(net, a, device, lambda t: net(t.transpose(1, 2))[1].amax(2))
              for a in (x, z)]
    return *values, dict(epochs=epochs, encoded_steps=cfg.features_len)


def _tst(x, z, s, device, groups, seed, *, epochs):
    import torch
    from .crop_networks import validation

    tr, va = validation(np.arange(len(x)), s['validation_fraction'], seed, groups)
    raw_train, valid, scale = standardize(x[tr], x[va], sample_sd=1)
    with crop_sources.modules('mvts_transformer', _TST_FILES, s['code_sha256']) as src:
        net = src['src.models.ts_transformer'].TSTransformerEncoder(
            1, x.shape[1], s['output_dims'], s['heads'], s['layers'], s['inner'], s['dropout'],
            s['position'], s['activation'], s['normalization']).to(device)
        noise = src['src.datasets.dataset'].noise_mask
    optimizer = torch.optim.Adam(net.parameters(), lr=s['lr'])

    def forward(t):
        return net(t, torch.ones(t.shape[:2], dtype=torch.bool, device=device))

    def masked(values, fit):
        net.train(fit)
        total, n = 0., 0
        for ix in torch.randperm(len(values)).split(s['batch_size']):
            query = torch.as_tensor(values[ix.numpy()], dtype=torch.float32, device=device)
            keep = np.stack([noise(values[i], s['mask_ratio'], s['mean_mask_length'],
                                   s['mask_mode'], s['mask_distribution']) for i in ix.tolist()])
            keep = torch.as_tensor(keep, device=device)
            if keep.all():
                continue
            diff = (forward(query*keep) - query)[~keep]
            loss = diff.square().mean()
            if fit:
                _update(loss, optimizer, s['gradient_limit'])
            total += float(loss.detach()) * diff.numel()
            n += diff.numel()
        if not n or not math.isfinite(total):
            raise ValueError('TST needs finite masked time steps')
        return total/n

    best = np.inf
    for epoch in range(1, epochs+1):
        masked(raw_train, True)
        if epoch in (1, epochs) or epoch % s['val_interval'] == 0:
            with torch.no_grad():
                score = masked(valid, False)
            if score < best:
                best, selected, state = score, epoch, deepcopy(net.state_dict())
    net.load_state_dict(state)
    net.output_layer = torch.nn.Identity()
    def encode(t):
        tokens = forward(t)
        return tokens if s['reduction'] == 'none' else tokens.amax(1)
    # Changing the batch length changed a held-out feature by 4.03e-5 on CPU.
    values = [_extract(net, (a-scale['mean'])/(scale['sd'] or 1.), device, encode,
                       batch_size=s['inference_batch']) for a in (x, z)]
    return *values, dict(epochs=epochs, selected_epoch=selected, scaling=scale,
                         validation_indices=va.tolist())


def _tnc_windows(series, s):
    """Temporal Neighborhood Coding sampling with the waveform stationarity test."""
    from statsmodels.tsa.stattools import adfuller

    size = s['window_size']
    count, half, length = s['samples_per_window'], size//2, len(series)
    t = np.random.randint(2*size, length-2*size)
    for epsilon in (1, 2, 3):
        k = epsilon * size
        try:
            p = adfuller(series[max(0, t-k):t+k])[1]
        except ValueError:
            p = 0.6  # the waveform implementation's fallback
        if not np.isfinite(p) or p >= 0.01:
            break
    delta = 5*epsilon*size
    near = np.clip((t+np.random.randn(count)*epsilon*size).astype(int), half+1, length-half)
    if t > length/2:
        far = np.random.randint(half, max(t-delta+1, half+1), count)
    else:
        far = np.random.randint(min(t+delta, length-size-1), length-half, count)
    offsets = np.arange(-half, half)
    return series[np.stack((np.full(count, t), near, far))[:, :, None]+offsets]


def _tnc(x, z, s, device, groups, seed, *, epochs):
    import torch
    from torch import nn
    from .crop_networks import validation
    from .crop_embeddings import _ts2vec_class

    net = _ts2vec_class()(input_dims=1, output_dims=s['output_dims'], device=device)._net
    d = s['output_dims']
    discriminator = nn.Sequential(nn.Linear(2*d, 4*d), nn.ReLU(), nn.Dropout(0.5), nn.Linear(4*d, 1))
    for layer in (discriminator[0], discriminator[-1]):
        nn.init.xavier_uniform_(layer.weight)
    discriminator.to(device)
    optimizer = torch.optim.Adam([*net.parameters(), *discriminator.parameters()],
                                 lr=s['lr'], weight_decay=s['weight_decay'])
    loss_fn = nn.BCEWithLogitsLoss()
    tr, va = validation(np.arange(len(x)), s['validation_fraction'], seed, groups)

    def epoch(indices, fit):
        net.train(fit)
        discriminator.train(fit)
        losses = []
        order = np.random.permutation(np.tile(indices, s['augmentation']))
        for i in range(0, len(order), s['batch_size']):
            v = np.stack([_tnc_windows(x[j, :, 0], s) for j in order[i:i+s['batch_size']]], axis=1)
            batch = torch.as_tensor(v, dtype=torch.float32, device=device).reshape(3, -1, s['window_size'], 1)
            # TS2Vec writes its NaN mask into the input in place. Slices of a
            # single tensor share a version counter, including disjoint slices.
            a, b, c = [net(t.clone(), mask='all_true').amax(1) for t in batch]
            positive = discriminator(torch.cat((a, b), dim=1))
            negative = discriminator(torch.cat((a, c), dim=1))
            loss = (loss_fn(positive, torch.ones_like(positive)) +
                    loss_fn(negative, torch.full_like(negative, s['weight']))) / 2
            if fit:
                _update(loss, optimizer)
            losses.append(float(loss.detach()))
        return float(np.mean(losses))

    best = np.inf
    for i in range(epochs):
        epoch(tr, True)
        with torch.no_grad():
            score = epoch(va, False)
        if not np.isfinite(score):
            raise ValueError('Nonfinite TNC validation loss')
        if score < best:
            best, selected, state = score, i, deepcopy(net.state_dict())
    net.load_state_dict(state)
    def encode(t):
        tokens = net(t, mask='all_true')
        return tokens if s['reduction'] == 'none' else tokens.amax(1)
    values = [_extract(net, values, device, encode) for values in (x, z)]
    return *values, dict(epochs=epochs, selected_epoch=selected+1, validation_indices=va.tolist())


def train(name, s, x, z, device, groups, seed):
    if name == 't_loss':
        return _t_loss(x, z, s, device, iterations=s['iterations'])
    if name == 'ts_tcc':
        return _ts_tcc(x, z, s, device, epochs=s['epochs'])
    return {'tst': _tst, 'tnc': _tnc}[name](x, z, s, device, groups, seed, epochs=s['epochs'])
