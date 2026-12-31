"""Training-only DiffTW comparison for Crop, following arXiv:2606.23472, §3.4.

The authors release pairwise alignment demonstrations. Their UCR driver,
choice of training pairs and exact Crop parameters are not in the release.
The two proposals retain the paper and demonstration optimizers separately.
"""
from time import perf_counter

import numpy as np


def candidates():
    for optimizer, steps in (('adam', 20), ('sgd', 19)):
        yield 'knn1_difftw', dict(
            revision='1b707ce4f7041b5e749df6e1be60778e4d3583f4',
            lambdas_logspace=[-2, 3, 100], bandwidth_linspace=[1/30, 1/5, 10],
            random_features=50, frequency_seed=3, initial_seed=3,
            initial_mean=0.001, initial_sd=0.001, learning_rate=1/512,
            optimizer=optimizer, integration_steps=steps, tuning_iterations=20,
            iterations=10, validation='even_odd', pairs='two_disjoint_pairs_per_class',
            tie='source_position')


def _projection(s, bandwidth):
    """Fourier basis with the two endpoint constraints in difftw.proj_kernel."""
    count = s['random_features']
    freq = np.random.RandomState(s['frequency_seed']).normal(size=count) / bandwidth
    z = np.outer([0., 1.], freq)
    endpoints = np.concatenate([np.cos(z), np.sin(z)], axis=1) / np.sqrt(count)
    proj = np.eye(2*count) - endpoints.T @ np.linalg.inv(endpoints @ endpoints.T) @ endpoints
    w, u = np.linalg.eigh(proj)
    keep = w >= 1e-14
    return freq, (np.sqrt(w[keep])[:, None] * u[:, keep].T) / np.sqrt(count)


def _objective(a, b, beta, reg, basis, steps):
    """For each pair warp the query times, then interpolate the training signal."""
    import torch

    freq, proj = basis
    coeff = beta @ proj
    time = torch.linspace(0, 1, a.shape[1], device=a.device, dtype=a.dtype).expand_as(a)
    for _ in range(steps):
        angles = time[..., None] * freq
        features = torch.cat((angles.cos(), angles.sin()), dim=-1)
        velocity = torch.bmm(features, coeff.unsqueeze(-1)).squeeze(-1)
        time = torch.clamp(time + velocity / steps, 0, 1)
    index = time * (b.shape[1] - 1)
    lo = index.long().clamp(max=b.shape[1]-2)
    left, right = b.gather(1, lo), b.gather(1, lo+1)
    warped = left + (index-lo) * (right-left)
    return (warped-a).square().mean(1) + reg*beta.square().sum(1)


def _optimize(s, a, b, reg, basis, iterations, validation=None):
    import torch

    rng = np.random.RandomState(s['initial_seed'])
    start = rng.normal(s['initial_mean'], s['initial_sd'], size=len(basis[1]))
    beta = torch.as_tensor(start, device=a.device).repeat(len(a), 1).requires_grad_()
    opt = (torch.optim.Adam([beta], lr=s['learning_rate'], eps=1e-7) if s['optimizer'] == 'adam'
           else torch.optim.SGD([beta], lr=s['learning_rate']))
    for _ in range(iterations):
        opt.zero_grad()
        losses = _objective(a, b, beta, reg, basis, s['integration_steps'])
        losses.sum().backward()
        opt.step()
    with torch.no_grad():
        if validation is not None:
            a, b = validation
        result = _objective(a, b, beta, reg, basis, s['integration_steps'])
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite DiffTW objective')
        return result


def _pairs(y, seed):
    rng = np.random.RandomState(seed)
    if np.unique(y, return_counts=True)[1].min() < 4:
        raise ValueError('DiffTW needs four training samples per class')
    return np.array([rng.choice(np.flatnonzero(y == c), size=4, replace=False)
                     for c in np.unique(y)])


def predict(s, x, y, z, seed, *, batch=128):
    """Process training comparisons in batches without excluding any neighbor."""
    import torch

    start = perf_counter()
    if x.shape[1:] != (46, 1) or x.shape[1:] != z.shape[1:]:
        raise ValueError('DiffTW aligns two univariate Crop signals')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pairs = _pairs(y, seed)
    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)
    train = tensor(x[..., 0])
    signals = train[pairs].reshape(len(pairs), 2, 2, 46).mean(2)
    a, b = signals.unbind(1)
    # Each class contributes equally. The two folds refer to temporal indices.
    first = torch.cat((a[:, ::2], a[:, 1::2]))
    second = torch.cat((b[:, ::2], b[:, 1::2]))
    held = tuple(torch.cat(t.chunk(2)[::-1]) for t in (first, second))
    score = float('inf')
    for bandwidth in np.linspace(*s['bandwidth_linspace']):
        basis = tuple(map(tensor, _projection(s, bandwidth)))
        for lam in np.logspace(*s['lambdas_logspace']):
            loss = _optimize(s, first, second, lam, basis, s['tuning_iterations'], held)
            value = float(loss.mean())
            if value < score:
                best_basis, best_lam, best_bw, score = basis, float(lam), float(bandwidth), value
    ready = perf_counter()
    pred = []
    for query in tensor(z[..., 0]):
        best = float('inf')
        for j in range(0, len(y), batch):
            targets = train[j:j+batch]
            loss = _optimize(s, query.expand_as(targets), targets, best_lam, best_basis, s['iterations'])
            value, offset = loss.min(dim=0)
            if float(value) < best:
                best, index = float(value), j+int(offset)
        pred.append(y[index])
    return np.asarray(pred), dict(fit_seconds=ready-start, predict_seconds=perf_counter()-ready,
                                  training_indices=pairs.tolist(), bandwidth=best_bw,
                                  regularization=best_lam, objective=score, device=device)
