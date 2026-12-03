#!/usr/bin/env python3
"""Seconds per epoch (networks) and seconds per fit (interval models) for the
candidate category-S models, on one outer fold of each S dataset.

Timing only. No score from this script is a result: the networks train for a
few batches, and every network is a plain-torch port written for timing (aeon's
networks are TensorFlow and do not import here; tsai's FCN/ResNet use kernel 7,
not 8).

One outer fold = 80% of the samples as training data, drawn at random with
seed 42 (the size KIRBy's 5 outer folds give).

Networks: time training batches for up to --net-seconds, then
seconds per epoch = seconds per batch x batches per epoch. The number of
batches measured is written next to every number.
Interval models (aeon 1.3.0, n_jobs=-1): one full fit, killed after
--interval-seconds; a killed fit is written as "> N s".

Kernel rule (Adelaide's note): a convolution window longer than the series is
dropped.

Usage:
    python tests/experiments/benchmarks/grid_s_seconds_per_fit.py --smoke
    python tests/experiments/benchmarks/grid_s_seconds_per_fit.py --part networks
    python tests/experiments/benchmarks/grid_s_seconds_per_fit.py --part intervals
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import sys
import json
import time
import argparse
import multiprocessing as mp
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[3]
OUT = Path('/Volumes/seagate/grid_s_timing')
SEED = 42


# ── Datasets: (X train of one outer fold, shape n x measurements x steps; y) ──

def _one_fold(X, y):
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(y))[: int(round(0.8 * len(y)))]
    return np.ascontiguousarray(X[idx], dtype=np.float32), np.asarray(y)[idx]


def load_lsst():
    d = np.load('/Volumes/seagate/benchmarks_protocol/lsst/lsst.npz', allow_pickle=True)
    return _one_fold(d['X'], d['y'])


def load_crop():
    base = '/Volumes/seagate/benchmarks_protocol/ucr_crop/raw/Crop/'
    a = np.vstack([np.loadtxt(base + 'Crop_TRAIN.txt'), np.loadtxt(base + 'Crop_TEST.txt')])
    return _one_fold(a[:, None, 1:], a[:, 0].astype(int))


def load_robo6():
    import pandas as pd
    base = '/Volumes/seagate/benchmarks_protocol/robo6/arrays/'
    mag = np.load(base + 'mag.npy', mmap_mode='r')
    ph = np.load(base + 'phase.npy', mmap_mode='r')
    y = pd.read_csv(base + 'meta.csv')['label'].astype('category').cat.codes.values
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.permutation(len(y))[: int(round(0.8 * len(y)))])
    X = np.stack([mag[idx], ph[idx]], axis=1).astype(np.float32)
    return np.nan_to_num(X), y[idx]


def load_speck():
    """Gohr 2019 input: 64 bits as 4 words x 16 bit positions; 1,000,000
    training pairs per round count (INTAKE_STEPS.md Part 2). 5 rounds; the round
    count does not change the shape, so the time is the same for 6 and 7."""
    sys.path.insert(0, str(ROOT / 'tests' / 'experiments' / 'benchmarks'))
    import b11_speck_published as sp
    ct, y = sp.make_pairs(1_000_000, 5, SEED)
    bits = sp.to_bits(ct).reshape(-1, 4, 16).astype(np.float32)
    return bits, y


DATASETS = {'lsst': load_lsst, 'crop': load_crop, 'robo6': load_robo6,
            'speck': load_speck}


# ── Networks, plain torch, settings from the S network table ──

def build_networks():
    import torch
    import torch.nn as nn

    def keep(ks, T):
        k = [k for k in ks if k <= T]
        return k or [min(ks)]

    class Flat(nn.Module):
        def __init__(self, c, T, n_out, sizes, drops):
            super().__init__()
            layers, d = [nn.Flatten()], c * T
            for h, p in zip(sizes, drops):
                layers += [nn.Dropout(p), nn.Linear(d, h), nn.ReLU()]
                d = h
            layers += [nn.Dropout(drops[-1] if len(drops) > len(sizes) else 0), nn.Linear(d, n_out)]
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    class AttnPool(nn.Module):
        def __init__(self, c, T, n_out, heads):
            super().__init__()
            self.score = nn.Linear(c, heads)
            self.out = nn.Linear(c * heads, n_out)

        def forward(self, x):                      # x: n x c x T
            x = x.transpose(1, 2)                  # n x T x c
            w = torch.softmax(self.score(x), dim=1)          # n x T x heads
            pooled = torch.einsum('nth,ntc->nhc', w, x).flatten(1)
            return self.out(pooled)

    def cbr(ci, co, k, dil=1):
        return nn.Sequential(nn.Conv1d(ci, co, k, padding='same', dilation=dil),
                             nn.BatchNorm1d(co), nn.ReLU())

    class FCN(nn.Module):
        def __init__(self, c, T, n_out):
            super().__init__()
            k = [8, 5, 3]
            self.net = nn.Sequential(cbr(c, 128, k[0]), cbr(128, 256, k[1]), cbr(256, 128, k[2]))
            self.out = nn.Linear(128, n_out)

        def forward(self, x):
            return self.out(self.net(x).mean(-1))

    class ResBlock(nn.Module):
        def __init__(self, ci, co, ks):
            super().__init__()
            self.body = nn.Sequential(cbr(ci, co, ks[0]), cbr(co, co, ks[1]),
                                      nn.Conv1d(co, co, ks[2], padding='same'), nn.BatchNorm1d(co))
            self.short = nn.Sequential(nn.Conv1d(ci, co, 1), nn.BatchNorm1d(co))

        def forward(self, x):
            return torch.relu(self.body(x) + self.short(x))

    class ResNet(nn.Module):
        def __init__(self, c, T, n_out):
            super().__init__()
            self.net = nn.Sequential(ResBlock(c, 64, [8, 5, 3]), ResBlock(64, 128, [8, 5, 3]),
                                     ResBlock(128, 128, [8, 5, 3]))
            self.out = nn.Linear(128, n_out)

        def forward(self, x):
            return self.out(self.net(x).mean(-1))

    class Gohr(nn.Module):
        """Gohr 2019: 1x1 conv 32 filters, `depth` residual blocks of two
        kernel-3 convs, dense 64, 64, output."""
        def __init__(self, c, T, n_out, depth):
            super().__init__()
            self.inp = cbr(c, 32, 1)
            self.blocks = nn.ModuleList([nn.Sequential(cbr(32, 32, 3), cbr(32, 32, 3))
                                         for _ in range(depth)])
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * T, 64), nn.BatchNorm1d(64),
                                      nn.ReLU(), nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                      nn.Linear(64, n_out))

        def forward(self, x):
            x = self.inp(x)
            for b in self.blocks:
                x = x + b(x)
            return self.head(x)

    class InceptionModule(nn.Module):
        def __init__(self, ci, nf, ks):
            super().__init__()
            self.bott = nn.Conv1d(ci, 32, 1, bias=False) if ci > 1 else nn.Identity()
            cb = 32 if ci > 1 else ci
            self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding='same', bias=False) for k in ks])
            self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(ci, nf, 1, bias=False))
            self.bn = nn.BatchNorm1d(nf * (len(ks) + 1))

        def forward(self, x):
            b = self.bott(x)
            return torch.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], 1)))

    class Inception(nn.Module):
        def __init__(self, c, T, n_out):
            super().__init__()
            ks = keep([40, 20, 10], T)
            nf, width = 32, 32 * (len(ks) + 1)
            self.mods = nn.ModuleList()
            self.shorts = nn.ModuleList()
            ci, res_in = c, c
            for d in range(6):
                self.mods.append(InceptionModule(ci, nf, ks))
                ci = width
                if d % 3 == 2:
                    self.shorts.append(nn.Sequential(nn.Conv1d(res_in, width, 1, bias=False),
                                                     nn.BatchNorm1d(width)))
                    res_in = width
            self.out = nn.Linear(width, n_out)

        def forward(self, x):
            res = x
            for d, m in enumerate(self.mods):
                x = m(x)
                if d % 3 == 2:
                    x = torch.relu(x + self.shorts[d // 3](res))
                    res = x
            return self.out(x.mean(-1))

    class SepConv(nn.Module):
        def __init__(self, ci, co, k, dil):
            super().__init__()
            self.dw = nn.Conv1d(ci, ci, k, padding='same', dilation=dil, groups=ci, bias=False)
            self.pw = nn.Conv1d(ci, co, 1, bias=False)
            self.bn = nn.BatchNorm1d(co)

        def forward(self, x):
            return torch.relu(self.bn(self.pw(self.dw(x))))

    class LITE(nn.Module):
        """aeon networks/_lite.py: 3 convolutions (kernel, kernel/2, kernel/4)
        plus fixed hand-crafted filters (sizes 2-64), then two separable
        convolutions (kernel/2, kernel/4; dilation 2, 4), global average."""
        def __init__(self, c, T, n_out):
            super().__init__()
            ks = keep([40, 20, 10], T)
            self.convs = nn.ModuleList([nn.Conv1d(c, 32, k, padding='same', bias=False) for k in ks])
            hk = [k for k in [2, 4, 8, 16, 32, 64] if k <= T] or [2]
            self.fixed = nn.ModuleList()
            for k in hk:
                for sign in (1, -1):
                    conv = nn.Conv1d(c, 1, k, padding='same', bias=False)
                    w = np.ones((1, c, k), dtype=np.float32)
                    w[..., np.arange(k) % 2 == 0] *= -1
                    conv.weight.data = torch.tensor(sign * w)
                    conv.weight.requires_grad_(False)
                    self.fixed.append(conv)
            width = 32 * len(ks) + len(self.fixed)
            self.bn = nn.BatchNorm1d(width)
            k2 = max(ks) // 2
            self.sep = nn.Sequential(SepConv(width, 32, max(k2, 1), 2), SepConv(32, 32, max(k2 // 2, 1), 4))
            self.out = nn.Linear(32, n_out)

        def forward(self, x):
            h = torch.relu(self.bn(torch.cat([m(x) for m in self.convs] + [m(x) for m in self.fixed], 1)))
            return self.out(self.sep(h).mean(-1))

    class RNN(nn.Module):
        def __init__(self, c, T, n_out, cell, hidden, dropout):
            super().__init__()
            self.rnn = (nn.LSTM if cell == 'lstm' else nn.GRU)(c, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hidden, n_out)

        def forward(self, x):
            h, _ = self.rnn(x.transpose(1, 2))
            return self.out(self.drop(h[:, -1]))

    class TST(nn.Module):
        """Zerveas 2021: input projection, learned positions, encoder
        layers, outputs of every time step concatenated, then linear."""
        def __init__(self, c, T, n_out, d, heads, layers=3, ff=256, dropout=0.1):
            super().__init__()
            self.proj = nn.Linear(c, d)
            self.pos = nn.Parameter(torch.zeros(1, T, d))
            enc = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=False)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.out = nn.Linear(d * T, n_out)

        def forward(self, x):
            h = self.enc(self.proj(x.transpose(1, 2)) + self.pos)
            return self.out(h.flatten(1))

    # name -> (builder(c, T, n_out), batch size, optimiser lr, ensemble size)
    return {
        'DNN, flattened':          (lambda c, T, k: Flat(c, T, k, [256, 128, 64], [0.2, 0.2, 0.2]), 256, 1e-3, 1),
        'MLP (Wang 2017), flattened': (lambda c, T, k: Flat(c, T, k, [500, 500, 500], [0.1, 0.2, 0.2, 0.3]), 16, 1e-3, 1),
        'Attention pooling, 1 head':  (lambda c, T, k: AttnPool(c, T, k, 1), 64, 1e-3, 1),
        'Attention pooling, 4 heads': (lambda c, T, k: AttnPool(c, T, k, 4), 64, 1e-3, 1),
        'FCN':                     (lambda c, T, k: FCN(c, T, k), 16, 1e-3, 1),
        'ResNet':                  (lambda c, T, k: ResNet(c, T, k), 64, 1e-2, 1),
        'Gohr ResNet, depth 1':    (lambda c, T, k: Gohr(c, T, k, 1), 5000, 2e-3, 1),
        'Gohr ResNet, depth 10':   (lambda c, T, k: Gohr(c, T, k, 10), 5000, 2e-3, 1),
        'Inception, one network':  (lambda c, T, k: Inception(c, T, k), 64, 1e-3, 1),
        'InceptionTime (5 networks)': (lambda c, T, k: Inception(c, T, k), 64, 1e-3, 5),
        'LITE, one network':       (lambda c, T, k: LITE(c, T, k), 64, 1e-3, 1),
        'LITETime (5 networks)':   (lambda c, T, k: LITE(c, T, k), 64, 1e-3, 5),
        'LSTM, 8 cells':           (lambda c, T, k: RNN(c, T, k, 'lstm', 8, 0.8), 128, 1e-3, 1),
        'LSTM, 64 cells':          (lambda c, T, k: RNN(c, T, k, 'lstm', 64, 0.8), 128, 1e-3, 1),
        'LSTM, 128 cells':         (lambda c, T, k: RNN(c, T, k, 'lstm', 128, 0.8), 128, 1e-3, 1),
        'GRU, 8 cells':            (lambda c, T, k: RNN(c, T, k, 'gru', 8, 0.8), 128, 1e-3, 1),
        'GRU, 64 cells':           (lambda c, T, k: RNN(c, T, k, 'gru', 64, 0.8), 128, 1e-3, 1),
        'GRU, 128 cells':          (lambda c, T, k: RNN(c, T, k, 'gru', 128, 0.8), 128, 1e-3, 1),
        'Transformer, width 128':  (lambda c, T, k: TST(c, T, k, 128, 16), 128, 1e-3, 1),
        'Transformer, width 64':   (lambda c, T, k: TST(c, T, k, 64, 8), 128, 1e-3, 1),
    }


def time_network(name, spec, X, y, budget_s):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    build, bs, lr, n_ens = spec
    n, c, T = X.shape
    classes, yi = np.unique(y, return_inverse=True)
    model = build(c, T, len(classes))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    bs = min(bs, n)
    batches_per_epoch = int(np.ceil(n / bs))
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(yi.astype(np.int64))
    model.train()
    done, t_first, t0 = 0, None, time.perf_counter()
    while done < batches_per_epoch:
        b = order[(done * bs) % n:(done * bs) % n + bs]
        opt.zero_grad()
        loss_fn(model(Xt[b]), yt[b]).backward()
        opt.step()
        done += 1
        if done == 1:            # first batch carries one-off set-up cost; not counted
            t_first = time.perf_counter()
            if batches_per_epoch == 1:
                break
        elif time.perf_counter() - t0 > budget_s:
            break
    measured = max(done - 1, 1)
    sec_batch = (time.perf_counter() - (t_first if done > 1 else t0)) / measured
    return {'model': name, 'batch_size': bs, 'batches_per_epoch': batches_per_epoch,
            'batches_timed': measured, 'networks_in_ensemble': n_ens,
            'sec_per_epoch': sec_batch * batches_per_epoch * n_ens,
            'n_parameters': int(sum(p.numel() for p in model.parameters()))}


# ── Interval models (aeon 1.3.0 defaults, n_jobs=-1, seed 42) ──

INTERVAL_MODELS = ['TSF', 'RISE', 'STSF', 'R-STSF', 'CIF', 'DrCIF', 'QUANT']


def _make_interval(name):
    from aeon.classification.interval_based import (
        TimeSeriesForestClassifier, RandomIntervalSpectralEnsembleClassifier,
        SupervisedTimeSeriesForest, RSTSF, CanonicalIntervalForestClassifier,
        DrCIFClassifier, QUANTClassifier)
    kw = dict(random_state=SEED)
    return {
        'TSF': lambda: TimeSeriesForestClassifier(n_jobs=-1, **kw),
        'RISE': lambda: RandomIntervalSpectralEnsembleClassifier(n_jobs=-1, **kw),
        'STSF': lambda: SupervisedTimeSeriesForest(n_jobs=-1, **kw),
        'R-STSF': lambda: RSTSF(n_jobs=-1, **kw),
        'CIF': lambda: CanonicalIntervalForestClassifier(n_jobs=-1, **kw),
        'DrCIF': lambda: DrCIFClassifier(n_jobs=-1, **kw),
        'QUANT': lambda: QUANTClassifier(random_state=SEED),
    }[name]()


def _fit_child(name, ds, q):
    X, y = DATASETS[ds]()
    t = time.perf_counter()
    _make_interval(name).fit(X.astype(np.float64), y)
    q.put(time.perf_counter() - t)


def time_interval(name, ds, budget_s):
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    p = ctx.Process(target=_fit_child, args=(name, ds, q))
    p.start()
    p.join(budget_s + 600)          # loading RoBo6 or Speck takes minutes, not counted in the fit
    if p.is_alive():
        p.terminate()
        p.join()
        return {'model': name, 'sec_per_fit': None, 'killed_after_s': budget_s}
    if q.empty():
        return {'model': name, 'sec_per_fit': None, 'error': f'exit code {p.exitcode}'}
    s = q.get()
    if s > budget_s:
        return {'model': name, 'sec_per_fit': None, 'killed_after_s': budget_s, 'finished_s': s}
    return {'model': name, 'sec_per_fit': s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['networks', 'intervals', 'both'], default='both')
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS))
    ap.add_argument('--net-seconds', type=float, default=60)
    ap.add_argument('--interval-seconds', type=float, default=1800)
    ap.add_argument('--smoke', action='store_true', help='LSST only, 2 s per network, no intervals')
    a = ap.parse_args()
    if a.smoke:
        a.datasets, a.net_seconds, a.part = ['lsst'], 2, 'networks'
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = OUT / f"seconds_{'smoke_' if a.smoke else ''}{a.part}_{stamp}.jsonl"
    print('writing', out, flush=True)
    for ds in a.datasets:
        if a.part in ('networks', 'both'):
            import torch
            print(f'== {ds}: loading', flush=True)
            X, y = DATASETS[ds]()
            print(f'== {ds}: train {X.shape}, torch threads {torch.get_num_threads()}', flush=True)
            for name, spec in build_networks().items():
                try:
                    r = time_network(name, spec, X, y, a.net_seconds)
                except Exception as e:  # noqa: BLE001  (e.g. out of memory: written, not hidden)
                    r = {'model': name, 'error': f'{type(e).__name__}: {str(e)[:200]}'}
                r.update(dataset=ds, part='network', n_train=int(len(y)),
                         shape=list(X.shape))
                print(json.dumps(r), flush=True)
                with open(out, 'a') as f:
                    f.write(json.dumps(r) + '\n')
            del X, y
        if a.part in ('intervals', 'both'):
            for name in INTERVAL_MODELS:
                r = time_interval(name, ds, a.interval_seconds)
                r.update(dataset=ds, part='interval')
                print(json.dumps(r), flush=True)
                with open(out, 'a') as f:
                    f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
