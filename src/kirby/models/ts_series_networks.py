"""Per-series networks from F41 build_network, kept importable for saved fits."""
import numpy as np
import torch
from torch import nn


def bn(ch):
    return nn.BatchNorm1d(ch, eps=1e-3, momentum=0.01)


def cbr(ci, co, k):
    return nn.Sequential(nn.Conv1d(ci, co, k, padding='same'), bn(co), nn.ReLU())


def keep_kernels(ks, length):
    return [k for k in ks if k <= length] or [min(ks)]


class ResBlock(nn.Module):
    def __init__(self, ci, co, ks):
        super().__init__()
        self.body = nn.Sequential(
            cbr(ci, co, ks[0]),
            cbr(co, co, ks[1]),
            nn.Conv1d(co, co, ks[2], padding='same'),
            bn(co),
        )
        # Wang 2017 / dl-4-tsc: 1x1 convolution + BN when channels change, else BN only
        self.short = nn.Sequential(nn.Conv1d(ci, co, 1), bn(co)) if ci != co else bn(co)

    def forward(self, x):
        return torch.relu(self.body(x) + self.short(x))


class ResNet(nn.Module):
    def __init__(self, c, n_out, filters, ks):
        super().__init__()
        f = filters
        self.net = nn.Sequential(
            ResBlock(c, f[0], ks), ResBlock(f[0], f[1], ks), ResBlock(f[1], f[2], ks)
        )
        self.out = nn.Linear(f[2], n_out)

    def forward(self, x):
        return self.out(self.net(x).mean(-1))


class SepConv(nn.Module):
    def __init__(self, ci, co, k, dil):
        super().__init__()
        self.dw = nn.Conv1d(ci, ci, k, padding='same', dilation=dil, groups=ci, bias=False)
        self.pw = nn.Conv1d(ci, co, 1, bias=False)
        self.bn = bn(co)

    def forward(self, x):
        return torch.relu(self.bn(self.pw(self.dw(x))))


class LITE(nn.Module):
    """aeon networks/_lite.py: kernels 40, 20, 10 (linear, no bias) plus
    fixed increase/decrease/peak filters, BN, ReLU; then separable
    convolutions kernel 20 dilation 2 and kernel 10 dilation 4; GAP."""

    def __init__(self, c, T, n_out, nf, k0):
        super().__init__()
        ks = keep_kernels([k0 // 2**i for i in range(3)], T)
        self.convs = nn.ModuleList([nn.Conv1d(c, nf, k, padding='same', bias=False) for k in ks])
        fixed = []
        sizes = [2, 4, 8, 16, 32, 64]
        for k in sizes:  # increasing detection
            if k <= T:
                w = np.ones(k, dtype=np.float32)
                w[np.arange(k) % 2 == 0] *= -1
                fixed.append(w)
        for k in sizes:  # decreasing detection
            if k <= T:
                w = np.ones(k, dtype=np.float32)
                w[np.arange(k) % 2 > 0] *= -1
                fixed.append(w)
        for k in sizes[1:]:  # peak detection, length k + k//2
            L = k + k // 2
            if L > T:
                continue
            w = np.zeros(L, dtype=np.float32)
            left = (np.linspace(0, 1, k // 4 + 1)[1:] ** 2).astype(np.float32)
            right = left[::-1]
            w[0 : k // 4] = -left
            w[k // 4 : k // 2] = -right
            w[k // 2 : 3 * k // 4] = 2 * left
            w[3 * k // 4 : k] = 2 * right
            w[k : 5 * k // 4] = -left
            w[5 * k // 4 :] = -right
            fixed.append(w)
        self.fixed = nn.ModuleList()
        for w in fixed:
            conv = nn.Conv1d(c, 1, len(w), padding='same', bias=False)
            conv.weight.data = torch.tensor(np.broadcast_to(w, (1, c, len(w))).copy())
            conv.weight.requires_grad_(False)
            self.fixed.append(conv)
        width = nf * len(ks) + len(self.fixed)
        self.bn = bn(width)
        k2 = k0 // 2
        self.sep = nn.Sequential(SepConv(width, nf, k2, 2), SepConv(nf, nf, k2 // 2, 4))
        self.out = nn.Linear(nf, n_out)

    def forward(self, x):
        parts = [m(x) for m in self.convs]
        if len(self.fixed):
            parts.append(torch.relu(torch.cat([m(x) for m in self.fixed], 1)))
        h = torch.relu(self.bn(torch.cat(parts, 1)))
        return self.out(self.sep(h).mean(-1))


class GRU(nn.Module):
    def __init__(self, channels, outputs, units, dropout):
        super().__init__()
        self.rnn = nn.GRU(channels, units, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(units, outputs)

    def forward(self, x):
        h, _ = self.rnn(x.transpose(1, 2))
        return self.out(self.drop(h[:, -1]))


def make_network(architecture, channels, steps, outputs, units, dropout):
    if architecture == 'gru':
        return GRU(channels, outputs, units, dropout)
    if architecture == 'resnet':
        net = ResNet(channels, outputs, [64, 64, 64], [7, 5, 3])
    elif architecture == 'lite':
        net = LITE(channels, steps, outputs, 32, 40)
    else:
        raise ValueError(f'Unknown per-series network {architecture!r}')
    for layer in net.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)) and layer.weight.requires_grad:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return net
