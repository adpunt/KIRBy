"""The two transformations that are plain numpy, copied from f41.

Her per-series table and her per-time-step table both hold a statistic set
("TSF set: mean, standard deviation, slope") and Signatures. Neither comes from
aeon in a KIRBy run: the statistic set is thirteen lines of numpy, and aeon's
`SignatureTransformer` needs esig, which does not install on the server, so the
numpy port is used on both machines and they give the same numbers.

Both functions are copied from framework experiment f41, read in the working
tree on 2026-12-16:
`tests/experiments/framework/f41_per_series_model_scores.py`, lines 1163-1233
(`tsf_set`, `_sig_levels`, `signatures_numpy`) and
`f41_transform_to_vector_scores.py` line 253 (`n_signature_features`). The f41
scripts are not edited.

One difference from f41, and it is the one her per-time-step table asks for:
`tsf_set` takes the intervals it computes over. f41 always computes over the
whole series, its two halves and its four quarters, which is 21 features per
feature of the panel. Her per-time-step table says "mean, standard deviation,
slope" over "last N time steps", 3 per feature, so the per-time-step views pass
one interval, the whole window. f41's own behaviour is what `bounds=None`
gives.

Input to both functions is (samples, features, time steps), which is aeon's
order and f41's order, not the (samples, time steps, features) order a KIRBy
view holds. `transform_base.iter_sample_chunks` is what transposes.

The numpy port of the signatures was compared against aeon's own transformer
with esig on 2026-12-03, on seven inputs:
`/Volumes/seagate/grid_transform_scores/signature_check/signature_check_20261203_035755.json`
(shapes equal; largest absolute difference 4e-16 on Speck, 3e-16 on UCR Crop,
3e-14 on random values, 2e-9 on RoBo6's first 500 time steps, and 107 against
values of 1.6e15 on LSST). That file was read by the chat that mapped f41, not
by this one.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    'tsf_set',
    'tsf_bounds_whole_halves_quarters',
    'tsf_bounds_whole_window',
    'tsf_statistic_names',
    'n_signature_features',
    'signatures_numpy',
    'SIGNATURE_DEPTH',
    'SIGNATURE_WINDOW_DEPTH',
]

# aeon's `SignatureTransformer` defaults, which f41 reproduces: the signature is
# truncated at level 4, and the dyadic windows go 3 deep (1 + 2 + 4 + 8 = 15
# windows).
SIGNATURE_DEPTH = 4
SIGNATURE_WINDOW_DEPTH = 3

# The three statistics of her table, in the order f41 writes them out.
TSF_STATISTICS = ('mean', 'standard_deviation', 'slope')


def tsf_bounds_whole_halves_quarters(n_steps: int) -> List[Tuple[int, int]]:
    """f41's seven intervals: the whole series, its halves, its quarters.

    21 features per feature of the panel, which is the number her per-series
    table gives for the statistic set.
    """
    n_steps = int(n_steps)
    return ([(0, n_steps)]
            + [(i * n_steps // 2, (i + 1) * n_steps // 2) for i in range(2)]
            + [(i * n_steps // 4, (i + 1) * n_steps // 4) for i in range(4)])


def tsf_bounds_whole_window(n_steps: int) -> List[Tuple[int, int]]:
    """One interval, the whole window: 3 features per feature of the panel.

    This is her per-time-step table's row for the statistic set -- "mean,
    standard deviation, slope" over the "last N time steps", "3 per measurement
    per window".
    """
    return [(0, int(n_steps))]


def tsf_statistic_names(feature_names: Sequence[str],
                        bounds: Sequence[Tuple[int, int]]) -> List[str]:
    """One name per output feature, in the order `tsf_set` writes them."""
    names: List[str] = []
    for start, stop in bounds:
        for statistic in TSF_STATISTICS:
            for feature in feature_names:
                names.append(f'{feature}__{statistic}__{start}_{stop}')
    return names


def tsf_set(X: np.ndarray,
            bounds: Optional[Sequence[Tuple[int, int]]] = None) -> np.ndarray:
    """Mean, standard deviation (ddof 0) and least-squares slope per interval.

    `X` is (samples, features, time steps). With `bounds=None` the intervals
    are f41's whole series, halves and quarters. The output holds one interval
    after another, and inside one interval every feature's mean, then every
    feature's standard deviation, then every feature's slope.

    Copied from `f41_per_series_model_scores.py:1163-1177`; only the intervals
    are an argument here.
    """
    n, c, T = X.shape
    if bounds is None:
        bounds = tsf_bounds_whole_halves_quarters(T)
    feats = []
    for a, b in bounds:
        seg = X[:, :, a:max(b, a + 1)].astype(np.float64)
        t = np.arange(seg.shape[2], dtype=np.float64)
        tc = t - t.mean()
        denom = (tc ** 2).sum()
        slope = (seg * tc).sum(-1) / denom if denom > 0 else np.zeros(seg.shape[:2])
        feats += [seg.mean(-1), seg.std(-1), slope]
    return np.concatenate(feats, 1)


def n_signature_features(c: int, depth: int = SIGNATURE_DEPTH,
                         window_depth: int = SIGNATURE_WINDOW_DEPTH) -> int:
    """How many features the signatures give, from the formula alone.

    No data is read, so the size of this view is known before a single window
    is gathered. Copied from `f41_transform_to_vector_scores.py:253-255`.
    """
    d = int(c) + 1                                  # add-time channel
    return (2 ** (window_depth + 1) - 1) * sum(d ** k for k in range(1, depth + 1))


def _sig_levels(paths: np.ndarray, depth: int) -> np.ndarray:
    """Truncated signature (levels 1..depth, words in C order, as esig) of
    piecewise-linear paths (n, L, d), by Chen's identity over the increments.

    Copied from `f41_per_series_model_scores.py:1180-1202`.
    """
    n, L, d = paths.shape
    S = [np.zeros((n,) + (d,) * k) for k in range(1, depth + 1)]
    inc = np.diff(paths, axis=1)

    def outer(a, b):                  # (n, d^i) x (n, d^j) -> (n, d^(i+j))
        ia, ib = a.ndim - 1, b.ndim - 1
        return a.reshape(a.shape + (1,) * ib) * b.reshape((n,) + (1,) * ia + b.shape[1:])
    for t in range(L - 1):
        dx = inc[:, t]
        E = [dx]                                  # exp(dx): E_k = dx^(x)k / k!
        for k in range(2, depth + 1):
            E.append(outer(E[-1], dx) / k)
        new = []
        # (S (x) exp(dx))_k = S_k + E_k + sum_i S_i (x) E_(k-i)
        for k in range(1, depth + 1):
            acc = S[k - 1] + E[k - 1]
            for i in range(1, k):
                acc = acc + outer(S[i - 1], E[k - i - 1])
            new.append(acc)
        S = new
    return np.concatenate([x.reshape(n, -1) for x in S], 1)


def signatures_numpy(X: np.ndarray, depth: int = SIGNATURE_DEPTH,
                     window_depth: int = SIGNATURE_WINDOW_DEPTH) -> np.ndarray:
    """aeon SignatureTransformer defaults: augmentations basepoint then
    addtime; dyadic windows of depth 3 (1 + 2 + 4 + 8 windows, grouped by
    depth as aeon orders them); signature depth 4 without the level-0 term.

    Copied from `f41_per_series_model_scores.py:1205-1233`.
    """
    n, c, T = X.shape
    data = np.concatenate([np.zeros((n, c, 1)), X.astype(np.float64)], 2)               # basepoint
    L = data.shape[2]
    data = np.concatenate([np.broadcast_to(np.linspace(0, 1, L), (n, 1, L)), data], 1)  # addtime
    data = np.swapaxes(data, 1, 2)
    if window_depth > int(np.floor(np.log2(L))):
        raise ValueError(f'dyadic depth {window_depth} too high for length {L} '
                         '(aeon raises the same)')
    by_depth = [[] for _ in range(window_depth + 1)]

    def dyadic(length, off, dep):
        by_depth[dep].append((int(off), int(off + length)))
        if dep < window_depth:
            dyadic(length / 2, off, dep + 1)
            dyadic(length / 2, off + length / 2, dep + 1)
    dyadic(float(L), 0.0, 0)
    width = data.shape[2]
    out = []
    for group in by_depth:
        for a, b in group:
            seg = data[:, a:b]
            if seg.shape[1] < 2:
                out.append(np.zeros((n, sum(width ** k for k in range(1, depth + 1)))))
            else:
                out.append(_sig_levels(seg, depth))
    return np.concatenate(out, 1)
