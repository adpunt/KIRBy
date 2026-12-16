"""Her rule for a convolution's kernel window length, written once.

Her words, 2026-12-02 (`S_AND_T_IMPLEMENTATION/02_her_decisions.md` line 78):

    "Note: In cases like LSST where the time steps per slice is smaller than
    the kernel window length, drop that kernel window (or if it's for some
    reason selected as the default, cut it in half)"

So the rule has two halves, and which half fires depends on whether the layer
has another kernel window length to fall back on:

- a layer offering SEVERAL kernel window lengths (the Inception and LITE
  families) drops the ones longer than the time steps per slice;
- a kernel window length the layer would use anyway -- its default, and the
  only one it has -- is cut in half instead, because dropping it would leave
  the layer with no convolution at all. Halving repeats until the length fits,
  so one call settles a kernel of 40 on a window of 8 time steps.

A layer offering several lengths of which EVERY one is longer than the slice is
neither half of her sentence: the drop half empties the layer and the halving
half is for a default. This file used to halve the shortest of them, which is a
third branch she did not write; it raises now instead.

`fit_kernel_windows` is the whole rule, and every network in this package with
kernels calls it. Per-series FCN gives one length per layer with
`layer_default=True`, so its 8, 5, 3 become 8, 5, 3 on any series of 8 or more
time steps and are halved below that. f41's own `keep_kernels`
(`tests/experiments/framework/f41_per_series_model_scores.py:569-573`) is the
drop half only, and f41's FCN never calls it; the halving half is this file's
reason to exist.
"""
from typing import List, NamedTuple, Sequence

__all__ = ['KernelWindows', 'fit_kernel_windows', 'halve_kernel_window']


class KernelWindows(NamedTuple):
    """What the rule did to one layer's kernel window lengths.

    kernels : the lengths the layer is built with, in the order given
    dropped : the lengths removed because they were longer than the slice
    halved  : (asked, used) for each length cut in half, so the model can
        report which kernel the rule shortened and to what
    """
    kernels: List[int]
    dropped: List[int]
    halved: List[tuple]

    @property
    def fired(self) -> bool:
        """True when the rule changed this layer."""
        return bool(self.dropped) or bool(self.halved)

    def note(self) -> str:
        """One line for a model's notes, empty when the rule changed nothing."""
        parts = []
        if self.dropped:
            parts.append('dropped kernel window(s) '
                         + ', '.join(str(k) for k in self.dropped))
        if self.halved:
            parts.append('halved ' + ', '.join(f'{a} to {b}'
                                               for a, b in self.halved))
        return '; '.join(parts)


def halve_kernel_window(kernel: int, n_time_steps: int) -> int:
    """A kernel window length cut in half until it fits the time steps.

    Integer division, floored at 1. 40 on a window of 8 time steps gives 5
    (40, 20, 10, 5); 8 on a window of 8 is unchanged.
    """
    kernel = int(kernel)
    n_time_steps = int(n_time_steps)
    if kernel < 1:
        raise ValueError(f'a kernel window length must be 1 or more, '
                         f'not {kernel}')
    if n_time_steps < 1:
        raise ValueError(f'the time steps per slice must be 1 or more, '
                         f'not {n_time_steps}')
    while kernel > n_time_steps:
        kernel = max(1, kernel // 2)
    return kernel


def fit_kernel_windows(kernels: Sequence[int], n_time_steps: int, *,
                       layer_default: bool) -> KernelWindows:
    """Her rule applied to one layer's kernel window lengths.

    Arguments
    ---------
    kernels : the lengths the layer was asked for
    n_time_steps : the time steps per slice the layer sees
    layer_default : True when each length given is one the layer would use
        anyway, so there is nothing to drop it in favour of and a length longer
        than the slice is halved. False when the layer holds several lengths
        side by side and the longer-than-the-slice ones are dropped; when every
        one of them is too long this raises, because dropping them all is what
        her sentence says and it leaves the layer with no convolution.
    """
    asked = [int(k) for k in kernels]
    if not asked:
        raise ValueError('a layer needs at least one kernel window length')
    n_time_steps = int(n_time_steps)

    if layer_default:
        used, halved = [], []
        for k in asked:
            fitted = halve_kernel_window(k, n_time_steps)
            used.append(fitted)
            if fitted != k:
                halved.append((k, fitted))
        return KernelWindows(used, [], halved)

    kept = [k for k in asked if k <= n_time_steps]
    dropped = [k for k in asked if k > n_time_steps]
    if kept:
        return KernelWindows(kept, dropped, [])
    # Every length the layer was asked for is longer than the slice, and none of
    # them is the layer's default. Her sentence has two halves and neither
    # covers this: "drop that kernel window" drops all of them, which leaves the
    # layer with no convolution, and "if it's for some reason selected as the
    # default, cut it in half" is the halving, which this layer's lengths are not
    # the default of. So her first half is followed -- every length is dropped --
    # and the layer cannot be built from nothing, which is what this says.
    raise ValueError(
        f'every kernel window length {asked} is longer than the '
        f'{n_time_steps} time steps per slice, and none of them is this '
        f"layer's default. Her rule is \"drop that kernel window (or if it's "
        f'for some reason selected as the default, cut it in half)", so every '
        f'one of these is dropped and the layer keeps no convolution. Give the '
        f'layer a kernel window length of {n_time_steps} or shorter, or build '
        f'it with layer_default=True, which halves a length instead of '
        f'dropping it.')
