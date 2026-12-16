"""TIMING, in her two forms: 3 segments and 50 segments.

The code is run_checks.py:267-300, which copies the TIMING authors'
`attribute_random_time_segments_one_dim_same_for_batch`
(`src_ts_explainers/TIMING/attribution/explainers.py:211-323`), moved from the
scripts' (samples, features, time steps) to KIRBy's
(samples, time steps, features). The baseline is zeros, as the authors'
`real/main.py` uses. 50 segments of length 1 to 48 are that file's own values
(real/main.py:74-76); 3 segments of length 1 to the window length are the
function's own defaults.

Two things measured on 2026-12-15 that this code carries:

- `max_seg_len = 48` is longer than the window of seven of her datasets. At 8,
  12 and 20 time steps the authors' indexing raises `IndexError`; at 36 and 46
  it raises nothing but `t_starts` goes negative and wraps, so the wrong time
  steps are masked. So the length is capped at the window: `min(48, T)`. Where
  the window is 48 time steps or longer this changes nothing.
- The authors' own masking writes `idx * valid`, which sends every padding
  index to time step 0. Time step 0 is then left unmasked in 0.08% of the 50
  draws instead of 91% of them, so time step 0 gets an attribution near zero
  for every feature. It is their published code and it is kept. Changing it
  would be a departure from the source.
"""
from typing import Optional

from .ts_deadline import Deadline

__all__ = ['TIMING_SAMPLES', 'TIMING_MIN_SEG_LEN', 'TIMING_MAX_SEG_LEN_50',
           'timing_attribution', 'max_seg_len_for']

TIMING_SAMPLES = 50          # run_checks.py:410-416, both forms
TIMING_MIN_SEG_LEN = 1
TIMING_MAX_SEG_LEN_50 = 48   # real/main.py:74-76


def max_seg_len_for(n_segments: int, n_time_steps: int) -> int:
    """The longest segment one of her two forms draws, capped at the window."""
    if int(n_segments) == 3:
        return int(n_time_steps)
    return min(TIMING_MAX_SEG_LEN_50, int(n_time_steps))


def timing_attribution(net, x, target, *, n_segments: int,
                       generator, n_samples: int = TIMING_SAMPLES,
                       min_seg_len: int = TIMING_MIN_SEG_LEN,
                       max_seg_len: Optional[int] = None,
                       elem_budget: int = 512 * 8 * 128,
                       deadline: Optional[Deadline] = None):
    """The attribution of one batch, as (batch, time steps, features).

    `net` takes (batch, time steps, features) and answers (batch, outputs).
    `target` is a tensor of one class index per sample, or None for a network
    with one output. The gradients are taken in sub-batches of `elem_budget`
    numbers, and the clock is asked before each one.
    """
    import torch

    batch, n_time_steps, n_features = x.shape
    device = x.device
    longest = (int(n_time_steps) if max_seg_len is None
               else min(int(max_seg_len), int(n_time_steps)))
    n_segments = int(n_segments)
    n_samples = int(n_samples)

    alphas = torch.linspace(0, 1 - 1 / n_samples, n_samples,
                            device=device).view(-1, 1, 1, 1)
    shape = (n_samples, batch, n_segments)
    dims = torch.randint(0, n_features, shape, generator=generator)
    lengths = torch.randint(int(min_seg_len), longest + 1, shape,
                            generator=generator)
    starts = (torch.rand(shape, generator=generator)
              * (n_time_steps - lengths)).long()

    mask = torch.ones(n_samples, batch, n_time_steps, n_features)
    draw_axis = torch.arange(n_samples).view(-1, 1, 1)
    sample_axis = torch.arange(batch).view(1, -1, 1)
    for seg in range(n_segments):
        width = int(lengths[:, :, seg].max())
        idx = starts[:, :, seg, None] + torch.arange(width)
        ends = (starts[:, :, seg] + lengths[:, :, seg])[..., None]
        valid = (idx < ends) & (idx < n_time_steps)
        # `idx * valid` is the authors' own line: it sends a padding index to
        # time step 0 instead of dropping it.
        mask[draw_axis, sample_axis, idx * valid, dims[:, :, seg, None]] = 0

    mask = mask.to(device)
    masked = (mask * alphas * x[None] + (1 - mask) * x[None]).reshape(
        -1, n_time_steps, n_features)
    gradient = torch.zeros_like(masked)
    targets = (target.repeat(n_samples) if torch.is_tensor(target) else None)
    rows = max(1, int(elem_budget) // max(1, n_time_steps * n_features))
    for start in range(0, masked.shape[0], rows):
        if deadline is not None:
            deadline.check()
        piece = masked[start:start + rows].detach().requires_grad_(True)
        out = net(piece)
        if targets is None:
            chosen = out[:, 0]
        else:
            chosen = out.gather(1, targets[start:start + rows, None])[:, 0]
        gradient[start:start + rows] = torch.autograd.grad(chosen.sum(),
                                                           piece)[0]
    gradient = gradient.reshape(n_samples, batch, n_time_steps, n_features)
    gradient[mask == 0] = 0
    smallest = torch.finfo(torch.float16).eps
    return gradient.sum(0) * x / (mask.sum(0) + smallest)
