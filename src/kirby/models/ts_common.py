"""What the per-series and per-time-step models share.

The four placeholder models (QUANT and FCN for per-series input, LightGBM and
LSTM for per-time-step input) all take one of two things: a plain
(samples, time steps, features) array, or a `kirby.timeseries.WindowedView`
over a per-time-step panel. This module holds the parts that do not depend on
which model is asking:

- reading a view's size without gathering a window;
- gathering a batch of samples, and only a batch: FI-2010's windows are
  21.15 GiB as float32 and no model in this package ever holds them all;
- the features-last to features-first transpose the convolutional networks and
  aeon want, done per batch;
- each sample's own time step, the last step of its window, for the tree model;
- coding class labels as 0..K-1 for cross entropy and for LightGBM's
  `multiclass`, and back again after predict;
- the training loop, ported from f41's `train_net`
  (`tests/experiments/framework/f41_per_time_step_model_scores.py:1048-1226`),
  with its time box, its smoke branch, its step-counted branch and its TLOB
  halving dropped, and returning the fitted network instead of deleting it.

Scaling is NOT done here. Each fold's training mean and SD per feature, and
each source's own fill for missing values, are the loading and preprocessing
step; a model in this package is handed the numbers it is to fit.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ._es_split import (INPUT_KIND_PER_SERIES, INPUT_KIND_PER_TIME_STEP,
                        INPUT_KIND_VECTOR, INPUT_KINDS)

__all__ = [
    'INPUT_KIND_VECTOR', 'INPUT_KIND_PER_SERIES', 'INPUT_KIND_PER_TIME_STEP',
    'INPUT_KINDS', 'DEFAULT_GATHER_BYTES', 'SEED',
    'ClassCoding', 'WindowFeed',
    'batch_rows_for', 'channels_first', 'check_finite', 'describe_input',
    'forward_in_batches', 'gather_rows', 'is_windowed_view',
    'last_step_matrix', 'select_device', 'sequence_of_ints', 'shape_of',
    'train_network', 'validation_rows',
]

# f41's seed, so a port of its loop starts where it starts.
SEED = 42

# How many bytes one gathered batch of windows may hold when the caller names
# no batch size. The same number `kirby.timeseries.WindowedView` uses. Changing
# it changes memory and speed, never a score.
DEFAULT_GATHER_BYTES = 64 * 1024 ** 2


def is_windowed_view(X) -> bool:
    """True for a `kirby.timeseries.WindowedView`, without importing torch."""
    return hasattr(X, 'take_samples') and hasattr(X, 'last_step')


def shape_of(X) -> Tuple[int, ...]:
    """The shape of a view or an array, without gathering a window."""
    shape = getattr(X, 'shape', None)
    if shape is None:
        return np.asarray(X).shape
    return tuple(int(s) for s in shape)


def _three_axis_shape(X, who: str) -> Tuple[int, int, int]:
    shape = shape_of(X)
    if len(shape) != 3:
        raise ValueError(
            f'{who} takes (samples, time steps, features), with the features '
            f'on the last axis; it was handed shape {shape}')
    return shape[0], shape[1], shape[2]


def batch_rows_for(n_time_steps: int, n_features: int,
                   itemsize: int = 4,
                   batch_size: Optional[int] = None,
                   batch_bytes: int = DEFAULT_GATHER_BYTES) -> int:
    """How many samples one gathered batch holds."""
    if batch_size is not None:
        return max(1, int(batch_size))
    per_sample = max(1, int(n_time_steps) * int(n_features) * int(itemsize))
    return max(1, int(batch_bytes) // per_sample)


def gather_rows(X, rows, dtype=np.float32) -> np.ndarray:
    """The windows of `rows`, as a contiguous (batch, time steps, features).

    `rows` are positions on the sample axis. A `WindowedView` gathers only
    those samples; an array is indexed and copied. This is the only place in
    this package that builds window numbers, so a batch size set by the caller
    bounds every model's memory.
    """
    rows = np.asarray(rows)
    if rows.dtype == bool:
        rows = np.flatnonzero(rows)
    if is_windowed_view(X):
        block = X.take_samples(rows).materialise()
    else:
        block = np.asarray(X)[rows]
    return np.ascontiguousarray(np.asarray(block, dtype=dtype))


def channels_first(block: np.ndarray) -> np.ndarray:
    """(batch, time steps, features) to (batch, features, time steps).

    What torch's Conv1d and aeon's collection transformers take. Done per
    batch, so the whole view is never transposed at once.
    """
    return np.ascontiguousarray(np.asarray(block).transpose(0, 2, 1))


def last_step_matrix(X, rows=None, dtype=np.float32,
                     batch_size: Optional[int] = None) -> np.ndarray:
    """Each sample's own time step, the last step of its window.

    Returns (samples, features). On a `WindowedView` this reads the panel cell
    of each sample through `last_step()`, so no window is gathered: that is
    what the per-time-step tree model is given, as Qlib's LightGBM and f41's
    `fit_tree` are given `X[entity, time step]`.
    """
    if is_windowed_view(X):
        view = X if rows is None else X.take_samples(rows)
        return np.asarray(view.last_step(batch_size=batch_size), dtype=dtype)
    arr = np.asarray(X)
    if arr.ndim == 3:
        arr = arr[:, -1, :]
    elif arr.ndim != 2:
        raise ValueError(
            'the per-time-step tree model takes (samples, time steps, '
            f'features) or (samples, features), not shape {arr.shape}')
    if rows is not None:
        rows = np.asarray(rows)
        if rows.dtype == bool:
            rows = np.flatnonzero(rows)
        arr = arr[rows]
    return np.ascontiguousarray(np.asarray(arr, dtype=dtype))


class ClassCoding:
    """Class labels as 0..K-1 for the fit, and back again after predict.

    Cross entropy needs 0..K-1, and so does LightGBM's `multiclass` objective
    with `num_class`. The same renumbering brief section 1 asks of XGBoost
    ("renumber classes to 0..K-1 before fit and back after predict"), kept in
    one place so every classifier in this package does it the same way.
    `classes_` is what sklearn callers read, and `predict_proba` follows it.
    """

    def __init__(self, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.shape[0] < 2:
            raise ValueError(
                f'a classifier needs 2 or more classes; the labels hold '
                f'{self.classes_.shape[0]}')

    @property
    def n_classes(self) -> int:
        return int(self.classes_.shape[0])

    def encode(self, y) -> np.ndarray:
        y = np.asarray(y).ravel()
        found = np.searchsorted(self.classes_, y)
        found = np.clip(found, 0, self.classes_.shape[0] - 1)
        if not np.array_equal(self.classes_[found], y):
            unknown = np.unique(y[self.classes_[found] != y])
            raise ValueError(f'labels not seen in fit: {unknown.tolist()}')
        return found.astype(np.int64, copy=False)

    def decode(self, codes) -> np.ndarray:
        return self.classes_[np.asarray(codes).astype(np.int64)]


def select_device():
    """cuda when torch sees it, else the CPU. f41's choice."""
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class WindowFeed:
    """One split's samples, handed to the training loop a batch at a time.

    f41's `Feed` (`f41_per_time_step_model_scores.py:1048-1065`), with the
    gather function replaced by `gather_rows` so it reads a `WindowedView` or
    an array, and with the layout kept: 'NTF' is (batch, time steps, features),
    which the LSTM takes, and 'NFT' is (batch, features, time steps), which the
    convolutional network takes.
    """

    def __init__(self, X, rows, y, layout: str, dtype=np.float32):
        if layout not in ('NTF', 'NFT'):
            raise ValueError(f"layout must be 'NTF' or 'NFT', not {layout!r}")
        self.X = X
        self.rows = np.asarray(rows, dtype=np.int64)
        self.y = y
        self.layout = layout
        self.dtype = dtype

    def __len__(self) -> int:
        return int(self.rows.shape[0])

    def x(self, pos):
        """The samples at positions `pos` of this split, as a torch tensor."""
        import torch
        block = gather_rows(self.X, self.rows[np.asarray(pos)], self.dtype)
        if self.layout == 'NFT':
            block = channels_first(block)
        return torch.from_numpy(block)


def _loss_value(out, y, kind: str):
    """f41's `_loss`: cross entropy for classes, mean squared error for
    numbers, the regression output flattened first."""
    import torch.nn.functional as Fn
    if kind == 'ce':
        return Fn.cross_entropy(out, y)
    return Fn.mse_loss(out.reshape(-1), y)


def forward_in_batches(net, feed: WindowFeed, device, batch_size: int = 2048):
    """Every sample of `feed` through the network, a batch at a time.

    f41's `_forward_all`. Returns a CPU tensor of the raw outputs: logits for a
    classifier, one number per sample for a regressor.
    """
    import torch
    net.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(feed), batch_size):
            pos = np.arange(start, min(start + batch_size, len(feed)))
            outs.append(net(feed.x(pos).to(device)).float().cpu())
    if not outs:
        return torch.zeros(0)
    return torch.cat([o.reshape(o.shape[0], -1) if o.ndim > 1 else o.reshape(-1)
                      for o in outs])


def train_network(net, train_feed: WindowFeed,
                  validation_feed: Optional[WindowFeed],
                  *, task_type: str, optimizer: dict, schedule: Optional[dict],
                  epochs: int, batch: int, patience: Optional[int],
                  select: str, clip: Optional[float] = None,
                  drop_last: bool = False, seed: int = SEED,
                  device=None, min_delta: float = 0.0) -> Tuple[object, dict]:
    """Train `net` and return it with a record of what the training did.

    The loop is f41's `train_net`'s epoch branch, verbatim in its order of
    operations: the permutation from `numpy.random.default_rng(seed)`, the last
    batch joined to the one before it when batch normalisation or a squeeze
    cannot take one sample, the plateau schedule stepped on the training loss
    when the schedule says so, the best epoch's weights cloned to the CPU and
    loaded back at the end.

    Dropped from the port: the time box, the smoke branch, the step-counted
    branch (Qlib's `DNNModelPytorch.fit`, which no placeholder uses) and the
    TLOB halving. Added: the network is returned fitted, because KIRBy needs an
    estimator with fit and predict and f41's loop only needed the predictions.

    `select` is 'train_loss' (per-series FCN keeps the epoch with the lowest
    TRAINING loss and has no validation split) or 'val_loss' (per-time-step
    LSTM keeps the epoch with the lowest validation loss and stops after
    `patience` epochs without one).
    """
    import torch

    if device is None:
        device = select_device()
    net = net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    if optimizer.get('name', 'adam') != 'adam':
        raise ValueError(
            f"the placeholder networks all use Adam; optimizer "
            f"{optimizer.get('name')!r} is not built here")
    opt = torch.optim.Adam(params, lr=optimizer['lr'],
                           eps=optimizer.get('eps', 1e-8),
                           weight_decay=optimizer.get('wd', 0.0))
    kind = 'ce' if task_type == 'classification' else 'mse'

    plateau = None
    plateau_on_train = False
    if schedule is not None:
        if schedule.get('kind') != 'plateau':
            raise ValueError(
                f"only a plateau schedule is built here, not "
                f"{schedule.get('kind')!r}")
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=schedule['factor'],
            patience=schedule['patience'], min_lr=schedule['min_lr'],
            threshold=schedule.get('threshold', 1e-4),
            threshold_mode=schedule.get('threshold_mode', 'abs'))
        plateau_on_train = True

    use_validation = (select == 'val_loss' and validation_feed is not None
                      and len(validation_feed) > 0)
    n = len(train_feed)
    if n == 0:
        raise ValueError('the training split holds no samples')
    bs = max(1, min(int(batch), n))
    rng = np.random.default_rng(seed)
    info = dict(batch_used=bs, n_fit=n,
                n_validation=len(validation_feed) if use_validation else 0,
                selection=select if use_validation or select != 'val_loss'
                else 'train_loss (no validation)')

    def step_batch(pos):
        xb = train_feed.x(pos).to(device)
        yb = train_feed.y[torch.from_numpy(pos)].to(device)
        opt.zero_grad()
        loss = _loss_value(net(xb), yb, kind)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_value_(net.parameters(), clip)
        opt.step()
        return float(loss.item())

    def validation_loss():
        out = forward_in_batches(net, validation_feed, device)
        with torch.no_grad():
            return float(_loss_value(out, validation_feed.y, kind).item())

    best, best_state, best_at, bad = float('inf'), None, None, 0
    epochs_run = 0
    for ep in range(int(epochs)):
        net.train()
        order = rng.permutation(n)
        batches = [order[i:i + bs] for i in range(0, n, bs)]
        if drop_last and len(batches) > 1 and len(batches[-1]) < bs:
            batches.pop()                      # Qlib DataLoader(drop_last=True)
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2] = np.concatenate(batches[-2:])
            batches.pop()
        if len(batches) == 1 and len(batches[0]) == 1:
            batches = [np.concatenate([batches[0], batches[0]])]
        total = 0.0
        for b in batches:
            total += step_batch(b) * len(b)
        train_loss = total / max(sum(len(b) for b in batches), 1)
        monitor = validation_loss() if use_validation else train_loss
        improved = monitor < best - min_delta
        if select == 'last' or monitor < best:
            best, best_at = monitor, ep + 1
            best_state = {k: t.detach().cpu().clone()
                          for k, t in net.state_dict().items()}
        bad = 0 if improved else bad + 1
        if plateau is not None:
            plateau.step(train_loss if plateau_on_train else monitor)
        epochs_run += 1
        if patience and bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    info.update(epochs_run=epochs_run, kept_epoch=best_at,
                best_monitor=None if best == float('inf') else float(best))
    return net, info


def check_finite(predictions, who: str, info: dict) -> np.ndarray:
    """Refuse NaN or infinite predictions, as f41 does.

    f41 raises `FloatingPointError` here
    (`f41_per_series_model_scores.py:1007-1008`) because NaN outputs score as
    "every sample is class 0" instead of as a failure.
    """
    predictions = np.asarray(predictions)
    if not np.isfinite(predictions).all():
        raise FloatingPointError(
            f'{who}: the network predicted NaN or infinity after '
            f'{info.get("epochs_run")} epochs')
    return predictions


def validation_rows(n_samples: int, groups, *, input_kind: str,
                    label_horizon: Optional[int], validation_split: float,
                    who: str, random_state: int = SEED
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """The split inside training, for a model that stops early.

    Per-time-step input takes the walk-forward carve: the last
    `validation_split` share of the ordered periods, with the training periods
    whose label reaches into the holdout dropped. `groups` holds each sample's
    period there. The carve itself is `_es_split.early_stopping_split`, which
    the networks in this package share with the vector DNN.
    """
    from ._es_split import early_stopping_split
    rng = np.random.RandomState(random_state)
    return early_stopping_split(np.zeros(int(n_samples)), groups, rng, who,
                                test_size=validation_split,
                                input_kind=input_kind,
                                label_horizon=label_horizon)


def describe_input(X, who: str) -> Tuple[int, int, int]:
    """(samples, time steps, features) of a view or array, and nothing read."""
    return _three_axis_shape(X, who)


def sequence_of_ints(values: Sequence[int], name: str, length: int
                     ) -> List[int]:
    """A setting given per layer, checked for length."""
    out = [int(v) for v in values]
    if len(out) != length:
        raise ValueError(f'{name} needs {length} values, not {len(out)}')
    return out
