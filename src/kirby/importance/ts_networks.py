"""The networks the per-series and per-time-step importance scores are read on.

Brief section 7:

    "Network: compute the scores on two networks, as she said: 'try both in the
    framework tests'. S: FCN with her table settings (the placeholder) and the
    2 December FCN. T: LSTM (the placeholder) and the 2 December causal FCN,
    explained at its output for the window's last time step. XCM Grad-CAM and
    MTEX-CNN Grad-CAM use their own networks from the 2 December scripts only.
    If a method cannot run on one network, record it as failed for that network
    with its error, and keep its scores from the other network."

    "Each method's own settings, and the XCM and MTEX-CNN networks, come from
    those scripts. Those scripts take (samples, features, time steps);
    reorder."

So six networks are reachable here:

| name | what it is | where it comes from |
|---|---|---|
| `fcn_placeholder` | her per-series placeholder model's own network | `kirby.models.ts_fcn.TSFCNClassifier` / `TSFCNRegressor` |
| `fcn_dec02` | tsai's FCN, kernels 7, 5, 3 | `tsai.models.FCN.FCN`, run_checks.py:97 |
| `lstm_placeholder` | her per-time-step placeholder model's own network | `kirby.models.ts_lstm.TSLSTMClassifier` / `TSLSTMRegressor` |
| `causal_fcn_dec02` | the causal FCN read at the window's last time step | fcn_filter/run_T.py:15-23 |
| `xcm` | tsai's XCM | run_checks.py:100 |
| `mtex_cnn` | the MTEX-CNN class | fcn_filter/gradcam_extra.py:16-25 |

The two placeholder networks are her models, so they are trained by her models'
own estimators and this module takes the fitted `nn.Module` out of them. Nothing
about her FCN's plateau schedule, best-epoch selection or kernel rule, or about
her LSTM's early-stopping carve, is rewritten here.

The four 2 December networks are trained by the loop those scripts used
(run_checks.py:135-157): Adam at 0.001, batch 64, the order drawn by
`torch.randperm`, a last batch of one sample skipped because batch
normalisation cannot take it, cross entropy for classes and mean squared error
for one number, `torch.manual_seed(0)` first and `net.eval()` after. Their
epochs are a named input with no default: 2 epochs in those scripts was a check
that the code runs, not a training choice (`TRAIN_EPOCHS = 2`,
run_checks.py:38), and her tables hold no epoch count for any of them.

Every network here is wrapped in `AsFeaturesLast`, so it takes KIRBy's
(samples, time steps, features) and answers (samples, outputs). The wrapper is
an `nn.Module` and not a function, because captum's DeepLift, Guided Backprop,
Deconvolution and LRP all hook modules: a plain function raises
`'function' object has no attribute 'register_forward_pre_hook'`.
"""
import copy
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..models.ts_common import (ClassCoding, WindowFeed, describe_input,
                                select_device)
from .ts_deadline import (TRAINING_TIMEOUT_SECONDS, Deadline, ImportanceTimeout)
from .ts_methods import (INPUT_KIND_PER_SERIES, INPUT_KIND_PER_TIME_STEP,
                         NETWORK_MTEX_CNN, NETWORK_PER_SERIES_DEC02,
                         NETWORK_PER_SERIES_PLACEHOLDER,
                         NETWORK_PER_TIME_STEP_DEC02,
                         NETWORK_PER_TIME_STEP_PLACEHOLDER, NETWORK_XCM)

__all__ = [
    'DEC02_LEARNING_RATE', 'DEC02_BATCH', 'DEC02_SEED',
    'AsFeaturesLast', 'CausalBlock', 'CausalFCNLastStep', 'FCNModulePool',
    'MTEXCNN', 'TrainedNetwork', 'NetworkStore',
    'build_dec02_network', 'module_pooled_copy', 'train_ts_network',
]

# run_checks.py:146 and 152-157, the loop every 2 December network trained in.
DEC02_LEARNING_RATE = 1e-3
DEC02_BATCH = 64
DEC02_SEED = 0


# ── wrappers ──────────────────────────────────────────────────────────────


class AsFeaturesLast(nn.Module):
    """KIRBy's (samples, time steps, features) in, (samples, outputs) out.

    `layout` is the layout the wrapped network itself reads: 'NFT' is
    (samples, features, time steps), which every convolutional network
    here reads, and 'NTF' is KIRBy's own order, which the LSTM reads.

    A network whose output is one number per sample answers a 1-D tensor
    (her LSTM ends in `squeeze(-1)`); this gives it a second axis, so
    `target=0` is a valid target for a regression network either way.
    """

    def __init__(self, net, layout: str):
        super().__init__()
        if layout not in ('NFT', 'NTF'):
            raise ValueError(
                f"layout must be 'NFT' or 'NTF', not {layout!r}")
        self.net = net
        self.layout = layout

    def forward(self, x):
        out = self.net(x.transpose(1, 2) if self.layout == 'NFT' else x)
        if out.dim() == 1:
            return out.reshape(-1, 1)
        if out.dim() != 2:
            raise ValueError(
                f'a network explained here answers (samples, outputs); '
                f'this one answered shape {tuple(out.shape)}')
        return out

class CausalBlock(nn.Module):
    """fcn_filter/run_T.py:15-18, padded on the left only."""

    def __init__(self, in_channels: int, out_channels: int, kernel: int):
        super().__init__()
        self.pad = nn.ConstantPad1d((int(kernel) - 1, 0), 0.0)
        self.conv = nn.Conv1d(int(in_channels), int(out_channels),
                              int(kernel))
        self.bn = nn.BatchNorm1d(int(out_channels))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(self.pad(x))))

class CausalFCNLastStep(nn.Module):
    """fcn_filter/run_T.py:20-23, read at the window's last time step.

    The script's head was `nn.Conv1d(128, 1, 1)` and its target was the sum
    of the series' T outputs, because it trained on a label at every time
    step of one series. A KIRBy per-time-step sample carries one label, the
    label at the window's last time step, and the earlier steps of the
    window can belong to other samples -- so the head is sized by the task
    and the output read is the last time step's,
    "explained at its output for the window's last time step".

    Kernels 7, 5 and 3 give a receptive field of 13 time steps, so on a
    window of 100 time steps this network sees the newest 13 of them. Every
    feature is then divided by the same number of time steps, so one score
    per feature is still one score per feature.
    """

    def __init__(self, n_features: int, n_out: int):
        super().__init__()
        self.b1 = CausalBlock(n_features, 128, 7)
        self.b2 = CausalBlock(128, 256, 5)
        self.b3 = CausalBlock(256, 128, 3)
        self.head = nn.Conv1d(128, int(n_out), 1)

    def forward(self, x):
        return self.head(self.b3(self.b2(self.b1(x))))[:, :, -1]

class FCNModulePool(nn.Module):
    """Her FCN's layers with the average over time as a module.

    Her FCN and f41's pool with `self.net(x).mean(-1)`, a function call,
    and captum cannot give a function an LRP rule: autograd then spreads
    relevance equally over the time steps instead of by activation. With
    `nn.AdaptiveAvgPool1d(1)` and `nn.Flatten()` in its place the outputs
    and the DeepLIFT attributions are unchanged and the LRP scores are not
    -- measured 2026-12-15 on the same weights, where the adding-up miss of
    the epsilon rule fell from 0.546 to 0.252. So the two LRP methods are
    read on this wrapper, every other method on her network as it is, and
    the wrapper is named in the store key.
    """

    def __init__(self, fcn):
        super().__init__()
        self.net = fcn.net
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flat = nn.Flatten()
        self.out = fcn.out

    def forward(self, x):
        return self.out(self.flat(self.pool(self.net(x))))

class MTEXCNN(nn.Module):
    """fcn_filter/gradcam_extra.py:16-25, as Fauvel 2020 describe it.

    Input is (samples, features, time steps). Two 2-D convolutions of 8x1
    and 6x1 with stride 2x1 (64 and 128 maps), a 1x1 convolution down to one
    map, then a 1-D convolution of window 2 and stride 2 to 128 channels and
    a linear output. `r2`, the ReLU after the second 2-D convolution, is the
    layer its Grad-CAM reads. Neither version of this class in those scripts
    has any dropout.
    """

    def __init__(self, n_features: int, n_time_steps: int, n_out: int):
        super().__init__()
        n_features, n_time_steps = int(n_features), int(n_time_steps)
        self.c1 = nn.Conv2d(1, 64, (8, 1), (2, 1), padding=(3, 0))
        self.r1 = nn.ReLU()
        self.c2 = nn.Conv2d(64, 128, (6, 1), (2, 1), padding=(2, 0))
        self.r2 = nn.ReLU()
        self.c3 = nn.Conv2d(128, 1, 1)
        self.r3 = nn.ReLU()
        self.c4 = nn.Conv1d(n_features, 128, 2, 2)
        self.r4 = nn.ReLU()
        with torch.no_grad():
            width = self.body(
                torch.zeros(1, n_features, n_time_steps)).shape[1]
        self.fc = nn.Linear(int(width), int(n_out))

    def block1(self, x):
        return self.r3(self.c3(self.r2(self.c2(self.r1(
            self.c1(x.transpose(1, 2).unsqueeze(1)))))))

    def body(self, x):
        return self.r4(self.c4(
            self.block1(x)[:, 0].transpose(1, 2))).flatten(1)

    def forward(self, x):
        return self.fc(self.body(x))


def module_pooled_copy(trained: 'TrainedNetwork') -> 'TrainedNetwork':
    """The same weights with the average over time as a module, for LRP.

    A copy, so the network every other method reads is left alone.
    """
    inner = trained.net.net if isinstance(trained.net, AsFeaturesLast) \
        else trained.net
    if not (hasattr(inner, 'net') and hasattr(inner, 'out')):
        raise TypeError(
            f'{trained.name} is not her FCN (it has no `net` and `out`), so '
            f'its average over time cannot be made a module for LRP')
    pooled = FCNModulePool(copy.deepcopy(inner))
    pooled.eval()
    out = trained.replace_net(AsFeaturesLast(pooled, trained.layout))
    out.settings = dict(trained.settings, pooling='module')
    return out


# ── what a trained network is ─────────────────────────────────────────────

@dataclass
class TrainedNetwork:
    """One fitted network, ready for every importance method that reads it."""

    name: str
    net: object                      # wrapped: (samples, time steps, features)
    layout: str                      # the layout the inner network reads
    n_out: int
    task_type: str
    settings: Dict[str, object] = field(default_factory=dict)
    seconds: float = 0.0
    coding: Optional[ClassCoding] = None
    gradcam_layer_name: Optional[str] = None
    device: object = None

    @property
    def is_classification(self) -> bool:
        return self.task_type == 'classification'

    def gradcam_layer(self):
        """The layer Grad-CAM reads, by name on the inner network."""
        if self.gradcam_layer_name is None:
            return None
        inner = getattr(self.net, 'net', self.net)
        return getattr(inner, self.gradcam_layer_name)

    def replace_net(self, net) -> 'TrainedNetwork':
        return TrainedNetwork(
            name=self.name, net=net, layout=self.layout, n_out=self.n_out,
            task_type=self.task_type, settings=dict(self.settings),
            seconds=self.seconds, coding=self.coding,
            gradcam_layer_name=self.gradcam_layer_name, device=self.device)


# ── building the four 2 December networks ─────────────────────────────────

def build_dec02_network(name: str, n_features: int, n_time_steps: int,
                        n_out: int, seed: int = DEC02_SEED):
    """One of the four networks those scripts built, untrained.

    Returns `(inner network, layout, name of the Grad-CAM layer or None)`.
    """
    torch.manual_seed(int(seed))
    n_features, n_time_steps, n_out = (int(n_features), int(n_time_steps),
                                       int(n_out))
    if name == NETWORK_PER_SERIES_DEC02:
        from tsai.models.FCN import FCN            # run_checks.py:23, 97
        return FCN(n_features, n_out), 'NFT', None
    if name == NETWORK_PER_TIME_STEP_DEC02:
        return CausalFCNLastStep(n_features, n_out), 'NFT', None
    if name == NETWORK_XCM:
        from tsai.models.XCM import XCM            # run_checks.py:100
        # nf 128 and window_perc 1.0 are XCM's own defaults, which
        # cam_family.py:134 states it used.
        return XCM(n_features, n_out, seq_len=n_time_steps), 'NFT', \
            'conv2dblock'
    if name == NETWORK_MTEX_CNN:
        return MTEXCNN(n_features, n_time_steps, n_out), 'NFT', 'r2'
    raise ValueError(f'{name!r} is not one of the 2 December networks')


def _train_dec02(net, X, y_tensor, task_type: str, *, epochs: int,
                 batch: int, learning_rate: float, seed: int, layout: str,
                 device, deadline: Deadline):
    """run_checks.py:135-157, with a clock check after every batch."""
    import torch.nn.functional as Fn

    n_samples = describe_input(X, 'the network being trained')[0]
    feed = WindowFeed(X, np.arange(n_samples), y_tensor, layout)
    torch.manual_seed(int(seed))
    net = net.to(device)
    opt = torch.optim.Adam(net.parameters(), float(learning_rate))
    net.train()
    for _ in range(int(epochs)):
        order = torch.randperm(n_samples)
        for start in range(0, n_samples, int(batch)):
            idx = order[start:start + int(batch)]
            if len(idx) < 2:
                continue                       # run_checks.py:156, batch norm
            deadline.check()
            pos = idx.numpy()
            xb = feed.x(pos).to(device)
            yb = y_tensor[idx].to(device)
            opt.zero_grad()
            out = net(xb)
            if task_type == 'classification':
                loss = Fn.cross_entropy(out, yb)
            else:
                loss = Fn.mse_loss(out[:, 0], yb)
            loss.backward()
            opt.step()
    net.eval()
    return net


# ── building and training any of the six ──────────────────────────────────

def _placeholder_estimator(input_kind: str, task_type: str, epochs,
                           label_horizon):
    """Her placeholder model for this kind of input, as an estimator."""
    settings = {}
    if epochs is not None:
        settings['epochs'] = int(epochs)
    if input_kind == INPUT_KIND_PER_SERIES:
        from ..models.ts_fcn import TSFCNClassifier, TSFCNRegressor
        cls = (TSFCNClassifier if task_type == 'classification'
               else TSFCNRegressor)
        return cls(**settings), 'NFT', 'ts_fcn'
    from ..models.ts_lstm import TSLSTMClassifier, TSLSTMRegressor
    cls = (TSLSTMClassifier if task_type == 'classification'
           else TSLSTMRegressor)
    if label_horizon is not None:
        settings['label_horizon'] = int(label_horizon)
    return cls(**settings), 'NTF', 'ts_lstm'


def train_ts_network(name: str, X, labels, *, input_kind: str, task_type: str,
                     epochs: Optional[int] = None,
                     groups=None, label_horizon: Optional[int] = None,
                     seed: int = DEC02_SEED,
                     batch: int = DEC02_BATCH,
                     learning_rate: float = DEC02_LEARNING_RATE,
                     device=None,
                     timeout_seconds: Optional[float] = TRAINING_TIMEOUT_SECONDS
                     ) -> TrainedNetwork:
    """Fit one network on this view's training samples.

    `X` is a (samples, time steps, features) array or a
    `kirby.timeseries.WindowedView`; the windows are gathered a batch at a time
    either way, because `WindowFeed` reads the view.

    `epochs` is a named input. The two placeholder networks fall back to her
    table's own value when it is None (2,000 for the FCN, 200 with a patience
    of 10 for the LSTM). The four 2 December networks have no value in any of
    her tables, so None is refused for them rather than guessed.

    Training has its own clock, of the same length as one method's. The four
    2 December networks check it after every batch. The two placeholder
    networks are trained by her models' own loop, which carries no clock, so
    their limit is read when the fit returns: a placeholder fit is not cut off
    part way.
    """
    if device is None:
        device = select_device()
    n_samples, n_time_steps, n_features = describe_input(X, f'network {name}')
    labels = np.asarray(labels).ravel()
    if labels.shape[0] != n_samples:
        raise ValueError(
            f'{labels.shape[0]} labels for {n_samples} samples')
    deadline = Deadline(timeout_seconds, f'training the {name} network')
    started = time.perf_counter()

    coding = None
    if task_type == 'classification':
        coding = ClassCoding(labels)
        n_out = coding.n_classes
    elif task_type == 'regression':
        n_out = 1
    else:
        raise ValueError(
            f"task_type must be 'classification' or 'regression', not "
            f"{task_type!r}")

    if name in (NETWORK_PER_SERIES_PLACEHOLDER,
                NETWORK_PER_TIME_STEP_PLACEHOLDER):
        wanted = (INPUT_KIND_PER_SERIES
                  if name == NETWORK_PER_SERIES_PLACEHOLDER
                  else INPUT_KIND_PER_TIME_STEP)
        if input_kind != wanted:
            raise ValueError(
                f'{name} is the {wanted} placeholder network and was asked for '
                f'{input_kind} input')
        estimator, layout, module = _placeholder_estimator(
            input_kind, task_type, epochs, label_horizon)
        estimator.fit(X, labels, groups=groups)
        net = estimator.model_
        settings = {k: v for k, v in estimator.get_params().items()
                    if k not in ('device',)}
        settings['from'] = f'kirby.models.{module}'
        coding = getattr(estimator, 'coding_', coding)
        gradcam_layer_name = None
    else:
        if epochs is None:
            raise ValueError(
                f'{name} needs epochs: it is one of the 2 December networks, '
                f'whose scripts ran 2 epochs as a check that the code runs '
                f'(TRAIN_EPOCHS = 2, run_checks.py:38), and no epoch count for '
                f'it appears in her hyperparameter tables. Pass the value.')
        inner, layout, gradcam_layer_name = build_dec02_network(
            name, n_features, n_time_steps, n_out, seed=seed)
        if task_type == 'classification':
            y_tensor = torch.from_numpy(coding.encode(labels))
        else:
            y_tensor = torch.from_numpy(
                np.asarray(labels, dtype=np.float32).ravel())
        wrapped = AsFeaturesLast(inner, layout)
        _train_dec02(wrapped, X, y_tensor, task_type, epochs=int(epochs),
                     batch=int(batch), learning_rate=float(learning_rate),
                     seed=int(seed), layout='NTF', device=device,
                     deadline=deadline)
        net = inner
        settings = dict(epochs=int(epochs), batch=int(batch),
                        learning_rate=float(learning_rate), seed=int(seed),
                        optimizer='adam', loss=('cross_entropy'
                                                if task_type == 'classification'
                                                else 'mse'),
                        from_='2026-12-02 scripts')

    wrapped = AsFeaturesLast(net, layout).to(device)
    wrapped.eval()
    seconds = time.perf_counter() - started
    if deadline.expired():
        raise ImportanceTimeout(
            f'training the {name} network took {seconds:.1f} s, past its '
            f'limit of {deadline.seconds:.0f} s; every importance method on '
            f'this network is a failure with this one reason')
    return TrainedNetwork(
        name=name, net=wrapped, layout=layout, n_out=n_out,
        task_type=task_type, settings=settings, seconds=seconds,
        coding=coding, gradcam_layer_name=gradcam_layer_name, device=device)


class NetworkStore:
    """The networks already fitted for this fold, so none is fitted twice.

    "Train each network once per (view, fold, network) and reuse it for all its
    methods. 21 methods x 2 networks must not mean 42 fits." One store belongs
    to one fold of one search; the key is the view's name and the network's
    name. A network whose training failed is remembered as that failure, so the
    next method on it is refused in no time rather than fitting again.
    """

    def __init__(self):
        self._fitted: Dict[Tuple[str, str], TrainedNetwork] = {}
        self._failed: Dict[Tuple[str, str], BaseException] = {}

    def __len__(self) -> int:
        return len(self._fitted)

    def names(self):
        return sorted({name for _, name in self._fitted})

    def get(self, view: str, name: str, X, labels, **settings
            ) -> TrainedNetwork:
        """The fitted network, fitting it the first time it is asked for."""
        key = (str(view), str(name))
        if key in self._failed:
            raise self._failed[key]
        if key not in self._fitted:
            try:
                self._fitted[key] = train_ts_network(name, X, labels,
                                                     **settings)
            except BaseException as error:        # kept, so the next ask is free
                self._failed[key] = error
                raise
        return self._fitted[key]

    def seconds(self) -> Dict[str, float]:
        """Training seconds per (view, network), reported apart from a method's."""
        return {f'{view}/{name}': net.seconds
                for (view, name), net in self._fitted.items()}
