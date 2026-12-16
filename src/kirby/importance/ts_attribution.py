"""One score per feature for per-series and per-time-step views.

This is the entry point brief section 7 asks for: every one of her 25
per-series and 21 per-time-step importance methods, plus the three that make
each time step a sample, each answering one score per feature, of length
`view.shape[-1]`.

The rule that turns an attribution into one score per feature, from brief
section 7:

    "One score per feature: average the absolute scores over samples and time
    steps (R1, run_checks.py:162). This matches the vector deeplift, which
    takes the mean absolute attribution over samples. Her words were
    'averageing over time steps'; the absolute value follows the vector code.
    Under R1, Saliency (signed) gives the same scores as Saliency (absolute
    value); keep both names, as she listed them. The budget counts features."

    "The attribution explains the sample's single prediction."

A classifier's prediction is explained at the sample's own class, as the
2 December scripts do (`target=tb`, run_checks.py:341ff), and a regression
network at its one output. Class labels are renumbered to 0..K-1 first: FI-2010
is coded 1, 2, 3 and LOBench -1, 0, 1, and a target of -1 would silently explain
the last class instead.

Memory. A view is never built whole. Every method reads the view through
`get(rows)`, which gathers one batch of windows and nothing else, and the
scores are accumulated as a running sum of absolute attributions per feature
and a count of (sample, time step) cells. FI-2010's windows are 21.15 GiB as
float32 and the local machine holds 17.18 GB, so a method that materialised a
view could not run there at all; LOBench would need 1.12e9 numbers just to hold
one method's attributions.

What each batch costs is run_checks.py's own budget (lines 40 and 430):
`ELEM_BUDGET = 512 * 8 * 128` numbers per network call, and a batch of
`budget // (features x time steps x copies)` samples, where copies is how many
network passes one sample costs. That number changes the random draws of the
uniform baseline, the SmoothGrad family, GradientSHAP and TIMING, so it is in
the store key.

Randomness. `NoiseTunnel` draws from torch's global generator and GradientSHAP
draws from torch's and from numpy's (captum `gradient_shap.py:371` calls
`np.random.uniform`), so both are seeded before a method and both states are put
back after it, and nothing else in the search sees a different stream.
"""
import contextlib
import copy
import time
from typing import Dict, Optional

import numpy as np

from ..models.ts_common import describe_input, is_windowed_view, select_device
from .ts_deadline import (IMPORTANCE_TIMEOUT_SECONDS, Deadline,
                          ImportanceTimeout)
from .ts_gradcam import gradcam_attribution
from .ts_methods import (FLATTENED_METHODS, HER_NAMES, INPUT_KIND_PER_SERIES,
                         INPUT_KIND_PER_TIME_STEP,
                         NETWORK_PER_SERIES_PLACEHOLDER, check_method,
                         copies_of, importance_key_token, is_flattened_method,
                         network_of_method, parse_method)
from .ts_networks import (DEC02_SEED, NetworkStore, TrainedNetwork,
                          module_pooled_copy, train_ts_network)
from .ts_timing import max_seg_len_for, timing_attribution

__all__ = [
    'ELEM_BUDGET', 'BASELINE_SEED', 'UNIFORM_SEED', 'TIMING_SEED',
    'IG_STEPS', 'SMOOTHGRAD_SAMPLES', 'SMOOTHGRAD_STDEVS', 'DEEPLIFT_EPS',
    'TARGET_RULE',
    'ScoreAccumulator', 'batch_getter', 'training_mean_baseline',
    'feature_scores_on_network', 'ts_feature_importance',
    'ts_feature_importance_scores', 'store_token', 'captum_version',
]

# run_checks.py:40 and 430.
ELEM_BUDGET = 512 * 8 * 128

# The three generators run_checks.py:319-323 seeds, in its order.
BASELINE_SEED = 1      # the 8 and 50 background grids, and the one real grid
UNIFORM_SEED = 2       # the uniform [0, 1) baseline, redrawn for every batch
TIMING_SEED = 3        # TIMING's segments

IG_STEPS = 50                  # run_checks.py:347-356, gausslegendre
SMOOTHGRAD_SAMPLES = 5         # run_checks.py:344-346
SMOOTHGRAD_STDEVS = 1.0        # the same lines; an absolute value, in the
                               # scaled units of the view
DEEPLIFT_EPS = 1e-10           # run_checks.py:369-377
GRADIENTSHAP_STDEVS = 0.0      # run_checks.py:363-368
LRP_EPSILON = 1e-9             # run_checks.py:304-315
LRP_GAMMA = 0.25               # the same lines

# What the attribution explains, kept in the store key because the scripts and
# one other 2 December file disagree: `cam_family.py` explains the predicted
# class, and the scripts whose seconds she approved explain the sample's own
# label. The brief sends every setting to those scripts, so the label it is.
TARGET_RULE = 'sample_label'


def captum_version() -> str:
    """Which captum is in this process, for the store key.

    captum 0.8.0 deletes every `layer.rule` after each `LRP.attribute` call, so
    the rules are set again before every batch here. 0.7.0 was never run with
    this code.
    """
    import captum
    return str(getattr(captum, '__version__', 'unknown'))


# ── reading a view in batches ─────────────────────────────────────────────

def batch_getter(X, *, device=None, dtype=np.float32, transform=None):
    """`get(rows)` -> a float tensor of (len(rows), time steps, features).

    `rows` are positions on the view's sample axis. A `WindowedView` gathers
    only those windows; an array is indexed. `transform`, when given, is the
    fold's fitted preprocessing, applied to the gathered batch and to nothing
    else.
    """
    import torch

    if device is None:
        device = select_device()

    def get(rows):
        rows = np.asarray(rows)
        if rows.dtype == bool:
            rows = np.flatnonzero(rows)
        rows = rows.astype(np.int64, copy=False)
        if is_windowed_view(X):
            block = X.take_samples(rows).materialise()
        else:
            block = np.asarray(X)[rows]
        block = np.asarray(block, dtype=dtype)
        if transform is not None:
            block = np.asarray(transform(block), dtype=dtype)
        return torch.from_numpy(np.ascontiguousarray(block)).to(device)

    return get


def training_mean_baseline(get, n_samples: int, n_time_steps: int,
                           n_features: int, *, rows: int = 4096,
                           deadline: Optional[Deadline] = None):
    """The mean of the training samples per (time step, feature) position.

    run_checks.py:333-335 builds it as `Xtr.mean(0, keepdim=True)`, shape
    (1, time steps, features) -- one mean per position in the window, not one
    mean per feature. Accumulated in float64 over batches, so the whole view is
    never held.
    """
    import torch

    total = torch.zeros(1, int(n_time_steps), int(n_features),
                        dtype=torch.float64)
    for start in range(0, int(n_samples), int(rows)):
        if deadline is not None:
            deadline.check()
        idx = np.arange(start, min(int(n_samples), start + int(rows)))
        total += get(idx).double().sum(0, keepdim=True).cpu()
    return (total / float(n_samples)).float()


class ScoreAccumulator:
    """The running mean absolute attribution per feature.

    One score per feature is the mean of |attribution| over samples and time
    steps, so this keeps the sum per feature and the number of
    (sample, time step) cells it came from. Nothing holds an attribution past
    its own batch: LOBench's would be 1.12e9 numbers.
    """

    def __init__(self, n_features: int):
        self.n_features = int(n_features)
        self.total = np.zeros(self.n_features, dtype=np.float64)
        self.cells = 0

    def add(self, attribution) -> None:
        if attribution.shape[-1] != self.n_features:
            raise ValueError(
                f'an attribution {attribution.shape[-1]} features wide was '
                f'added to scores for {self.n_features} features')
        self.total += attribution.abs().double().sum((0, 1)).cpu().numpy()
        self.cells += int(attribution.shape[0]) * int(attribution.shape[1])

    def scores(self, who: str) -> np.ndarray:
        if self.cells == 0:
            raise ValueError(f'{who}: no sample was explained')
        out = self.total / float(self.cells)
        if out.shape != (self.n_features,) or not np.isfinite(out).all():
            raise ValueError(
                f'{who}: the scores are not {self.n_features} finite numbers')
        return out


# ── one method on one network ─────────────────────────────────────────────

def _set_lrp_rules(net, kind: str) -> None:
    """run_checks.py:304-315. Called again before every batch.

    captum 0.8.0's `LRP._restore_model` removes every rule it finds when a call
    ends, so a second batch raises "Module of type Conv1d has no rule defined"
    unless the rules are set again. On the 2,000-sample check of 2 December
    that happened after 102 samples.
    """
    import torch.nn as nn
    from captum.attr._utils.lrp_rules import (EpsilonRule, GammaRule,
                                              IdentityRule)

    for module in net.modules():
        if list(module.children()):
            continue
        if isinstance(module, (nn.ReLU, nn.Dropout, nn.Tanh)):
            continue
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.rule = IdentityRule()
        elif kind == 'gamma' and isinstance(module, (nn.Conv1d, nn.Conv2d,
                                                     nn.Linear)):
            module.rule = GammaRule(gamma=LRP_GAMMA)
        else:
            module.rule = EpsilonRule(epsilon=LRP_EPSILON)


def _baseline_indices(n_samples: int, seed: int = BASELINE_SEED):
    """The background grids, drawn in run_checks.py:319-323's order.

    One generator gives the 8 grids of DeepLiftShap and GradientSHAP (5
    samples), then the 50 of GradientSHAP (50 samples), then the one real
    training grid of the "real training grid" baselines -- in that order, so
    the draws are the scripts' draws.
    """
    import torch

    generator = torch.Generator().manual_seed(int(seed))
    eight = torch.randperm(int(n_samples), generator=generator)[:8]
    fifty = torch.randperm(int(n_samples), generator=generator)[:50]
    one = torch.randperm(int(n_samples), generator=generator)[:1]
    return eight.numpy(), fifty.numpy(), one.numpy()


def _make_method(method: str, trained: TrainedNetwork, get, *, n_samples: int,
                 n_time_steps: int, n_features: int, input_kind: str,
                 mean_baseline, device, deadline: Deadline,
                 batch_budget: int):
    """`(copies, fn(x, target) -> attribution)` for one method."""
    import torch
    from captum.attr import (Deconvolution, DeepLift, DeepLiftShap,
                             GradientShap, GuidedBackprop, InputXGradient,
                             IntegratedGradients, LRP, NoiseTunnel, Saliency)

    family, option = parse_method(method, input_kind)
    net = trained.net
    eight, fifty, one = _baseline_indices(n_samples)
    uniform_generator = torch.Generator().manual_seed(UNIFORM_SEED)
    timing_generator = torch.Generator().manual_seed(TIMING_SEED)

    def baseline_of(kind):
        """run_checks.py:333-335's four single baselines."""
        if kind == 'zeros':
            return lambda x: torch.zeros_like(x)
        if kind == 'train_mean':
            if mean_baseline is None:
                raise ValueError(
                    'the training-mean baseline was not computed')
            return lambda x: mean_baseline.to(x.device).expand_as(x)
        if kind == 'uniform01':
            # A new uniform [0, 1) array for every batch, in the view's own
            # scaled units, as the scripts draw it.
            return lambda x: torch.rand(x.shape,
                                        generator=uniform_generator).to(x.device)
        if kind == 'real_series':
            grid = get(one)
            return lambda x: grid.to(x.device).expand_as(x)
        raise ValueError(f'no baseline named {kind!r}')

    if family == 'saliency':
        want_abs = option == 'abs'

        def fn(x, target):
            return Saliency(net).attribute(x, target=target, abs=want_abs)

    elif family == 'input_x_gradient':
        def fn(x, target):
            return InputXGradient(net).attribute(x, target=target)

    elif family in ('smoothgrad', 'smoothgrad_sq', 'vargrad'):
        # NoiseTunnel over Saliency keeps Saliency's own `abs=True`, so
        # SmoothGrad here is the mean of absolute gradients.
        nt_type = family

        def fn(x, target):
            return NoiseTunnel(Saliency(net)).attribute(
                x, nt_type=nt_type, nt_samples=SMOOTHGRAD_SAMPLES,
                stdevs=SMOOTHGRAD_STDEVS, target=target)

    elif family == 'ig':
        make_baseline = baseline_of(option)

        def fn(x, target):
            return IntegratedGradients(net).attribute(
                x, baselines=make_baseline(x), target=target,
                n_steps=IG_STEPS, method='gausslegendre')

    elif family == 'gradientshap':
        n_shap = int(option)
        background = get(eight if n_shap == 5 else fifty)

        def fn(x, target):
            return GradientShap(net).attribute(
                x, baselines=background.to(x.device), n_samples=n_shap,
                stdevs=GRADIENTSHAP_STDEVS, target=target)

    elif family == 'deeplift':
        make_baseline = baseline_of(option)

        def fn(x, target):
            return DeepLift(net, eps=DEEPLIFT_EPS).attribute(
                x, baselines=make_baseline(x), target=target)

    elif family == 'deepliftshap':
        background = get(eight)

        def fn(x, target):
            return DeepLiftShap(net).attribute(
                x, baselines=background.to(x.device), target=target)

    elif family == 'guided_backprop':
        def fn(x, target):
            return GuidedBackprop(net).attribute(x, target=target)

    elif family == 'deconvolution':
        def fn(x, target):
            return Deconvolution(net).attribute(x, target=target)

    elif family == 'lrp':
        # A copy of the weights, as the scripts do, and the rules set again
        # before every batch.
        own = copy.deepcopy(net)
        own.eval()

        def fn(x, target):
            _set_lrp_rules(own, option)
            return LRP(own).attribute(x, target=target)

    elif family == 'timing':
        n_segments = int(option)
        longest = max_seg_len_for(n_segments, n_time_steps)

        def fn(x, target):
            return timing_attribution(
                net, x, target, n_segments=n_segments,
                generator=timing_generator, max_seg_len=longest,
                elem_budget=batch_budget, deadline=deadline)

    elif family == 'gradcam':
        layer = trained.gradcam_layer()
        if layer is None:
            raise ValueError(
                f'{HER_NAMES[method]} needs its own network; the '
                f'{trained.name} network names no Grad-CAM layer')
        network_name = trained.name

        def fn(x, target):
            return gradcam_attribution(net, layer, x, target,
                                       network=network_name,
                                       n_features=n_features)

    else:
        raise ValueError(f'no attribution built for family {family!r}')

    return copies_of(method), fn


def feature_scores_on_network(method: str, trained: TrainedNetwork, X, labels,
                              *, input_kind: str, device=None,
                              batch_budget: int = ELEM_BUDGET,
                              transform=None,
                              timeout_seconds: Optional[float]
                              = IMPORTANCE_TIMEOUT_SECONDS) -> np.ndarray:
    """One score per feature, on one already-fitted network.

    Returns an array of length `X.shape[-1]`, every entry zero or above, which
    is what KIRBy's "a feature is selected only if its score is above zero"
    rule reads.
    """
    import torch
    import torch.nn as nn

    check_method(method)
    if is_flattened_method(method):
        raise ValueError(
            f'{method} reads no network; call ts_feature_importance')
    n_samples, n_time_steps, n_features = describe_input(
        X, f'{method} on {trained.name}')
    if device is None:
        device = trained.device or select_device()
    deadline = Deadline(timeout_seconds,
                        f'{HER_NAMES[method]} on the {trained.name} network')

    family, option = parse_method(method, input_kind)
    # The two LRP methods read her placeholder FCN through the module-pooling
    # wrapper, because that network takes the average over time with a function
    # call and captum cannot give a function an LRP rule. The 2 December FCN
    # (tsai's) already pools with modules, so it is read as it is.
    read_on = trained
    if family == 'lrp' and trained.name == NETWORK_PER_SERIES_PLACEHOLDER:
        read_on = module_pooled_copy(trained)
    net = read_on.net
    net.eval()

    if trained.is_classification:
        if trained.coding is None:
            raise ValueError(
                f'{trained.name} was fitted as a classifier with no class '
                f'coding, so the target class of each sample is unknown')
        target_index = torch.from_numpy(
            trained.coding.encode(np.asarray(labels).ravel()))
    else:
        target_index = None

    get = batch_getter(X, device=device, transform=transform)

    # The backward pass through a cuDNN LSTM raises "cudnn RNN backward can
    # only be called in training mode" while the network is in eval().
    has_rnn = any(isinstance(m, nn.RNNBase) for m in net.modules())
    cudnn_off = (torch.backends.cudnn.flags(enabled=False)
                 if (getattr(device, 'type', str(device)) == 'cuda' and has_rnn)
                 else contextlib.nullcontext())

    numpy_state = np.random.get_state()
    try:
        fork = torch.random.fork_rng(
            devices=[device] if getattr(device, 'type', '') == 'cuda' else [])
        with fork, cudnn_off:
            torch.manual_seed(DEC02_SEED)
            np.random.seed(DEC02_SEED)
            mean_baseline = None
            if option == 'train_mean':
                mean_baseline = training_mean_baseline(
                    get, n_samples, n_time_steps, n_features,
                    deadline=deadline)
            copies, fn = _make_method(
                method, read_on, get, n_samples=n_samples,
                n_time_steps=n_time_steps, n_features=n_features,
                input_kind=input_kind, mean_baseline=mean_baseline,
                device=device, deadline=deadline, batch_budget=batch_budget)
            rows = max(1, int(batch_budget)
                       // max(1, n_time_steps * n_features * copies))
            scores = ScoreAccumulator(n_features)
            for start in range(0, n_samples, rows):
                deadline.check()
                idx = np.arange(start, min(n_samples, start + rows))
                batch = get(idx)
                if target_index is None:
                    target = 0
                else:
                    target = target_index[idx].to(device)
                attribution = fn(batch, target).detach()
                scores.add(attribution)
            deadline.check()
    finally:
        np.random.set_state(numpy_state)
    return scores.scores(f'{HER_NAMES[method]} on {trained.name}')


# ── the entry point ───────────────────────────────────────────────────────

def ts_feature_importance(X, labels, *, method: str, input_kind: str,
                          task_type: str = 'regression',
                          network: Optional[str] = None,
                          trained: Optional[TrainedNetwork] = None,
                          network_store: Optional[NetworkStore] = None,
                          view: str = 'view',
                          epochs: Optional[int] = None,
                          groups=None, label_horizon: Optional[int] = None,
                          device=None, batch_budget: int = ELEM_BUDGET,
                          transform=None,
                          timeout_seconds: Optional[float]
                          = IMPORTANCE_TIMEOUT_SECONDS,
                          **settings) -> np.ndarray:
    """One score per feature for one view, under one of her method names.

    `X` is (samples, time steps, features) -- an array or a
    `kirby.timeseries.WindowedView`. `method` is one of the names in
    `ts_methods`. `network` is one of the two networks for this kind of input
    and has no default, because her decision is to compute the scores on both;
    `trained` or `network_store` reuse a network already fitted for this fold,
    so 21 methods on 2 networks cost 2 fits and not 42.

    The three names that make each time step a sample read no network and take
    `network=None`.
    """
    check_method(method)
    if input_kind not in (INPUT_KIND_PER_SERIES, INPUT_KIND_PER_TIME_STEP):
        raise ValueError(
            f'{method} is a per-series and per-time-step importance method; '
            f'input_kind {input_kind!r} is neither')
    if is_flattened_method(method):
        from .ts_flattened import flattened_feature_importance
        return flattened_feature_importance(
            X, labels, method=method, task_type=task_type,
            groups=groups, transform=transform,
            timeout_seconds=timeout_seconds, **settings)

    network = network_of_method(method, input_kind, network)
    if trained is None:
        fit = dict(input_kind=input_kind, task_type=task_type, epochs=epochs,
                   groups=groups, label_horizon=label_horizon, device=device)
        if network_store is not None:
            trained = network_store.get(view, network, X, labels, **fit)
        else:
            trained = train_ts_network(network, X, labels, **fit)
    elif trained.name != network:
        raise ValueError(
            f'{method} was asked for the {network} network and handed a '
            f'{trained.name} one')
    return feature_scores_on_network(
        method, trained, X, labels, input_kind=input_kind, device=device,
        batch_budget=batch_budget, transform=transform,
        timeout_seconds=timeout_seconds)


def ts_feature_importance_scores(base_reps: Dict[str, object], labels, *,
                                 method: str, input_kind: str,
                                 failed: Optional[object] = None,
                                 **settings) -> Dict[str, np.ndarray]:
    """`{view name: one score per feature}`, the contract the search reads.

    `failed`, when given, is a `ts_deadline.FailedMethodMemory` for this
    search: a view and method already recorded as failed is not run again, and
    a view that fails here is recorded, so the 20-minute limit is paid once and
    not once per configuration.

    A view that fails is left out of the answer, and the run goes on with the
    views that scored. When no view at all scored, the first error is raised,
    so the search's own `ImportanceFailed` sentinel marks the method and no
    configuration asks for it again.
    """
    out: Dict[str, np.ndarray] = {}
    network = settings.get('network')
    first_error = None
    for name, view in base_reps.items():
        if failed is not None and failed.has_failed(name, method, network):
            if first_error is None:
                first_error = RuntimeError(
                    failed.why(name, method, network)['error'])
            continue
        started = time.perf_counter()
        try:
            out[name] = ts_feature_importance(
                view, labels, method=method, input_kind=input_kind,
                view=name, **settings)
        except Exception as error:      # ImportanceTimeout is one of these
            if failed is None:
                raise
            failed.record(name, method, network, error,
                          time.perf_counter() - started)
            if first_error is None:
                first_error = error
    if not out and first_error is not None:
        raise first_error
    return out


def store_token(method: str, trained: Optional[TrainedNetwork], *,
                input_kind: str, n_time_steps: Optional[int] = None,
                batch_budget: int = ELEM_BUDGET,
                task_type: str = 'regression',
                preprocessing_id: Optional[str] = None) -> str:
    """The name the per-fold importance store files these scores under.

    Every setting that changes one of these numbers is in it, the network
    included, as brief section 7 asks.
    """
    network = None if trained is None else trained.name
    network_settings = None if trained is None else {
        k: v for k, v in trained.settings.items()
        if isinstance(v, (int, float, str, bool, type(None)))}
    longest = None
    if method.startswith('ts_timing_') and n_time_steps is not None:
        longest = max_seg_len_for(int(method.rsplit('_', 1)[1]),
                                  int(n_time_steps))
    return importance_key_token(
        method, input_kind=input_kind, network=network,
        network_settings=network_settings, n_time_steps=n_time_steps,
        batch_budget=batch_budget, target_rule=TARGET_RULE,
        max_seg_len=longest, seed=DEC02_SEED, task_type=task_type,
        captum_version=captum_version(), preprocessing_id=preprocessing_id)
