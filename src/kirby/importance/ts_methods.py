"""The importance method names for per-series and per-time-step input.

Brief section 7 lists 25 per-series methods and 21 per-time-step methods, and
then three more candidates that turn every time step into a sample. This module
holds one code name for each, the default list per kind of input, and the parts
of the store key. It imports neither torch nor captum, so the search can read a
list of names without paying for them.

Her two lists are 00 lines 634-644, minus Grad-CAM (last block) and HiResCAM
(last block), which she removed on 2026-12-10 ("no remove them"). Her other cuts
(TFSR, Integrated Gradients at 300 steps, shap's GradientExplainer, TSR in both
forms, LRP with captum's default rules) were never in the two lists and are not
here.

Per-time-step input gets her per-series list without the two LRP rules, XCM
Grad-CAM and MTEX-CNN Grad-CAM: 25 - 4 = 21.

Two things the brief fixes that these names do NOT carry:

- The network. "Network: compute the scores on two networks, as she said: 'try
  both in the framework tests'." One method on two networks gives two sets of
  scores, so the network is a separate named input, and
  `importance_key_token` folds it into the token the per-fold importance store
  files the scores under ("The importance store key (03 section 5) must include
  every setting that changes a score, including the network").
- Which of the two networks, if either, she keeps. "She has not chosen her
  final 3 yet", so the default list is every method for that kind, in both the
  fast tier and the full tier.

Under the one score per feature rule -- the mean absolute attribution over
samples and time steps -- Saliency (signed) gives exactly the scores Saliency
(absolute value) gives. Both names are here, as she listed both.
"""
import hashlib
import json
from typing import Dict, List, Optional, Tuple

INPUT_KIND_PER_SERIES = 'per_series'
INPUT_KIND_PER_TIME_STEP = 'per_time_step'

__all__ = [
    'INPUT_KIND_PER_SERIES', 'INPUT_KIND_PER_TIME_STEP',
    'HER_NAMES', 'METHOD_FAMILY', 'METHOD_OPTION', 'METHOD_COPIES',
    'NETWORK_PER_SERIES_PLACEHOLDER', 'NETWORK_PER_SERIES_DEC02',
    'NETWORK_PER_TIME_STEP_PLACEHOLDER', 'NETWORK_PER_TIME_STEP_DEC02',
    'NETWORK_XCM', 'NETWORK_MTEX_CNN',
    'NETWORKS_PER_SERIES', 'NETWORKS_PER_TIME_STEP', 'OWN_NETWORK',
    'PER_SERIES_NETWORK_METHODS', 'PER_TIME_STEP_NETWORK_METHODS',
    'FLATTENED_METHODS', 'FLATTENED_VECTOR_METHOD',
    'DEFAULT_PER_SERIES_IMPORTANCE_METHODS',
    'FAST_PER_SERIES_IMPORTANCE_METHODS',
    'DEFAULT_PER_TIME_STEP_IMPORTANCE_METHODS',
    'FAST_PER_TIME_STEP_IMPORTANCE_METHODS',
    'TS_IMPORTANCE_METHODS',
    'default_importance_methods_for', 'is_ts_importance_method',
    'is_flattened_method', 'networks_for', 'network_of_method',
    'methods_for', 'parse_method', 'check_method', 'copies_of',
    'importance_key_parts', 'importance_key_token',
]


# ── the names ─────────────────────────────────────────────────────────────
#
# Each entry is (code name, her words, family, option). The family and the
# option are what `ts_attribution` switches on; her words are what a report
# prints, so a reader of a table never meets a code name alone.

_PER_SERIES_ROWS: List[Tuple[str, str, str, str]] = [
    ('ts_saliency_abs', 'Saliency (absolute value)', 'saliency', 'abs'),
    ('ts_saliency_signed', 'Saliency (signed)', 'saliency', 'signed'),
    ('ts_input_x_gradient', 'Input x Gradient', 'input_x_gradient', ''),
    ('ts_smoothgrad', 'SmoothGrad', 'smoothgrad', ''),
    ('ts_smoothgrad_sq', 'SmoothGrad-squared', 'smoothgrad_sq', ''),
    ('ts_vargrad', 'VarGrad', 'vargrad', ''),
    ('ts_integrated_gradients_zeros',
     'Integrated Gradients (zeros)', 'ig', 'zeros'),
    ('ts_integrated_gradients_train_mean',
     'Integrated Gradients (training mean)', 'ig', 'train_mean'),
    ('ts_integrated_gradients_uniform01',
     'Integrated Gradients (uniform [0, 1))', 'ig', 'uniform01'),
    ('ts_integrated_gradients_real_series',
     'Integrated Gradients (real training grid)', 'ig', 'real_series'),
    ('ts_gradientshap_5', 'GradientSHAP (5 samples)', 'gradientshap', '5'),
    ('ts_gradientshap_50', 'GradientSHAP (50 samples)', 'gradientshap', '50'),
    ('ts_deeplift_zeros', 'DeepLIFT (zeros)', 'deeplift', 'zeros'),
    ('ts_deeplift_train_mean',
     'DeepLIFT (training mean)', 'deeplift', 'train_mean'),
    ('ts_deeplift_uniform01',
     'DeepLIFT (uniform [0, 1))', 'deeplift', 'uniform01'),
    ('ts_deeplift_real_series',
     'DeepLIFT (real training grid)', 'deeplift', 'real_series'),
    ('ts_deepliftshap', 'DeepLiftShap', 'deepliftshap', ''),
    ('ts_guided_backprop', 'Guided Backprop', 'guided_backprop', ''),
    ('ts_deconvolution', 'Deconvolution', 'deconvolution', ''),
    ('ts_lrp_epsilon', 'LRP (epsilon rule)', 'lrp', 'eps'),
    ('ts_lrp_gamma', 'LRP (gamma rule)', 'lrp', 'gamma'),
    ('ts_timing_3', 'TIMING (3 segments)', 'timing', '3'),
    ('ts_timing_50', 'TIMING (50 segments)', 'timing', '50'),
    ('ts_gradcam_xcm', 'XCM Grad-CAM', 'gradcam', 'xcm'),
    ('ts_gradcam_mtex_cnn', 'MTEX-CNN Grad-CAM', 'gradcam', 'mtex_cnn'),
]

# The four her per-time-step list does not hold.
_PER_TIME_STEP_LEAVES_OUT = ('ts_lrp_epsilon', 'ts_lrp_gamma',
                             'ts_gradcam_xcm', 'ts_gradcam_mtex_cnn')

# "Three more candidate methods: each time step becomes a sample carrying its
# sample's label, with the same features, so the input is
# (samples x time steps) by features. Each of lightgbm_gain, treeshap and
# deeplift on that input is its own importance method name."
_FLATTENED_ROWS: List[Tuple[str, str, str, str]] = [
    ('ts_flat_lightgbm_gain',
     'lightgbm_gain on each time step as a sample', 'flattened',
     'lightgbm_gain'),
    ('ts_flat_treeshap',
     'treeshap on each time step as a sample', 'flattened', 'treeshap'),
    ('ts_flat_deeplift',
     'deeplift on each time step as a sample', 'flattened', 'deeplift'),
]

_ROWS = _PER_SERIES_ROWS + _FLATTENED_ROWS

HER_NAMES: Dict[str, str] = {name: words for name, words, _, _ in _ROWS}
METHOD_FAMILY: Dict[str, str] = {name: fam for name, _, fam, _ in _ROWS}
METHOD_OPTION: Dict[str, str] = {name: opt for name, _, _, opt in _ROWS}

PER_SERIES_NETWORK_METHODS: List[str] = [name for name, _, _, _
                                         in _PER_SERIES_ROWS]
PER_TIME_STEP_NETWORK_METHODS: List[str] = [
    name for name in PER_SERIES_NETWORK_METHODS
    if name not in _PER_TIME_STEP_LEAVES_OUT]
FLATTENED_METHODS: List[str] = [name for name, _, _, _ in _FLATTENED_ROWS]

# Which vector importance method each flattened name hands the
# (samples x time steps) by features matrix to.
FLATTENED_VECTOR_METHOD: Dict[str, str] = {
    name: METHOD_OPTION[name] for name in FLATTENED_METHODS}

TS_IMPORTANCE_METHODS: Tuple[str, ...] = tuple(
    PER_SERIES_NETWORK_METHODS + FLATTENED_METHODS)


# ── how many network passes one sample costs ──────────────────────────────
#
# run_checks.py's "copies" column, which sizes the batch
# (`chunk = max(1, ELEM_BUDGET // (F * T * copies))`, run_checks.py:40, 430).
# Everything not named here costs one pass.
METHOD_COPIES: Dict[str, int] = {
    'smoothgrad': 5, 'smoothgrad_sq': 5, 'vargrad': 5,
    'ig': 50, 'deeplift': 2, 'deepliftshap': 16,
}
_COPIES_BY_OPTION: Dict[Tuple[str, str], int] = {
    ('gradientshap', '5'): 5, ('gradientshap', '50'): 50,
    ('timing', '3'): 50, ('timing', '50'): 50,
}


def copies_of(method: str) -> int:
    """Network passes per sample, for sizing a batch only."""
    check_method(method)
    fam, opt = METHOD_FAMILY[method], METHOD_OPTION[method]
    if (fam, opt) in _COPIES_BY_OPTION:
        return _COPIES_BY_OPTION[(fam, opt)]
    return METHOD_COPIES.get(fam, 1)


# ── the networks ──────────────────────────────────────────────────────────
#
# "S: FCN with her table settings (the placeholder) and the 2 December FCN.
#  T: LSTM (the placeholder) and the 2 December causal FCN, explained at its
#  output for the window's last time step. XCM Grad-CAM and MTEX-CNN Grad-CAM
#  use their own networks from the 2 December scripts only."

NETWORK_PER_SERIES_PLACEHOLDER = 'fcn_placeholder'
NETWORK_PER_SERIES_DEC02 = 'fcn_dec02'
NETWORK_PER_TIME_STEP_PLACEHOLDER = 'lstm_placeholder'
NETWORK_PER_TIME_STEP_DEC02 = 'causal_fcn_dec02'
NETWORK_XCM = 'xcm'
NETWORK_MTEX_CNN = 'mtex_cnn'

NETWORKS_PER_SERIES: Tuple[str, ...] = (NETWORK_PER_SERIES_PLACEHOLDER,
                                        NETWORK_PER_SERIES_DEC02)
NETWORKS_PER_TIME_STEP: Tuple[str, ...] = (NETWORK_PER_TIME_STEP_PLACEHOLDER,
                                           NETWORK_PER_TIME_STEP_DEC02)

# A method that brings its own network, so the caller does not choose one.
OWN_NETWORK: Dict[str, str] = {
    'ts_gradcam_xcm': NETWORK_XCM,
    'ts_gradcam_mtex_cnn': NETWORK_MTEX_CNN,
}


# ── the default lists ─────────────────────────────────────────────────────
#
# "With the flag off, the default importance list for S or T, in both fast and
# full, is every method above for that kind. She has not chosen her final 3
# yet. These S and T lists are separate from the vector lists."

DEFAULT_PER_SERIES_IMPORTANCE_METHODS: List[str] = list(
    PER_SERIES_NETWORK_METHODS) + list(FLATTENED_METHODS)
FAST_PER_SERIES_IMPORTANCE_METHODS: List[str] = list(
    DEFAULT_PER_SERIES_IMPORTANCE_METHODS)

DEFAULT_PER_TIME_STEP_IMPORTANCE_METHODS: List[str] = list(
    PER_TIME_STEP_NETWORK_METHODS) + list(FLATTENED_METHODS)
FAST_PER_TIME_STEP_IMPORTANCE_METHODS: List[str] = list(
    DEFAULT_PER_TIME_STEP_IMPORTANCE_METHODS)

_DEFAULTS_BY_KIND = {
    INPUT_KIND_PER_SERIES: (DEFAULT_PER_SERIES_IMPORTANCE_METHODS,
                            FAST_PER_SERIES_IMPORTANCE_METHODS),
    INPUT_KIND_PER_TIME_STEP: (DEFAULT_PER_TIME_STEP_IMPORTANCE_METHODS,
                               FAST_PER_TIME_STEP_IMPORTANCE_METHODS),
}

_NETWORKS_BY_KIND = {
    INPUT_KIND_PER_SERIES: NETWORKS_PER_SERIES,
    INPUT_KIND_PER_TIME_STEP: NETWORKS_PER_TIME_STEP,
}

_METHODS_BY_KIND = {
    INPUT_KIND_PER_SERIES: DEFAULT_PER_SERIES_IMPORTANCE_METHODS,
    INPUT_KIND_PER_TIME_STEP: DEFAULT_PER_TIME_STEP_IMPORTANCE_METHODS,
}


def default_importance_methods_for(input_kind: str,
                                   speed: str = 'full') -> List[str]:
    """The importance methods a per-series or per-time-step search runs.

    Both tiers are the same list until her framework experiments pick the final
    three.
    """
    if input_kind not in _DEFAULTS_BY_KIND:
        raise ValueError(
            f"input_kind must be {INPUT_KIND_PER_SERIES!r} or "
            f"{INPUT_KIND_PER_TIME_STEP!r}, not {input_kind!r}; the vector "
            f"lists are DEFAULT_IMPORTANCE_METHODS and "
            f"FAST_IMPORTANCE_METHODS in find_best_hybrid")
    full, fast = _DEFAULTS_BY_KIND[input_kind]
    if speed not in ('fast', 'full'):
        raise ValueError(f"speed must be 'fast' or 'full', not {speed!r}")
    return list(fast if speed == 'fast' else full)


def methods_for(input_kind: str) -> List[str]:
    """Every method name this kind of input accepts."""
    if input_kind not in _METHODS_BY_KIND:
        raise ValueError(f'no per-series or per-time-step importance methods '
                         f'for input kind {input_kind!r}')
    return list(_METHODS_BY_KIND[input_kind])


def networks_for(input_kind: str) -> Tuple[str, ...]:
    """The two networks the scores are computed on for this kind of input."""
    if input_kind not in _NETWORKS_BY_KIND:
        raise ValueError(f'no per-series or per-time-step networks for input '
                         f'kind {input_kind!r}')
    return _NETWORKS_BY_KIND[input_kind]


def network_of_method(method: str, input_kind: str,
                      network: Optional[str]) -> Optional[str]:
    """The network `method` is explained on, checked against the kind.

    A flattened method fits its own model inside the vector importance code and
    takes no network, so it answers None. XCM Grad-CAM and MTEX-CNN Grad-CAM
    bring their own network and refuse another. Every other method needs one of
    the kind's two networks, and there is no default: she asked for both to be
    tried, so the caller says which one these scores are.
    """
    check_method(method)
    if method in FLATTENED_METHODS:
        if network is not None:
            raise ValueError(
                f'{method} fits its own model on the (samples x time steps) by '
                f'features matrix, so it takes no network; network='
                f'{network!r} was passed')
        return None
    if method in OWN_NETWORK:
        own = OWN_NETWORK[method]
        if network is not None and network != own:
            raise ValueError(
                f'{HER_NAMES[method]} is computed on its own {own} network '
                f'from the 2 December scripts; network={network!r} was passed')
        return own
    allowed = networks_for(input_kind)
    if network is None:
        raise ValueError(
            f'{method} needs a network: one of {list(allowed)}. There is no '
            f'default, because her decision is to compute the scores on both '
            f'("try both in the framework tests")')
    if network not in allowed:
        raise ValueError(
            f'{method} on {input_kind} input runs on {list(allowed)}, not '
            f'{network!r}')
    return network


def is_ts_importance_method(method: str) -> bool:
    """True for one of the names in this module."""
    return method in METHOD_FAMILY


def is_flattened_method(method: str) -> bool:
    """True for one of the three that make each time step a sample."""
    return method in FLATTENED_METHODS


def check_method(method: str) -> None:
    if method not in METHOD_FAMILY:
        raise ValueError(
            f'{method!r} is not a per-series or per-time-step importance '
            f'method. The names are: {sorted(METHOD_FAMILY)}')


def parse_method(method: str, input_kind: str) -> Tuple[str, str]:
    """`(family, option)` of a method, refused when the kind does not hold it."""
    check_method(method)
    if method not in methods_for(input_kind):
        raise ValueError(
            f'{HER_NAMES[method]} is not in her {input_kind} list; that list '
            f'is {methods_for(input_kind)}')
    return METHOD_FAMILY[method], METHOD_OPTION[method]


# ── the store key ─────────────────────────────────────────────────────────

def importance_key_parts(method: str, *, input_kind: str,
                         network: Optional[str],
                         network_settings: Optional[dict] = None,
                         n_time_steps: Optional[int] = None,
                         batch_budget: Optional[int] = None,
                         target_rule: Optional[str] = None,
                         max_seg_len: Optional[int] = None,
                         seed: Optional[int] = None,
                         task_type: Optional[str] = None,
                         captum_version: Optional[str] = None,
                         preprocessing_id: Optional[str] = None,
                         extra: Optional[dict] = None) -> Dict[str, object]:
    """Every setting of these scores that changes a number.

    Brief section 7: "The importance store key (03 section 5) must include
    every setting that changes a score, including the network." 03 section 5
    says the per-fold importance store keys on
    (dataset, kind, fold, method name, input hash) and that "any importance
    setting not folded into the method name is not in the key" -- so these
    parts are hashed into the method-name token by `importance_key_token`,
    which is what the store is given.

    Each part is here because it moves a score:

    - `network` and `network_settings`: a different network, or the same
      network trained for a different number of epochs or at a different
      learning rate, gives different attributions.
    - `n_time_steps`: the look-back window N of a per-time-step dataset.
    - `batch_budget`: the batch size changes the random draws of the uniform
      baseline, the SmoothGrad family, GradientSHAP and TIMING.
    - `target_rule`: which output the attribution explains.
    - `max_seg_len`: TIMING (50 segments) runs with `min(48, T)`.
    - `seed`: the draw of the baseline grids and of TIMING's segments.
    - `task_type`: a classifier is explained at the sample's class, a
      regressor at its one output.
    - `captum_version`: captum 0.8.0 deletes an LRP rule after each call and
      0.7.0 was never run; the two cannot be assumed to agree.
    - `preprocessing_id`: the fold's fitted scaling and fill.
    """
    parts: Dict[str, object] = {
        'method': method,
        'input_kind': input_kind,
        'network': network,
        'reduction': 'mean_abs_over_samples_and_time_steps',
    }
    if network_settings:
        parts['network_settings'] = dict(sorted(network_settings.items()))
    for name, value in (('n_time_steps', n_time_steps),
                        ('batch_budget', batch_budget),
                        ('target_rule', target_rule),
                        ('max_seg_len', max_seg_len),
                        ('seed', seed),
                        ('task_type', task_type),
                        ('captum_version', captum_version),
                        ('preprocessing_id', preprocessing_id)):
        if value is not None:
            parts[name] = value
    if extra:
        parts.update(extra)
    return parts


def importance_key_token(method: str, **parts) -> str:
    """One string naming the method and every setting that changes its scores.

    This is what the per-fold importance store files the scores under, in place
    of the bare method name: `<method>@<network>#<12 hex>`. Two runs whose
    settings differ anywhere cannot read each other's stored scores.
    """
    key = importance_key_parts(method, **parts)
    blob = json.dumps(key, sort_keys=True, default=str).encode()
    digest = hashlib.sha1(blob).hexdigest()[:12]
    network = key.get('network')
    return f'{method}@{network or "no_network"}#{digest}'
