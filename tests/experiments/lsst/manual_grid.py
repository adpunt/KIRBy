"""Per-passband measurements on the released LSST positions.

Each position is a coordinate after resampling within one passband.
Units of change refer to these positions. No elapsed time is inferred.
"""
import numpy as np


BANDS = "ugrizy"
SOURCE = "PAPER2_DATASETS/feature_reports/lsst.md"
SCALE = dict(mad_multiplier=1.4826, fallback="training_median_per_band", invalid=0)
_SUMMARIES = ("robust_scale", "noise_estimate", "inv_eta", "cusum_range", "stetJ_mean",
              "stetK", "beyond2_fraction", "scale_fallback", "scale_valid",
              "variation_valid", "stetJ_valid", "stetK_valid")
SWT = "https://github.com/PyWavelets/pywt/blob/v1.5.0/pywt/_swt.py"
SFA = ("https://github.com/aeon-toolkit/aeon/blob/v1.3.0/aeon/transformations/"
       "collection/dictionary_based/_sfa_fast.py")


def candidates():
    def view(name, settings, source=SOURCE, **kwargs):
        return dict(name=name, kind="grid", settings=settings, source=source,
                    manual_grid=True, **kwargs)

    return [
        view("level_excess", dict(**SCALE, windows=[5, 9], local_scatter="MAD")),
        view("level_excess_local", dict(windows=[5, 9], local_scatter="MAD")),
        view("variability", dict(**SCALE, ddof=1, beyond=2,
                                 prefix="sum_online_mean_deviations_over_expanding_sd")),
        dict(name="variability_summary", kind="vector", source=SOURCE, manual_grid=True,
             settings=dict(**SCALE, ddof=1, beyond=2, fields=list(_SUMMARIES),
                           center="median_for_robust_terms_mean_for_cusum_and_eta")),
        view("shape", dict(**SCALE, lags=[2, 4, 8], excess_windows=[5, 9],
                           plateau="middle_left", prominence="full")),
        view("excursions", dict(**SCALE, length=3, cutoffs=[2, 3]),
             "https://academic.oup.com/mnras/article/464/1/274/2194634#section-2-13"),
        *[view(f"swt_{wavelet}_{level}", dict(
            wavelet=wavelet, level=level, norm=False, approximation=2,
            reflect_per_side=2 if level == 3 else 0), SWT)
          for wavelet in ("haar", "db2") for level in (2, 3)],
        view("sfa_positions", dict(alphabet_size=4, binning_method="equi-depth",
                                   anova=False, variance=False, norm=False, bigrams=False,
                                   lower_bounding=True, return_sparse=False, n_jobs=1),
             SFA, requires=["window_size", "word_length"]),
    ]


def resolve(view, inputs):
    if (view["name"] != "sfa_positions" or set(inputs) != {"window_size", "word_length"}
            or any(type(v) is not int for v in inputs.values())
            or not 2 <= inputs["word_length"] <= inputs["window_size"] <= 36
            or inputs["word_length"] % 2):
        raise ValueError("LSST SFA needs a window of 2 to 36 positions and an even word length within it")
    result = {k: v for k, v in view.items() if k != "requires"}
    return dict(result, settings=dict(view["settings"], **inputs))


def estimated_width(view):
    cfg = view["settings"]
    if view.get("requires"):
        return None
    name = view["name"]
    if name in ("level_excess", "level_excess_local"):
        return 19 * len(cfg["windows"]) + (18 if name == "level_excess" else 0)
    if name == "variability":
        return 6 * (6 + 5)
    if name == "variability_summary":
        return 6 * len(_SUMMARIES)
    if name == "shape":
        return 6 * (8 + len(cfg["lags"]) + len(cfg["excess_windows"])) + 2 + len(cfg["lags"])
    if name == "excursions":
        return 6 * (len(cfg["cutoffs"]) + 1)
    if name.startswith("swt_"):
        return 6 * (cfg["level"] + 1) + 2 * cfg["level"]
    if name == "sfa_positions":
        return 6 * cfg["word_length"] + 1
    raise ValueError(name)


def _mad(x, axis=1):
    return np.median(abs(x - np.median(x, axis=axis, keepdims=True)), axis=axis, keepdims=True)


def _divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 0)


def _rolling(x, width):
    half = width // 2
    padded = np.pad(x, ((0, 0), (half, half), (0, 0)), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1)
    median = np.nanmedian(windows, axis=-1)
    scatter = np.nanmedian(abs(windows - median[..., None]), axis=-1)
    return median, scatter


def _features(x):
    parts, names = [], []

    def add(name, values):
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[None, :, None]
        if values.ndim != 3 or values.shape[2] not in (1, 6):
            raise ValueError("Expected a shared position mask or one measurement per passband")
        parts.append(np.broadcast_to(values, (*x.shape[:2], values.shape[2])))
        names.extend([name] if values.shape[2] == 1 else [b + "." + name for b in BANDS])

    return add, parts, names


def _level(x, cfg, add, med=None, scale=None):
    positions = np.arange(x.shape[1])
    for w in cfg["windows"]:
        level, scatter = _rolling(x, w)
        add(f"level_w{w}", level)
        add(f"excess_w{w}", x - level)
        add(f"scatter_w{w}", scatter)
        add(f"edge_w{w}", np.minimum(positions, len(positions) - positions - 1) < w // 2)
    if scale is not None:
        add("z", _divide(x - med, scale))
        add("asinh", np.arcsinh(_divide(x, scale)))
        add("scale_valid", scale > 0)


def _variability(x, cfg, add, med, scale):
    n = x.shape[1]
    diff = np.diff(x, axis=1)
    previous = (np.arange(n) > 0)[None, :, None]
    centred = x - x.mean(axis=1, keepdims=True)
    ss = np.sum(centred ** 2, axis=1, keepdims=True)
    ss[np.ptp(x, axis=1, keepdims=True) == 0] = 0
    sd = np.sqrt(ss / (n - cfg["ddof"]))
    add("vn_step", _divide(np.diff(x, axis=1, prepend=x[:, :1]) ** 2, ss))
    add("vn_step_valid", previous & (ss > 0))
    add("cusum", _divide(np.cumsum(centred, axis=1), n * sd))
    add("cusum_valid", sd > 0)

    # Update each contribution once. Recentring all earlier measurements
    # on the mean at j would force every partial sum to zero.
    mu = x[:, 0].copy()
    total = np.zeros_like(mu)
    m2 = np.zeros_like(mu)
    prefix = np.zeros_like(x)
    valid = np.zeros_like(x, dtype=bool)
    for j in range(1, n):
        delta = x[:, j] - mu
        mu += delta / (j + 1)
        change = x[:, j] - mu
        m2 += delta * change
        total += change
        s = np.sqrt(np.maximum(m2, 0) / j)
        prefix[:, j] = _divide(total, (j + 1) * s)
        valid[:, j] = s > 0
    add("cusum_prefix", prefix)
    add("cusum_prefix_valid", valid)

    noise = cfg["mad_multiplier"] * _mad(diff) / np.sqrt(2.)
    d = np.sqrt(n / (n - 1)) * _divide(x - med, noise)
    product = d[:, 1:] * d[:, :-1]
    pair = np.zeros_like(x)
    pair[:, 1:] = np.sign(product) * np.sqrt(abs(product))
    add("stetJ_pair", pair)
    add("stetJ_pair_valid", previous & (noise > 0))
    z = _divide(x - med, scale)
    add("stetK_term", abs(z))
    add("beyond2", abs(z) > cfg["beyond"])
    add("scale_valid", scale > 0)


def _extrema(x):
    from scipy.signal import find_peaks

    turns, prom, asym = (np.zeros_like(x) for _ in range(3))
    valid = np.zeros_like(x, dtype=bool)
    for i in range(len(x)):
        for b, series in enumerate(x[i].T):
            high, props = find_peaks(series, prominence=(None, None))
            low, _ = find_peaks(-series)
            turns[i, high, b] = 1
            turns[i, low, b] = -1
            prom[i, high, b] = props["prominences"]
            pos = np.searchsorted(low, high)
            inside = (pos > 0) & (pos < len(low))
            peak, index = high[inside], pos[inside]
            rise, fall = peak - low[index - 1], low[index] - peak
            asym[i, peak, b] = (rise - fall) / (rise + fall)
            valid[i, peak, b] = True
    return turns, prom, asym, valid


def _summary(values, cfg, med, scale, fallback_used):
    """Per-band reductions of the same variability measurements, with explicit support."""
    add, parts, names = _features(values)
    _variability(values, cfg, add, med, scale)
    tracks = np.concatenate(parts, axis=-1)

    def field(name):
        return tracks[..., [names.index(b + "." + name) for b in BANDS]]

    eta = field("vn_step").sum(1)
    noise = cfg["mad_multiplier"] * _mad(np.diff(values, axis=1))[:, 0] / np.sqrt(2.)
    # The scale cancels in K. Use the original centred observations even if
    # the median deviation vanishes for a nonconstant signal.
    deviation = np.abs(values - med)
    rms = np.sqrt(np.mean(deviation ** 2, axis=1))
    features = (scale[:, 0], noise, _divide(np.ones_like(eta), eta), np.ptp(field("cusum"), axis=1),
                field("stetJ_pair")[:, 1:].mean(1), _divide(deviation.mean(1), rms), field("beyond2").mean(1),
                fallback_used[:, 0], scale[:, 0] > 0, eta > 0, noise > 0, rms > 0)
    labels = [b + "." + k for b in BANDS for k in _SUMMARIES]
    return np.stack(features, axis=-1).reshape(len(values), -1), labels


def _shape(x, cfg, add, scale):
    n = x.shape[1]
    j = np.arange(n)
    for lag in [1, *cfg["lags"]]:
        d = np.zeros_like(x)
        d[:, lag:] = x[:, lag:] - x[:, :-lag]
        name = "d1" if lag == 1 else f"dk{lag}"
        add(name, d)
        add(name + "_valid", j >= lag)
    curvature = np.zeros_like(x)
    curvature[:, 1:-1] = np.diff(x, n=2, axis=1)
    add("d2", curvature)
    add("interior", (j > 0) & (j < n - 1))
    for name, value in zip(("turn", "prom", "asym", "asym_valid"), _extrema(x)):
        add(name, value)
    for width in cfg["excess_windows"]:
        sign = np.sign(x - _rolling(x, width)[0])
        reset = (sign == 0) | (sign != np.roll(sign, 1, axis=1))
        reset[:, 0] = True
        start = np.maximum.accumulate(reset * j[None, :, None], axis=1)
        add(f"run_w{width}", np.where(sign == 0, 0, j[None, :, None] - start + 1))
    variation = np.cumsum(abs(np.diff(x, axis=1, prepend=x[:, :1])), axis=1)
    add("tv", _divide(variation, n * scale))
    add("tv_valid", scale > 0)


def _excursions(x, cfg, add, med, scale):
    z = _divide(x - med, scale)
    length = cfg["length"]
    triples = np.lib.stride_tricks.sliding_window_view(z, length, axis=1)
    for cutoff in cfg["cutoffs"]:
        flag = np.zeros_like(z)
        flag[:, length - 1:] = np.where((triples >= cutoff).all(-1), 1,
                                       np.where((triples <= -cutoff).all(-1), -1, 0))
        add(f"same_sign_{length}_beyond{cutoff}", flag)
    add("same_sign_valid", (scale > 0) & (np.arange(x.shape[1])[None, :, None] >= length - 1))


def _wavelet(x, cfg, add):
    import pywt

    pad = cfg["reflect_per_side"]
    values = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="reflect") if pad else x
    wavelet = pywt.Wavelet(cfg["wavelet"])
    coeff = pywt.swt(values, wavelet, level=cfg["level"], axis=1, norm=cfg["norm"])
    n = x.shape[1]
    j = np.arange(n)
    for level in range(1, cfg["level"] + 1):
        approximation, detail = coeff[-level]
        add(f"swt_d{level}", detail[:, pad:pad + n])
        if level == cfg["approximation"]:
            add(f"swt_a{level}", approximation[:, pad:pad + n])
        add(f"edge_{level}", np.minimum(j, n - 1 - j) < 2 ** level)
        # PyWavelets indexes from 1 - filter_length/2 through filter_length/2.
        dilation_sum = 2 ** level - 1
        left = (wavelet.dec_len // 2 - 1) * dilation_sum
        right = wavelet.dec_len // 2 * dilation_sum
        add(f"support_{level}_valid", (j >= left) & (j + right < n))


def _sfa(x, z, cfg):
    from aeon.transformations.collection.dictionary_based import SFAFast
    from aeon.transformations.collection.dictionary_based._sfa_fast import generate_words

    length, width = cfg["window_size"], cfg["word_length"]
    shifts = 2 * np.arange(width - 1, -1, -1, dtype=np.uint32)
    results = [np.zeros((len(v), 36, width * 6 + 1), dtype=np.float64) for v in (x, z)]
    names = []
    for j, band in enumerate(BANDS):
        channels = [np.ascontiguousarray(v[:, :, j]) for v in (x, z)]
        sfa = SFAFast(**cfg).fit(channels[0][:, None, :])
        if sfa.letter_bits != 2 or sfa.word_length_actual != width:
            raise ValueError("SFA settings differ from the requested word")
        for inputs, output in zip(channels, results):
            coefficients = sfa.transform_mft(inputs)
            if width <= 16:
                words = generate_words(coefficients, False, False, length, sfa.breakpoints,
                                       width, sfa.letter_bits)
                letters = (words[..., None] >> shifts) & 3
            else:
                # A packed 32-bit word cannot retain more than 16 base-4 letters.
                letters = np.stack([np.digitize(coefficients[:, :, k], sfa.breakpoints[k],
                                                right=True) for k in range(width)], axis=-1)
            output[:, :37-length, j*width:(j+1)*width] = letters
        names.extend(f"{band}.letter_{i}" for i in range(width))
    for output in results:
        output[:, :37-length, -1] = 1
    return *results, [*names, "window_valid"], dict(support="window_start", window=length,
                                                     padding="zero outside full windows")


def _mask_counts(info, names, train, heldout):
    """Count positions outside support separately from real zeros and edge flags."""
    info["channels"] = list(BANDS)
    masks = [(i, name) for i, name in enumerate(names)
             if name.endswith("_valid") or name == "interior"]
    info["outside_support"] = {
        split: {name: int((values[..., i] == 0).sum()) for i, name in masks}
        for split, values in (("train", train), ("heldout", heldout))}


def transform(view, x, y, z, seed, device):
    name, cfg = view["name"], view["settings"]
    x, z = (np.asarray(v, dtype=np.float64) for v in (x, z))
    if name == "sfa_positions":
        train, heldout, names, info = _sfa(x, z, cfg)
        _mask_counts(info, names, train, heldout)
        return train, heldout, names, info
    info = {}
    if "mad_multiplier" in cfg:
        fallback = np.median(cfg["mad_multiplier"] * _mad(x), axis=0, keepdims=True)
        info.update(fallback=fallback.ravel().tolist(), fallback_samples={})
    if name.startswith("swt_"):
        info.update(reflect_per_side=cfg["reflect_per_side"], extension="periodic_after_reflection",
                    padding="reflect_2_per_side" if cfg["reflect_per_side"] else "none")

    def calculate(values, split):
        add, parts, names = _features(values)
        if name.startswith("swt_"):
            _wavelet(values, cfg, add)
        elif name == "level_excess_local":
            _level(values, cfg, add)
        else:
            med = np.median(values, axis=1, keepdims=True)
            scale = cfg["mad_multiplier"] * _mad(values)
            info["fallback_samples"][split] = {
                b: np.flatnonzero(scale[:, 0, j] == 0).tolist() for j, b in enumerate(BANDS)}
            fallback_used = scale == 0
            scale = np.where(fallback_used, fallback, scale)
            if name == "variability_summary":
                return _summary(values, cfg, med, scale, fallback_used)
            if name == "level_excess":
                _level(values, cfg, add, med, scale)
            elif name == "variability":
                _variability(values, cfg, add, med, scale)
            elif name == "shape":
                _shape(values, cfg, add, scale)
            elif name == "excursions":
                _excursions(values, cfg, add, med, scale)
            else:
                raise ValueError(name)
        return np.concatenate(parts, axis=-1), names

    train, names = calculate(x, "train")
    heldout, other = calculate(z, "heldout")
    if names != other or len(names) != estimated_width(view):
        raise ValueError(f"LSST measurement names differ for {name}")
    _mask_counts(info, names, train, heldout)
    return train, heldout, names, info
