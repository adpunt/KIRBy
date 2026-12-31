"""Fits in archive positions for LSST. No passband shares a physical time.

The view factory supplies only its ordered training labels. Supervised
profiles exclude a whole inner fold for every training sample.
"""
from collections import Counter
from importlib.metadata import version

import numpy as np

from .data import LABELS


_BANDS = "ugrizy"
_N = 36
_SOURCE = "PAPER2_DATASETS/lsst_fitted.md#"
_TREND = ("flat_resid", "lin_resid")
_BLOCKS = ("block_level", "block_excess", "block_len", "dist_cp",
           "block_valid", "dist_cp_valid", "noise_fallback")
_BAZIN = ("bazin_fit", "bazin_resid", "bazin_sresid", *_TREND,
          "bazin_fit_valid", "bazin_sresid_valid")
_PARAMETERS = ("amplitude", "offset", "j0", "tau_rise", "tau_fall", "peak_position",
               "bazin_scaled_sse", "flat_median_scaled_sse", "constant_scaled_sse",
               "linear_scaled_sse", "bic_bazin_minus_constant", "bic_bazin_minus_linear",
               "bazin_fit_valid", "peak_position_valid", "scaled_sse_valid",
               "bazin_scaled_sse_valid")
_GP = ("gp_mean", "gp_std", "gp_resid", "gp_sresid", "gp_valid", "noise_fallback")


def candidates():
    """Enumerate the proposals. Nothing here reads curves or fits a model."""
    def view(name, fields, section, *, kind="grid", requires=(), **settings):
        if fields:
            settings["output_dims"] = len(fields) * len(_BANDS)
        result = dict(name=name, kind=kind, settings=settings,
                      source=_SOURCE + section, fitted_grid=True)
        if requires:
            result["requires"] = list(requires)
        return result

    noise = dict(noise="1.4826*MAD(diff)/sqrt(2)", fallback="training_positive_median")
    blocks = dict(noise, fitness="measures", change_points="midpoint",
                  nearest_tie="earlier", prior="astropy")
    trend = dict(flat="median", linear="ordinary_least_squares_with_intercept")
    bazin = dict(trend, positions=[1, 36], tau_bounds=[0.3, 36], j0_bounds=[-10, 46],
                 min_amplitude=0, noise=noise["noise"], scale="range", solver="trf",
                 tolerance=1e-8, initial="twice_range_min_first_max",
                 requires=["initial_rise", "initial_fall", "max_nfev"])
    supervised = dict(supervised=True, folds="shuffle_without_labels")
    items = [
        view("bayesian_blocks", _BLOCKS, "segmentation", p0=0.05, **blocks),
        view("bayesian_blocks_calibrated", _BLOCKS, "segmentation",
             requires=["p0_values", "shuffles"], target_fraction=0.05,
             calibration="nearest_fraction_with_change_then_smallest_p0", **blocks),
        view("trend_grid", _TREND, "template-fits", **trend),
        view("bazin_grid", _BAZIN, "template-fits", prefix=False, **bazin),
        view("bazin_prefix", (*_BAZIN, "lin_resid_valid"), "template-fits", prefix=True, **bazin),
        view("bazin_parameters", _PARAMETERS, "template-fits", kind="vector",
             prefix=False, **bazin),
        view("index_gp", _GP, "gaussian-process", requires=["length_scale"],
             kernel="Matern32", variance="within_band_population", mean="median", **noise),
    ]
    for k in (None, 1, 2, 3):
        method = "median" if k is None else f"medoid{k}"
        for distance in ("absdiff", "dtw"):
            items.append(view(
                f"prototype_{method}_{distance}", (), "class-profiles",
                requires=["inner_folds"], method="median" if k is None else "PAM_Euclidean",
                k=k, distance=distance, radius=2 if distance == "dtw" else None,
                match="lowest_sum_whole_band", scale="1.4826*MAD", fallback="training_median",
                output_dims=2 * len(_BANDS) * len(LABELS), **supervised))
    items.append(view(
        "shapelet_profiles", (), "shapelet-profiles",
        requires=["inner_folds", "n_shapelet_samples", "shapelets_per_class"],
        extractor="aeon.RandomShapeletTransform", aeon="1.3.0", min_shapelet_length=3,
        remove_self_similar=True, batch_size=100, distance="z_normalised_mean_square",
        placement="window_start", order="passband_class_quality", **supervised))
    return items


def estimated_width(view):
    return view["settings"].get("output_dims")


def diagnostic_inputs(view):
    """Small explicit fixtures for tests. The adapter never calls this function."""
    settings = dict(p0_values=[0.01, 0.05], shuffles=2, initial_rise=2., initial_fall=4.,
                    max_nfev=500, inner_folds=2, length_scale=3.,
                    n_shapelet_samples=32, shapelets_per_class=1)
    return {name: settings[name] for name in view.get("requires", ())}


def resolve(view, inputs):
    """Validate all missing settings before the comparison acquires an identity."""
    if (not view.get("requires") or not isinstance(inputs, dict)
            or inputs.keys() != set(view["requires"])):
        raise ValueError("Supply exactly the required LSST fit inputs")

    def finite(number):
        return type(number) in (int, float) and np.isfinite(number)

    cfg = dict(view["settings"])
    for key, value in inputs.items():
        if key == "p0_values":
            if (not isinstance(value, list) or not value
                    or not all(finite(p) and 0 < p < 1 for p in value)
                    or len(set(value)) != len(value)):
                raise ValueError("p0_values requires distinct probabilities in (0, 1)")
            cfg[key] = list(value)
            continue
        if key in ("initial_rise", "initial_fall"):
            lo, hi = cfg["tau_bounds"]
            ok = finite(value) and lo <= value <= hi
        elif key == "length_scale":
            ok = finite(value) and value > 0
        else:
            ok = type(value) is int and value >= (2 if key == "inner_folds" else 1)
        if not ok:
            raise ValueError(f"Invalid LSST fit input {key}")
        cfg[key] = value
    if "shapelets_per_class" in cfg:
        cfg["output_dims"] = 2 * len(_BANDS) * len(LABELS) * cfg["shapelets_per_class"]
    return dict({k: v for k, v in view.items() if k != "requires"}, settings=cfg)


def _mad(values):
    return 1.4826 * np.median(abs(values - np.median(values, axis=1, keepdims=True)), axis=1)


def _noise(values):
    return _mad(np.diff(values, axis=1)) / np.sqrt(2.)


def _positive_median(noise):
    return np.array([np.median(a[a > 0]) if np.any(a > 0) else 0. for a in noise.T])


def _trend(values):
    flat = values - np.median(values, axis=1, keepdims=True)
    if values.shape[1] == 1:
        return flat, np.zeros_like(values)
    t = np.arange(values.shape[1]) - (values.shape[1] - 1) / 2
    centered = flat - flat.mean(axis=1, keepdims=True)
    slope = np.einsum("ijk,j->ik", centered, t) / (t @ t)
    return flat, centered - slope[:, None, :] * t[None, :, None]


def _pack(fields, arrays):
    """Keep all quantities for a passband adjacent, in the given order."""
    return np.stack([arrays[k] for k in fields], -1).reshape(*arrays[fields[0]].shape[:-1], -1)


def _starts(normalized, p0):
    """Astropy PointMeasures for equal uncertainty within each passband.

    Each prefix tries every possible start of its final block. Trace back
    through all starts, including the case of 36 individual blocks.
    """
    n, length = normalized.shape
    penalty = 4 - np.log(73.53 * p0 * length ** -0.478)
    best = np.zeros((n, length + 1))
    last = np.zeros((n, length + 1), dtype=int)
    samples = np.arange(n)
    for end in range(1, length + 1):
        sums = np.cumsum(normalized[:, end - 1::-1], axis=1)[:, ::-1]
        score = sums**2 / (2 * np.arange(end, 0, -1)) - penalty + best[:, :end]
        last[:, end] = score.argmax(axis=1)
        best[:, end] = score[samples, last[:, end]]
    starts = np.zeros((n, length), dtype=bool)
    end = np.full(n, length)
    while np.any(end):
        end = last[samples, end]
        starts[samples, end] = True
    return starts


def _block_locations(values, fallback, p0):
    noise = _noise(values)
    sig = np.where(noise > 0, noise, fallback)
    level = np.median(values, axis=1, keepdims=True)
    z = np.divide(values - level, sig[:, None], where=sig[:, None] > 0,
                  out=np.zeros_like(values))
    valid = (sig > 0) | (np.ptp(values, axis=1) == 0)
    starts = _starts(z.transpose(0, 2, 1).reshape(-1, _N), p0)
    starts = starts.reshape(len(values), -1, _N).transpose(0, 2, 1)
    return starts, valid, (noise == 0) & (sig > 0)


def _calibrate(values, fallback, cfg, seed):
    rng = np.random.default_rng(seed)
    hits = Counter()
    trials = 0
    for _ in range(cfg["shuffles"]):
        shuffled = rng.permuted(values, axis=1)
        for p in cfg["p0_values"]:
            starts, valid, _ = _block_locations(shuffled, fallback, p)
            hits[p] += int(np.sum(starts[:, 1:].any(axis=1) & valid))
        trials += int(valid.sum())
    if trials == 0:
        raise ValueError("No valid shuffled LSST passbands for calibration")
    best = min(hits, key=lambda p: (abs(hits[p] / trials - cfg["target_fraction"]), p))
    return dict(p0=best, valid_shuffled_bands=trials,
                with_change=[dict(p0=p, count=hits[p]) for p in cfg["p0_values"]])


def _blocks(values, fallback, p0):
    starts, valid, used = _block_locations(values, fallback, p0)
    j = np.arange(_N)[None, :, None]
    first = np.maximum.accumulate(np.where(starts, j, 0), axis=1)
    end = np.minimum.accumulate(np.where(starts, j, _N)[:, ::-1], axis=1)[:, ::-1]
    stop = np.concatenate((end[:, 1:], np.full_like(end[:, :1], _N)), axis=1)
    length = stop - first
    sums = np.concatenate((np.zeros_like(values[:, :1]), np.cumsum(values, axis=1)), axis=1)
    level = (np.take_along_axis(sums, stop, 1) - np.take_along_axis(sums, first, 1)) / length
    left = np.where(first > 0, j - first + 0.5, np.inf)
    right = np.where(stop < _N, stop - j - 0.5, np.inf)
    distance = np.where(left <= right, left, -right)
    ok = np.broadcast_to(valid[:, None], values.shape)
    cp = ok & np.isfinite(distance)
    return _pack(_BLOCKS, dict(
        block_level=np.where(ok, level, 0.),
        block_excess=np.where(ok, level - np.median(values, axis=1, keepdims=True), 0.),
        block_len=length * ok, dist_cp=np.where(cp, distance, 0.),
        block_valid=ok, dist_cp_valid=cp, noise_fallback=np.broadcast_to(used[:, None], values.shape)))


def _gp(values, fallback, length_scale):
    """Condition each band independently via the shared correlation eigensystem."""
    j = np.arange(_N)
    d = np.sqrt(3.) * abs(j[:, None] - j) / length_scale
    eigenvalues, basis = np.linalg.eigh((1 + d) * np.exp(-d))
    correlation = np.maximum(eigenvalues, 0.)
    noise = _noise(values)
    sig = np.where(noise > 0, noise, fallback)
    median = np.median(values, axis=1, keepdims=True)
    centered = values - median
    prior = np.var(centered, axis=1)[:, :, None] * correlation
    gain = np.divide(prior, prior + sig[:, :, None]**2, out=np.zeros_like(prior),
                     where=sig[:, :, None] > 0)
    projected = np.einsum("ijk,jm->ikm", centered, basis)
    mean = median + np.einsum("ikm,jm->ijk", gain * projected, basis)
    std = sig[:, None] * np.sqrt(np.einsum("ikm,jm->ijk", gain, basis ** 2))
    ok = np.broadcast_to(sig[:, None] > 0, values.shape)
    resid = np.where(ok, values - mean, 0.)
    scaled = np.divide(resid, np.hypot(std, sig[:, None]), out=np.zeros_like(std), where=ok)
    used = (noise == 0) & (sig > 0)
    return _pack(_GP, dict(
        gp_mean=np.where(ok, mean, 0.), gp_std=std, gp_resid=resid, gp_sresid=scaled,
        gp_valid=ok, noise_fallback=np.broadcast_to(used[:, None], values.shape)))


def _bazin(parameters, positions, *, jacobian=False):
    amplitude, offset, j0, rise, fall = parameters
    u = positions - j0
    curve = np.exp(-u / fall - np.logaddexp(0., -u / rise))
    if not jacobian:
        return amplitude * curve + offset
    weighted = amplitude * curve
    logistic = np.exp(-np.logaddexp(0., u / rise))
    return np.stack([curve, np.ones_like(u), weighted * (1 / fall - logistic / rise),
                     -weighted * u * logistic / rise**2, weighted * u / fall**2], axis=1)


def _fit_bazin(series, cfg, counts):
    """Fit one passband using only the supplied positions."""
    from scipy.optimize import least_squares

    span = np.ptp(series)
    if len(series) < 5 or span == 0:
        counts["short" if len(series) < 5 else "constant"] += 1
        return None
    j = np.arange(1., len(series) + 1.)
    # Affine flux scaling preserves the least-squares objective up to a factor.
    floor = series.min()
    y = (series - floor) / span
    initial = [2., 0., j[y.argmax()], cfg["initial_rise"], cfg["initial_fall"]]
    low, high = cfg["tau_bounds"]
    a, b = cfg["j0_bounds"]
    tol = cfg["tolerance"]
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            fit = least_squares(
                lambda p: _bazin(p, j) - y, initial,
                jac=lambda p: _bazin(p, j, jacobian=True),
                bounds=([cfg["min_amplitude"], -np.inf, a, low, low],
                        [np.inf, np.inf, b, high, high]),
                method=cfg["solver"], ftol=tol, gtol=tol, xtol=tol, x_scale=1.,
                max_nfev=cfg["max_nfev"])
    except (FloatingPointError, np.linalg.LinAlgError):
        counts["numerical_failure"] += 1
        return None
    if not fit.success or not np.isfinite(fit.x).all():
        counts["limit" if fit.status == 0 else "fit_failure"] += 1
        return None
    parameters = fit.x.copy()
    parameters[0] *= span
    parameters[1] = parameters[1] * span + floor
    fitted = _bazin(parameters, j)
    if not np.isfinite(parameters).all() or not np.isfinite(fitted).all():
        counts["numerical_failure"] += 1
        return None
    counts["success"] += 1
    counts["bound"] += int(np.any(fit.active_mask))
    amplitude, _, j0, rise, fall = parameters
    peak = None
    if fall > rise and amplitude > 0 and not fit.active_mask[0]:
        peak = j0 + rise * np.log((fall - rise) / rise)
        counts["outside"] += int(peak < j[0] or peak > j[-1])
    else:
        counts["no_peak"] += 1
    return parameters, fitted, peak


def _templates(values, cfg, *, static):
    """Retain fitted trajectories, or the separately requested static parameters."""
    prefix = cfg["prefix"]
    counts = Counter()
    result = {name: np.zeros_like(values) for name in (*_BAZIN, "lin_resid_valid")}
    if static:
        params = {name: np.zeros((len(values), len(_BANDS))) for name in _PARAMETERS}
    for stop in (range(1, _N + 1) if prefix else [_N]):
        part = values[:, :stop]
        flat, linear = _trend(part)
        at = slice(stop - 1, stop) if prefix else slice(0, stop)
        result["flat_resid"][:, at] = flat[:, at]
        result["lin_resid"][:, at] = linear[:, at]
        result["lin_resid_valid"][:, at] = stop >= 2
        if stop < 5:
            counts["short"] += len(values) * len(_BANDS)
            continue
        noise = _noise(part)
        if static:
            for key, difference in (("flat_median", flat), ("linear", linear),
                                    ("constant", part - part.mean(axis=1, keepdims=True))):
                scaled = np.divide(difference, noise[:, None], where=noise[:, None] > 0,
                                   out=np.zeros_like(difference))
                params[f"{key}_scaled_sse"] = np.sum(scaled ** 2, axis=1)
            params["scaled_sse_valid"] = noise > 0
        for i, band in np.ndindex(noise.shape):
            series = part[i, :, band]
            fit = _fit_bazin(series, cfg, counts)
            if fit is None:
                continue
            p, fitted, peak = fit
            residual = series - fitted
            index = (i, at, band)
            result["bazin_fit"][index] = fitted[at]
            result["bazin_resid"][index] = residual[at]
            result["bazin_fit_valid"][index] = 1
            if noise[i, band] > 0:
                result["bazin_sresid"][index] = residual[at] / noise[i, band]
                result["bazin_sresid_valid"][index] = 1
            else:
                counts["zero_noise"] += 1
            if not static:
                continue
            for key, value in zip(_PARAMETERS[:5], p):
                params[key][i, band] = value
            params["bazin_fit_valid"][i, band] = 1
            if peak is not None:
                params["peak_position"][i, band] = peak
                params["peak_position_valid"][i, band] = 1
            if noise[i, band] > 0:
                error = np.sum(result["bazin_sresid"][index] ** 2)
                params["bazin_scaled_sse"][i, band] = error
                params["bazin_scaled_sse_valid"][i, band] = 1
                for name, k in (("constant", 1), ("linear", 2)):
                    difference = error - params[f"{name}_scaled_sse"][i, band]
                    params[f"bic_bazin_minus_{name}"][i, band] = difference + (5 - k) * np.log(stop)
    if static:
        matrix = _pack(_PARAMETERS, params)
    else:
        matrix = _pack((*_BAZIN, "lin_resid_valid") if prefix else _BAZIN, result)
    return matrix, dict(counts)


def _medoids(curves, k):
    """Find k distinct observed profiles by PAM BUILD and best improving SWAP."""
    from scipy.spatial.distance import cdist

    if np.unique(curves, axis=0).shape[0] < k:
        return None
    distance = cdist(curves, curves, metric="euclidean")
    current = np.full(len(curves), np.inf)
    selected = []
    for _ in range(k):
        cost = np.minimum(distance, current).sum(axis=1)
        cost[current == 0] = np.inf
        selected.append(int(cost.argmin()))
        current = np.minimum(current, distance[selected[-1]])
    if k == 1:
        return selected
    while True:
        total = distance[selected].min(axis=0).sum()
        swap = None
        for j in range(k):
            others = distance[selected[:j] + selected[j + 1:]].min(axis=0)
            cost = np.minimum(distance, others).sum(axis=1)
            cost[others == 0] = np.inf
            index = int(cost.argmin())
            if cost[index] < total:
                total = cost[index]
                swap = (j, index)
        if swap is None:
            return selected
        selected[swap[0]] = swap[1]


def _dtw(values, reference, radius):
    """Local squared costs along the optimal path, summed at each query position."""
    n, width = values.shape
    costs = np.full((n, width + 1, width + 1), np.inf)
    costs[:, 0, 0] = 0
    for i in range(1, width + 1):
        for j in range(max(1, i - radius), min(i + radius, width) + 1):
            best = np.minimum(costs[:, i - 1, j - 1],
                              np.minimum(costs[:, i - 1, j], costs[:, i, j - 1]))
            costs[:, i, j] = best + (values[:, i - 1] - reference[j - 1])**2
    output = np.zeros_like(values)
    i, j = np.full(n, width), np.full(n, width)
    while np.any(i):
        active = np.flatnonzero(i)
        a, b = i[active], j[active]
        output[active, a - 1] += (values[active, a - 1] - reference[b - 1])**2
        move = np.argmin([costs[active, a - 1, b - 1],
                          costs[active, a - 1, b], costs[active, a, b - 1]], axis=0)
        i[active] -= move != 2
        j[active] -= move != 1
    return output


def _standardize(values, fallback):
    scale = _mad(values)
    sig = np.where(scale > 0, scale, fallback)
    centered = values - np.median(values, axis=1, keepdims=True)
    z = np.divide(centered, sig[:, None], out=np.zeros_like(values), where=sig[:, None] > 0)
    return z, sig > 0, (scale == 0) & (sig > 0)


def _prototypes(train, labels, query, source_indices, cfg, seed):
    """Fit class profiles in each passband, then compare unseen curves."""
    fallback = np.median(_mad(train), axis=0)
    ref, ok, _ = _standardize(train, fallback)
    values, valid, used = _standardize(query, fallback)
    meta = dict(scale_fallback=fallback.tolist(), fallback_count=used.sum(axis=0).tolist(),
                eligible={}, medoids={})
    output = np.zeros((len(query), _N, cfg["output_dims"]))
    for channel, band in enumerate(_BANDS):
        for c, label in enumerate(LABELS):
            key = f"{band}.{label}"
            match = (labels == c) & ok[:, channel]
            meta["eligible"][key] = int(match.sum())
            if not match.any():
                continue
            curves = ref[match, :, channel]
            if cfg["method"] == "median":
                profiles = [np.median(curves, axis=0)]
            else:
                ids = _medoids(curves, cfg["k"])
                if ids is None:
                    continue
                meta["medoids"][key] = source_indices[match][ids].tolist()
                profiles = curves[ids]
            offset = 2 * (channel * len(LABELS) + c)
            best = np.full(len(query), np.inf)
            for profile in profiles:
                x = values[:, :, channel]
                cost = (abs(x - profile) if cfg["distance"] == "absdiff"
                        else _dtw(x, profile, cfg["radius"]))
                total = cost.sum(axis=1)
                take = valid[:, channel] & (total < best)
                output[take, :, offset] = cost[take]
                output[take, :, offset + 1] = 1
                best[take] = total[take]
    return output, meta


def _profile(values, template, min_sd):
    """Score each complete window. Position j is the start of the window."""
    windows = np.lib.stride_tricks.sliding_window_view(values, len(template), axis=1)
    diff = windows - windows.mean(axis=2, keepdims=True)
    scale = windows.std(axis=2, keepdims=True)
    normalized = np.divide(diff, scale, where=scale > min_sd, out=np.zeros_like(diff))
    return ((normalized - template) ** 2).mean(axis=2)


def _shapelets(train, labels, query, source_indices, cfg, seed):
    """Within each passband, compare against class-specific shapelets by gain."""
    from aeon.transformations.collection.shapelet_based import RandomShapeletTransform
    from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD

    if version("aeon") != cfg["aeon"]:
        raise ImportError(f"LSST shapelet profiles require aeon=={cfg['aeon']}")
    output = np.zeros((len(query), _N, cfg["output_dims"]))
    meta = dict(shapelets=[], min_sd=AEON_NUMBA_STD_THRESHOLD)
    k = cfg["shapelets_per_class"]
    n_classes = len(np.unique(labels))
    if n_classes < 2:
        return output, meta
    for channel, band in enumerate(_BANDS):
        values = np.ascontiguousarray(train[:, None, :, channel])
        if not np.ptp(values, axis=0).any() or not np.ptp(values, axis=2).any():
            continue
        selector = RandomShapeletTransform(
            n_shapelet_samples=cfg["n_shapelet_samples"], max_shapelets=n_classes * k,
            batch_size=cfg["batch_size"], min_shapelet_length=cfg["min_shapelet_length"],
            remove_self_similar=cfg["remove_self_similar"], random_state=seed, n_jobs=1)
        selector.fit(values, labels)
        found = Counter()
        for gain, length, start, _, idx, c, template in selector.shapelets:
            rank = found[c]
            if rank >= k:
                raise ValueError("Unexpected number of class shapelets")
            found[c] += 1
            meta["shapelets"].append(dict(
                band=band, label=LABELS[c], rank=rank + 1, start=int(start),
                length=int(length), gain=float(gain), training_sample=int(source_indices[idx])))
            offset = 2 * ((channel * len(LABELS) + c) * k + rank)
            profile = _profile(query[:, :, channel], template, AEON_NUMBA_STD_THRESHOLD)
            output[:, :profile.shape[1], offset] = profile
            output[:, :profile.shape[1], offset + 1] = 1
    return output, meta


def _crossfit(x, y, z, cfg, seed, build):
    """Use the same membership after changing a training label."""
    folds = cfg["inner_folds"]
    if folds > len(x):
        raise ValueError("LSST inner_folds exceeds the training sample count")
    order = np.random.default_rng(seed).permutation(len(x))
    membership = np.empty(len(x), dtype=int)
    for f, heldout in enumerate(np.array_split(order, folds)):
        membership[heldout] = f
    train = np.empty((len(x), _N, cfg["output_dims"]))
    info = dict(inner_fold=membership.tolist(), inner_fits=[])
    for f in range(folds):
        ref = np.flatnonzero(membership != f)
        heldout = np.flatnonzero(membership == f)
        train[heldout], details = build(x[ref], y[ref], x[heldout], ref, cfg, seed)
        info["inner_fits"].append(details)
    test, info["full_fit"] = build(x, y, z, np.arange(len(x)), cfg, seed)
    return train, test, info


def _descriptions(name, cfg):
    """Return passband fields and an explicit association to each required mask."""
    if name == "trend_grid":
        return _TREND, {}
    if name.startswith("bayesian_blocks"):
        return _BLOCKS, {**dict.fromkeys(_BLOCKS[:3], "block_valid"), "dist_cp": "dist_cp_valid"}
    if name == "index_gp":
        return _GP, dict.fromkeys(_GP[:4], "gp_valid")
    if name == "bazin_parameters":
        return _PARAMETERS, {
            **dict.fromkeys(_PARAMETERS[:5], "bazin_fit_valid"),
            "peak_position": "peak_position_valid",
            "bazin_scaled_sse": "bazin_scaled_sse_valid",
            **dict.fromkeys(_PARAMETERS[7:10], "scaled_sse_valid"),
            **dict.fromkeys(_PARAMETERS[10:12], "bazin_scaled_sse_valid")}
    if name in ("bazin_grid", "bazin_prefix"):
        masks = {**dict.fromkeys(_BAZIN[:2], "bazin_fit_valid"),
                 "bazin_sresid": "bazin_sresid_valid"}
        if cfg["prefix"]:
            return (*_BAZIN, "lin_resid_valid"), dict(masks, lin_resid="lin_resid_valid")
        return _BAZIN, masks
    if name == "shapelet_profiles":
        fields = [f"shapelet{label}_rank{r + 1}" for label in LABELS
                  for r in range(cfg["shapelets_per_class"])]
    elif name.startswith("prototype_"):
        fields = [f"proto{label}_{cfg['distance']}" for label in LABELS]
    else:
        raise ValueError(f"Unknown LSST fitted view {name!r}")
    masks = {field: f"{field}_valid" for field in fields}
    return [field for pair in masks.items() for field in pair], masks


def transform(view, x, y, z, seed, device):
    """Build one fitted view through the same interface as other LSST views."""
    if view.get("requires"):
        raise ValueError(f"Supply LSST view inputs {view['requires']}")
    x, z = (np.asarray(a, dtype=np.float64) for a in (x, z))
    if any(a.ndim != 3 or a.shape[1:] != (_N, len(_BANDS)) or not len(a)
           or not np.isfinite(a).all() for a in (x, z)):
        raise ValueError("LSST requires finite flux at 36 positions and 6 passbands")
    y = np.asarray(y)
    if (y.shape != (len(x),) or y.dtype.kind not in "iu"
            or y.min() < 0 or y.max() >= len(LABELS)):
        raise ValueError("LSST requires the ordered training class codes")
    cfg = view["settings"]
    name = view["name"]
    fields, masks = _descriptions(name, cfg)
    names = [f"{band}.{field}" for band in _BANDS for field in fields]
    info = dict(passbands=list(_BANDS), coordinate="resampled_index", fit_device="cpu")
    dependencies = []
    if cfg.get("supervised"):
        selector = _shapelets if name == "shapelet_profiles" else _prototypes
        train, test, evidence = _crossfit(x, y, z, cfg, seed, selector)
        info.update(evidence)
        if selector is _shapelets:
            dependencies.extend(["aeon", "numba", "scikit-learn"])
        elif cfg["k"] is not None:
            dependencies.append("scipy")
    elif name == "trend_grid":
        train, test = (_pack(_TREND, dict(zip(_TREND, _trend(a)))) for a in (x, z))
    elif name.startswith("bazin_"):
        static = name == "bazin_parameters"
        train, info["train_fits"] = _templates(x, cfg, static=static)
        test, info["heldout_fits"] = _templates(z, cfg, static=static)
        dependencies.append("scipy")
    else:
        fallback = _positive_median(_noise(x))
        info["training_noise_median"] = fallback.tolist()
        if name == "index_gp":
            train, test = (_gp(a, fallback, cfg["length_scale"]) for a in (x, z))
        else:
            calibration = (dict(p0=cfg["p0"]) if name == "bayesian_blocks"
                           else _calibrate(x, fallback, cfg, seed))
            info.update(calibration)
            train, test = (_blocks(a, fallback, calibration["p0"]) for a in (x, z))

    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise FloatingPointError(f"LSST {name} produced a nonfinite output")
    info["fit_packages"] = {pkg: version(pkg) for pkg in dependencies}
    info["validity"] = {f"{band}.{key}": f"{band}.{value}" for band in _BANDS
                        for key, value in masks.items()}
    info["undefined"] = {}
    for split, matrix in (("train", train), ("heldout", test)):
        counts = {}
        indices = {feature: i for i, feature in enumerate(names)}
        for key, mask in info["validity"].items():
            count = int(np.count_nonzero(matrix[..., indices[mask]] == 0))
            if count:
                counts[key] = count
        info["undefined"][split] = counts
    return train, test, names, info
