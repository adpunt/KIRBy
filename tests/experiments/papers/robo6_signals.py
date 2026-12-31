"""Additional RoBo6 inputs from the two reports. Settings describe proposals only."""
from hashlib import sha256
from itertools import product

import numpy as np

from . import robo6_periodic as periodic
from .robo6_data import STEPS

SOURCE = "PAPER2_DATASETS/robo6_step2.md"
# Names in one set describe the actual ordered input. Masks used only inside
# a calculation live in View.support, never in the allocation as another view.
CLOCK = {
    "observation_pattern": "observed padding",
    "observation_pattern_angle": "observed padding angle_observed",
    "intervals": "since until",
    "clock_gaps": "magnitude elapsed since until observed padding",
    "clock_gaps_scaled": "magnitude scaled elapsed since until observed padding",
}
LOCAL = {
    "relative_flux": "relative_flux", "change_range": "change range",
    "glint_edges": "onset rise fall", "extrema": "peak minimum prominence duration",
    "glint_shape": "relative_flux change range peak glint area before after ratio asymmetry change_cycle",
    "glint_spacing": "spacing alternating"
}
LIGHT = {"angle_rate": "angle rate", "corrected": "corrected", "detrended": "detrended",
         "illumination": "angle rate corrected detrended light_ok", "lighting_residual": "residual",
         "angle_curve": "curve"}
ROTATION = {
    "rotation_fraction": "fraction", "rotation_phase": "phase_sin phase_cos",
    "cycle": "cycle", "rotation_fit": "fitted", "rotation_error": "error",
    "fit_error": "fitted error", "period_errors": "half double",
    "period_errors_three": "half error double", "profile_fit": "lookup",
    "profile_error": "lookup_error", "profile_pair": "lookup lookup_error",
    "drift_period": "drift local_period",
    "rotation": "cycle phase_sin phase_cos fitted error half double "
                "harmonic_1 harmonic_2 harmonic_3 harmonic_4 harmonic_5 harmonic_6 lookup drift local_period",
}
ROTATION["rotation_raw"] = "fraction " + ROTATION["rotation"]
WAVE = " ".join(f"scale_{i+1}" for i in range(8))
LS = "dominant power fundamental twice"
SPECTRUM = {"sliding_spectrum": LS, "sliding_coverage": LS + " coverage",
            "sliding_dispersion": "local_period theta", "wavelet_eight": WAVE,
            "time_frequency": LS + " " + WAVE + " spectrum_ok"}
SETS = {**CLOCK, **LOCAL, **LIGHT, **ROTATION, **SPECTRUM, "two_periods": "primary secondary",
        "class_templates": " ".join(f"error_{i}" for i in range(6))}
CONTEXT = {"context": "count duration padding_fraction",
           "part_context": "count duration padding_fraction part_index part_count",
           "conditions": "count duration padding_fraction part_index part_count period angle mean",
           "angle_statistics": "angle angle_sd", "period_ratio": "ratio", "period_bic": "delta_bic",
           "part_period": "period", "part_log_period": "log_period",
           "part_dispersion": "period theta", "lc_eta": "EtaE", "lc_periodogram": "period signal_noise"}
VECTORS = {**{name: len(keys.split()) for name, keys in CONTEXT.items()},
           **{f"coefficients_{k}": 2*k+1 for k in (5, 6, 8)},
           "fold_vector_100": 100, "fold_vector_200": 200, "fold_pca_12": 12}
SHORT = {"first_500_phase": (500, 1), "mean_10_phase": (1000, 1),
         "mean_100_phase": (100, 1), "mean_8_harmonics": (1200, 6),
         "folded_phase_benchmark": (200, 2)}
PCA = {f"wavelet_pc_{i}": i for i in range(1, 9)}
ALL = set(SETS) | set(VECTORS) | set(SHORT) | set(PCA) | {"scaled_harmonics"}
PERIOD = ("supplied", "lomb", "pdm")
CLOCK_GRIDS = {"part", "first_observation"}


def register(namespace, spec, time, vector):
    namespace["scaled_harmonics"] = spec(STEPS, 6, ("source", "train_nonzero"), time, SOURCE)
    for name, keys in SETS.items():
        rules = ("source", "train_nonzero") if name == "clock_gaps_scaled" else ("raw",)
        namespace[name] = spec(STEPS, len(keys.split()), rules, time, SOURCE)
    for name, width in PCA.items():
        namespace[name] = spec(STEPS, width, ("raw",), time, SOURCE)
    for name, width in VECTORS.items():
        namespace[name] = spec(None, width, ("raw",), vector, SOURCE)
    refs = ("furfaro", "mean_10", "mean_100", "allworth", "yao_benchmark")
    for name, ref in zip(SHORT, refs):
        origin = namespace[ref]
        namespace[name] = spec(*SHORT[name], origin.preprocessing, origin.coordinates, SOURCE)


def variants(name):
    """Evidence-backed candidate values. No arguments are filled at fit time."""
    if name == "scaled_harmonics":
        return [dict(period_to_steps=1)]
    if name.startswith("clock_gaps"):
        return [dict(origin=origin) for origin in sorted(CLOCK_GRIDS)]
    if name in CLOCK or name in ("relative_flux", "lighting_residual", "context", "part_context",
                                "angle_statistics", "lc_eta", "lc_periodogram") or name in SHORT:
        return [{}]
    if name == "angle_rate":
        return [dict(radius=30., minimum=20)]
    if name == "angle_curve":
        return [dict(degree=d) for d in (1, 2)]
    if name in ROTATION or name == "period_bic":
        orders = (6,) if name in ("rotation", "rotation_raw") else (5, 6, 8)
        hypotheses = ("whole", "other_cycles") if name in (
            "rotation_fit", "rotation_error", "fit_error", "period_errors",
            "period_errors_three", "rotation", "rotation_raw") else ("whole",)
        anchors = ("brightest", "first") if name != "period_bic" else ("first",)
        return [dict(period=p, order=k, ridge=penalty, fit=mode, anchor=anchor,
                     min_cycles=1.5, min_bins=75, bins=200, lag_bins=100)
                for p, k, penalty, mode, anchor in product(PERIOD, orders, (0., .001), hypotheses, anchors)]
    if name in LOCAL:
        return [dict(period=p, half_window=1., noise=3., brightness=.5, duration_fraction=.1,
                     coverage=.5, neighbor_span=1.) for p in PERIOD]
    if name in ("corrected", "illumination", "detrended"):
        geometry = [dict(reference=ref, centre=centre, max_angle=175., floor=.001)
                    for ref, centre in product(("ninety", "fraction"), (False, True))]
        trend = [dict(period=p, min_seconds=60., min_periods=2.) for p in PERIOD]
        if name == "corrected":
            return geometry
        if name == "detrended":
            return trend
        return [dict(a, **b, radius=30., minimum=20) for a, b in product(geometry, trend)]
    if name in SPECTRUM or name in PCA:
        proposals = []
        for p in PERIOD:
            item = dict(period=p)
            if name in PCA or name in ("wavelet_eight", "time_frequency"):
                item.update(short_scale=.5, long_scale=200., max_gap=1.)
            if name in SPECTRUM and name != "wavelet_eight":
                item.update(min_window=30., window_cycles=3., hop=1., coverage=.5)
                if name == "sliding_dispersion":
                    item["trials"] = 1000
                else:
                    proposals.append(dict(item, unit="seconds"))
                    item["unit"] = "Hz"
            proposals.append(item)
        return proposals
    if name == "class_templates":
        return [dict(basis="lighting", bins=100)] + [
            dict(basis="cycle", period=p, bins=200) for p in PERIOD]
    if name == "part_dispersion":
        return [dict(period="pdm")]
    if name.startswith("coefficients_"):
        return [dict(period_to_steps=i) for i in (1, 10)]
    methods = PERIOD[1:] if name in ("part_period", "part_log_period", "period_ratio") else PERIOD
    return [dict(period=p) for p in methods]


def _unit(key):
    if key in ("since", "until", "elapsed", "spacing", "before", "after", "duration",
               "local_period", "period"):
        return "seconds"
    if key in ("rise", "fall", "change"):
        return "mag/s"
    if key in ("angle", "angle_sd"):
        return "degrees"
    if key == "rate":
        return "degrees/s"
    if key in ("observed", "angle_observed", "padding", "onset", "peak", "minimum", "glint",
               "spectrum_ok", "light_ok"):
        return "indicator"
    if key in ("magnitude", "range", "prominence", "alternating", "residual", "fitted", "half",
               "double", "curve", "lookup", "lookup_error", "error", "detrended", "corrected",
               "mean", "change_cycle", "primary", "secondary") or key.startswith(("harmonic_", "error_", "scale_")):
        return "mag"
    if key == "area":
        return "relative flux seconds"
    if key == "drift":
        return "cycles"
    return "unitless"


def _clock(sample, scaled, s):
    mag, angle = sample.T
    obs = mag != 0
    pos = np.flatnonzero(obs)
    steps = np.arange(len(mag))
    since = np.full(len(mag), np.nan)
    until = since.copy()
    since[pos[1:]] = until[pos[:-1]] = np.diff(pos) / 10
    offset = pos[0] if s.get("origin") == "first_observation" else 0
    return dict(magnitude=mag, scaled=scaled, observed=obs, angle_observed=angle != 0,
                padding=steps > pos[-1], elapsed=(steps - offset) / 10, since=since, until=until)


def _local(pos, mag, p, s):
    """Compute at observations. Peak edges, half height and slopes never cross gaps."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    from scipy.signal import find_peaks

    n = len(pos)
    unknown = lambda: np.full(n, np.nan)
    flux = 10. ** (-.4 * (mag - np.median(mag)))
    result = {k: unknown() for keys in LOCAL.values() for k in keys.split()}
    result["relative_flux"] = flux
    issues = dict(unresolved=np.zeros(n, bool), flat_top=np.zeros(n, bool))
    if not s or not np.isfinite(p):
        return result, issues
    contiguous = np.diff(pos) == 1
    rates = (pos[2:] - pos[:-2]) / 10
    ok = contiguous[:-1] & contiguous[1:] & (rates <= s["neighbor_span"])
    result["change"][1:-1] = np.where(ok, (mag[2:] - mag[:-2]) / rates, np.nan)
    half = int(np.floor(5 * p))
    size = 2 * half + 1
    grid = np.full(STEPS, np.nan)
    grid[pos] = mag
    left = np.searchsorted(pos, pos - half)
    right = np.searchsorted(pos, pos + half, side="right")
    eligible = ((right - left >= size * s["coverage"]) & (pos - half >= pos[0])
                & (pos + half <= pos[-1]))
    high = maximum_filter1d(np.where(np.isfinite(grid), grid, -np.inf), size)
    low = minimum_filter1d(np.where(np.isfinite(grid), grid, np.inf), size)
    result["range"][eligible] = (high - low)[pos[eligible]]
    back = pos - round(10 * p)
    lookup = np.full(STEPS, np.nan)
    lookup[pos] = result["range"]
    result["change_cycle"] = result["range"] - np.where(back >= 0, lookup[back.clip(min=0)], np.nan)
    step = np.diff(mag)[contiguous]
    if not len(step):
        return result, issues
    sigma = 1.4826 * np.median(np.abs(step - np.median(step))) / np.sqrt(2)
    radius = int(np.ceil(10 * max(s["half_window"], p / 8)))
    peaks, resolved = [], []
    starts = np.r_[0, np.flatnonzero(~contiguous) + 1, n]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < 3:
            continue
        valid = slice(a + 1, b - 1)
        for k in ("peak", "minimum", "glint", "onset"):
            result[k][valid] = 0.
        faint, _ = find_peaks(mag[a:b])
        result["minimum"][a + faint] = 1.
        indices, stats = find_peaks(-mag[a:b], prominence=(None, None), width=(None, None),
                                    plateau_size=(None, None), wlen=2*radius + 1)
        for j, i in enumerate(indices + a):
            lo, hi = max(a, i - radius), min(b, i + radius + 1)
            prominence = stats["prominences"][j]
            if mag[i] > mag[lo:hi].min() or prominence < sigma * s["noise"]:
                continue
            peaks.append(i)
            result["peak"][i] = 1.
            result["prominence"][i] = prominence
            issues["flat_top"][i] = stats["plateau_sizes"][j] > 1
            l = a + stats["left_ips"][j]
            r = a + stats["right_ips"][j]
            # At most one sample above half height cannot resolve the two edges.
            if (np.floor(r) <= np.ceil(l) or l <= a or r >= b - 1
                    or i == a or i == b - 1):
                issues["unresolved"][i] = True
                result["glint"][i] = np.nan
                continue
            duration = (r - l) / 10
            result["duration"][i] = duration
            result["asymmetry"][i] = ((i-l)-(r-i))/(r-l)
            if duration >= p * s["duration_fraction"] or prominence < s["brightness"]:
                continue
            result["glint"][i] = 1.
            resolved.append(i)
            start, end = int(np.floor(l)), int(np.ceil(r))
            result["onset"][start] = 1.
            result["rise"][i] = 10 * (mag[start] - mag[i]) / (i - start)
            result["fall"][i] = 10 * (mag[end] - mag[i]) / (end - i)
            baseline = flux[i] * 10. ** (-.4 * prominence)
            result["area"][i] = np.maximum(flux[start:end+1] - baseline, 0).sum() / 10
    # One-sided candidates beside holes are not assigned a fall, width or glint.
    for i in np.flatnonzero(~contiguous):
        if i and contiguous[i-1] and mag[i-1] > mag[i]:
            issues["unresolved"][i] = True
        if i+2 < n and contiguous[i+1] and mag[i+2] > mag[i+1]:
            issues["unresolved"][i+1] = True
    peaks = np.asarray(peaks, int)
    if len(peaks):
        previous = np.searchsorted(peaks, np.arange(n)) - 1
        following = np.searchsorted(peaks, np.arange(n), side="right")
        keep = previous >= 0
        result["before"][keep] = (pos[keep] - pos[peaks[previous[keep]]]) / 10
        keep = following < len(peaks)
        result["after"][keep] = (pos[peaks[following[keep]]] - pos[keep]) / 10
        delta = np.diff(pos[peaks])
        result["ratio"][peaks[2:]] = delta[1:] / delta[:-1]
    if len(resolved) > 1:
        result["spacing"][resolved[1:]] = np.diff(pos[resolved]) / 10
        result["alternating"][resolved[1:]] = np.diff(mag[resolved])
    return result, issues


def _lighting(sample, p, s, keys, common):
    from scipy.interpolate import LSQUnivariateSpline

    mag, angle = sample.T
    m, a = mag != 0, angle != 0
    both = m & a
    result = {k: np.full(STEPS, np.nan) for k in keys}
    result["angle"] = np.where(a, angle, np.nan)
    if "rate" in keys:
        pos = np.flatnonzero(a)
        t, y = pos / 10, angle[a]
        l = np.searchsorted(t, t - s["radius"])
        r = np.searchsorted(t, t + s["radius"], side="right")
        n = r - l

        def total(x):
            z = np.r_[0., np.cumsum(x)]
            return z[r] - z[l]

        numerator = n * total(t*y) - total(t)*total(y)
        denominator = n * total(t*t) - total(t)**2
        good = (n >= s["minimum"]) & (denominator > 0)
        result["rate"][pos[good]] = numerator[good] / denominator[good]
    if "corrected" in keys:
        g = (1 + np.cos(np.deg2rad(angle))) / (2 if s["reference"] == "fraction" else 1)
        good = both & (angle <= s["max_angle"]) & (angle > 0) & (g >= s["floor"])
        result["light_ok"] = good
        v = mag[good] - 2.5 * np.log10(g[good])
        result["corrected"][good] = v - v.mean() if len(v) and s["centre"] else v
    if "detrended" in keys and np.isfinite(p):
        t = np.flatnonzero(m) / 10
        width = max(s["min_seconds"], s["min_periods"] * p)
        intervals = int(np.ptp(t) / width)
        if intervals >= 2 and len(t) >= intervals + 3:
            knots = np.linspace(t[0], t[-1], intervals + 1)[1:-1]
            try:
                trend = LSQUnivariateSpline(t, mag[m], knots, k=3, check_finite=True)
                result["detrended"][m] = mag[m] - trend(t)
            except ValueError:
                # Knots without observations on both sides are unsupported.
                pass
    if "curve" in keys and np.count_nonzero(both) > s["degree"]:
        z = angle[both] - angle[both].mean()
        matrix = np.vander(z, s["degree"]+1)
        w = periodic.fit(matrix, mag[both], 0.)
        if w is not None:
            result["curve"][both] = matrix @ w
    if "residual" in keys:
        intercept, slope, lo, hi = common
        good = both & (angle >= lo) & (angle <= hi)
        result["residual"][good] = mag[good] - (intercept + slope*angle[good])
    return result


def _common_lighting(x, train):
    sums = np.zeros(5)
    lo, hi = np.inf, -np.inf
    for i in train:
        mag, angle = x[i].T
        good = (mag != 0) & (angle != 0)
        t, y = angle[good], mag[good]
        if len(t):
            sums += [len(t), t.sum(), y.sum(), t @ y, t @ t]
            lo, hi = min(lo, t.min()), max(hi, t.max())
    n, sx, sy, sxy, sxx = sums
    if not n:
        raise ValueError("Training has no paired angles and magnitudes")
    b = (n*sxy - sx*sy)/(n*sxx - sx**2) if lo != hi else 0.
    return [(sy - b*sx)/n, b, lo, hi]


def _part_periods(x, period, s):
    method = s.get("period", "supplied")
    if method == "supplied":
        return period / 10
    result = []
    for sample in x:
        pos = np.flatnonzero(sample[:, 0])
        result.append(periodic.estimate(pos/10, sample[pos, 0], method))
    return np.asarray(result)


def _templates(x, periods, train, labels, groups, s, details):
    """Exclude every part and occurrence from the same training track."""
    if groups is None or labels is None or len(labels) != len(train) or len(groups) != len(x):
        raise ValueError("Class templates require ordered training labels and all track numbers")
    bins = s["bins"]
    by_track = {}
    totals = np.zeros((6, bins, 2))
    codes = {}
    locations = []
    for sample, period in zip(x, periods):
        mag, angle = sample.T
        if s["basis"] == "lighting":
            pos = np.flatnonzero((mag != 0) & (angle > 0) & (angle <= 180))
            fraction = angle[pos] / 180.
        elif np.isfinite(period):
            pos = np.flatnonzero(mag)
            fraction = ((pos - pos[0]) / (10 * period)) % 1
        else:
            pos, fraction = np.array([], int), np.array([])
        locations.append((pos, np.minimum((bins*fraction).astype(int), bins-1)))
    for i, c in zip(train, labels):
        g = groups[i]
        if codes.setdefault(g, c) != c or c not in range(6):
            raise ValueError("Inconsistent RoBo6 track labels in template training")
        pos, b = locations[i]
        track = by_track.setdefault(g, np.zeros((bins, 2)))
        track[:, 0] += np.bincount(b, weights=x[i, pos, 0], minlength=bins)
        track[:, 1] += np.bincount(b, minlength=bins)
    for g, values in by_track.items():
        totals[codes[g]] += values
    details.update(excluded_training_track=True, class_order=list(range(6)), training_tracks=len(by_track))
    for i, (pos, b) in enumerate(locations):
        values = totals.copy()
        g = groups[i]
        if g in by_track:
            values[codes[g]] -= by_track[g]
        means = np.divide(values[:, :, 0], values[:, :, 1],
                          out=np.full((6, bins), np.nan), where=values[:, :, 1] > 0)
        yield pos, x[i, pos, 0, None] - means[:, b].T


def _short(name, x, period, train, prep, details):
    from . import robo6_views as views
    if name == "mean_8_harmonics":
        scaled = views._scaled(x, prep, train, details)
        out = np.zeros((len(x), 1200, 6), np.float32)
        present = (x[:, :9600, 0] != 0).reshape(len(x), 1200, 8).sum(2)
        for i, sample in enumerate(x):
            pos = np.flatnonzero(sample[:, 0])
            matrix = periodic.design(pos, period[i], 6)
            w = periodic.fit(matrix, scaled[i, pos, 0], 0.)
            if w is None:
                raise ValueError("Grouped harmonics have insufficient rank")
            h = (matrix[:, 1:] * w[1:]).reshape(len(pos), 6, 2).sum(2)
            keep = pos < 9600
            np.add.at(out[i], pos[keep] // 8, h[keep])
        values = out / np.maximum(present[..., None], 1)
        return values, present > 0, [f"harmonic_{i+1}" for i in range(6)], ["mag" if prep == "raw" else "unitless"] * 6
    grid = views._scaled(x, prep, train, details)
    phase, valid = grid[..., 1], x[..., 1] != 0
    unit = "degrees" if prep == "raw" else "unitless"
    if name == "folded_phase_benchmark":
        details.update(period_sha256=sha256(period.astype("<f8", copy=False).tobytes()).hexdigest())
        values = np.zeros((len(x), 200, 2))
        for i, p in enumerate(period):
            bins = views._assign(p, benchmark=True)
            count = np.bincount(bins[valid[i]], minlength=200)
            sums = np.bincount(bins, phase[i], minlength=200)
            values[i, :, 0] = sums / np.maximum(count, 1)
            values[i, :, 1] = count / np.maximum(np.bincount(bins, minlength=200), 1)
        return values, values[..., 1] > 0, ["phase", "observed_fraction"], [unit, "fraction"]
    if name == "first_500_phase":
        return phase[:, :500, None], valid[:, :500], ["phase"], [unit]
    width = SHORT[name][0]
    counts = valid.reshape(len(x), width, -1).sum(2)
    means = phase.reshape(len(x), width, -1).sum(2) / np.maximum(counts, 1)
    return means[..., None], counts > 0, ["phase"], [unit]


def _vector(name, x, period, periods, train, parts, groups, s, details, support):
    from . import robo6_views as views
    if name.startswith("coefficients_"):
        order = int(name.rsplit("_", 1)[1])
        full, _, names, units = views._fourier("fourier_" + str(order), x, period, s, details)
        return full[:, :-1], None, names[:-1], units[:-1]
    if name.startswith("fold_"):
        bins = 100 if name == "fold_vector_100" else 200
        values = np.zeros((len(x), bins))
        if not np.isfinite(periods).all():
            raise ValueError("Missing part period for a folded vector")
        if bins == 200:
            values = views._fold("yao", x[..., 0].astype("f"), x[..., 0] != 0, periods*10)[0][:, :, 0]
        else:
            for i, p in enumerate(periods):
                step = float(np.float32(p*10)) / bins
                assigned = np.rint((np.arange(STEPS) - step/2) / step).astype(int) % bins
                counts = np.bincount(assigned, minlength=bins)
                values[i] = np.bincount(assigned, weights=x[i, :, 0], minlength=bins) / np.maximum(counts, 1)
        if name == "fold_pca_12":
            from sklearn.decomposition import PCA as Projection
            rank = int(np.linalg.matrix_rank(values[train] - values[train].mean(0)))
            if rank < 12:
                raise ValueError("Folded PCA needs training rank at least 12")
            transform = Projection(n_components=12, svd_solver="full").fit(values[train])
            details.update(training_rank=rank, components_sha256=sha256(transform.components_.tobytes()).hexdigest())
            return transform.transform(values), None, [f"PC{i+1}" for i in range(12)], ["mag"] * 12
        return values, None, [f"bin_{i}" for i in range(bins)], ["mag"] * bins
    keys = CONTEXT[name].split()
    values = np.full((len(x), len(keys)), np.nan)
    if "part_index" in keys:
        if groups is None or parts is None:
            raise ValueError("Track context requires part and track membership")
        membership = {}
        for group, part in zip(groups, parts):
            membership.setdefault(group, set()).add(part)
        details["requires_whole_track"] = True
    if name.startswith("lc_"):
        import light_curve as lc
        extractor = lc.EtaE() if name == "lc_eta" else lc.Periodogram(peaks=1)
        details["library_names"] = list(extractor.names)
    for i, sample in enumerate(x):
        pos = np.flatnonzero(sample[:, 0])
        t, y, p = pos / 10, sample[pos, 0], periods[i]
        angle = sample[sample[:, 1] != 0, 1]
        if name == "period_bic":
            values[i] = periodic.compare(t, y, p, s)
        elif name == "period_ratio":
            values[i] = p / (period[i] / 10)
        elif name == "part_dispersion":
            values[i, 0] = p
            if np.isfinite(p):
                values[i, 1] = views.dispersion(t, y, p)
        elif name.startswith("lc_"):
            values[i] = extractor(t, y, sorted=True)
        else:
            item = dict(count=len(pos), duration=np.ptp(t), padding_fraction=(STEPS-1-pos[-1])/STEPS,
                        period=p, log_period=np.log(p), angle=angle.mean() if len(angle) else np.nan,
                        angle_sd=angle.std() if len(angle) else np.nan, mean=y.mean())
            if "part_index" in keys:
                item.update(part_index=parts[i], part_count=len(membership[groups[i]]))
            values[i] = [item[k] for k in keys]
    details["undefined"] = {key: np.flatnonzero(~np.isfinite(v)).tolist() for key, v in zip(keys, values.T)}
    for v in values.T:
        if not np.isfinite(v[train]).any():
            raise ValueError(f"Undefined {name} throughout training")
        v[~np.isfinite(v)] = np.median(v[train][np.isfinite(v[train])])
    return values, None, keys, [_unit(k) for k in keys]


def _projection(values, support, train, n, details):
    # Accumulate the covariance over supported training observations without
    # making a second dense copy of every wavelet in the release.
    valid = np.logical_and.reduce([support["valid_" + key] for key in WAVE.split()])
    count = 0
    total = np.zeros(8)
    outer = np.zeros((8, 8))
    for i in train:
        a = values[i, valid[i]].astype(float)
        total += a.sum(0)
        outer += a.T @ a
        count += len(a)
    if count < 2:
        raise ValueError("Insufficient wavelet support for training PCA")
    mean = total / count
    covariance = outer - count * np.outer(mean, mean)
    rank = int(np.linalg.matrix_rank(covariance))
    if rank < n:
        raise ValueError(f"Requested {n} wavelet components but training rank is {rank}")
    _, directions = np.linalg.eigh(covariance)
    matrix = directions[:, ::-1][:, :n]
    matrix *= np.sign(matrix[np.argmax(abs(matrix), axis=0), np.arange(n)])
    details.update(training_rank=rank, center=mean.tolist(), projection=matrix.tolist())
    out = np.zeros((*valid.shape, n), np.float32)
    for i in range(len(values)):
        out[i, valid[i]] = (values[i, valid[i]] - mean) @ matrix
    support.clear()
    support["valid_projection"] = valid
    return out, valid, [f"PC{i+1}" for i in range(n)], ["mag"] * n


def calculate(name, x, period, train, prep, s, details, groups, parts, labels, support):
    from . import robo6_views as views
    if name == "scaled_harmonics":
        scaled = views._scaled(x, prep, train, details)
        values = np.zeros((len(x), STEPS, 6), np.float32)
        for i, mag in enumerate(x[..., 0]):
            pos = np.flatnonzero(mag)
            matrix = periodic.design(pos, period[i], 6)
            w = periodic.fit(matrix, scaled[i, pos, 0], 0.)
            if w is None:
                raise ValueError("Scaled harmonic fit lacks full rank")
            values[i, pos] = (matrix[:, 1:] * w[1:]).reshape(len(pos), 6, 2).sum(2)
        return values, x[..., 0] != 0, [f"harmonic_{k+1}" for k in range(6)], ["unitless"] * 6
    if not np.all(np.any(x[:, :, 0] != 0, axis=1)):
        raise ValueError("Expected observed magnitudes in every RoBo6 part")
    if name in SHORT:
        return _short(name, x, period, train, prep, details)
    periods = _part_periods(x, period, s)
    if "period" in s:
        details.update(period_source=s["period"], period_seconds=[
            float(p) if np.isfinite(p) else None for p in periods])
    if name in VECTORS:
        return _vector(name, x, period, periods, train, parts, groups, s, details, support)
    keys = (WAVE if name in PCA else SETS[name]).split()
    units = [_unit(k) for k in keys]
    if "dominant" in keys:
        units[0] = s["unit"]
    scaled = views._scaled(x, prep, train, details)[:, :, 0] if name == "clock_gaps_scaled" else None
    common = None
    if name == "lighting_residual":
        common = _common_lighting(x, train)
        details["training_lighting_fit"] = common
    if name == "class_templates":
        templates = _templates(x, periods, train, labels, groups, s, details)
    values = np.zeros((len(x), STEPS, len(keys)), np.float32)
    observed = np.zeros((len(x), STEPS), bool)
    for k in keys:
        support["valid_" + k] = np.zeros_like(observed)
    if name in ("glint_shape", "extrema", "glint_edges"):
        support.update(flat_top=np.zeros_like(observed), unresolved=np.zeros_like(observed))
    for i, (sample, p) in enumerate(zip(x, periods)):
        pos = np.flatnonzero(sample[:, 0])
        mag = sample[pos, 0]
        target = pos
        if name in CLOCK:
            target = np.arange(STEPS)
            features = _clock(sample, None if scaled is None else scaled[i], s)
        elif name in LOCAL:
            features, flags = _local(pos, mag, p, s)
            for k, flag in flags.items():
                if k in support:
                    support[k][i, pos] = flag
        elif name in LIGHT:
            target = np.arange(STEPS)
            features = _lighting(sample, p, s, keys, common)
        elif name in ROTATION:
            features, flags, diag = periodic.rotations(pos/10, mag, p, s, keys)
            details.setdefault("coverage", []).append(diag)
            for k, flag in flags.items():
                details.setdefault(k, []).append(flag)
        elif name == "two_periods":
            result = periodic.two_periods(pos/10, mag, p)
            if result is None:
                continue
            features = dict(zip(keys, result.T))
        elif name in SPECTRUM or name in PCA:
            features = {}
            if name == "sliding_dispersion":
                features.update(zip(keys, periodic.sliding(pos, mag, p, s, pdm=True).T))
            elif name in SPECTRUM and name != "wavelet_eight":
                local = periodic.sliding(pos, mag, p, s)
                features.update(zip((LS + " coverage").split(), local.T))
                features["spectrum_ok"] = np.isfinite(local[:, :4]).all(1)
            if name in PCA or name in ("wavelet_eight", "time_frequency"):
                features.update(zip(WAVE.split(), periodic.wavelets(pos, mag, p, s).T))
        elif name == "class_templates":
            target, result = next(templates)
            features = dict(zip(keys, result.T))
        else:
            raise ValueError(f"Unknown RoBo6 calculation {name}")
        for j, k in enumerate(keys):
            v = np.asarray(features[k])
            valid = np.isfinite(v)
            support["valid_" + k][i, target] = valid
            values[i, target[valid], j] = v[valid]
        observed[i, pos] = True
        if name == "angle_rate":
            observed[i] = sample[:, 1] != 0
    if name in PCA:
        return _projection(values, support, train, PCA[name], details)
    details.update(invalid_fill="zero with separate validity",
                   valid_count={k: int(v.sum()) for k, v in support.items()},
                   unsupported_parts={k: int((~v.any(1)).sum()) for k, v in support.items()})
    if name in LIGHT and "corrected" in keys:
        details["calibration"] = "fraction of illuminated sphere hypothesis only"
    return values, observed, keys, units


def attachment_names(view):
    """Supplementary indicators belong to a measurement with the same coordinates."""
    from .robo6_views import _TIME
    name = view["name"]
    if view["transformation"]:
        return ()
    if view["kind"] == "vector":
        return ("anchor_valid", "repeated_valid") if name.startswith(("fourier_", "coefficients_")) else ()
    result = []
    if view["coordinates"] == _TIME and not name.startswith("clock_gaps"):
        result += ["elapsed", "since_first"]
    if name == "interpolated":
        result += ["interior_fill"]
    if name in ("extrema", "glint_shape", "glint_edges"):
        result += ["unresolved", "flat_top"]
    if name in SETS:
        shared = {"magnitude", "observed", "angle_observed", "padding", "scaled", "elapsed",
                  "spectrum_ok", "light_ok"}
        if name == "illumination":
            shared.add("corrected")
        result.extend("valid_" + k for k in SETS[name].split() if k not in shared)
    if name in PCA:
        result.append("valid_projection")
    if view["embedding"]:
        result.append("token_valid")
    return tuple(result)


def attachments(view, data, support, names):
    if (not names or len(set(names)) != len(names)
            or any(k not in attachment_names(view) for k in names)):
        raise ValueError("Invalid support measurements for the given RoBo6 input")
    arrays, units = [], []
    observed = data.x[..., 0] != 0
    first = observed.argmax(1)
    for name in names:
        if name in ("elapsed", "since_first"):
            origin = first[:, None] if name == "since_first" else 0
            v = np.broadcast_to((np.arange(STEPS) - origin) / 10, observed.shape)
            units.append("seconds")
        else:
            units.append("indicator")
            if name == "interior_fill":
                last = STEPS - 1 - observed[:, ::-1].argmax(1)
                times = np.arange(STEPS)
                v = ~observed & (times > first[:, None]) & (times < last[:, None])
            elif name in ("anchor_valid", "repeated_valid"):
                flags = []
                order = 6 if view["name"] == "fourier_summary" else int(view["name"].split("_")[-1])
                for x, p in zip(data.x, data.period):
                    pos = np.flatnonzero(x[:, 0])
                    t = pos / 10
                    period = p * view["settings"]["period_to_steps"] / 10
                    bins, valid = periodic.repeated(t, period, dict(min_cycles=1.5, min_bins=75))
                    if name == "anchor_valid":
                        matrix = periodic.design(t, period, order)
                        weights = periodic.fit(matrix, x[pos, 0], 0.)
                        valid = valid and weights is not None and np.linalg.norm(weights[1:]) > 1e-10
                    flags.append(valid)
                v = np.array(flags)
            else:
                v = support[name]
        if any(np.array_equal(v, a) for a in arrays):
            raise ValueError("Duplicate RoBo6 support indicator in one addition")
        arrays.append(v)
    return np.stack(arrays, -1).astype("f"), ["support." + k for k in names], units
