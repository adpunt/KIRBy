"""Timing in seconds on one released part. Magnitudes decrease as light increases."""
import numpy as np


def design(time, period, order):
    angles = 2 * np.pi * time[:, None] / period * np.arange(1, order + 1)
    return np.column_stack((np.ones(len(time)),
                            np.stack((np.cos(angles), np.sin(angles)), 2).reshape(len(time), -1)))


def fit(x, y, penalty):
    """Do not let the ridge term hide a deficient design. Leave the mean unpenalised."""
    if len(x) < x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
        return None
    if penalty:
        x = np.vstack((x, np.sqrt(penalty) * np.eye(x.shape[1])[1:]))
        y = np.r_[y, np.zeros(x.shape[1] - 1)]
    return np.linalg.lstsq(x, y, rcond=None)[0]


def powers(t, y, cycles):
    from astropy.timeseries import LombScargle

    if len(t) < 4 or not np.ptp(y) or np.ptp(t) <= cycles / 5:
        return None
    ls = LombScargle(t, y, fit_mean=True, normalization="standard")
    freq, power = ls.autopower(minimum_frequency=cycles / np.ptp(t),
                               maximum_frequency=5., samples_per_peak=5)
    # The exact Nyquist frequency has a zero sine term on the released grid.
    keep = (freq < 5. - 1e-10) & np.isfinite(power)
    if not keep.any():
        return None
    return ls, freq[keep], power[keep]


def dispersion(t, y, candidates):
    """Ten equal bins. Exclude frequencies without residual degrees of freedom."""
    if len(t) < 4 or not np.ptp(y):
        return np.nan, np.nan
    best, value = np.nan, np.inf
    variance = np.var(y, ddof=1)
    for offset in range(0, len(candidates), 64):
        periods = np.asarray(candidates[offset:offset+64])
        fractions = np.remainder(t[None, :], periods[:, None]) / periods[:, None]
        labels = np.minimum(np.floor(10 * fractions).astype(int), 9)
        labels += np.arange(len(periods))[:, None] * 10
        bins = 10 * len(periods)
        counts = np.bincount(labels.ravel(), minlength=bins)
        totals = np.bincount(labels.ravel(), np.broadcast_to(y, labels.shape).ravel(), minlength=bins)
        means = totals / np.maximum(counts, 1)
        residual = y - means[labels]
        dof = len(t) - (counts.reshape(-1, 10) > 0).sum(1)
        trials = (residual**2).sum(1)/np.maximum(dof, 1)/variance
        trials[dof <= 0] = np.inf
        j = trials.argmin()
        if trials[j] < value:
            best, value = periods[j], trials[j]
    return best, value if np.isfinite(value) else np.nan


def estimate(t, y, method):
    """Use observations in this part only. No bound is derived from the supplied value."""
    if method == "pdm":
        return dispersion(t, y, np.geomspace(.2, np.ptp(t) / 2, 1002)[1:-1])[0] if np.ptp(t) > .4 else np.nan
    result = powers(t, y, 2)
    if result is None:
        return np.nan
    _, freq, strength = result
    return 1 / freq[np.argmax(strength)]


def repeated(t, period, s):
    if not np.isfinite(period) or period <= 0:
        return 0, False
    bins = np.floor(np.remainder(t / period, 1) * 100).astype(int)
    occupied = int(len(np.unique(bins)))
    return occupied, np.ptp(t) >= s["min_cycles"] * period and occupied >= s["min_bins"]


def _fit_one(t, y, p, s):
    x = design(t, p, s["order"])
    bins, eligible = repeated(t, p, s)
    coeff = fit(x, y, s["ridge"]) if eligible and bins >= 3 * s["order"] else None
    return x, coeff, bins


def _predict_cycles(x, y, cycles, s):
    """Remove every reading in the predicted cycle together before solving."""
    prediction = np.full(len(y), np.nan)
    basis = np.full((len(y), s["order"]), np.nan)
    for cycle in np.unique(cycles):
        test = cycles == cycle
        if np.count_nonzero(~test) < x.shape[1]:
            continue
        coefficients = fit(x[~test], y[~test], s["ridge"])
        if coefficients is not None:
            prediction[test] = x[test] @ coefficients
            basis[test] = (x[test, 1:] * coefficients[1:]).reshape(test.sum(), -1, 2).sum(2)
    return prediction, basis


def _profile(y, fraction, cycles, bins):
    """Mean at the same fractional position using other cycles exclusively."""
    positions = np.minimum((fraction * bins).astype(int), bins - 1)
    _, groups = np.unique(cycles * bins + positions, return_inverse=True)
    counts = np.bincount(positions)[positions] - np.bincount(groups)[groups]
    total = np.bincount(positions, y)[positions] - np.bincount(groups, y)[groups]
    return np.divide(total, counts, out=np.full(len(y), np.nan), where=counts > 0)


def _drift(t, y, p, cycles, anchor, coeff, s):
    """Estimate the lag once per observed cycle, in a two-cycle window."""
    unique = np.unique(cycles)
    offsets = np.full(len(unique), np.nan)
    slope = offsets.copy()
    shifts = np.arange(-.5, .5, 1 / s["lag_bins"])
    # One quadrature per lag, without interpolation across data gaps.
    weights = coeff[1:].reshape(-1, 2)
    angle = shifts[:, None] * np.arange(1, len(weights) + 1) * 2 * np.pi
    c, z = np.cos(angle), np.sin(angle)
    rotated = np.stack((c * weights[:, 0] - z * weights[:, 1],
                        z * weights[:, 0] + c * weights[:, 1]), 2).reshape(len(shifts), -1)
    signals = design(t, p, s["order"])[:, 1:]
    for j, cycle in enumerate(unique):
        centre = (cycle + .5) * p + anchor
        if centre - p < t[0] or centre + p > t[-1]:
            continue
        lo, hi = np.searchsorted(t, [centre - p, centre + p])
        if hi - lo < p * 10 or hi - lo < 3:
            continue
        values = y[lo:hi] - y[lo:hi].mean()
        predicted = signals[lo:hi] @ rotated.T
        predicted -= predicted.mean(0)
        norm = np.linalg.norm(values) * np.linalg.norm(predicted, axis=0)
        scores = np.divide(values @ predicted, norm, out=np.full(len(shifts), np.nan), where=norm > 0)
        if np.isfinite(scores).any() and np.nanmax(scores) > 0:
            best = np.nanmax(scores)
            if np.count_nonzero(np.isclose(scores, best)) == 1:
                offsets[j] = shifts[np.nanargmax(scores)]
    if len(unique) >= 3:
        change = np.diff(offsets)
        valid = (np.diff(unique) == 1) & (np.abs(change) < .5)
        slope[1:-1] = np.where(valid[:-1] & valid[1:], (change[:-1] + change[1:]) / 2, np.nan)
    ix = np.searchsorted(unique, cycles)
    return offsets[ix], p / (1 - slope[ix])


def rotations(t, y, p, s, keys):
    result = {k: np.full(len(t), np.nan) for k in keys}
    flags = dict(anchor_valid=False, repeated_valid=False)
    diagnostic = {}
    if not np.isfinite(p):
        return result, flags, diagnostic
    for ratio, key in ((1, "error"), (.5, "half"), (2, "double")):
        if key != "error" and key not in keys:
            continue
        period = ratio * p
        x, weights, bins = _fit_one(t, y, period, s)
        diagnostic[key] = [float(np.ptp(t) / period), bins, weights is not None]
        if weights is None:
            # A short part may still carry a phase relative to its first reading.
            if ratio == 1 and s["anchor"] == "first":
                cycle = (t - t[0]) / p
                result.update(fraction=cycle % 1, phase_sin=np.sin(2 * np.pi * cycle),
                              phase_cos=np.cos(2 * np.pi * cycle), cycle=np.floor(cycle))
            continue
        anchor = t[0]
        valid = False
        if s["anchor"] == "brightest":
            search = np.arange(1000) * period / 1000
            curve = design(search, period, s["order"]) @ weights
            if np.ptp(curve) > 1e-10:
                anchor = search[np.argmin(curve)]
                valid = True
        continuous = (t - anchor) / period
        fraction = continuous % 1
        cycles = np.floor(continuous).astype(int)
        if s["fit"] == "other_cycles":
            fitted, harmonics = _predict_cycles(x, y, cycles, s)
        else:
            fitted = x @ weights
            harmonics = (x[:, 1:] * weights[1:]).reshape(len(y), -1, 2).sum(2)
        result[key] = y - fitted
        if ratio != 1:
            continue
        flags.update(anchor_valid=valid, repeated_valid=True)
        result.update(fraction=fraction, phase_sin=np.sin(2 * np.pi * fraction),
                      phase_cos=np.cos(2 * np.pi * fraction), cycle=cycles, fitted=fitted)
        result.update({f"harmonic_{i+1}": v for i, v in enumerate(harmonics.T)})
        if set(keys) & {"lookup", "lookup_error"}:
            lookup = _profile(y, fraction, cycles, s["bins"])
            result.update(lookup=lookup, lookup_error=y - lookup)
            diagnostic["other_cycle_matches"] = int(np.isfinite(lookup).sum())
        if "drift" in keys:
            result["drift"], result["local_period"] = _drift(t, y, p, cycles, anchor, weights, s)
    return result, flags, diagnostic


def compare(t, y, p, settings):
    """Gaussian BIC with a common set of observed readings at P and 2P."""
    if not np.isfinite(p):
        return np.nan
    bic = []
    for period in (p, 2 * p):
        x, w, _ = _fit_one(t, y, period, settings)
        if w is None:
            return np.nan
        mse = np.mean((x @ w - y) ** 2)
        if mse <= 0:
            return np.nan
        bic.append(len(y) * np.log(mse) + x.shape[1] * np.log(len(y)))
    return bic[0] - bic[1]


def two_periods(t, y, p):
    """Look for an independent peak in the residuals and jointly refit both sinusoids."""
    if not np.isfinite(p) or np.ptp(t) < 2 * p:
        return None
    primary = design(t, p, 1)
    w = fit(primary, y, 0.)
    if w is None:
        return None
    spectrum = powers(t, y - primary @ w, 2)
    if spectrum is None:
        return None
    _, freq, power = spectrum
    ratio = np.maximum(freq * p, 1 / (freq * p))
    good = (np.abs(ratio - np.round(ratio)) * np.minimum(freq, 1 / p) * np.ptp(t)) > 1
    if not good.any():
        return None
    other = freq[good][power[good].argmax()]
    matrix = np.column_stack([primary, design(t, 1 / other, 1)[:, 1:]])
    w = fit(matrix, y, 0.)
    if w is None:
        return None
    return np.column_stack((matrix[:, 1:3] @ w[1:3], matrix[:, 3:] @ w[3:]))


def sliding(pos, mag, p, s, *, pdm=False):
    """Use the closest eligible time centre, including the earlier one on a tie."""
    observed = pos / 10.
    width = 2 if pdm else 5
    result = np.full((len(pos), width), np.nan)
    if not np.isfinite(p):
        return result
    span = max(s["min_window"], s["window_cycles"] * p)
    hop = s["hop"]
    if np.ptp(observed) < span:
        return result
    first = observed[0] + span / 2
    centres = np.arange(first, observed[-1] - span / 2 + 1e-8, hop)
    nearest = np.clip(np.ceil((observed - first) / hop - .5).astype(int), 0, len(centres)-1)
    for j, centre in enumerate(centres):
        hit = (nearest == j) & (np.abs(observed - centre) <= hop / 2 + 1e-8)
        if not hit.any():
            continue
        lo, hi = np.searchsorted(observed, [centre - span / 2, centre + span / 2])
        ratio = (hi - lo) / np.ceil(span * 10)
        if not pdm:
            result[hit, 4] = ratio
        t, y = observed[lo:hi], mag[lo:hi]
        if ratio < s["coverage"] or len(t) < 4 or not np.ptp(y):
            continue
        if pdm:
            if np.ptp(t) > .4:
                result[hit] = dispersion(t, y, np.geomspace(.2, np.ptp(t) / 2, s["trials"]+2)[1:-1])
        else:
            ls = powers(t, y, 2)
            if ls is None:
                continue
            model, f, strength = ls
            best = np.argmax(strength)
            result[hit, 0] = f[best] if s["unit"] == "Hz" else 1 / f[best]
            result[hit, 1] = strength[best]
            for n in (1, 2):
                if n / p < 5 - 1e-10:
                    result[hit, n + 1] = model.power(n / p)
    return result


def wavelets(pos, mag, p, s):
    import pywt

    result = np.full((len(pos), 8), np.nan)
    if not np.isfinite(p) or p <= s["short_scale"]:
        return result
    grid = np.arange(pos[0], pos[-1] + 1)
    interior = np.interp(grid, pos, mag)
    scales = 10 * np.geomspace(s["short_scale"], min(s["long_scale"], p), 8)
    values, _ = pywt.cwt(interior, scales, "morl", sampling_period=.1, method="fft")
    distances = np.minimum(pos - pos[0] + 1, pos[-1] - pos + 1)
    for i in np.flatnonzero(np.diff(pos) - 1 > 10 * s["max_gap"]):
        distances = np.minimum(distances, np.maximum(pos[i] + 1 - pos, pos - pos[i+1] + 1))
    support = distances[:, None] > np.sqrt(2) * scales[None]
    result[support] = np.abs(values[:, pos - pos[0]].T)[support]
    return result
