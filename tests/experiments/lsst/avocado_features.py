"""Boone's 41 PLAsTiCC features on the matched LSST objects.

Source: kboone/avocado at cd7809db4d7eb92860b178d8f5a53ab16f03ad91,
avocado/plasticc.py, PlasticcFeaturizer. No simulated objects or class labels.
The inputs are background-subtracted observations and daily GP predictions.
"""
import warnings

import numpy as np


DAYS = np.arange(59480, 60776)
FRACTIONS = (.5, .2)
SIDES = ("fwd", "bwd")
COLOURS = (("red", 5), ("blue", 1))
PERCENTILES = (10, 30, 50, 70, 90)
HOST = ("hostgal_photoz", "hostgal_photoz_err")


def names():
    fields = ["host_photoz", "host_photoz_error", "length_scale", "max_mag", "pos_flux_ratio",
              "max_flux_ratio_red", "max_flux_ratio_blue", "min_flux_ratio_red", "min_flux_ratio_blue",
              "max_dt", "positive_width", "negative_width"]
    for side in SIDES:
        intervals = [f"time_{side}_max_{fraction}" for fraction in FRACTIONS]
        fields += intervals + [f"{name}_ratio_{colour}" for name in intervals for colour, _ in COLOURS]
    fields += ["frac_s2n_5", "frac_s2n_-5", "frac_background", "time_width_s2n_5", "count_max_center"]
    fields += [f"count_max_{side}_{n}" for side in ("rise", "fall") for n in (20, 50, 100)]
    fields += ["peak_frac_2", "total_s2n"]
    return fields + [f"percentile_diff_{q}_50" for q in PERCENTILES if q != 50]


def _interval(x, peak, step):
    after = x[peak::step][1:]
    result = []
    for fraction in FRACTIONS:
        found = np.flatnonzero(after < x[peak] * fraction)
        result.append(found[0] + 1 if len(found) else np.nan)
    return np.asarray(result)


def _median(values, axis=None):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        return np.nanmedian(values, axis=axis)


@np.errstate(divide="ignore", invalid="ignore")
def extract(curve, host, flux, daily, log_time_metric):
    """Retain the published order and undefined values until fold imputation."""
    from scipy.signal import find_peaks

    if daily.shape != (6, len(DAYS)) or len(host) != 2 or len(flux) != len(curve.mjd):
        raise ValueError("Expected two host measurements and six daily PLAsTiCC predictions")
    peak = np.argmax(daily, axis=1)
    high, low = daily.max(axis=1), daily.min(axis=1)
    i = 3
    result = [*host, log_time_metric, -2.5 * np.log10(abs(high[i])), high[i] / (high[i] - low[i])]
    for height in (abs(high), abs(low)):
        result.extend(height[k] / (height[k] + height[i]) for _, k in COLOURS)
    result += [peak[5] - peak[1], np.maximum(daily[i], 0).sum() / high[i],
               np.minimum(daily[i], 0).sum() / low[i]]
    for step in (1, -1):
        times = np.array([_interval(x, j, step) for x, j in zip(daily, peak)])
        result.extend(times[i])
        for t in times.T:
            result.extend(t[k] / (t[k] + t[i]) for _, k in COLOURS)
    sn = flux / curve.error
    significant = curve.mjd[np.abs(sn) > 5]
    result += [(sn > 5).mean(), (sn < -5).mean(), (np.abs(sn) < 3).mean(),
               np.ptp(significant) if len(significant) > 1 else -1]
    offset = curve.mjd - np.median(DAYS[peak])
    middle = np.count_nonzero(np.abs(offset) < 5)
    result.append(middle)
    for side in (-1, 1):
        # The original bins are open at both ends, including shared boundaries.
        total = middle
        for left, right in ((5, 20), (20, 50), (50, 100)):
            total += np.count_nonzero((side * offset > left) & (side * offset < right))
            result.append(total)
    secondary = []
    quantiles = np.full((6, len(PERCENTILES)), np.nan)
    for k, x in enumerate(daily):
        _, properties = find_peaks(x, height=np.abs(x).max() / 5.)
        peaks = np.sort(properties["peak_heights"])
        if len(peaks) >= 2:
            secondary.append(peaks[-2] / peaks[-1])
        observed = flux[curve.band == k]
        if len(observed):
            quantiles[k] = (np.percentile(observed, PERCENTILES) - low[k]) / (high[k] - low[k])
    result += [_median(secondary) if secondary else np.nan, np.linalg.norm(sn)]
    q = _median(quantiles, axis=0)
    result.extend(q[[0, 1, 3, 4]] - q[2])
    return np.asarray(result, dtype=float)
