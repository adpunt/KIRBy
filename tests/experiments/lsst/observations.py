"""Separate PLAsTiCC comparisons on verified UEA objects.

The archive index is never used as a date. Only an archive ID can select a
curve. Neither the source class nor a supervised training label enters a view.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from io import BytesIO
from itertools import combinations
import json
import math
import os
from pathlib import Path

import numpy as np

from . import avocado_features, observation_models
from .data import DIGEST, N_TEST, N_TRAIN


SOURCE = "https://zenodo.org/records/2539456"
MAPPING = "e67546e419ea83bdd25ec5bd03bf4d61c5839d0eb076da3c274009a52b2c391d"
LIGHTCURVES = "1c49a9df7e11a96f774b3d111741ea081321a72a169e311600a7e5ecba0424d3"
METADATA = "58b008e50426e12aae6a0b9df4d0901bf63e7f9a0da579011988c628a63f23d4"
AVOCADO = "cd7809db4d7eb92860b178d8f5a53ab16f03ad91"
LIGHT_CURVE = "ac72ff5284b42a28ee3176248e794148de878876"
BANDS = "ugrizy"
WAVELENGTHS = (3671., 4827., 6223., 7546., 8691., 9710.)  # avocado, Angstroms
STEPS = 36
BOUNDARY = 1_048_575  # excludes the CSV header
LAST_OBJECT = 64576696
HISTORIES = ("boundary", "full")
EPOCHS = ("observed_quantiles", "detected_span")
_GRID = ("measurements", "cadence", "variability_steps", "distance_scaled", "gp", "gp_colours", "gp_lagged",
         "gp_wavelets",
         "bazin", "villar", "phase", *observation_models.SERIES)
_VECTOR = ("variability", "periodogram", "bazin_parameters", "villar_parameters", "avocado",
           *observation_models.SUMMARIES)
_METADATA = ("context", "context_specz")
_MEASURED = ("mjd", "passband", "flux", "flux_err", "detected_bool")
_CONTEXT = ("ra", "decl", "ddf_bool", "hostgal_photoz", "hostgal_photoz_err", "distmod", "mwebv")
_VARIABILITY = ("visits", "detections", "span_days", "detected_span_days", "weighted_flux",
                "reduced_chi2", "excess_variance", "eta_e", "stetson_k", "successive_j")
_MEASUREMENTS = ("flux", "flux_error", "offset_days", "visits", "detections", "observed")
_GP = ("mean", "sd", "residual", "supported", "residual_valid")
_PARAMS = ("amplitude", "baseline", "t0_days", "rise_days", "fall_days")
_FREQUENCIES = "frequencies_per_day"
_OBS_IDS = tuple(f"LSST_{part}.ts:{i}" for part, n in (("TRAIN", N_TRAIN), ("TEST", N_TEST))
                 for i in range(n))


def _parameters(model):
    return _PARAMS + (("plateau_fraction", "plateau_days") if model == "villar" else ())


def _names(settings):
    family = settings["family"]
    if family == "avocado":
        return avocado_features.names()
    if family in _METADATA:
        return [*_CONTEXT, "distmod_valid", "galactic", "gal_l", "gal_b",
                *(["hostgal_specz", "specz_valid"] if family == "context_specz" else [])]
    prefix = ["mjd", "epoch_valid"] if family in _GRID else []
    if family in (*observation_models.SERIES, *observation_models.SUMMARIES):
        bands = [f"{band}_{field}" for band in BANDS for field in observation_models.fields(family)]
        return prefix + bands + (observation_models.peak_colours() if family == "gp_peaks" else [])
    if family in ("gp_colours", "gp_lagged"):
        difference = "asinh_difference" if family == "gp_colours" else "asinh_lagged_difference"
        return prefix + [f"{a}_{b}_{f}" for a, b in combinations(BANDS, 2)
                         for f in (difference, "valid")]
    if family == "measurements":
        fields = _MEASUREMENTS
    elif family == "cadence":
        fields = ("visits", "since_days", "until_days", "since_valid", "until_valid")
    elif family == "variability_steps":
        fields = (*_VARIABILITY[5:], *(f"{f}_valid" for f in _VARIABILITY[5:]))
    elif family == "distance_scaled":
        fields = ("distance_scaled_flux", "distance_scaled_flux_error", "observed", "distance_scaled_valid")
    elif family == "gp":
        fields = _GP
    elif family == "gp_wavelets":
        fields = _wavelet_fields(settings["level"])
    elif family in ("bazin", "villar"):
        fields = ("fit", "supported", "residual", "residual_valid")
    elif family.endswith("_parameters"):
        fields = (*_parameters(family.split("_")[0]), "reduced_chi2", "fit_valid")
    elif family == "phase":
        fields = ("phase_sin", "phase_cos", "periodic_fit", "fit_valid")
    elif family == "periodogram":
        fields = (*(f"power_{f:.17g}_per_day{suffix}" for f in settings[_FREQUENCIES]
                    for suffix in ("", "_valid")),
                  "period_days", "peak_power", "fit_valid")
    elif family == "variability":
        fields = (*_VARIABILITY, *(f"{f}_valid" for f in _VARIABILITY[2:]))
    else:
        raise ValueError("Unknown PLAsTiCC feature family")
    return prefix + [f"{band}_{field}" for band in BANDS for field in fields]


def estimated_width(view):
    settings = view["settings"]
    if settings["family"] == "periodogram" and _FREQUENCIES not in settings:
        return None
    if settings["family"] == "gp_wavelets" and "level" not in settings:
        return None
    return len(_names(settings))


def _candidate(family, history, epochs):
    kind = "grid" if family in _GRID else "vector"
    name = "plasticc_" + family
    settings = dict(family=family, archive_sha256=DIGEST, mapping_sha256=MAPPING)
    if family in _METADATA:
        settings.update(metadata_sha256=METADATA, specz=family == "context_specz")
    else:
        settings.update(history=history, lightcurves_sha256=LIGHTCURVES,
                        boundary_observations=BOUNDARY, passbands=BANDS)
        name += ("_detected" if epochs == "detected_span" else "") + "_" + history
    item = dict(name=name, kind=kind, settings=settings, original_observations=True, source=SOURCE)
    if kind == "grid":
        item["clock"] = "shared_mjd"
        settings.update(steps=STEPS, epochs=epochs, channels=estimated_width(item))
        if epochs == "observed_quantiles":
            settings["interpolation"] = "linear_exact_rank"
    if family == "distance_scaled":
        settings.update(metadata_sha256=METADATA, distance="distmod_from_hostgal_photoz",
                        correction="inverse_square_only", redshift_error_propagated=False)
        item["requires"] = ["reference_mpc"]
    elif family.startswith("gp") or family == "avocado":
        settings.update(avocado=AVOCADO, wavelength_angstrom=list(WAVELENGTHS),
                        wavelength_scale_angstrom=6000., initial_days=20.,
                        bounds_days=[1., 1000.], kernel="Matern32", background="biweight")
        if family == "avocado":
            item["source"] = f"https://github.com/kboone/avocado/blob/{AVOCADO}/avocado/plasticc.py"
            settings.update(metadata_sha256=METADATA, features=avocado_features.names(),
                            prediction_days=[59480, 60775], include_background=False,
                            imputation="training_median_zero_if_all_missing", implementation="scipy")
        else:
            item["requires"] = ["max_gp_sd"]
        if family == "gp_lagged":
            item["requires"].append("lag_days")
        if family == "gp_wavelets":
            if epochs != "detected_span":
                raise ValueError("Dated wavelets require equally spaced dates")
            item["source"] = "https://arxiv.org/abs/1603.00882"
            item["requires"].extend(["wavelet", "level"])
            settings.update(transform="stationary", approximation=2, norm=False,
                            spacing="detection_span_days / 35", support="all_filter_inputs")
    elif family.startswith(("bazin", "villar")):
        settings.update(light_curve=LIGHT_CURVE, solver="weighted_trf", time_unit="days")
        if family.startswith("villar"):
            settings.update(starts=["light_curve", "steepest_rise_and_decline_if_present"],
                            max_nfev_scope="per_start", select="minimum_full_rank_chi2")
        item["requires"] = ["max_nfev"]
    elif family in ("periodogram", "phase"):
        settings.update(method="weighted_floating_mean", normalization="standard")
        item["requires"] = [_FREQUENCIES]
    elif family in ("variability", "variability_steps"):
        settings["light_curve"] = LIGHT_CURVE
        if family == "variability_steps":
            settings.update(placement="nearest_epoch", pairs="later_visit", reduction="sum",
                            normalization="all_visits_in_history")
    elif family == "cadence":
        settings.update(placement="nearest_epoch", neighbours="same_band_inclusive")
    if family in (*observation_models.SERIES, *observation_models.SUMMARIES):
        observation_models.register(item)
    return item


def candidates():
    """Explicit alternatives. Object metadata has no observation history."""
    return ([_candidate(f, h, e) for h in HISTORIES for e in EPOCHS for f in _GRID
             if f != "gp_wavelets" or e == "detected_span"]
            + [_candidate(f, h, None) for h in HISTORIES for f in _VECTOR]
            + [_candidate(f, None, None) for f in _METADATA])


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def resolve(view, inputs):
    """Require all settings needed for this PLAsTiCC view."""
    if not isinstance(inputs, dict) or set(inputs) != set(view.get("requires", ())):
        raise ValueError("Missing or unexpected PLAsTiCC settings")
    if _FREQUENCIES in inputs:
        freqs = inputs[_FREQUENCIES]
        if (not isinstance(freqs, list) or not freqs or not all(map(_positive, freqs))
                or any(a >= b for a, b in zip(freqs, freqs[1:]))):
            raise ValueError("Supply increasing positive frequencies in cycles per day")
        inputs = {_FREQUENCIES: list(map(float, freqs))}
    if "max_nfev" in inputs and (type(inputs["max_nfev"]) is not int or inputs["max_nfev"] < 1):
        raise ValueError("Supply a positive integer evaluation limit for the template fit")
    if "max_gp_sd" in inputs and not _positive(inputs["max_gp_sd"]):
        raise ValueError("Supply a positive maximum GP standard deviation in flux units")
    if "reference_mpc" in inputs and not _positive(inputs["reference_mpc"]):
        raise ValueError("Supply a finite positive reference distance in Mpc")
    for key in ("tau_bounds_days", "sd_bounds_relative"):
        if key in inputs:
            bounds = inputs[key]
            if (not isinstance(bounds, list) or len(bounds) != 2
                    or not all(map(_positive, bounds)) or bounds[0] >= bounds[1]):
                raise ValueError(f"Supply two increasing positive bounds for {key}")
    if "epsilon" in inputs and (not _positive(inputs["epsilon"]) or 1. + inputs["epsilon"] == 1.):
        raise ValueError("Supply a positive epsilon that separates the two Gaussian widths")
    if "lag_days" in inputs:
        lag = inputs["lag_days"]
        if type(lag) not in (int, float) or not math.isfinite(lag) or lag == 0:
            raise ValueError("Supply a signed nonzero lag in days")
    result = {k: v for k, v in view.items() if k != "requires"}
    result["settings"] = {**view["settings"], **inputs}
    if view["settings"]["family"] == "gp_wavelets":
        if (inputs["wavelet"] not in ("haar", "db2") or type(inputs["level"]) is not int
                or inputs["level"] not in (2, 3)):
            raise ValueError("Supply Haar or db2 and a wavelet level of 2 or 3")
        result["settings"].update(channels=estimated_width(result),
                                  reflect_per_side=2 if inputs["level"] == 3 else 0)
    return result


def _read(path, digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"PLAsTiCC SHA-256 mismatch: {path}")
    return payload


def _mapping(root):
    record = json.loads(_read(root / "precision.json", MAPPING))
    objects = record["suggested_object_ids"]
    if (record["digest"] != DIGEST or tuple(record["sample_ids"]) != _OBS_IDS
            or len(objects) != len(_OBS_IDS) or len(set(objects)) != len(objects)
            or not all(type(i) is int and i > 0 for i in objects)
            or record["ambiguous"] or record["min_margin"] <= 0 or record["precision"]["best"] != 0
            or record["prefix_observations"] != BOUNDARY
            or objects[N_TRAIN + 1295] != LAST_OBJECT):
        raise ValueError("Expected exact unique PLAsTiCC matches in UEA order")
    return dict(zip(_OBS_IDS, objects))


def _table(root, name, digest, fields, limit=None):
    import pandas as pd

    path = root / "plasticc" / f"plasticc_train_{name}.csv.gz"
    return pd.read_csv(BytesIO(_read(path, digest)), compression="gzip", nrows=limit,
                       usecols=["object_id", *fields])


@dataclass(frozen=True)
class Curve:
    mjd: np.ndarray
    band: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    detected: np.ndarray

    def subset(self, use):
        return Curve(self.mjd[use], self.band[use], self.flux[use], self.error[use],
                     self.detected[use])


def _measurements(root, mapping, history):
    if history not in HISTORIES:
        raise ValueError("Choose boundary or full observations")
    table = _table(root, "lightcurves", LIGHTCURVES, _MEASURED,
                   limit=BOUNDARY if history == "boundary" else None)
    ids = table["object_id"].to_numpy()
    dates, bands, flux, error, detected = (table[k].to_numpy() for k in _MEASURED)
    if (len(ids) != (BOUNDARY if history == "boundary" else 1_421_705)
            or (np.diff(ids) < 0).any() or ids[BOUNDARY - 1] != LAST_OBJECT
            or not all(np.isfinite(x).all() for x in (dates, flux, error))
            or not (error > 0).all() or not np.isin(detected, [0, 1]).all()
            or not np.isin(bands, np.arange(6)).all()):
        raise ValueError("Invalid PLAsTiCC observation order, errors or passbands")
    objects, starts = np.unique(ids, return_index=True)
    if sorted(mapping.values()) != objects[starts < BOUNDARY].tolist():
        raise ValueError("PLAsTiCC object mapping differs from source order")
    # Additional objects in the complete file never enter either partition.
    stops = np.r_[starts[1:], len(ids)]
    if stops[len(mapping) - 1] != BOUNDARY + (105 if history == "full" else 0):
        raise ValueError("Unexpected number of readings for the final matched object")
    data = Curve(dates, bands, flux, error, detected.astype(bool))
    result = {}
    for obj, start, stop in zip(objects[:len(mapping)], starts, stops):
        curve = data.subset(slice(start, stop))
        if np.any(np.diff(curve.mjd) < 0):
            raise ValueError("PLAsTiCC dates decrease within a light curve")
        result[obj] = curve
    return result


def _metadata(root, objects, include_specz):
    from astropy.coordinates import SkyCoord

    # The unblinded file also contains simulation truth. Never read those fields.
    fields = [*_CONTEXT, *(["hostgal_specz"] if include_specz else [])]
    table = _table(root, "metadata", METADATA, fields).set_index("object_id", verify_integrity=True)
    data = table.loc[objects, fields]
    a = data[list(_CONTEXT)].to_numpy(dtype=float, copy=True)
    coords = SkyCoord(ra=a[:, 0], dec=a[:, 1], unit="deg", frame="icrs").galactic
    valid = a[:, 5] != -9.
    a[~valid, 5] = 0
    features = [a, valid, a[:, 3] == 0, coords.l.deg, coords.b.deg]
    if include_specz:
        specz = data["hostgal_specz"].to_numpy()
        features.extend([np.where(specz == -9., 0., specz), specz != -9.])
    return np.column_stack(features)


def _distances(root, objects):
    table = _table(root, "metadata", METADATA, ["distmod"]).set_index("object_id", verify_integrity=True)
    values = table.loc[objects, "distmod"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0.) & (values != -9.)):
        raise ValueError("Unexpected PLAsTiCC distance modulus")
    return values


def _epochs(curve, rule):
    if rule == "observed_quantiles":
        times = np.unique(curve.mjd)
        if len(times) < 2:
            return None
        # Calculate each rank as an exact fraction before interpolation. A one-bit
        # shift at an observed visit can move a gap to the preceding season.
        lo, remainder = np.divmod(np.arange(STEPS) * (len(times) - 1), STEPS - 1)
        hi = lo + (remainder > 0)
        return times[lo] + (times[hi] - times[lo]) * (remainder / (STEPS - 1))
    if rule != "detected_span":
        raise ValueError("Unknown PLAsTiCC time coordinates")
    times = curve.mjd[curve.detected]
    if len(times) < 2 or times[0] == times[-1]:
        return None
    return np.linspace(times[0], times[-1], STEPS)


def _bins(mjd, epochs):
    """Assign in-range visits to the closest grid position. Ties go earlier."""
    valid = (mjd >= epochs[0]) & (mjd <= epochs[-1])
    return valid, np.searchsorted((epochs[1:] + epochs[:-1]) / 2., mjd[valid], side="left")


def _visits(curve, epochs):
    valid, j = _bins(curve.mjd, epochs)
    keys = j * 6 + curve.band[valid]

    def sums(values):
        return np.bincount(keys, weights=values, minlength=6 * STEPS).reshape(STEPS, 6)

    weight = 1. / curve.error[valid] ** 2
    total = sums(weight)
    observed = total > 0
    denom = np.where(observed, total, 1.)
    flux = sums(curve.flux[valid] * weight) / denom
    sigma = np.where(observed, 1. / np.sqrt(denom), 0.)
    offset = sums((curve.mjd[valid] - epochs[j]) * weight) / denom
    return np.stack((flux, sigma, offset, sums(None), sums(curve.detected[valid]), observed),
                    axis=-1).reshape(STEPS, -1)


def _cadence(curve, epochs):
    """Visit coverage and gaps at each epoch, independent of measured flux and errors."""
    t = curve.mjd
    result = np.zeros((len(epochs), 5))
    if t.size:
        _, j = _bins(t, epochs)
        result[:, 0] = np.bincount(j, minlength=len(epochs))
        prev = np.searchsorted(t, epochs, side="right") - 1
        after = np.searchsorted(t, epochs, side="left")
        left, right = prev >= 0, after < t.size
        result[left, 1] = epochs[left] - t[prev[left]]
        result[right, 2] = t[after[right]] - epochs[right]
        result[:, 3], result[:, 4] = left, right
    return result


def _variability_steps(curve, epochs):
    """Split five whole-band statistics into additive contributions on the common dates.

    Sum individual contributions before any aggregation of repeated observations.
    A pair contributes at the later visit. The span uses all visits in this history.
    """
    t, x, error = curve.mjd, curve.flux, curve.error
    n, width = len(t), len(_VARIABILITY) - 5
    result = np.zeros((len(epochs), 2*width))
    if n < 2:
        return result
    terms = np.full((n, width), np.nan)
    residual = (x - np.average(x, weights=error**-2)) / error
    terms[:, 0] = residual**2 / (n - 1)
    average = x.mean()
    if average != 0:
        terms[:, 1] = ((x-average)**2 / (n-1) - error**2 / n) / average**2
    variance = x.var(ddof=1)
    dt = np.diff(t)
    if variance > 0 and (dt > 0).all():
        terms[1:, 2] = np.ptp(t)**2 * (np.diff(x) / dt)**2 / (variance * (n-1)**3)
    chi2 = residual @ residual
    if chi2 > 0 and np.ptp(x) > 0:
        terms[:, 3] = np.abs(residual) / np.sqrt(n * chi2)
    products = n / (n - 1) * residual[:-1] * residual[1:]
    terms[1:, 4] = np.sign(products) * np.sqrt(np.abs(products)) / (n - 1)
    in_range, positions = _bins(t, epochs)
    included = terms[in_range]
    valid = np.isfinite(included)
    np.add.at(result[:, :width], positions, np.where(valid, included, 0.))
    np.maximum.at(result[:, width:], positions, valid)
    return result


def _distance_scaled(curve, epochs, distmod, reference_mpc):
    """Only apply the inverse-square distance factor. No spectral correction."""
    visits = _visits(curve, epochs).reshape(STEPS, 6, -1)
    result = np.zeros((STEPS, 6, 4))
    result[..., 2] = visits[..., 5]
    if distmod != -9.:
        distance_mpc = 10. ** ((distmod - 25.) / 5.)
        result[..., :2] = visits[..., :2] * (distance_mpc / reference_mpc) ** 2
        result[..., 3] = visits[..., 5]
    return result.reshape(STEPS, -1)


def _variability(curve):
    n = len(curve.flux)
    visits = curve.mjd[curve.detected]
    values = np.full(len(_VARIABILITY), np.nan)
    values[:2] = n, len(visits)
    if n:
        mean = np.average(curve.flux, weights=curve.error ** -2)
        values[2:5] = np.ptp(curve.mjd), np.ptp(visits) if visits.size else np.nan, mean
    if n > 1:
        residual = (curve.flux - mean) / curve.error
        chi2 = residual @ residual
        values[5] = chi2 / (n - 1)
        variance = np.var(curve.flux, ddof=1)
        average = curve.flux.mean()
        if average != 0:
            values[6] = (variance - np.mean(curve.error ** 2)) / average ** 2
        dt = np.diff(curve.mjd)
        if variance > 0 and (dt > 0).all():
            values[7] = np.ptp(curve.mjd)**2 * np.sum((np.diff(curve.flux) / dt)**2) / (
                variance * (n - 1)**3)
        if chi2 > 0 and np.ptp(curve.flux) > 0:
            values[8] = np.sum(np.abs(residual)) / np.sqrt(n * chi2)
        products = n / (n - 1) * residual[:-1] * residual[1:]
        values[9] = np.mean(np.sign(products) * np.sqrt(np.abs(products)))
    valid = np.isfinite(values[2:])
    return np.r_[np.where(np.isfinite(values), values, 0.), valid]


def _period(curve, epochs, frequencies):
    """Weighted Lomb–Scargle with an intercept, evaluated in cycles per day."""
    t, f, e = curve.mjd, curve.flux, curve.error
    powers = np.full(len(frequencies), np.nan)
    fits = {}
    if len(t) > 3 and np.ptp(f) > 0:
        null = np.sum(((f - np.average(f, weights=1. / e**2)) / e)**2)
        for j, freq in enumerate(frequencies):
            angle = 2. * np.pi * freq * (t - t[0])
            design = np.column_stack((np.ones(len(t)), np.sin(angle), np.cos(angle)))
            coef, _, rank, _ = np.linalg.lstsq(design / e[:, None], f / e, rcond=None)
            if rank == 3:
                powers[j] = 1. - np.sum(((f - design @ coef) / e)**2) / null
                fits[j] = coef
    valid = np.isfinite(powers)
    best = int(np.nanargmax(powers)) if valid.any() else None
    if epochs is None:
        peak = [0., 0., 0.] if best is None else [1. / frequencies[best], powers[best], 1.]
        return np.r_[np.column_stack([np.where(valid, powers, 0.), valid]).ravel(), peak]
    if best is None:
        return np.zeros((len(epochs), 4))
    mean, a, b = fits[best]
    phase = 2. * np.pi * frequencies[best] * (epochs - t[0]) - np.arctan2(a, b)
    fit = mean + np.hypot(a, b) * np.cos(phase)
    return np.column_stack([np.sin(phase), np.cos(phase), fit, np.ones(len(epochs))])


def _residuals(mjd, residual, epochs):
    """Average standardized residuals evaluated at the actual visits in each bin."""
    valid, j = _bins(mjd, epochs)
    counts = np.bincount(j, minlength=len(epochs))
    total = np.bincount(j, weights=residual[valid], minlength=len(epochs))
    return total / np.maximum(1, counts), counts > 0


def _profile(model, t, params):
    from scipy.special import expit

    amplitude, baseline, t0, rise, fall = params[:5]
    dt = t - t0
    if model == "bazin":
        # With fall > rise the exponent is nonpositive on both sides of t0.
        pulse = np.exp(-dt / fall - np.logaddexp(0., -dt / rise))
    elif model == "villar":
        fraction, duration = params[5:]
        plateau = 1. - fraction * np.minimum(dt / duration, 1.)
        pulse = expit(dt / rise) * plateau * np.exp(-np.maximum(dt - duration, 0.) / fall)
    else:
        raise ValueError("Unknown transient profile")
    return baseline + amplitude * pulse


def _villar_start(t, f):
    """Estimate rise midpoint and plateau end from slopes on either side of the peak."""
    peak = int(np.argmax(f))
    dt = np.diff(t)
    slope = np.divide(np.diff(f), dt, where=dt > 0, out=np.zeros_like(dt))
    if not (slope[:peak] > 0).any() or not (slope[peak:] < 0).any():
        return None
    i = int(np.argmax(slope[:peak]))
    j = peak + int(np.argmin(slope[peak:]))
    amplitude, baseline = np.ptp(f), f.min()
    t0 = (t[i] + t[i + 1]) / 2
    # Mid-rise logistic slope A/(4 * rise) and initial exponential decay slope.
    rise = amplitude / (4 * slope[i])
    fall = (f[j] - baseline) / -slope[j]
    fraction = (f[peak] - f[j]) / amplitude
    return [amplitude, baseline, t0, rise, fall, fraction, t[j] - t0]


def _template(curve, model, epochs, max_nfev, failures):
    """Fit the light-curve profiles on measured days with independent errors."""
    from scipy.optimize import least_squares

    npar = len(_parameters(model))
    t, f, error = curve.mjd, curve.flux, curve.error

    def invalid(reason):
        failures[model + "_" + reason] += 1
        return np.zeros(npar + 2) if epochs is None else np.zeros((len(epochs), 4))

    if len(np.unique(t)) <= npar:
        return invalid("insufficient_dates")
    span, amplitude = np.ptp(t), np.ptp(f)
    if amplitude == 0:
        return invalid("constant")
    x = t - t[0]
    lower = [0., f.min() - 100 * amplitude, -10 * span, np.finfo(float).eps, np.finfo(float).eps]
    upper = [100 * amplitude, f.max() + 100 * amplitude, 11 * span, 10 * span, 10 * span]
    initial = [amplitude / 2, f.min(), x[f.argmax()], span / 2, span / 2]
    if model == "villar":
        lower[2] = -20 * span
        lower += [0., np.finfo(float).eps]
        upper += [np.nextafter(1., 0.), 10 * span]
        initial += [0., span / 10]
    else:
        # Parameterise a longer fall than rise while retaining the upper bound.
        initial[3:] = [span / 4, 1. / 39]
        upper[4] = 1.

    def physical(p):
        if model == "villar":
            return p
        result = p.copy()
        result[4] = p[3] + (10 * span - p[3]) * p[4]
        return result

    def objective(p):
        return (_profile(model, x, physical(p)) - f) / error

    starts = [initial]
    if model == "villar":
        alternative = _villar_start(x, f)
        if alternative is not None:
            starts.append(np.clip(alternative, lower, upper))
    fit = None
    reason = "solver_failed"
    for start in starts:
        attempt = least_squares(objective, start, bounds=(lower, upper), method="trf",
                                x_scale="jac", max_nfev=max_nfev)
        if not attempt.success:
            continue
        if not np.isfinite(attempt.x).all() or not np.isfinite(attempt.fun).all():
            raise FloatingPointError("Nonfinite PLAsTiCC template fit")
        if np.linalg.matrix_rank(attempt.jac) < npar:
            reason = "rank_deficient"
            continue
        if fit is None or attempt.cost < fit.cost:
            fit = attempt
    if fit is None:
        return invalid(reason)
    params = physical(fit.x)
    if epochs is None:
        return np.r_[params, fit.fun @ fit.fun / (len(f) - npar), 1.]
    support = (epochs >= t[0]) & (epochs <= t[-1])
    track = np.zeros(len(epochs))
    track[support] = _profile(model, epochs[support] - t[0], params)
    residual, observed = _residuals(t, -fit.fun, epochs)
    return np.column_stack([track, support, residual, observed])


def _wavelet_fields(depth):
    return [name for level in range(1, depth + 1)
            for name in ([f"swt_d{level}"] + (["swt_a2"] if level == 2 else [])
                         + [f"swt_{level}_valid"])]


def _dated_wavelets(epochs, mean, support, settings):
    """An LSST adaptation on a regular grid within each object's detection span.

    Use the same coefficients as the archive calculation. A filter response
    needs every input of its receptive field, including at the coarser scales.
    Never treat gaps or padded predictions as observed brightness.
    """
    import pywt
    from .manual_grid import _wavelet

    diff = np.diff(epochs)
    if (len(epochs) != STEPS or not (diff > 0).all()
            or not np.allclose(diff, diff[0], rtol=0, atol=2*np.spacing(np.max(np.abs(epochs))))):
        raise ValueError("Dated wavelets require 36 equally spaced dates")
    fields = {}
    _wavelet(mean[None, ...], settings, fields.__setitem__)
    half = pywt.Wavelet(settings["wavelet"]).dec_len // 2
    for level in range(1, settings["level"] + 1):
        dilation = 2**level - 1
        left, right = (half - 1) * dilation, half * dilation
        padded = np.pad(support, ((left, right), (0, 0)), constant_values=False)
        window = np.lib.stride_tricks.sliding_window_view(padded, left + right + 1, axis=0)
        valid = fields[f"swt_{level}_valid"] = window.all(axis=-1)
        for name in (f"swt_d{level}", f"swt_a{level}"):
            if name in fields:
                fields[name] = np.where(valid, fields[name][0], 0.)
    return np.stack([fields[k] for k in _wavelet_fields(settings["level"])], axis=-1).reshape(STEPS, -1)


def _gp(curve, epochs, settings, failures, *, host=None):
    """avocado-style joint fit. Use each object's dates, flux, errors and bands."""
    from astropy.stats import biweight_location
    from scipy.linalg import cho_factor, cho_solve, solve_triangular
    from scipy.optimize import minimize

    t, f, e, b = curve.mjd, curve.flux, curve.error, curve.band
    waves = np.asarray(settings["wavelength_angstrom"])
    background = np.zeros(6)
    scales = np.zeros(6)
    first = np.full(6, np.inf)
    last = np.full(6, -np.inf)
    for k in np.unique(b):
        indices = np.flatnonzero(b == k)
        y = f[indices]
        first[k], last[k] = t[indices[0]], t[indices[-1]]
        background[k] = biweight_location(y)
        scales[k] = 1.4826 * np.median(np.abs(y - np.median(y)))
    centred = f - background[b]
    scale = abs(centred[np.argmax(abs(centred) / np.hypot(e, .01 * centred.max()))])
    colours = settings["family"] in ("gp_colours", "gp_lagged")
    if scale == 0:
        failures["gp_constant"] += 1
        if settings["family"] == "avocado":
            return avocado_features.extract(curve, host, centred,
                                            np.zeros((6, len(avocado_features.DAYS))), np.nan)
        if settings["family"] == "gp_peaks":
            return np.zeros(len(_names(settings)))
        return np.zeros((len(epochs), len(_names(settings))-2))

    dt2 = (t[:, None] - t)**2
    wavelength_scale = settings["wavelength_scale_angstrom"]
    dw2 = ((waves[b, None] - waves[b]) / wavelength_scale)**2

    def factor(p):
        v = dt2 / np.exp(p[1])
        u = np.sqrt(3 * (v + dw2))
        exp = np.exp(p[0] - u)
        kernel = (1. + u) * exp
        decomp = cho_factor(kernel + np.diag(e ** 2), lower=True)
        return kernel, 1.5 * v * exp, decomp, cho_solve(decomp, centred)

    def objective(p):
        kernel, derivative, decomp, alpha = factor(p)
        loss = .5 * centred @ alpha + np.log(np.diag(decomp[0])).sum()
        q = cho_solve(decomp, np.eye(len(t))) - np.outer(alpha, alpha)
        return loss, .5 * np.array([(q * kernel).sum(), (q * derivative).sum()])

    initial = 2. * np.log([scale / 2., settings["initial_days"]])
    limits = [(initial[0] - 10., initial[0] + 10.), tuple(2. * np.log(settings["bounds_days"]))]
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=limits)
    if not fit.success:
        failures["gp_source_initial_values"] += 1
    p = fit.x if fit.success else initial
    _, _, decomp, alpha = factor(p)

    def predict(times, bands, *, centered_mean_only=False):
        v = (times[:, None] - t)**2 / np.exp(p[1])
        w = ((waves[bands, None] - waves[b]) / wavelength_scale)**2
        u = np.sqrt(3 * (v + w))
        cross = (1. + u) * np.exp(p[0] - u)
        if centered_mean_only:
            return cross @ alpha
        proj = solve_triangular(decomp[0], cross.T, lower=True)
        var = np.exp(p[0]) - np.sum(proj * proj, axis=0)
        return cross @ alpha + background[bands], np.sqrt(np.maximum(0., var))

    def grid(times):
        mean, sd = predict(np.repeat(times, 6), np.tile(np.arange(6), len(times)))
        mean, sd = mean.reshape(-1, 6), sd.reshape(-1, 6)
        support = (sd <= settings["max_gp_sd"]) & (first <= times[:, None]) & (times[:, None] <= last)
        return mean, sd, support

    if settings["family"] == "avocado":
        # The source predicts the background-subtracted mean on every day,
        # and stores the optimiser's log squared time scale even on fallback.
        days = avocado_features.DAYS
        daily = np.array([predict(days, np.full(len(days), k), centered_mean_only=True) for k in range(6)])
        return avocado_features.extract(curve, host, centred, daily, fit.x[1])
    if settings["family"] in ("gp_event", "gp_peaks"):
        return observation_models.peaks(grid, epochs, settings)
    mean, sd, support = grid(epochs)
    if settings["family"] == "gp_wavelets":
        return _dated_wavelets(epochs, mean, support, settings)
    if colours:
        denom = np.where(scales > 0, scales, 1.)
        z = np.arcsinh(mean / denom)
        support &= scales > 0
        shifted, valid = z, support
        if settings["family"] == "gp_lagged":
            times = epochs + settings["lag_days"]
            inside = (times >= epochs[0]) & (times <= epochs[-1])
            shifted = np.zeros_like(z)
            valid = np.zeros_like(support)
            if inside.any():
                mu, _, ok = grid(times[inside])
                shifted[inside] = np.arcsinh(mu / denom)
                valid[inside] = ok & (scales > 0)
        features = []
        for a, k in combinations(range(6), 2):
            both = support[:, a] & valid[:, k]
            features.extend((np.where(both, z[:, a] - shifted[:, k], 0.), both))
        return np.column_stack(features)
    mu, sigma = predict(t, b)
    resid = (f - mu) / np.hypot(e, sigma)
    features = []
    for k in range(6):
        keep = (b == k) & (sigma <= settings["max_gp_sd"])
        residual, valid = _residuals(t[keep], resid[keep], epochs)
        features.extend((np.where(support[:, k], mean[:, k], 0.), sd[:, k],
                         residual, support[:, k], valid))
    return np.column_stack(features)


def _curve_features(curve, settings, failures, distmod=None):
    family = settings["family"]
    epochs = None
    if family in _GRID:
        epochs = _epochs(curve, settings["epochs"])
        if epochs is None:
            failures["undefined_epoch_range"] += 1
            return np.zeros((STEPS, settings["channels"]))
    if family == "measurements":
        result = _visits(curve, epochs)
    elif family == "distance_scaled":
        if distmod is None:
            raise ValueError("PLAsTiCC distance scaling needs the released distmod")
        result = _distance_scaled(curve, epochs, distmod, settings["reference_mpc"])
    elif family.startswith("gp"):
        result = _gp(curve, epochs, settings, failures)
    else:
        parts = []
        for k in range(6):
            band = curve.subset(curve.band == k)
            if family == "variability":
                parts.append(_variability(band))
            elif family == "cadence":
                parts.append(_cadence(band, epochs))
            elif family == "variability_steps":
                parts.append(_variability_steps(band, epochs))
            elif family.startswith(("iar", "drw")):
                parts.append(observation_models.irregular(band, epochs, settings, failures, _residuals))
            elif family.startswith("mexican_hat"):
                parts.append(observation_models.mexican_hat(band, epochs, settings, _residuals))
            elif family in ("phase", "periodogram"):
                parts.append(_period(band, epochs, settings[_FREQUENCIES]))
            else:
                parts.append(_template(band, family.split("_")[0], epochs, settings["max_nfev"], failures))
        result = np.concatenate(parts, axis=-1)
    if epochs is None:
        return result
    return np.column_stack((epochs, np.ones(STEPS), result))


def _validated_settings(view):
    if view.get("requires"):
        raise ValueError("Resolve PLAsTiCC view settings before loading observations")
    settings = view["settings"]
    family = settings["family"]
    history, epochs = settings.get("history"), settings.get("epochs")
    if (family not in (*_GRID, *_VECTOR, *_METADATA)
            or family not in _METADATA and history not in HISTORIES
            or family in _GRID and epochs not in EPOCHS):
        raise ValueError("Invalid PLAsTiCC family, history or time coordinates")
    template = _candidate(family, history, epochs)
    args = {k: settings.get(k) for k in template.get("requires", ())}
    if resolve(template, args) != view:
        raise ValueError("PLAsTiCC view or pinned settings changed")
    return settings


def _ordered_ids(train_ids, heldout_ids, mapping):
    ordered = []
    for ids in (train_ids, heldout_ids):
        if (np.ndim(ids) != 1 or not len(ids) or
                not all(isinstance(i, str) and i in mapping for i in ids)):
            raise ValueError("Expected known, ordered LSST sample IDs")
        ordered.extend(mapping[i] for i in ids)
    if len(set(ordered)) != len(ordered):
        raise ValueError("Duplicate PLAsTiCC object or training and held-out overlap")
    return ordered


def transform(view, train_ids, heldout_ids):
    """Read the public training files in fold order. No class label is accepted."""
    settings = _validated_settings(view)
    root = Path(os.environ["KIRBY_LSST_OBSERVATIONS"])
    mapping = _mapping(root)
    objects = _ordered_ids(train_ids, heldout_ids, mapping)
    split = len(train_ids)
    names = _names(settings)
    family = settings["family"]
    grid = family in _GRID
    shape = (len(objects), *((STEPS,) if grid else ()), len(names))
    failures = {"train": Counter(), "heldout": Counter()}
    packages = ["numpy", "pandas", "scipy"]
    if family in _METADATA or family.startswith("gp") or family == "avocado":
        packages.append("astropy")
    if family == "gp_wavelets":
        packages.append("PyWavelets")
    info = dict(source_view="plasticc", features=len(names), clock=view.get("clock"),
                history=settings.get("history"), epochs=settings.get("epochs"),
                packages={p: version(p) for p in packages}, object_ids_used_as_features=False,
                mapping_sha256=MAPPING, data_sha256=METADATA if family in _METADATA else LIGHTCURVES,
                padding="invalid values zero with explicit support", failures=failures)
    if family in _METADATA:
        matrix = _metadata(root, objects, settings["specz"])
    else:
        data = _measurements(root, mapping, settings["history"])
        distances = None
        if family == "distance_scaled":
            distances = _distances(root, objects)
            info.update(metadata_sha256=METADATA, missing_distance={
                "train": int(np.sum(distances[:split] == -9.)),
                "heldout": int(np.sum(distances[split:] == -9.))})
        matrix = np.empty(shape, dtype=np.float64)
        if family == "avocado":
            hosts = _table(root, "metadata", METADATA, avocado_features.HOST).set_index(
                "object_id", verify_integrity=True).loc[objects, list(avocado_features.HOST)].to_numpy(float)
            info.update(metadata_sha256=METADATA, padding="training_median_zero_if_all_missing")
        for i, obj in enumerate(objects):
            counts = failures["train" if i < split else "heldout"]
            if family == "avocado":
                matrix[i] = _gp(data[obj], None, settings, counts, host=hosts[i])
            else:
                matrix[i] = _curve_features(data[obj], settings, counts,
                                            None if distances is None else distances[i])
        info["observations"] = dict(train=sum(len(data[o].mjd) for o in objects[:split]),
                                    heldout=sum(len(data[o].mjd) for o in objects[split:]))
        if grid:
            info.update(input_steps=STEPS, bounds=[0, STEPS], index_origin=0,
                        epoch_sha256=hashlib.sha256(matrix[..., 0].astype("<f8").tobytes()).hexdigest())
    if family == "avocado":
        from .views import _impute
        a, b, missing = _impute(matrix[:split], matrix[split:], names)
        matrix = np.concatenate([a, b])
    if (len(set(names)) != len(names) or matrix.shape != shape or not np.isfinite(matrix).all()):
        raise ValueError("Invalid PLAsTiCC feature names, shape or values")
    if family == "avocado":
        info["undefined"] = missing
        return matrix[:split], matrix[split:], names, info
    info["undefined"] = {}
    masks = [i for i, s in enumerate(names) if s.endswith(("_valid", "_supported", "_observed"))]
    for part, x in (("train", matrix[:split]), ("heldout", matrix[split:])):
        invalid = {names[j]: int((x[..., j] == 0).sum()) for j in masks}
        info["undefined"][part] = {k: v for k, v in invalid.items() if v}
    return matrix[:split], matrix[split:], names, info


def test_inputs(view):
    """Explicit small input examples for crash checks only."""
    examples = {_FREQUENCIES: [.001, .01, .1], "max_gp_sd": 100., "lag_days": 3.,
                "wavelet": "haar", "level": 2,
                "reference_mpc": 1., "max_nfev": 100, "epsilon": 1.,
                "tau_bounds_days": [1., 1000.], "sd_bounds_relative": [.01, 10.]}
    return {key: examples[key] for key in view.get("requires", ())}
