"""Time-dependent PLAsTiCC proposals. Each fit uses just one object's signed fluxes."""
import numpy as np


SERIES = ("iar", "drw", "mexican_hat", "gp_event")
SUMMARIES = ("iar_parameters", "drw_parameters", "mexican_hat_power", "gp_peaks")
ALERCE = "4a37f6ee6a6ce6726fca4976b5206cffda8128b5"
_FRACTIONS = (0.8, 0.5, 0.2)
_SCALES = (10., 100.)


def fields(family):
    if family in ("iar", "drw"):
        return ["prediction", "prediction_sd", "innovation", "prediction_valid"]
    if family in ("iar_parameters", "drw_parameters"):
        return ["phi_per_day", "tau_days", "stationary_sd", "fit_valid", "at_bound"]
    if family == "mexican_hat":
        return [name for d in _SCALES for name in
                (f"response_{d:g}d", f"noise_sd_{d:g}d", f"response_{d:g}d_valid")]
    if family == "mexican_hat_power":
        return ["variance_10d", "variance_100d", "ratio", "log_ratio", "variance_10d_valid",
                "variance_100d_valid", "ratio_valid", "log_ratio_valid"]
    if family == "gp_event":
        return ["days_since_max", "gap_to_max", "above_20_percent", "peak_valid"]
    if family == "gp_peaks":
        base = ["peak_flux", "peak_mjd", "peak_valid"]
        for side in ("rise", "decline"):
            for fraction in _FRACTIONS:
                name = f"{side}_{fraction*100:g}_days"
                base.extend([name, name + "_valid"])
        return base
    raise ValueError(f"Unknown LSST time feature {family}")


def peak_colours():
    return [f"{k}_i_at_i_peak{suffix}" for k in "gy" for suffix in ("", "_valid")]


def register(item):
    """Keep the settings for each proposed adaptation in its view identity."""
    cfg = item["settings"]
    family = cfg["family"]
    if family.startswith("gp_"):
        cfg.update(daily_mjd_inclusive=[59480, 60775], fractions=list(_FRACTIONS),
                   support="within_band_and_max_gp_sd", peak="first_supported_positive_maximum")
        return
    cfg.update(alerce=ALERCE, input="signed_difference_flux", placement="mean_per_nearest_epoch")
    if family.startswith("mexican_hat"):
        cfg.update(scales_days=list(_SCALES), method="difference_of_mask_normalized_gaussians",
                   filters="Arevalo2012", weighting="uniform_visits", noise="propagate_diagonal",
                   support="centre_weight_changes_in_float64")
        if family == "mexican_hat_power":
            cfg.update(ratio="representable_float32", log_ratio="natural_log_positive_powers")
        item["requires"] = ["epsilon"]
    else:
        cfg.update(method="Sanchez-Saez2021_eq3" if family.startswith("iar") else "exponential_covariance",
                   centre="mean", optimizer="L-BFGS-B", unit="days", initial="geometric_bounds_centre")
        item["requires"] = ["tau_bounds_days", "sd_bounds_relative"]


def _whiten(t, centred, err, tau, sd, method):
    """Conditional mean, observation SD and innovation at every actual visit."""
    if method == "iar":
        # Equation 3 predicts from the previous measurement. No smoothing of that measurement.
        dt = np.diff(t)
        pred = np.r_[0., np.exp(-dt/tau) * centred[:-1]]
        var = sd**2 * np.r_[1., -np.expm1(-2.*dt/tau)] + err**2
        sigma = np.sqrt(var)
        return pred, sigma, (centred - pred) / sigma
    if method != "drw":
        raise ValueError("Unknown irregular-time LSST model")
    # In an ordered Cholesky factor the diagonal gives conditional SDs.
    # Triangular whitening gives the innovation given all preceding observations.
    from scipy.linalg import cholesky, solve_triangular
    cov = sd**2 * np.exp(-np.abs(t[:, None] - t) / tau)
    cov[np.diag_indices_from(cov)] += err**2
    lower = cholesky(cov, lower=True)
    innovation = solve_triangular(lower, centred, lower=True)
    sigma = lower.diagonal()
    return centred - sigma * innovation, sigma, innovation


def irregular(curve, epochs, settings, failures, aggregate):
    """Use the entire history to fit the parameters. This is classification, not forecasting."""
    from scipy.optimize import minimize

    method = settings["family"].split("_")[0]
    t, y, err = curve.mjd, curve.flux, curve.error
    static = epochs is None
    empty = np.zeros(5) if static else np.zeros((len(epochs), 4))
    if len(t) < 3 or np.ptp(t) == 0 or np.ptp(y) == 0:
        failures[method + "_insufficient_variation"] += 1
        return empty
    centred = y - y.mean()
    scale = np.std(y, ddof=1)
    limits = np.log([settings["tau_bounds_days"], np.array(settings["sd_bounds_relative"]) * scale])

    def objective(log_params):
        tau, sd = np.exp(log_params)
        _, sigma, z = _whiten(t, centred, err, tau, sd, method)
        return np.log(sigma).sum() + .5 * (z @ z)

    result = minimize(objective, limits.mean(axis=1), method="L-BFGS-B", bounds=limits)
    if not result.success or not np.isfinite(result.fun):
        failures[method + "_optimizer"] += 1
        return empty
    tau, sd = np.exp(result.x)
    bound = bool(np.any(result.x[:, None] == limits))
    if bound:
        failures[method + "_at_bound"] += 1
    if static:
        return np.array([np.exp(-1./tau), tau, sd, 1., float(bound)])
    pred, sigma, z = _whiten(t, centred, err, tau, sd, method)
    # The first visit has no earlier visit. Aggregate later predictions at the
    # same common dates as the other PLAsTiCC views.
    prediction, valid = aggregate(t[1:], y.mean() + pred[1:], epochs)
    uncertainty, _ = aggregate(t[1:], sigma[1:], epochs)
    innovation, _ = aggregate(t[1:], z[1:], epochs)
    return np.column_stack((prediction, uncertainty, innovation, valid))


def _mexican_response(time, flux, errors, days, epsilon):
    """Difference of two unit-mass smoothers evaluated at the observed visits."""
    width = days / (np.pi * np.sqrt(2))
    delta = (time[:, None] - time) / width
    a = np.exp(-.5 * delta**2 * (1. + epsilon))
    b = np.exp(-.5 * delta**2 / (1. + epsilon))
    weights = a / a.sum(axis=1, keepdims=True) - b / b.sum(axis=1, keepdims=True)
    # If neither smoother can distinguish the centre from the unit weight,
    # tiny Gaussian tails can produce an arbitrary variance from distant visits.
    # Check the normalised central weight before measuring the contrast.
    valid = weights.diagonal() > 0.
    weights[~valid] = 0.
    response = weights @ (flux - flux.mean())
    noise = np.sqrt((weights**2) @ (errors**2))
    return response, noise, valid


def mexican_hat(curve, epochs, settings, aggregate):
    if len(curve.mjd) < 2:
        return np.zeros(len(fields("mexican_hat_power"))) if epochs is None else np.zeros((len(epochs), 6))
    powers, usable, sequence = [], [], []
    for days in settings["scales_days"]:
        response, noise, keep = _mexican_response(curve.mjd, curve.flux, curve.error, days, settings["epsilon"])
        if epochs is None:
            usable.append(keep.sum() > 1)
            powers.append(np.var(response[keep]) if usable[-1] else 0.)
        else:
            values, valid = aggregate(curve.mjd[keep], response[keep], epochs)
            uncertainty, _ = aggregate(curve.mjd[keep], noise[keep], epochs)
            sequence.extend([values, uncertainty, valid])
    if epochs is not None:
        return np.column_stack(sequence)
    log_valid = bool(all(usable) and min(powers) > 0.)
    log_ratio = np.log(powers[1]) - np.log(powers[0]) if log_valid else 0.
    valid = all(usable) and powers[0] > 0. and log_ratio <= np.log(float(np.finfo(np.float32).max))
    ratio = powers[1] / powers[0] if valid else 0.
    return np.array([*powers, ratio, log_ratio, *usable, valid, log_valid], dtype=float)


def _crossing(flux, support, maximum, direction, fraction):
    """First supported daily sample strictly below the threshold before a gap."""
    indices = np.arange(maximum + direction, len(flux) if direction == 1 else -1, direction)
    stops = np.flatnonzero(~support[indices] | (flux[indices] < fraction * flux[maximum]))
    if stops.size and support[indices[stops[0]]]:
        return abs(indices[stops[0]] - maximum), 1.
    return 0., 0.


def peaks(grid, epochs, settings):
    """Use the released avocado daily dates, requiring within-band support at each step."""
    start, stop = settings["daily_mjd_inclusive"]
    days = np.arange(start, stop + 1)
    # Bound the temporary covariance size without changing any evaluation date.
    daily = [grid(part) for part in np.array_split(days, 36)]
    means = np.concatenate([part[0] for part in daily])
    valid = np.concatenate([part[2] for part in daily])
    maxima = np.argmax(np.where(valid, means, -np.inf), axis=0)
    peak = means[maxima, np.arange(6)]
    available = valid.any(axis=0) & (peak > 0)
    if epochs is not None:
        flux, _, supported = grid(epochs)
        ok = supported & available
        return np.stack([np.where(ok, epochs[:, None] - days[maxima], 0.),
                         np.where(ok, peak - flux, 0.), ok & (flux >= .2 * peak), ok],
                        axis=-1).reshape(len(epochs), -1)
    result = []
    for k, p in enumerate(maxima):
        if not available[k]:
            result.extend([0.] * len(fields("gp_peaks")))
            continue
        result.extend([peak[k], days[p], 1.])
        for direction in (-1, 1):
            for fraction in settings["fractions"]:
                result.extend(_crossing(means[:, k], valid[:, k], p, direction, fraction))
    # Simultaneous contrast at the i maximum. Relative signed fluxes are not magnitudes.
    p = maxima[3]
    for k in (1, 5):
        other = means[p, k]
        ok = bool(available[3] and valid[p, k])
        result.extend([(other - peak[3]) / (abs(other) + peak[3]) if ok else 0., float(ok)])
    return np.asarray(result)
