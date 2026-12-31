"""Crop smoothing and seasonal features. Time is the observation index."""
from functools import lru_cache

import numpy as np


FEATURES = ('start', 'end', 'duration', 'base', 'midpoint', 'maximum', 'amplitude',
            'rising_rate', 'falling_rate', 'integral', 'integral_above_base',
            'start_value', 'end_value')


def _basis(t, name, parameters):
    """TIMESAT 3.3 manual, equations 7 and 8."""
    if name == 'asymmetric_gaussian':
        peak, right_width, right_power, left_width, left_power = parameters
        width = np.where(t > peak, right_width, left_width)
        power = np.where(t > peak, right_power, left_power)
        return np.exp(-(np.abs(t - peak) / width) ** power)
    from scipy.special import expit
    rise, rise_scale, fall, fall_scale = parameters
    return expit((t - rise) / rise_scale) - expit((t - fall) / fall_scale)


def _nonlinear(x, name, settings):
    """Fit the local function on one interval with explicit bounds and start values."""
    from scipy.optimize import least_squares
    t = np.arange(x.shape[1], dtype=float)
    result = np.empty_like(x)
    for i, curve in enumerate(x):
        if np.ptp(curve) == 0:
            result[i] = curve
            continue

        def residual(p):
            design = np.column_stack((np.ones_like(t), _basis(t, name, p)))
            coefficients, _, rank, _ = np.linalg.lstsq(design, curve, rcond=None)
            if rank < 2:
                raise ValueError(f'{name} is singular for sample {i}')
            return design @ coefficients - curve

        fit = least_squares(residual, settings['initial'], max_nfev=settings['max_nfev'],
                            bounds=(settings['lower'], settings['upper']))
        if not fit.success or (name == 'double_logistic' and fit.x[0] >= fit.x[2]):
            raise ValueError(f'{name} failed for sample {i} after {fit.nfev} evaluations')
        result[i] = fit.fun + curve
    return result


@lru_cache(maxsize=32)
def _whittaker_correction(length, penalty):
    """Apply the inverse through second differences, keeping linear trends intact."""
    from scipy.linalg import solve
    d = np.diff(np.eye(length), n=2, axis=0)
    gram = d @ d.T
    identity = np.eye(len(d))
    # D Dᵀ is positive definite. I + λ Dᵀ D loses its two linear modes
    # numerically for the largest penalties in the FORMOSAT-2 comparison.
    if penalty >= 1:
        correction = solve(gram + identity / penalty, d, assume_a='pos')
    else:
        correction = solve(identity + penalty * gram, penalty * d, assume_a='pos')
    correction.flags.writeable = False
    return correction


def smooth(x, name, settings):
    if name == 'savgol':
        from scipy.signal import savgol_filter
        z = savgol_filter(x, settings['window'], 2, mode='interp')
    elif name == 'whittaker':
        correction = _whittaker_correction(x.shape[1], settings['lambda'])
        z = x - np.diff(x, n=2, axis=1) @ correction
    elif name == 'fourier':
        coefficients = np.fft.rfft(x)
        coefficients[:, settings['harmonics'] + 1:] = 0
        z = np.fft.irfft(coefficients, n=x.shape[1])
    else:
        z = _nonlinear(x, name, settings)
    flat = np.ptp(x, axis=1) == 0
    z[flat] = x[flat]
    return z


def _harmonics(length, k):
    angles = np.arange(length) * (2 * np.pi / length)
    return np.column_stack([np.ones(length)] + [fn(j * angles)
                           for j in range(1, k + 1) for fn in (np.cos, np.sin)])


def hants(x, settings):
    """Reject the largest residual in the specified direction and refit."""
    design = _harmonics(x.shape[1], settings['harmonics'])
    n = design.shape[1]
    penalty = np.diag([0.0] + [settings['delta']] * (n - 1))
    limit = min(settings['max_rejections'], x.shape[1] - n - settings['overdetermination'])
    result = np.empty((len(x), n))
    for i, curve in enumerate(x):
        keep = np.ones(len(curve), bool)
        for rejected in range(limit + 1):
            matrix = design[keep]
            coef = np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ curve[keep])
            errors = curve - design @ coef
            if settings['reject'] == 'low':
                errors *= -1
            errors[~keep] = -np.inf
            worst = errors.argmax()
            if errors[worst] <= settings['tolerance'] or rejected == limit:
                result[i] = coef
                break
            keep[worst] = False
    return result


def _edge(side, level):
    """Distance from maximum to each linear crossing, moving out towards a minimum."""
    height = side[0] - side.min()
    if height <= 0:
        return np.nan, np.nan, np.nan, np.nan

    def crossing(fraction):
        value = side.min() + fraction * height
        j = np.flatnonzero(side <= value)[0]
        if not j:
            return np.nan
        return j - 1 + (side[j - 1] - value) / (side[j - 1] - side[j])

    low, high = crossing(0.2), crossing(0.8)
    rate = 0.6 * height / (low - high) if low > high else np.nan
    return crossing(level), high, rate, side.min() + level * height


def _season(s, peak, level, offset):
    """TIMESAT 3.3 §4.4 for a sampled curve between two minima."""
    left, right = s[peak::-1], s[peak:]
    base = (left.min() + right.min()) / 2
    l, l80, rising, start_value = _edge(left, level)
    r, r80, falling, end_value = _edge(right, level)
    start, end = peak - l, peak + r
    midpoint = peak + (r80 - l80) / 2
    if np.isfinite(start + end):
        inside = np.arange(int(np.floor(start)) + 1, int(np.ceil(end)))
        t = np.r_[start, inside, end]
        values = np.r_[start_value, s[inside], end_value]
        integral = np.sum((values[1:] + values[:-1]) * np.diff(t)) / 2
    else:
        integral = np.nan
    return [offset + start, offset + end, end - start, base, offset + midpoint,
            s[peak], s[peak] - base, rising, falling, integral, integral - (end - start) * base,
            start_value, end_value]


def _single(curve, periodic, level):
    peak = int(np.argmax(curve))
    if not periodic:
        return _season(curve, peak, level, 0)
    length = len(curve)
    s = np.tile(curve, 3)
    peak += length
    left = peak - int(np.argmin(s[peak:peak - length:-1]))
    right = peak + int(np.argmin(s[peak:peak + length]))
    return _season(s[left:right + 1], peak - left, level, left - length)


def _multiple(curve, settings):
    """Locate up to two seasons using a second harmonic and an explicit amplitude ratio."""
    from scipy.signal import detrend, find_peaks
    n = len(curve)
    periodic, level = settings['periodic'], settings['level']
    s = np.tile(curve, 3) if periodic else curve
    t = np.arange(n, 2*n) if periodic else np.arange(n)
    design = _harmonics(n, 2)
    rough = design @ np.linalg.lstsq(design, detrend(s)[t], rcond=None)[0]
    peaks = find_peaks(np.tile(rough, 3) if periodic else rough)[0]
    peaks = peaks[np.isin(peaks, t)]
    records = []
    if len(peaks) == 2 and np.ptp(rough) > 0:
        i, j = peaks
        divide = i + int(np.argmin(s[i:j + 1]))
        left = j - n + int(np.argmin(s[j - n:i + 1])) if periodic else 0
        right = left + n if periodic else n - 1
        for a, b in ((left, divide), (divide, right)):
            section = s[a:b + 1]
            records.append(_season(section, int(np.argmax(section)), level, a - t[0]))
        records.sort(key=lambda record: -record[6])
        if not (records[1][6] > settings['seasonality'] * records[0][6]):
            records = []
    if not records:
        records = [_single(curve, periodic, level)]
    if settings['order'] == 'chronological':
        records.sort(key=lambda record: record[0])
    missing = [np.nan] * len(FEATURES) + [0]
    out = []
    for record in records:
        out.extend(record + [1] if np.isfinite(record[2]) else missing)
    return out + missing * (2 - len(records))


def seasons(name, settings, x):
    if name == 'phenology_b11':
        from experiments.benchmarks.b11_ucr_crop_views import PHENOLOGY_NAMES, phenology
        # The polynomial end fits in SciPy can vary with the number of simultaneous
        # signals. Evaluate b11 on one sample at a time, including constant curves.
        values = [phenology(curve[None, :], 'savgol', settings['window'], settings['level'])[0]
                  for curve in x]
        return np.asarray(values), PHENOLOGY_NAMES

    smoother, params, periodic = settings['smoother'], settings['smoothing'], settings['periodic']
    if periodic and smoother in ('savgol', 'whittaker'):
        n = x.shape[1]
        z = smooth(np.tile(x, (1, 3)), smoother, params)[:, n:2*n]
    elif smoother in ('double_logistic', 'asymmetric_gaussian'):
        from .crop_growth import fitted
        z = fitted(x, dict(family=smoother, fit=params))[0][..., 0]
    else:
        z = smooth(x, smoother, params)
    if name == 'phenology_multiple':
        names = [f'season_{i}_{f}' for i in (1, 2) for f in (*FEATURES, 'available')]
        missing = ([np.nan] * len(FEATURES) + [0]) * 2
        return np.asarray([_multiple(s, settings) if np.isfinite(s).all() else missing
                           for s in z]), names
    return np.asarray([_single(s, periodic, settings['level']) if np.isfinite(s).all()
                       else [np.nan] * len(FEATURES) for s in z]), FEATURES
