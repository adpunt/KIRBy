"""Seasonal fits on the 46 Crop observations, with rates per image position."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from .crop_phenology import _basis


# TIMESAT uses widths for the two transitions. The other functions follow
# phenofit/R/doubleLogistics_R.R. Zhang's switch is a discrete image position.
SIZES = {'double_logistic': 4, 'asymmetric_gaussian': 5, 'elmore': 7,
         'gu': 9, 'zhang': 7, 'klos': 13}
BECK = ('minimum', 'maximum', 'rise_position', 'rise_rate', 'fall_position',
        'fall_rate', 'r_squared', 'rmse')


def validate(s):
    from .crop_views import validate as check
    if not isinstance(s, dict) or s.keys() != {'family', 'fit'}:
        raise ValueError('Specify the Crop curve family and fit settings')
    name, fit = s['family'], s['fit']
    if name not in SIZES or not isinstance(fit, dict):
        raise ValueError('Unknown Crop curve family')
    if name in ('double_logistic', 'asymmetric_gaussian'):
        check('sequence', name, fit)
        return
    if (fit.keys() != {'initial', 'lower', 'upper', 'max_nfev'}
            or type(fit['max_nfev']) is not int or fit['max_nfev'] < 1):
        raise ValueError('Supply curve bounds, initial parameters and a positive evaluation limit')
    p, lo, hi = (fit[k] for k in ('initial', 'lower', 'upper'))
    for a in (p, lo, hi):
        if (not isinstance(a, list) or len(a) != SIZES[name]
                or not all(type(x) in (float, int) and np.isfinite(x) for x in a)):
            raise ValueError(f'{name} requires {SIZES[name]} finite parameters')
    positive = {'elmore': (3, 5), 'gu': (4, 6, 7, 8), 'zhang': (4, 6),
                'klos': (5, 6, 9, 10, 11, 12)}[name]
    if (not all(l < h and l <= v <= h for l, h, v in zip(lo, hi, p))
            or any(lo[j] <= 0 for j in positive)
            or name == 'zhang' and not 0 <= lo[0] < hi[0] <= 45):
        raise ValueError('Invalid Crop curve bounds, rates or powers')


def _logistic(t, centre, rate, power=1., q=1.):
    """Return the value and its first two time derivatives."""
    f = expit(rate * (t - centre) - np.log(q))
    value = f ** power
    d = power * rate * (1 - f)
    return np.stack((value, value * d, value * (d*d - power*rate*rate*f*(1 - f))))


def _evaluate(t, name, p):
    if name == 'asymmetric_gaussian':
        base, amplitude, peak, wr, ar, wl, al = p
        w = np.where(t > peak, wr, wl)
        a = np.where(t > peak, ar, al)
        u = np.abs(t - peak) / w
        value = amplitude * np.exp(-u**a)
        d = -np.sign(t-peak) * a/w * u**(a-1)
        return np.stack((base + value, value*d, value*(d*d - a*(a-1)/w**2*u**(a-2))))
    if name == 'double_logistic':
        base, amplitude, r, wr, f, wf = p
        out = amplitude * (_logistic(t, r, 1/wr) - _logistic(t, f, 1/wf))
    elif name == 'zhang':
        peak, base, high, r, kr, f, kf = p
        out = (high-base) * np.where(t <= peak, _logistic(t, r, kr), _logistic(t, f, -kf))
    elif name == 'gu':
        base, a, b, r, kr, f, kf, u, v = p
        out = a * _logistic(t, r, kr, u) - b * _logistic(t, f, kf, v)
    else:
        if name == 'elmore':
            base, c, r, kr, f, kf, slope = p
            a1, a2, b2, u, v, q1, q2 = 0., 0., -slope, 1., 1., 1., 1.
        elif name == 'klos':
            a1, a2, base, b2, c, kr, kf, r, f, q1, q2, u, v = p
        else:
            raise ValueError(f'Unknown season {name}')
        level, d, dd = _logistic(t, r, kr, u, q1) - _logistic(t, f, kf, v, q2)
        m, dm = a2*t*t + b2*t + c, 2*a2*t + b2
        out = np.stack((a1*t + m*level, a1 + m*d + dm*level,
                        m*dd + 2*dm*d + 2*a2*level))
    out[0] += base
    return out


def _fit(t, x, name, s):
    start, lo, hi = (np.asarray(s[k], float) for k in ('initial', 'lower', 'upper'))
    limit = s['max_nfev']
    if name in ('double_logistic', 'asymmetric_gaussian'):
        # Estimate the linear terms exactly at every proposed shape, as in TIMESAT.
        def params(p):
            a = np.stack((np.ones_like(t), _basis(t, name, p)), axis=1)
            coeff, _, rank, _ = np.linalg.lstsq(a, x, rcond=None)
            if rank != 2:
                raise ValueError('Singular seasonal fit')
            return np.r_[coeff, p]

        def errors(p):
            return _evaluate(t, name, params(p))[0] - x

        opt = least_squares(errors, start, bounds=(lo, hi), max_nfev=limit)
        if not opt.success or name == 'double_logistic' and opt.x[0] >= opt.x[2]:
            raise ValueError('Seasonal fit failed')
        return params(opt.x)
    if name == 'zhang':
        # The switch has zero derivative between images. Optimise continuously
        # on each feasible side of every possible switch and keep the least error.
        best = None
        for peak in sorted(range(int(np.ceil(lo[0])), int(hi[0])+1),
                           key=lambda j: abs(j-start[0])):
            left, right = lo[1:].copy(), hi[1:].copy()
            right[2] = min(right[2], np.nextafter(peak-1., -np.inf))
            left[4] = max(left[4], np.nextafter(peak+1., np.inf))
            if np.any(left >= right):
                continue
            opt = least_squares(lambda p: _evaluate(t, name, np.r_[peak, p])[0]-x,
                                np.clip(start[1:], left, right), bounds=(left, right),
                                max_nfev=limit)
            if opt.success and (best is None or opt.cost < best[0]):
                best = opt.cost, np.r_[peak, opt.x]
        if best is None:
            raise ValueError('No valid Zhang transition')
        return best[1]
    opt = least_squares(lambda p: _evaluate(t, name, p)[0]-x, start, bounds=(lo, hi),
                        max_nfev=limit)
    r, f = {'elmore': (2, 4), 'gu': (3, 5), 'klos': (7, 8)}[name]
    if not opt.success or opt.x[r] >= opt.x[f]:
        raise ValueError('Seasonal fit failed')
    return opt.x


def _uncertainty(t, name, p, residual):
    """Delta method including baseline and amplitude, conditional on the fit."""
    if name == 'zhang':
        # A discrete switch has no identifiable local time derivative.
        return np.full_like(t, np.nan)
    step = np.cbrt(np.finfo(float).eps) * np.maximum(1., np.abs(p))
    jac = np.stack([(_evaluate(t, name, p+delta)[0] - _evaluate(t, name, p-delta)[0])/(2*h)
                    for delta, h in zip(np.diag(step), step)], axis=1)
    if not np.isfinite(jac).all() or np.linalg.matrix_rank(jac) < len(p):
        return np.full_like(t, np.nan)
    # diag(J cov(p) J.T) = residual variance times the leverage at each image.
    q, _ = np.linalg.qr(jac)
    return np.sqrt((residual @ residual)/(len(t)-len(p)) * np.sum(q*q, axis=1))


def fitted(x, definition, *, uncertainty=False):
    """Keep every pixel. Mark undefined measurements before training-only filling."""
    n, length = x.shape
    t = np.arange(length, dtype=float)
    name, settings = definition['family'], definition['fit']
    values = np.full((n, length, 3), np.nan)
    errors = np.full((n, length), np.nan)
    features = np.full((n, len(BECK)), np.nan)
    flat = np.ptp(x, axis=1) == 0
    for i, curve in enumerate(x):
        if flat[i]:
            values[i, :, 0], values[i, :, 1:] = curve, 0.
            features[i, :2], features[i, -1] = curve[0], 0.
            continue
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                p = _fit(t, curve, name, settings)
                out = _evaluate(t, name, p).T
                if not np.isfinite(out).all():
                    continue
                values[i] = out
                residual = curve - out[:, 0]
                if name == 'double_logistic':
                    base, amplitude, r, wr, f, wf = p
                    loss = residual @ residual
                    features[i] = (base, base+amplitude, r, 1/wr, f, 1/wf,
                                   1-loss/np.sum((curve-curve.mean())**2), np.sqrt(loss/length))
                if uncertainty:
                    errors[i] = _uncertainty(t, name, p, residual)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            # Singular uncertainty does not erase an otherwise valid fitted curve.
            continue
    return values, errors, features, flat


def filled(train, test, info):
    """Use only the training median at each position. Record all-missing positions."""
    finite = np.isfinite(train)
    median = np.ma.median(np.ma.masked_invalid(train), axis=0).filled(0.)
    info['missing_in_all_training'] = np.argwhere(~finite.any(axis=0)).tolist()
    info['unavailable'] = {label: np.flatnonzero(~np.isfinite(a.reshape(len(a), -1)).all(1)).tolist()
                           for label, a in [('training', train), ('heldout', test)]}
    return tuple(np.where(np.isfinite(a), a, median) for a in (train, test))
