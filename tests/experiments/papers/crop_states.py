"""Local linear trend estimates for the equally spaced Crop image indices."""
import warnings

import numpy as np


def _model(x):
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    return UnobservedComponents(x, level='local linear trend')


def _parameters(curve, limit):
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    if np.ptp(curve) == 0:
        return np.zeros(3)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            result = _model(curve).fit(disp=False, maxiter=limit, cov_type='none')
        if result.mle_retvals['converged'] and np.isfinite(result.params).all():
            return result.params
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass
    return np.full(3, np.nan)


def estimate(train, test, settings, info):
    """Fit shared variances inside training. Never estimate them from the query batch."""
    from .crop_growth import filled
    limit = settings['maxiter']
    params = np.stack([_parameters(x, limit) for x in train])
    valid = np.isfinite(params).all(1)
    if settings['variance'] == 'training_median':
        if not valid.any():
            raise ValueError('No valid Crop training estimates for the state variances')
        shared = np.median(params[valid], axis=0)
        info['variance'] = shared.tolist()
        info['missing_variance_estimates'] = np.flatnonzero(~valid).tolist()
        params = np.broadcast_to(shared, params.shape)
        other = np.broadcast_to(shared, (len(test), 3))
    else:
        other = np.stack([_parameters(x, limit) for x in test])

    def apply(x, variances):
        a = np.full((len(x), x.shape[1], 5), np.nan)
        for i, (curve, p) in enumerate(zip(x, variances)):
            if not np.isfinite(p).all():
                continue
            if not p.any() and np.ptp(curve) == 0:
                a[i, :, 0], a[i, :, 1:] = curve, 0.
                continue
            model = _model(curve)
            if settings['estimate'] == 'smoothed':
                result = model.smooth(p, cov_type='none')
                mean, cov = result.smoothed_state, result.smoothed_state_cov
            else:
                result = model.filter(p, cov_type='none')
                mean, cov = result.filtered_state, result.filtered_state_cov
            a[i, :, :2] = mean.T
            a[i, :, 2] = result.filter_results.standardized_forecasts_error[0]
            a[i, :, 3:] = np.sqrt(np.maximum(cov.diagonal(axis1=0, axis2=1), 0.))
        return a

    return filled(apply(train, params), apply(test, other), info)
