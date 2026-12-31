"""Bounded Crop checks. Settings here apply to local fixtures only."""
from pathlib import Path
import os
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import (crop_alignment, crop_data, crop_embeddings, crop_fit,
                                crop_growth, crop_models, crop_phenology, crop_views)


BECK = dict(family='double_logistic', fit=dict(initial=[12, 2, 33, 2],
            lower=[0, .2, 24, .2], upper=[21, 20, 45, 20], max_nfev=100))
STATE = dict(estimate='filtered', variance='per_sample', maxiter=100)
CHANGES = dict(boundary=0, window=5, ddof=0)
INNER = dict(inner_folds=2, inner_seed=5)
QUANT = dict(n_estimators=2, max_features=.2, interval_depth=6, quantile_divisor=8)


def simple_data():
    y = np.tile(np.arange(24), 4)
    x = np.random.default_rng(12).normal(size=(len(y)+3, 46, 1))
    return x[:-3], y, x[-3:]


def standalone(seq, a, y, b, names):
    crop_fit._features(a, b, names, 'sequence' if seq else 'vector', len(y), len(b), False)
    model, s = ('quant', QUANT) if seq else ('random_forest', dict(n_estimators=2, max_features='sqrt'))
    p, result = crop_models.predict(model, s, a, y, b, 21)
    crop_fit._check_proba(result['probabilities'], p, result)
    assert p.shape == (len(b),)


def test_changes_cycles_edges_and_real_sample():
    x, y, z = simple_data()
    x[0] = .1
    if os.getenv('KIRBY_BENCHMARKS_DIR'):
        first = crop_data.load().X_source[7200]
        x[1] = first
        np.testing.assert_allclose(first[[17, 32], 0], .738)
    for name, s in crop_views.candidates('sequence'):
        a, b, names, info = crop_views.transform('sequence', name, s, x, y, z, 19)
        assert a.shape[1:] == (46, crop_views.channels(name))
        standalone(True, a, y, b, names)
        if name.startswith('changes'):
            np.testing.assert_allclose(a[:, 1:-1, 1], np.diff(x[..., 0], n=2))
            np.testing.assert_allclose(a[:, 0, 2], x[:, 0, 0] - np.median(x[:, :3, 0], axis=1))
            np.testing.assert_allclose(a[:, -1, 3], np.std(x[:, -3:, 0], axis=1))
            if os.getenv('KIRBY_BENCHMARKS_DIR'):
                np.testing.assert_allclose(a[1, [17, 32], 0], [.036, -.034], atol=1e-7)
                np.testing.assert_allclose(a[1, [17, 32], 4], [0, -.088], atol=1e-7)
            if name.endswith('indicators'):
                np.testing.assert_array_equal(a[0, [0, 1, -1], 5:], [[0, 0], [1, 1], [1, 0]])
        if name.startswith('cycles'):
            match = crop_phenology.smooth(x[..., 0], 'fourier', {'harmonics': a.shape[-1]})
            np.testing.assert_allclose(a.sum(-1), match, atol=1e-12)
        if name == 'minmax':
            assert info['constant_samples']['train'] == 1
            assert not a[0].any() and a.min() == 0 and a.max() == 1
    for name, s in [('cycle_statistics', dict(prominence=.1)), ('minmax', {'constant': 'zero'})]:
        a, b, names, _ = crop_views.transform('vector', name, s, x, y, z, 19)
        standalone(False, a, y, b, names)


def test_curve_rates_errors_and_failure_preserves_samples():
    x, y, z = simple_data()
    t = np.arange(46.)
    shape = crop_phenology._basis(t, 'double_logistic', BECK['fit']['initial'])
    x[:8, :, 0] = .15 + np.arange(1, 9)[:, None]*shape/10
    x[1] = .5
    x, y = x[:8], y[:8]
    z[0] = x[0]
    results = {}
    for name in ('season', 'season_slope', 'season_slope_curvature', 'departure', 'beck_parameters'):
        kind = 'vector' if name == 'beck_parameters' else 'sequence'
        a, b, names, info = crop_views.transform(kind, name, BECK, x, y, z, 2)
        assert info['training']['flat'] == [1]
        standalone(kind == 'sequence', a, y, b, names)
        results[name] = a
    np.testing.assert_allclose(results['beck_parameters'][0], [.15, .25, 12, .5, 33, .5, 1, 0], atol=1e-9)
    np.testing.assert_allclose(results['season'] + results['departure'], x)
    np.testing.assert_allclose(results['season_slope_curvature'][1, :, 1:], 0)
    np.testing.assert_array_equal(results['season_slope'], results['season_slope_curvature'][..., :2])
    bad = dict(BECK, fit=dict(BECK['fit'], max_nfev=1))
    a, b, _, info = crop_views.transform('sequence', 'season', bad, x, y, z, 2)
    assert info['heldout']['failed'] == [1, 2]
    np.testing.assert_allclose(b[2], np.median(a, axis=0))
    filled, held = crop_growth.filled(np.full((4, 46, 1), np.nan), z, {})
    assert not filled.any()
    np.testing.assert_array_equal(held, z)


@pytest.mark.parametrize('family,p', [
    ('asymmetric_gaussian', [23, 6, 3, 7, 4]),
    ('elmore', [.1, .8, 12, .5, 32, .5, .005]),
    ('gu', [.1, .8, .7, 12, .5, 32, .5, 1., 1.]),
    ('klos', [.002, .001, .1, .001, .5, .5, .5, 12, 32, 1., 1., 1., 1.]),
    ('zhang', [22, .1, .8, 12, .5, 32, .5]),
    ('double_logistic', [12, 2, 33, 2])])
def test_seasonal_families(family, p):
    t = np.arange(46.)
    params = [.1, .7, *p] if len(p) < 6 else p
    lo, hi = np.asarray(p)-.01, np.asarray(p)+.01
    s = dict(family=family, fit=dict(initial=p, lower=lo.tolist(), upper=hi.tolist(), max_nfev=10))
    values = crop_growth._evaluate(t, family, params)
    h = 1e-4
    pos = crop_growth._evaluate(t+h, family, params)
    neg = crop_growth._evaluate(t-h, family, params)
    keep = t != 22 if family == 'zhang' else np.ones(46, bool)
    np.testing.assert_allclose(values[1:, keep], ((pos-neg)/(2*h))[:-1, keep], atol=1e-6)
    curves = np.tile(values[0], (4, 1))[:, :, None]
    a, b, names, info = crop_views.transform('sequence', 'season_slope_curvature', s, curves,
                                             np.arange(4), curves[:1], 42)
    assert not info['heldout']['failed']
    np.testing.assert_allclose(a[0], values.T, atol=1e-8)
    standalone(True, a, np.arange(4), b, names)


@pytest.mark.parametrize('method', ['filtered', 'smoothed'])
@pytest.mark.parametrize('variance', ['per_sample', 'training_median'])
def test_states(method, variance):
    x, y, z = simple_data()
    s = dict(STATE, estimate=method, variance=variance)
    x, y = x[:8], y[:8]
    x[0] = .5
    a, b, names, info = crop_views.transform('sequence', 'state', s, x, y, z, 2)
    c, d, _, _ = crop_views.transform('sequence', 'state', s, x, y, z[:1], 2)
    assert len(names) == 3 and not info['missing_in_all_training']
    np.testing.assert_allclose(a, c)
    np.testing.assert_allclose(b[0], d[0])
    standalone(True, a, y, b, names)


def test_alignment_offsets_cost_and_folds():
    y = np.repeat(np.arange(24), 12)
    x = np.random.default_rng(12).normal(size=(len(y), 46, 1))
    z = x[-3:].copy()
    t = np.arange(46.)
    cost, values = crop_alignment.measurements(t, t, None)
    assert not cost and not values.any()
    example = np.r_[0., t[:-1]]
    _, v = crop_alignment.measurements(t, example, None)
    assert v[0, 1] == .5 and v[1, 1] == 1 and v[1, 0] == 0
    x[1] = x[0]
    groups = np.arange(len(y))
    groups[1] = 0
    for name, proto in [('class_alignment', 'dtw_mean'), ('nearest_alignment', 'ed_medoid'),
                        ('ed_mean', None), ('dtw_mean', None)]:
        kind = 'sequence' if proto else 'vector'
        s = dict(prototype=proto, settings=INNER, window=None) if proto else INNER
        a, b, names, info = crop_views.transform(kind, name, s, x, y, z, 7, groups=groups)
        folds = info['inner_fold_by_training_sample']
        assert folds[0] == folds[1] and set(folds) == {0, 1}
        assert len(names) == (crop_views.channels(name) if proto else 24)
        standalone(bool(proto), a, y, b, names)
        with pytest.raises(ValueError, match='24 classes'):
            crop_views.transform(kind, name, s, x[:-12], y[:-12], z, 7)


@pytest.mark.skipif(not os.environ.get('KIRBY_CROP_SOURCES'), reason='Needs the causal CNN release')
def test_tloss_before_projection():
    x, y, z = simple_data()
    s = dict(crop_embeddings.candidates('sequence'))['t_loss']
    a, b, _ = crop_embeddings.crop_self_supervised._t_loss(x[:10], z, s, 'cpu', iterations=1)
    assert a.shape == (10, 46, 160) and b.shape == (3, 46, 160)
    assert all(crop_views.channels(k) == 320 for k in ('tst', 'tnc', 'ts2vec'))
    standalone(True, a, y[:10], b, [str(j) for j in range(160)])
