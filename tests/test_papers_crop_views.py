"""UCR Crop transformations on small synthetic folds."""
import json
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]
from experiments.papers import crop_views as views, crop_phenology as seasons


def samples(n=16):
    y = np.arange(n) % 2
    train = np.random.default_rng(74).normal(size=(n, 46, 1)) + 2 * y[:, None, None]
    return train, y, train[[2, 1]].copy()


def vector(name, settings, data):
    return views.transform('vector', name, settings, *data, 14)


def test_vector_families_as_standalone_inputs():
    from test_papers_crop_signals import BECK, standalone
    x, y, z = samples(48)
    y = np.tile(np.arange(24), 2)
    proposed = dict(views.candidates('vector'))
    to_check = {name: proposed[name] for name in (
        'raw', 'z_normalized', 'minmax', 'savgol', 'fourier', 'diff1', 'diff2', 'power',
        'fourier_coefficients', 'periodogram', 'harmonic2', 'harmonic3', 'phenology',
        'phenology_b11', 'tsf_set', 'signatures', 'quant', 'ed_training', 'dtw_training')}
    to_check.update(
        whittaker={'lambda': 10}, double_logistic=BECK['fit'],
        asymmetric_gaussian=dict(initial=[23, 7, 3, 9, 4], lower=[0, 1, 2.2, 1, 2.2],
                                 upper=[45, 20, 7, 20, 7], max_nfev=40),
        hants=dict(harmonics=2, reject='low', tolerance=.2, max_rejections=2,
                   overdetermination=1, delta=0.),
        phenology_multiple=dict(smoother='savgol', smoothing=dict(window=11), level=.3,
                                periodic=True, seasonality=.1, order='chronological'))
    for name, s in to_check.items():
        a, b, names, _ = vector(name, s, (x, y, z))
        standalone(False, a, y, b, names)


def test_proposals_and_open_settings():
    for kind in ('sequence', 'vector'):
        seen = set()
        for name, s in views.candidates(kind):
            views.validate(kind, name, json.loads(json.dumps(s, allow_nan=False)))
            assert (name, str(s)) not in seen
            seen.add((name, str(s)))
            with pytest.raises(ValueError):
                views.validate(kind, name, dict(s, extra=True))
        assert len(seen) == (18 if kind == 'sequence' else 88)
        for name, fields in views.open_settings(kind).items():
            assert fields
            with pytest.raises(ValueError):
                views.validate(kind, name, {})
    for name, values in [('hants', {'harmonics': 2}), ('catch22', {}),
                         ('quant', {'interval_depth': 6, 'quantile_divisor': True}),
                         ('whittaker', {'lambda': -1}), ('whittaker', {'lambda': np.inf}),
                         ('missing', {})]:
        with pytest.raises(ValueError):
            views.validate('vector', name, values)
    with pytest.raises(ValueError):
        views.validate('sequence', 'tsf_set', {})


def test_reject_invalid_input():
    train, y, test = samples()
    for bad in (train[:, :-1], np.tile(train, (1, 1, 2)), train * np.nan, train[:0]):
        with pytest.raises(ValueError):
            vector('raw', {}, (bad, y, test))
    for bad in (y[:-1], y + 24, y.astype(float), y[:, None]):
        with pytest.raises(ValueError):
            vector('raw', {}, (train, bad, test))


@pytest.mark.parametrize('ddof', [0, 1])
def test_per_series_z_normalization(ddof):
    train, y, heldout = samples()
    train[0] = 0.1
    heldout[1] = 10
    settings = dict(ddof=ddof, constant='zero')
    data = train, y, heldout
    a, b, _, info = vector('z_normalized', settings, data)
    assert info['constant_samples'] == {'train': 1, 'heldout': 1}
    np.testing.assert_array_equal(a[0], 0)
    np.testing.assert_array_equal(b[1], 0)
    np.testing.assert_array_equal(a[2], b[0])
    np.testing.assert_allclose(a[1:].mean(1), 0, atol=1e-14)
    np.testing.assert_allclose(a[1:].std(1, ddof=ddof), 1)
    x, z, _, _ = views.transform('sequence', 'z_normalized', settings, *data, 14)
    np.testing.assert_array_equal(a, x[..., 0])
    np.testing.assert_array_equal(b, z[..., 0])


def test_changes_align_to_ending_step():
    train = np.arange(46)[None, :, None]
    data = train, np.array([0]), train
    for n, value in ((1, 1), (2, 0)):
        name = f'diff{n}'
        a, _, names, info = vector(name, {}, data)
        assert a.shape == (1, 46 - n) and len(names) == 46 - n and not info['augmentation']
        assert np.all(a == value)
        g, h, names, _ = views.transform('sequence', name, {'boundary': -77}, *data, 4)
        assert g.shape == (1, 46, 2) and len(names) == 2
        np.testing.assert_array_equal(g, h)
        np.testing.assert_array_equal(g[0, :, 1], np.arange(46) >= n)
        assert (g[0, :n, 0] == -77).all() and (g[0, n:, 0] == value).all()


def test_fourier_and_harmonic_features():
    angle = np.arange(46) * 2 * np.pi / 46
    x = (3 + 2 * np.cos(angle) - np.sin(2 * angle))[None, :, None]
    data = x, np.array([0]), x
    for k in (2, 3):
        a, _, names, _ = vector(f'harmonic{k}', {}, data)
        assert len(names) == 1 + 2*k
        expected = [3, 2, 0, 0, -1] + [0, 0] * (k - 2)
        np.testing.assert_allclose(a[0], expected, atol=1e-12)
        grid = views.transform('sequence', 'fourier', {'harmonics': k}, *data, 2)[0]
        np.testing.assert_allclose(grid, x, atol=1e-12)
    fft = vector('fourier_coefficients', {}, data)[0][0]
    assert len(fft) == 46
    np.testing.assert_allclose(np.fft.irfft(fft[:24] + 1j * np.r_[0, fft[24:], 0]), x[0, :, 0])
    magnitude = vector('periodogram', {}, data)[0]
    assert magnitude.shape == (1, 23)
    np.testing.assert_allclose(magnitude[0, :2], [46, 23])
    np.testing.assert_allclose(vector('power', {}, data)[0], magnitude ** 2)
    noisy = x.copy()
    noisy[0, 8, 0] -= 10
    settings = dict(harmonics=2, reject='low', tolerance=0.01, max_rejections=1,
                    overdetermination=1, delta=0)
    a, _, _, _ = vector('hants', settings, (noisy, data[1], x))
    np.testing.assert_allclose(a[0], [3, 2, 0, 0, -1], atol=1e-12)
    a = vector('hants', dict(settings, reject='high'), (-noisy, data[1], x))[0]
    np.testing.assert_allclose(a[0], [-3, -2, 0, 0, 1], atol=1e-12)
    with_spike = noisy, data[1], x
    ordinary = vector('harmonic2', {}, with_spike)[0]
    a = vector('hants', dict(settings, max_rejections=0), with_spike)[0]
    np.testing.assert_allclose(a, ordinary, atol=1e-12)


def test_smoothing_proposals_and_failed_fit():
    train, y, test = samples()
    penalty = 2.0
    z = vector('whittaker', {'lambda': penalty}, (train, y, test))[0]
    difference = np.diff(np.eye(46), n=2, axis=0)
    np.testing.assert_allclose(z @ (np.eye(46) + penalty * difference.T @ difference), train[..., 0])
    for name, initial, lower, upper in [
        ('asymmetric_gaussian', [24, 9, 4, 10, 6], [0, 1, 3, 1, 3], [45, 20, 7, 20, 7]),
        ('double_logistic', [14, 2, 32, 3], [0, 1, 24, 1], [21, 20, 45, 20]),
    ]:
        settings = dict(initial=initial, lower=lower, upper=upper, max_nfev=50)
        curve = seasons._basis(np.arange(46), name, initial)
        train = np.stack((0.25 + 2 * curve, np.ones(46)))[:, :, None]
        a, b, _, _ = views.transform('sequence', name, settings, train, y[:2], train[:1], 2)
        np.testing.assert_allclose(a, train, atol=1e-12)
        np.testing.assert_allclose(b, train[:1], atol=1e-12)
        bad = dict(settings, max_nfev=1)
        with pytest.raises(ValueError, match='failed'):
            seasons.smooth(samples()[0][..., 0], name, bad)
        a, b, _, info = vector(name, bad, samples())
        assert info['training']['failed'] and np.isfinite(a).all() and np.isfinite(b).all()
        season = dict(smoother=name, smoothing=bad, periodic=False, level=.3)
        a, b, _, info = vector('phenology_multiple',
                               dict(season, seasonality=.1, order='chronological'), samples())
        assert info['undefined']['train'] and not a[:, [13, 27]].any()
    for name, settings in views.candidates('sequence'):
        a, b, _, _ = views.transform('sequence', name, settings, *samples(), 2)
        assert a.shape[1:] == b.shape[1:] == (46, views.channels(name))
        np.testing.assert_allclose(a[2], b[0], atol=1e-12)


@pytest.mark.parametrize('length', [46, 138])
def test_whittaker_proposals_preserve_trends_and_trace(length):
    t = np.arange(length, dtype=float)
    trends = np.stack((t, 3 - 0.25 * t, np.full_like(t, 0.1)))
    smoothed = seasons.smooth(trends, 'whittaker', {'lambda': 10**15})
    np.testing.assert_array_equal(smoothed, trends)
    identity = np.eye(length)
    d = np.diff(identity, n=2, axis=0)
    # Verify the solve independently in the singular-vector basis of D.
    _, singular, vt = np.linalg.svd(d, full_matrices=False)
    for penalty in (0.125, *(10**i for i in range(16))):
        actual = seasons.smooth(identity, 'whittaker', {'lambda': penalty})
        weights = penalty * singular**2
        expected = identity - (vt.T * (weights / (1 + weights))) @ vt
        trace = 2 + np.sum(1 / (1 + weights))
        print(f'Whittaker length {length}, lambda {penalty}, '
              f'trace {actual.trace():.12g}, singular values {trace:.12g}')
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
        np.testing.assert_allclose(actual.trace(), trace, rtol=0, atol=1e-8)


def test_crossings_fractions_boundaries_and_season_mask():
    curve = np.r_[np.arange(5), np.arange(3, 0, -1)]
    np.testing.assert_allclose(seasons._single(curve, False, 0.5),
                               [2, 5.5, 3.5, 0.5, 3.9, 4, 3.5, 1, 1, 10.875, 9.125, 2, 2.5])
    for data in (np.ones(46), np.arange(46), np.arange(46)[::-1]):
        assert np.isnan(seasons._single(data, False, 0.3)[2])
    boundary = np.cos(np.arange(46) * 2 * np.pi / 46)
    assert np.isnan(seasons._single(boundary, False, 0.5)[0])
    assert seasons._single(boundary, True, 0.5)[0] < 0
    x = np.stack((np.ones(46), boundary, -np.cos(np.arange(46) * 4 * np.pi / 46)))[:, :, None]
    data = x, np.arange(3), x[:1]
    for name, settings in views.candidates('vector'):
        if name.startswith('phenology'):
            a, b, names, info = vector(name, settings, data)
            assert len(names) == 13 and a.shape == (3, 13)
            np.testing.assert_array_equal(a[:1], b)
            if name == 'phenology':
                assert info['undefined']['heldout']['duration'] == 1
                assert info['undefined_mask_hex_little_endian']['heldout']['duration'] == '01'
    settings = dict(smoother='savgol', smoothing={'window': 11}, periodic=True, level=0.5,
                    seasonality=0.5, order='chronological')
    a, _, names, _ = vector('phenology_multiple', settings, data)
    assert len(names) == 28
    np.testing.assert_array_equal(a[:, [13, 27]], [[0, 0], [1, 0], [1, 1]])
    angle = np.arange(46) * 2 * np.pi / 46
    asymmetric = (-np.cos(2 * angle) - 0.45 * np.sin(angle))[None, :, None]
    data = asymmetric, np.array([0]), asymmetric.copy()
    chronological = vector('phenology_multiple', settings, data)[0]
    by_size = vector('phenology_multiple', dict(settings, order='amplitude'), data)[0]
    assert chronological[0, 0] < chronological[0, 14]
    assert by_size[0, 6] > by_size[0, 20]
    np.testing.assert_array_equal(chronological[:, :14], by_size[:, 14:])


def test_distance_class_order_ties_and_absent_classes():
    y = np.repeat(np.arange(24), 2)
    x = np.broadcast_to(np.arange(48)[:, None, None], (48, 46, 1)).astype(float)
    for name in ('ed_training', 'dtw_training'):
        a, b, names, _ = vector(name, {}, (x, y, x[[4]]))
        np.testing.assert_allclose(a[[4]], b)
        assert len(names) == 48
    for name in ('ed_medoid', 'dtw_medoid', 'dtw_barycenter'):
        s = dict(inner_folds=2, inner_seed=8)
        if name == 'dtw_barycenter':
            s.update(init_barycenter='mean', max_iters=2, tol=0.0)
        a, b, names, info = vector(name, s, (x, y, x[[4]]))
        assert len(names) == 24
        # Exactly one other training sample represents the class in each inner fold.
        assert (np.diag(a[::2]) > 0).all()
        if name.endswith('medoid'):
            assert b[0, 2] == 0
            np.testing.assert_array_equal(info['heldout_medoid_indices'], np.arange(0, 48, 2))
            for fold, positions in enumerate(info['inner_medoid_indices']):
                assert all(info['inner_fold_by_training_sample'][i] != fold for i in positions)
            with pytest.raises(ValueError, match='24 classes'):
                vector(name, s, (x[:-2], y[:-2], x[:1]))


def test_prototypes_grouped_and_heldout_invariance():
    x, _, z = samples(240)
    groups = np.repeat(np.arange(120), 2)
    y = groups % 24
    settings = dict(inner_folds=5, inner_seed=8)
    def fit(test):
        return views.transform('vector', 'ed_medoid', settings, x, y, test, 14, groups=groups)
    a, b, names, info = fit(z)
    z[1] = -1000
    aa, bb, ids, more = fit(z)
    assert info == more and names == ids
    np.testing.assert_array_equal(a, aa)
    np.testing.assert_array_equal(b[0], bb[0])
    fold = info['inner_fold_by_training_sample']
    assert fold[::2] == fold[1::2]


def test_memory_guards():
    data = samples()
    for name in ('ed_training', 'dtw_training', 'multirocket', 'raw'):
        s = dict(views.candidates('vector'))[name]
        with pytest.raises(MemoryError, match=name):
            views.transform('vector', name, s, *data, 1, max_feature_matrix_gb=1e-10)


def test_tsf_signatures_and_quant_match_existing_functions():
    from experiments.papers.crop_models import _reference
    from types import SimpleNamespace
    train, y, test = samples()
    f41 = _reference()
    expected_width = {4: [513, 286, 163, 120], 6: [793, 491, 368, 325],
                      8: [793, 491, 368, 325]}
    for name, s in views.candidates('vector'):
        if name not in ('tsf_set', 'signatures', 'quant'):
            continue
        a, b, names, _ = vector(name, s, (train, y, test))
        if name == 'quant':
            position = [2, 4, 8, 16].index(s['quantile_divisor'])
            assert len(names) == expected_width[s['interval_depth']][position]
        if name == 'quant' and s != dict(interval_depth=6, quantile_divisor=4):
            assert len(names) == a.shape[1] == b.shape[1]
            np.testing.assert_allclose(a[[2, 1]], b, rtol=1e-6, atol=1e-6)
            continue
        fit, predict, _ = f41.make_transform(name, {}, SimpleNamespace())
        np.testing.assert_allclose(a, fit(train.transpose(0, 2, 1), y), atol=1e-12)
        np.testing.assert_allclose(b, predict(test.transpose(0, 2, 1)), atol=1e-12)
        assert len(names) == a.shape[1] and a.shape[1] == b.shape[1]


def test_impute_with_training_values_including_all_missing_feature():
    a = np.array([[np.nan, 1], [np.nan, 5], [np.nan, np.nan]])
    b = np.array([[np.nan, np.nan], [np.nan, np.inf], [np.nan, -np.inf], [np.nan, -1000]])
    evidence = {}
    x, z = views._replace_undefined(a, b, ['empty', 'x'], 'tsfresh', evidence)
    np.testing.assert_array_equal(x, [[0, 1], [0, 5], [0, 3]])
    np.testing.assert_array_equal(z, [[0, 3], [0, 5], [0, 1], [0, -1000]])
    assert evidence['undefined']['heldout'] == {'empty': 4, 'x': 3}
    _, z = views._replace_undefined(a, b, ['empty', 'x'], 'training_median', evidence)
    np.testing.assert_array_equal(z, [[0, 3], [0, 3], [0, 3], [0, -1000]])
    _, z = views._replace_undefined(a, b, ['empty', 'x'], 'nan', evidence)
    np.testing.assert_array_equal(np.isnan(z), ~np.isfinite(b))


@pytest.mark.parametrize('name,settings', [(n, s) for n, s in views.candidates('vector')
                                          if n.startswith('tsfresh')])
def test_tsfresh_heldout_independence(name, settings):
    from test_papers_crop_signals import standalone
    x, y, z = samples(32)
    z[0] = 1
    a, b, names, info = vector(name, settings, (x, y, z))
    standalone(False, a, y, b, names)
    changed = z.copy()
    changed[1] = 1e4
    aa, bb, ids, evidence = vector(name, settings, (x, y, changed))
    assert names == ids and len(names) > 0
    assert info['undefined_policy'] == settings.get('undefined', 'tsfresh')
    assert info['undefined']['train'] == evidence['undefined']['train']
    np.testing.assert_allclose(a, aa)
    np.testing.assert_allclose(b[:1], bb[:1])


def test_catch22_and_patch_positions():
    from test_papers_crop_signals import standalone
    data = samples()
    for name, s in views.candidates('vector'):
        if name.startswith('catch'):
            a, b, names, _ = vector(name, s, data)
            assert len(names) == (24 if name == 'catch24' else 22)
            if s['undefined'] == 'training_median':
                standalone(False, a, data[1], b, names)
            np.testing.assert_allclose(a[[2, 1]], b, equal_nan=True)
    settings = {'boundaries': [0, 6, 12, 18, 24, 30, 36, 41, 46], 'ddof': 0, 'pycatch22': '0.4.5'}
    if version('pycatch22') != '0.4.5':
        with pytest.raises(ValueError, match='0.4.5'):
            vector('catch22_plus', settings, data)
    else:
        a, b, names, _ = vector('catch22_plus', settings, data)
        standalone(False, a, data[1], b, names)
        assert len(names) == 38
        np.testing.assert_allclose(a[:, -2], data[0][:, 41:, 0].mean(1))
        np.testing.assert_allclose(a[[2, 1]], b)


@pytest.mark.parametrize('name,settings', [(n, s) for n, s in views.candidates('vector')
                                          if s.get('n_estimators') == 200])
def test_interval_forest_before_tree_fit(name, settings):
    from test_papers_crop_signals import standalone
    from experiments.papers.crop_intervals import _forest
    x, y, z = samples()
    widths = []
    a, b, names = _forest(name, dict(settings, n_estimators=2), x.transpose(0, 2, 1), y,
                          z.transpose(0, 2, 1), 14, widths.append)
    assert len(widths) == 2 and widths[0] < widths[1] == a.shape[1]
    standalone(False, a, y, b, names)
    assert a.shape[1] == len(names) == len(set(names))
    assert all('_ch0_' in n for n in names)
    assert any('member1_' in n for n in names)
    assert any('periodogram' in n for n in names) == (name == 'drcif')
    np.testing.assert_allclose(a[[2, 1]], b)


@pytest.mark.parametrize('name', ['random_intervals', 'supervised_intervals', 'rstsf',
                                  'rocket', 'minirocket', 'multirocket', 'hydra',
                                  'multirocket_hydra', 'shapelets', 'rdst'])
def test_aeon_transforms(name):
    from test_papers_crop_signals import standalone
    train, y, test = samples()
    settings = dict(views.candidates('vector'))[name]
    a, b, names, _ = vector(name, settings, (train, y, test))
    standalone(False, a, y, b, names)
    assert len(names) == a.shape[1] == b.shape[1]
    fixed_width = {'rocket': 20000, 'minirocket': 9996, 'multirocket': 99456,
                   'hydra': 3072, 'multirocket_hydra': 52800}
    if name in fixed_width:
        assert len(names) == fixed_width[name]
    np.testing.assert_allclose(a[[2, 1]], b, rtol=1e-5, atol=1e-5)
    if name == 'rstsf':
        repeat, _, repeat_names, _ = vector(name, settings, (train, y, test))
        assert names == repeat_names
    test[1] = -test[1, ::-1]
    aa, bb, ids, _ = vector(name, settings, (train, y, test))
    assert ids == names
    if name == 'rstsf':
        # Require identical selected intervals and discrete counts. Repeated floating
        # point transforms on this Mac differed by up to 7.11e-15.
        for source in ('raw', 'diff1', 'periodogram', 'ar'):
            mask = np.array([f'__{source}_' in n for n in names])
            assert mask.any()
            for label, result in (('same inputs', repeat), ('changed held-out sample', aa)):
                delta = np.abs(a[:, mask] - result[:, mask])
                print(f'R-STSF {source} {label} {np.count_nonzero(delta)}/{delta.size} changed, '
                      f'maximum absolute difference {delta.max():.12g}')
        exact = [i for i, n in enumerate(names)
                 if '__raw_' in n or '__diff1_' in n or '_count_' in n]
        for x, z in ((a, repeat), (a, aa), (b[:1], bb[:1])):
            np.testing.assert_array_equal(x[:, exact], z[:, exact])
            np.testing.assert_allclose(x, z, rtol=0, atol=1e-12)
    else:
        np.testing.assert_array_equal(a, aa)
        np.testing.assert_array_equal(b[0], bb[0])
    if name == 'rdst':
        assert a.shape[1] % 3 == 0


def test_rstsf_training_precedes_prediction_and_matches_aeon(monkeypatch):
    from aeon.classification.interval_based import RSTSF
    from aeon.transformations.collection.interval_based import SupervisedIntervals
    train, y, test = samples()
    calls = []
    fit, predict = SupervisedIntervals.fit_transform, SupervisedIntervals.transform

    def fitting(self, x, labels):
        calls.append(('fit', len(x), x.shape[-1]))
        return fit(self, x, labels)

    def predicting(self, x):
        calls.append(('predict', len(x), x.shape[-1]))
        return predict(self, x)

    settings = dict(views.candidates('vector'))['rstsf']
    with monkeypatch.context() as patch:
        patch.setattr(SupervisedIntervals, 'fit_transform', fitting)
        patch.setattr(SupervisedIntervals, 'transform', predicting)
        a, b, names, _ = vector('rstsf', settings, (train, y, test))
    assert calls == [(op, len(data), length)
                     for op, data in (('fit', train), ('predict', test))
                     for length in (46, 45, 32, 9)]

    x, z = train.transpose(0, 2, 1), test.transpose(0, 2, 1)
    source = RSTSF(n_estimators=2, n_intervals=50, min_interval_length=3,
                   random_state=14, n_jobs=1).fit(x, y)
    expected = []
    for key, selector in zip(('raw', 'diff1', 'periodogram', 'ar'), source._transformers,
                             strict=True):
        # Restore every interval before the fitted trees' feature selection.
        selector.set_features_to_transform([True] * len(selector.intervals_))
        for i, (start, stop, channel, stat) in enumerate(selector.intervals_):
            expected.append(f'rstsf__ch0__{key}_{i}_ch{channel}_{start}_{stop}_'
                            + stat.__name__.removeprefix('row_'))
    assert names == expected
    np.testing.assert_allclose(a, source._predict_transform(x), rtol=0, atol=1e-12)
    np.testing.assert_allclose(b, source._predict_transform(z), rtol=0, atol=1e-12)


def test_multirocket_requests_and_combined_width():
    candidates = [s for name, s in views.candidates('vector') if name == 'multirocket']
    assert [s['n_kernels'] for s in candidates] == [1250, 2500, 6250, 12500]
    assert dict(views.candidates('vector'))['multirocket_hydra']['multirocket'] == candidates[2]
    for s in candidates:
        a, b, names, _ = vector('multirocket', s, samples())
        assert len(names) == (s['n_kernels'] // 84) * 84 * 8
        np.testing.assert_allclose(a[[2, 1]], b)


def test_words_training_vocabulary_unknowns_and_zero_prefix():
    from experiments.papers.crop_words import _bigrams, _bigram_name, _counts
    raw = np.array([[0, 1, 5], [0, 3, 5]])
    pairs = _bigrams(raw, 2, 4)
    assert _bigram_name(pairs[0, 0], 4) == 'bigram0_5'
    a, b, words = _counts(raw, np.array([[9, 4, 1], [0, 0, 0]]))
    np.testing.assert_array_equal(words, [0, 1, 3, 5])
    np.testing.assert_array_equal(a.toarray(), [[1, 1, 0, 1], [1, 0, 1, 1]])
    np.testing.assert_array_equal(b.toarray(), [[0, 1, 0, 0], [3, 0, 0, 0]])
    with pytest.raises(ValueError, match='two distinct classes'):
        x, y, z = samples()
        vector('tde', dict(views.candidates('vector'))['tde'], (x[:2], y[:2], z))


@pytest.mark.parametrize('name', sorted(views.WORDS))
def test_words_histograms_before_classification(name):
    from scipy.sparse import isspmatrix_csr
    from experiments.papers import crop_fit, crop_models
    train, y, test = samples(24)
    settings = dict(views.candidates('vector'))[name]
    a, b, names, _ = vector(name, settings, (train, y, test))
    assert all(isspmatrix_csr(x) and x.nnz for x in (a, b))
    assert (a[[2, 1]] != b).nnz == 0
    assert all('__ch0__member' in s for s in names)
    models = dict(crop_models.candidates('vector'))
    codes, info = crop_models.predict('lightgbm', models['lightgbm'], a, y, b, 42)
    crop_fit._check_proba(info['probabilities'], codes, info)
    assert codes.shape == (2,) and set(codes) <= set(y)
    print(name, 'LightGBM', a.shape, a.dtype, info['fit_seconds'], info['predict_seconds'])
    test[1] = -test[1, ::-1]
    aa, bb, ids, _ = vector(name, settings, (train, y, test))
    assert ids == names
    assert (a != aa).nnz == 0 and (b[:1] != bb[:1]).nnz == 0
    if name in ('weasel', 'muse'):
        assert all(int(n.split('_w')[1].split('_')[0]) % 2 == 0 for n in names)
    if name in ('weasel2', 'weasel2_shared'):
        assert any('_diff1_' in s for s in names)
        assert any('_raw_' in s for s in names)


def test_words_shared_limit_uses_training_only():
    from scipy.sparse import csr_matrix
    from experiments.papers.crop_words import _shared_limit
    a = csr_matrix([[1, 2, 0], [1, 2, 0], [0, 2, 1], [0, 2, 1]])
    b = csr_matrix([[3, 100, 1]])
    x, z, names = _shared_limit(a, b, list('abc'), [0, 0, 1, 1], 2)
    assert names == ['a', 'c']
    np.testing.assert_array_equal(z.toarray(), [[3, 1]])
    np.testing.assert_array_equal(x.toarray(), a[:, [0, 2]].toarray())
