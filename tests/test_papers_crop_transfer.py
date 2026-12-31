"""Crop comparison models on short, independent inputs containing all 24 classes."""
import json
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import crop_fit, crop_networks as net, crop_transfer as models


def sample():
    data = np.random.default_rng(717).normal(size=(51, 46, 3)).astype('float32')
    return data[:48], np.tile(np.arange(24), 2), data[[48, 49, 50, 48]]


def check(y, info):
    assert y.shape == (4,) and y.dtype.kind in 'iu' and 0 <= y.min() <= y.max() < 24
    assert y[0] == y[-1] and info['fit_seconds'] >= 0 and info['predict_seconds'] >= 0
    p = info.pop('probabilities', None)
    if p is not None:
        crop_fit._check_proba(p, y, info)
        np.testing.assert_allclose(p[0], p[-1], atol=1e-5, rtol=1e-5)
    json.dumps(info, allow_nan=False)


def check_devices(name, devices):
    print(name, 'fitted devices', sorted(set(devices)))
    assert devices
    if os.getenv('KIRBY_CROP_TEST_CUDA'):
        assert all('cuda' in d.lower() or 'gpu:' in d.lower() for d in devices), devices


def test_candidate_coverage():
    assert set(dict(models.candidates('vector'))) | set(dict(models.candidates('sequence'))) == models.MODELS
    for kind in ('sequence', 'vector'):
        for name, settings in models.candidates(kind):
            models.validate(kind, name, settings)
            with pytest.raises(ValueError):
                models.validate(kind, name, dict(settings, unknown=12))
    for name in ('breizh_lstm', 'breizh_starrnn'):
        with pytest.raises(ValueError, match='LayerNorm'):
            models.validate_width(name, 1)
    with pytest.raises(ValueError, match='zero filters'):
        models.validate_width('breizh_omniscalecnn', 320)
    for shape in ((10001, 1), (7200, 501)):
        with pytest.raises(ValueError, match='10,000'):
            models._tabular('tabpfn', {}, shape, 0)


def test_training_partition_and_normalization():
    a, y, b = sample()
    groups = np.tile(np.arange(24), 2)
    t, v = net.validation(y, .33, 123, groups)
    assert not set(groups[t]) & set(groups[v])
    assert np.array_equal(np.sort(np.r_[t, v]), np.arange(len(y)))
    np.testing.assert_array_equal(net.standardize_series(np.ones_like(b)), 0)
    np.testing.assert_array_equal(net.standardize_series(np.full(b.shape, 0.1)), 0)
    z = net.standardize_series(a)
    np.testing.assert_allclose(z.mean(1), 0, atol=1e-14)
    np.testing.assert_allclose(z.std(1), 1, atol=1e-14)
    slices = net._slices(a, 41)
    assert slices.shape == (48*6, 41, 3)
    for i in range(6):
        np.testing.assert_array_equal(slices[i::6], a[:, i:i+41])


def test_distance_training_exclusion_and_ties():
    a = np.array([0, 0, 1, 1], dtype='float64').reshape(4, 1, 1)
    y = np.array([4, 5, 6, 7])
    np.testing.assert_array_equal(models._nearest(a, y, a, 0), [4, 4, 6, 6])
    np.testing.assert_array_equal(models._nearest(a, y, a, 0, omit_self=True), [5, 4, 7, 6])
    omitted = models._nearest(a, y, a, 0, omit_self=True, groups=a.ravel())
    np.testing.assert_array_equal(omitted, [6, 6, 4, 4])


@pytest.mark.parametrize('s', [s for _, s in models.crop_difftw.candidates()])
def test_difftw(s):
    from experiments.papers import crop_difftw
    # Exercise both optimizers, both validation folds and the final neighbor
    # on a small grid. The published search is checked separately.
    assert s['lambdas_logspace'][-1] == 100 and s['bandwidth_linspace'][-1] == 10
    assert (s['iterations'], s['tuning_iterations'], s['random_features']) == (10, 20, 50)
    s = dict(s, lambdas_logspace=[-2, 3, 2], bandwidth_linspace=[1/30, 1/5, 2],
             iterations=2, tuning_iterations=2)
    a = np.repeat([0.2, 0.4, 0.6], 4)[:, None, None] * np.ones((1, 46, 1))
    y = np.repeat([5, 9, 12], 4)
    with pytest.raises(ValueError, match='four training'):
        crop_difftw._pairs(y[:-1], 0)
    z = a[[9, 1, 4, 9]]
    p, info = crop_difftw.predict(s, a, y, z, 11)
    check(p, info)
    check_devices('DiffTW', [info['device']])
    np.testing.assert_array_equal(p, [12, 5, 9, 12])
    np.testing.assert_array_equal(np.sort(np.ravel(info['training_indices'])), np.arange(12))
    assert p[0] == crop_difftw.predict(s, a, y, z[:1], 11, batch=3)[0][0]


@pytest.mark.parametrize('name', [*models._DISTANCES, 'twiesn'])
def test_distance_and_twiesn(name):
    a, y, b = sample()
    s = dict(models.candidates('sequence'))[name]
    for chosen in ([0], [0, 1, 2], [2, 0]):
        pred, info = models.predict(name, s, a[:, :, chosen], y, b[:, :, chosen], 19)
        check(pred, info)
        if name == 'knn1_dtw_cv':
            counts = info['training_correct_by_radius']
            assert set(counts) == set(range(47))
            assert info['radius'] == min(k for k in counts if counts[k] == max(counts.values()))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_NETWORKS'), reason='Explicit short network check')
@pytest.mark.parametrize('name', net.SETTINGS)
def test_network(name):
    a, y, b = sample()
    s = net.SETTINGS[name]
    if s['revision'] in (net.DL_REVISION, net.CF_REVISION):
        a, b = (net.standardize_series(x, revision=s['revision']) for x in (a, b))
    channels = [2, 0] if name in ('breizh_starrnn', 'breizh_lstm') else [0]
    pred, info = net.predict(name, s, a[:, :, channels], y, b[:, :, channels], 17,
                             np.tile(np.arange(24), 2), epochs=1)
    assert info['epochs_run'] == 1
    if 'members' in s:
        assert [m['seed'] for m in info['members']] == list(range(17, 17 + s['members']))
        assert all(m['selected_epoch'] == 1 for m in info['members'])
    check(pred, info)
    check_devices(name, [info['device']] if name in net._SOURCES
                  else info['device'] + info['prediction_devices'])
    print(name, round(info['fit_seconds'], 4), round(info['predict_seconds'], 4))
    for chosen in ([0], [0, 1, 2], [2, 0]):
        z = b[:, :, chosen]
        if name in net._SOURCES:
            import torch
            device = torch.device('cuda' if os.getenv('KIRBY_CROP_TEST_CUDA') else 'cpu')
            model = net._breizh_model(name, s, len(chosen), device).eval()
            if name == 'breizh_inception':
                assert 'inception_modules_list.0.convolutions.0.weight' in model.state_dict()
            def predict(x):
                with torch.no_grad():
                    return model(torch.tensor(x, device=device)).reshape(len(x), 24).cpu().numpy()
        else:
            if name == 'dl_tlenet':
                z = net._slices(z, 41)
            model = net._keras_model(name, s, z.shape[1:])
            def predict(x):
                return model(x, training=False).numpy()
        scores = predict(z)
        assert scores.shape == (len(z), 24) and np.isfinite(scores).all()
        np.testing.assert_allclose(predict(z[[2]])[0], scores[2], atol=1e-5, rtol=1e-5)
        if len(chosen) == 1 and name in ('breizh_lstm', 'breizh_starrnn'):
            np.testing.assert_allclose(scores[1], scores[0])


@pytest.mark.skipif(not os.environ.get('KIRBY_CROP_TEST_UCR'), reason='Needs original Keras releases')
@pytest.mark.parametrize('name,source,digest', [
    ('keras_inception', 'InceptionTime/classifiers/inception.py',
     'f6aa09c31b21fa49ee7e9ae6e9ed156e84344993a52cf904a918e61e7f83a190'),
    ('cf_h_inceptiontime', 'CF-4-TSC/classifiers/H_Inception.py',
     '5df2f46256e4f03d242844a3f06a055991dd7f02edf3a2e45ff4c7b784f98dcd'),
])
def test_inception_releases(name, source, digest, monkeypatch):
    """Compare the published networks with identical trainable weights on Crop."""
    import ast
    import tensorflow as tf
    from experiments.papers import crop_data

    path = Path(os.environ['KIRBY_CROP_SOURCES']) / source
    code = path.read_bytes()
    assert hashlib.sha256(code).hexdigest() == digest
    definition, = [n for n in ast.parse(code).body if isinstance(n, ast.ClassDef)]
    scope = dict(np=np, tf=tf, keras=tf.keras)
    # Build the original graph without the experiment driver or file callbacks.
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), scope)
    monkeypatch.setattr(tf.keras.callbacks, 'ModelCheckpoint', lambda *a, **kw: None)
    monkeypatch.setattr(tf.keras.layers, 'normalization', tf.keras.layers, raising=False)
    if name == 'keras_inception':
        clf = scope[definition.name]('', (46, 1), 24, build=False)
        original = clf.build_model((46, 1), 24)
    else:
        original = scope[definition.name]('', 46, 24).model
    model = net._keras_model(name, net.SETTINGS[name], (46, 1))
    assert original.count_params() == model.count_params()
    for target, value in zip(model.trainable_weights, original.trainable_weights, strict=True):
        target.assign(value)
    for a, b in zip(model.non_trainable_weights, original.non_trainable_weights, strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    x = crop_data.load().X_source[[0, 300, 7199, 7200, -1]]
    a, b = model(x, training=False).numpy(), original(x, training=False).numpy()
    print(name, 'parameters', model.count_params(), 'maximum difference', np.max(abs(a-b)))
    np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_TABULAR'), reason='Requires pinned libraries and weights')
@pytest.mark.parametrize('name', models._TABULAR)
@pytest.mark.parametrize('chosen', [[0], list(range(46)), [32, 0, 2]], ids=['one', 'all', 'reordered'])
def test_tabular(name, chosen, monkeypatch):
    if name == 'tabpfn':
        from tabpfn import TabPFNClassifier as Classifier
    else:
        from tabicl import TabICLClassifier as Classifier
    devices = []
    # ManyClassClassifier fits a new clone at prediction for each subproblem.
    predict_proba = Classifier.predict_proba
    def capture(self, *args, **kwargs):
        p = predict_proba(self, *args, **kwargs)
        if name == 'tabpfn':
            devices.extend(str(d) for d in self.devices_)
        else:
            devices.append(str(self.device_))
        return p
    monkeypatch.setattr(Classifier, 'predict_proba', capture)
    a, y, b = sample()
    seed = 42 if name == 'tabicl' else 0
    pred, info = models.predict(name, models._TABULAR[name],
                                a[:, chosen, 0], y, b[:, chosen, 0], seed)
    check(pred, info)
    check_devices(name, devices)
    reported = info['device'] if name == 'tabpfn' else [info['device']]
    assert set(reported) == set(devices)
    print(name, len(chosen), round(info['fit_seconds'], 4), round(info['predict_seconds'], 4))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_TABULAR'), reason='Requires pinned libraries and weights')
def test_tabular_missing_values():
    a, y, b = sample()
    a[1, 1, 0] = b[2, 0, 0] = np.nan
    assert models.accepts_nan('tabpfn') and not models.accepts_nan('tabicl')
    result = models.predict('tabpfn', models._TABULAR['tabpfn'], a[:, :3, 0], y, b[:, :3, 0], 0)
    check(*result)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_ROCKET'), reason='Explicit MultiRocket check')
@pytest.mark.parametrize('s', [s for n, s in models.candidates('sequence') if n == 'multirocket_ridge'])
def test_multirocket(s):
    a, y, b = sample()
    for chosen in ([0], [0, 1, 2], [2, 0]):
        pred, info = models.predict('multirocket_ridge', s, a[:, :, chosen], y, b[:, :, chosen], 10)
        check(pred, info)
        assert info['n_features'] == s['n_kernels'] // 84 * 84 * 8
        print(s['requested_features'], len(chosen), info)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_ROCKET'), reason='Requires original MultiRocket code')
@pytest.mark.parametrize('s', [s for n, s in models.candidates('sequence') if n == 'multirocket_source'])
def test_published_multirocket(s):
    a, y, b = sample()
    with pytest.raises(ValueError, match='one channel'):
        models._published_multirocket(s, a, y, b, 10)
    if s['classifier'] == 'logistic':
        s = dict(s, max_epochs=1)
    pred, info = models._published_multirocket(s, a[:, :, :1], y, b[:, :, :1], 10)
    check(pred, info)
    assert info['n_features'] == s['n_kernels'] // 84 * 84 * 8
    print(s['requested_features'], info)
