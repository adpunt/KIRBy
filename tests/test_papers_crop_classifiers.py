"""Short prediction checks. The full classifier settings remain in the inventory."""
from copy import deepcopy
import os

import numpy as np
import pytest

from test_papers_crop_models import check_codes
from test_papers_crop_sweep import request, DIRECT, VECTOR
from experiments.papers import crop_classifiers as classifiers, crop_additions, crop_sweep


def settings(name):
    if name == 'nearest_barycenter':
        return dict(init_barycenter='mean', max_iters=2, tol=0.)
    if name == 'nearest_position_weighted':
        return dict(steepness_per_image=.7, midpoint_images=2)
    return deepcopy(dict(classifiers.candidates('sequence'))[name])


def samples(classes, n):
    rng = np.random.default_rng(318)
    y = np.tile(np.arange(classes), n)
    pattern = np.sin(np.arange(1, classes+1)[:, None, None] * np.arange(46)[:, None] * .12)
    x = pattern[y] + rng.normal(scale=.1, size=(len(y), 46, 2))
    z = pattern[:3] + rng.normal(scale=.1, size=(min(3, classes), 46, 2))
    return x, y, z


def test_model_contract():
    assert not list(classifiers.candidates('vector'))
    for name in classifiers.MODELS:
        proposed = settings(name)
        start = request(name, proposed, split='individual')
        assert not crop_sweep.specification(DIRECT, start)['comparison']['source_only']
        with pytest.raises(ValueError):
            crop_sweep.specification(VECTOR, start)
        with pytest.raises(ValueError):
            classifiers.validate('sequence', name, dict(proposed, unused='value'))
        augmented = crop_additions.request(start, 'diff2', dict(boundary=0), budget=2)
        if name in classifiers._SINGLE:
            with pytest.raises(ValueError, match='one Crop trajectory'):
                crop_sweep.specification(DIRECT, augmented)
        else:
            assert crop_sweep.specification(DIRECT, augmented)['comparison']['augmentation']
        if name in classifiers._AEON:
            obj = classifiers._estimator(name, proposed, 42)
            assert type(obj).__name__ == proposed['classifier']
            assert all(obj.get_params()[k] == v for k, v in proposed['parameters'].items())


def test_class_templates():
    x, y, z = samples(24, 2)
    for name in sorted(classifiers._TEMPLATES):
        variants = [s for n, s in classifiers.candidates('sequence') if n == name] or [settings(name)]
        for variant in variants:
            p, info = classifiers.predict(name, variant, x, y, z, 2)
            check_codes(p, info, len(z))
            assert info['fitted_classes'] == list(range(24))
            if name == 'nearest_medoid':
                assert len(info['medoid_indices']) == 24
            if name == 'nearest_average' and variant['distance'] == 'euclidean':
                means = np.stack([x[y == i].mean(0) for i in range(24)])
                expected = ((z[:, None]-means)**2).sum((2, 3)).argmin(1)
                np.testing.assert_array_equal(p, expected)
    s = settings('nearest_position_weighted')
    seq = np.zeros((1, 2, 46))
    cost = classifiers._position_distances(seq, seq, s)
    np.testing.assert_allclose(cost, 46/(1+np.exp(.7*2)))


def _short(obj, name):
    from aeon.classification.sklearn import RotationForestClassifier
    from sklearn.ensemble import ExtraTreesClassifier
    limits = dict(n_estimators=2, n_groups=4, n_trees=2, n_parameter_samples=5, max_ensemble_size=3,
                  randomly_selected_params=2, n_shapelet_samples=24, max_shapelets=20)
    if name in ('rocket_classifier', 'minirocket_classifier', 'arsenal'):
        limits['n_kernels'] = 168
    options = {k: v for k, v in limits.items() if k in obj.get_params()}
    if name == 'stc':
        options['estimator'] = RotationForestClassifier(n_estimators=2)
    if name == 'rist':
        options.update(n_shapelets=4, n_intervals=2, estimator=ExtraTreesClassifier(n_estimators=2))
    if name == 'elastic_ensemble':
        options.update(proportion_of_param_options=.01)
    if name.startswith('hivecote'):
        options = type(obj)._get_test_params()
        if isinstance(options, list):
            options = options[0]
    return obj.set_params(**options)


@pytest.mark.parametrize('name', sorted(classifiers._AEON))
def test_aeon_prediction(name, monkeypatch):
    x, y, z = samples(3, 12)
    if name in classifiers._SINGLE:
        x, z = x[..., :1], z[..., :1]
    else:
        x, z = x[..., ::-1], z[..., ::-1]
    make = classifiers._estimator
    monkeypatch.setattr(classifiers, '_estimator', lambda key, s, seed: _short(make(key, s, seed), key))
    p, info = classifiers.predict(name, settings(name), x, y, z, 19)
    check_codes(p, info, len(z))
    assert info['fitted_classes'] == [0, 1, 2] and info['estimator'] == settings(name)['classifier']


@pytest.mark.parametrize('name', sorted(classifiers._STATS))
def test_statistic_replacements(name):
    x, y, z = samples(2, 32)
    x += y[:, None, None]*10.
    z[0] = 0.
    s = dict(settings(name), n_estimators=2)
    a, b, info = classifiers._summaries(name, s, x, y, z)
    c, d, _ = classifiers._summaries(name, s, x, y, z[:1])
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b[:1], d)
    assert len(info['features']) == a.shape[1]
    if name != 'catch22_forest':
        assert info['replacement']['0']['undefined']['heldout']
    p, result = classifiers.predict(name, s, x, y, z, 12)
    check_codes(p, result, len(z))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_BAKEOFF_PYTHON'), reason='Needs the release interpreter')
@pytest.mark.parametrize('name', sorted(classifiers._RELEASE))
def test_release_prediction(name):
    x, y, z = samples(24, 3)
    if name in classifiers._SINGLE:
        x, z = x[..., :1], z[..., :1]
    p, info = classifiers.predict(name, settings(name), x, y, z, 42)
    check_codes(p, info, len(z))
    assert info['input'] == 'supplied_trajectories'
    assert info['seed'] == 42 and 'resample' not in info
