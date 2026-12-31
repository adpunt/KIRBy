"""Verify aligned Crop features with shortened, isolated network fits."""
import os
import numpy as np
import pytest

from test_papers_crop_additions import start, build
from test_papers_crop_signals import standalone
from experiments.papers import crop_activations as features, crop_data, crop_views, crop_additions


def test_correspondence_and_components():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(9, 46, 64))
    perm = rng.permutation(64)
    order, sign, info = features.match(x, x[..., perm])
    np.testing.assert_array_equal(x, x[..., perm][..., order]*sign)
    np.testing.assert_allclose(info['correlation'], 1)
    y = x[..., perm]*rng.choice([-1, 1], 64)
    order, sign, _ = features.match(x, y, signed=True)
    np.testing.assert_array_equal(x, y[..., order]*sign)
    mean, axes = features._axes([x[:2], x[2:]], 2)
    flat = x.reshape(-1, 64)
    np.testing.assert_allclose(mean, flat.mean(0))
    _, _, vh = np.linalg.svd(flat-mean, full_matrices=False)
    np.testing.assert_allclose(abs(vh[:2] @ axes), np.eye(2), atol=1e-10)
    for k in (1, 2, 3, 64):
        assert crop_views.channels(f'tempcnn_pca_{k}') == k
    with pytest.raises(ValueError):
        crop_views.channels('tempcnn_pca_65')
    name = 'fcn_features'
    s = features.settings(name, 'dl_fcn', inner_folds=2, inner_seed=1)
    crop_views.validate('sequence', name, s)
    for bad in [dict(s, alignment='none'), dict(s, network='dl_resnet'), dict(s, inner_seed=-1)]:
        with pytest.raises(ValueError):
            crop_views.validate('sequence', name, bad)


@pytest.fixture(scope='module')
def pixels():
    from types import SimpleNamespace
    data = crop_data.load()
    # Preserve real pixel values, order the held-out samples separately, repeat a training group.
    train = []
    for label in range(24):
        ids = np.flatnonzero((data.y == label) & data.train)
        _, indices = np.unique(data.groups[ids], return_index=True)
        train.extend(ids[indices[:10]])
    all_ids = np.r_[train, train[0], 7200, 7301, 7530]
    data = SimpleNamespace(**{k: getattr(data, k)[all_ids] for k in ('X', 'X_source', 'y', 'groups')},
                           digest=data.digest)
    tr, te = np.arange(len(train)+1), np.arange(len(train)+1, len(all_ids))
    import tensorflow as tf
    eager = tf.config.functions_run_eagerly()
    try:
        if os.getenv('KIRBY_CROP_TEST_EAGER'):
            tf.config.run_functions_eagerly(True)
        yield data, tr, te
    finally:
        tf.config.run_functions_eagerly(eager)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_NETWORKS'), reason='Explicit short network check')
@pytest.mark.parametrize('name,network', [
    ('tempcnn_features', 'tempcnn'), ('tempcnn_pca_1', 'tempcnn'), ('tempcnn_pca_2', 'tempcnn'),
    ('fcn_features', 'dl_fcn'), ('resnet_features', 'dl_resnet'),
    ('class_maps', 'dl_fcn'), ('class_maps', 'dl_resnet'), ('class_maps', 'keras_inception'),
    ('class_maps', 'keras_inceptiontime')])
def test_supervised_trajectories(name, network, pixels):
    data, tr, te = pixels
    s = features.settings(name, network, inner_folds=2, inner_seed=11)
    s['training']['epochs'] = 1
    a, b, view = build(data, start(name, s), tr, te)
    width = crop_views.channels(name)
    assert a.shape == (len(tr), 46, width) and b.shape == (len(te), 46, width)
    folds = view.info['inner_fold_by_training_sample']
    assert folds[0] == folds[-1] and set(folds) == {0, 1}
    assert len(view.info['heldout_fit']) == s['training'].get('members', 1)
    for records in [*view.info['training_fits'], view.info['heldout_fit']]:
        for record in records:
            assert record['selected_epoch'] == 1
            if name == 'class_maps':
                assert record['class_order'] == list(range(1, 25))
            else:
                key = 'components' if width <= 2 else 'filters'
                assert sorted(record[key]['indices']) == list(range(width))
                assert np.isfinite(record[key]['correlation']).all()
    standalone(True, a, data.y[tr], b, view.names)
    if width <= 2:
        from experiments.papers.crop_fit import input_digests
        extra = crop_additions.request(start(), name, s, budget=width)
        aa, bb, both = build(data, extra, tr, te)
        assert both.names[1:] == view.names
        # The saved pair reader checks the bytes of the standalone view.
        # Numerical closeness would let an unrepeatable learned view pass here.
        check = input_digests(a, b)
        assert input_digests(aa[..., 1:], bb[..., 1:]) == check
        for split in ('training', 'heldout'):
            assert both.info['augmentation'][split]['added'] == check[split]
        standalone(True, aa, data.y[tr], bb, both.names)
