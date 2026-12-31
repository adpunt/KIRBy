"""Supervised Crop trajectories. Every training prediction comes from another fold."""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import crop_networks, crop_signals


ALIGNMENT = 'fixed_probe_correlation_v1'
NETWORKS = {
    'tempcnn_features': ('tempcnn',), 'fcn_features': ('dl_fcn',),
    'resnet_features': ('dl_resnet',),
    'class_maps': ('dl_fcn', 'dl_resnet', 'keras_inception', 'keras_inceptiontime'),
}


def settings(name, network, *, inner_folds, inner_seed):
    from copy import deepcopy
    return dict(network=network, training=deepcopy(crop_networks.SETTINGS[network]),
                inner_folds=inner_folds, inner_seed=inner_seed,
                alignment='class_order' if name == 'class_maps' else ALIGNMENT)


def validate(name, s):
    allowed = ('tempcnn',) if crop_signals.components(name) else NETWORKS[name]
    if (s['network'] not in allowed or type(s['inner_folds']) is not int or s['inner_folds'] < 2
            or type(s['inner_seed']) is not int or not 0 <= s['inner_seed'] < 2**32):
        raise ValueError('Specify the Crop network, inner folds and split seed')
    expected = settings(name, s['network'], inner_folds=s['inner_folds'], inner_seed=s['inner_seed'])
    training = s['training']
    if (not isinstance(training, dict) or type(training.get('epochs')) is not int
            or training['epochs'] < 1):
        raise ValueError('Supply a positive training duration')
    expected['training']['epochs'] = training['epochs']
    if json.dumps(s, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('Check Crop training parameters and filter alignment')


def probes():
    """No archive sample or label contributes to filter correspondence."""
    eye = np.eye(46)
    t = np.linspace(-1., 1., 46)
    waves = np.pi*np.arange(1, 23)[:, None]*t
    return np.vstack((eye, -eye, t, -t, np.cos(waves), np.sin(waves))).astype('f')[..., None]


def match(reference, learned, *, signed=False):
    """Find a one-to-one mapping of responses to identical synthetic inputs."""
    def standardized(values):
        flat = np.asarray(values, dtype=float).reshape(-1, values.shape[-1])
        flat = flat - flat.mean(axis=0)
        norm = np.linalg.norm(flat, axis=0)
        return np.divide(flat, norm, out=np.zeros_like(flat), where=norm > 0)
    if reference.shape != learned.shape:
        raise ValueError('Inconsistent Crop filter responses')
    scores = standardized(reference).T @ standardized(learned)
    target, source = linear_sum_assignment(abs(scores) if signed else scores, maximize=True)
    correlations = scores[target, source]
    sign = np.where(correlations < 0, -1, 1) if signed else np.ones(len(source), int)
    return source, sign, dict(indices=source.tolist(), sign=sign.tolist(),
                              correlation=correlations.tolist())


def _axes(batches, count):
    """Leading covariance eigenvectors without a copy of the whole training matrix."""
    total = 0
    sums = np.zeros(64)
    cross = np.zeros((64, 64))
    for values in batches:
        part = np.asarray(values, dtype=float).reshape(-1, 64)
        sums += part.sum(0)
        cross += part.T @ part
        total += len(part)
    mean = sums/total
    _, v = np.linalg.eigh(cross/total - np.outer(mean, mean))
    return mean, v[:, ::-1][:, :count]


class _Extract:
    def __init__(self, name, train):
        self.name, self.train = name, train
        self.info = {}

    def before_training(self, model):
        from tensorflow import keras
        layer_type = (keras.layers.Flatten if self.name.startswith('tempcnn')
                      else keras.layers.GlobalAveragePooling1D)
        reducing, = [layer for layer in model.layers if isinstance(layer, layer_type)]
        self.features = keras.Model(model.input, reducing.input)
        if self.features.output_shape[1] != 46:
            raise ValueError('This CNN does not preserve all Crop positions')
        if self.name != 'class_maps':
            self.reference = self.features(probes(), training=False).numpy()

    def _batches(self, values):
        for first in range(0, len(values), 128):
            yield self.features(values[first:first+128], training=False).numpy()

    def after_training(self, model, query):
        if self.name == 'class_maps':
            weight, bias = model.layers[-1].get_weights()
            maps = np.concatenate([a @ weight for a in self._batches(query)])
            # The time average plus the intercept must give the same logits.
            from scipy.special import softmax
            check = softmax(maps[:1].mean(axis=1) + bias, axis=1)
            np.testing.assert_allclose(check, model(query[:1], training=False).numpy(), atol=2e-5)
            self.info['class_order'] = list(range(1, 25))
            return maps
        current = self.features(probes(), training=False).numpy()
        order, _, self.info['filters'] = match(self.reference, current)
        count = crop_signals.components(self.name)
        if not count:
            return np.concatenate([a[..., order] for a in self._batches(query)])
        mean, axes = _axes((a[..., order] for a in self._batches(self.train)), count)
        ref_mean, ref_axes = _axes([self.reference], count)
        positions, sign, self.info['components'] = match(
            (self.reference-ref_mean) @ ref_axes, (current[..., order]-mean) @ axes, signed=True)
        projection = axes[:, positions] * sign
        return np.concatenate([((a[..., order]-mean) @ projection).astype('f')
                               for a in self._batches(query)])


def transform(name, s, x, y, z, seed, groups, info):
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    validate(name, s)
    training = s['training']
    count = crop_signals.width(name)
    if training['revision'] == crop_networks.DL_REVISION:
        x, z = (crop_networks.standardize_series(v, revision=training['revision']) for v in (x, z))
    x, z = x.astype('f', copy=False), z.astype('f', copy=False)
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != y.shape or len(np.unique(groups)) < s['inner_folds']:
            raise ValueError('Insufficient Crop groups for supervised features')
    splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
    cv = splitter(n_splits=s['inner_folds'], shuffle=True, random_state=s['inner_seed'])
    assignment = np.full(len(x), -1)
    out = np.empty((len(x), 46, count), dtype='f')
    info['alignment'] = s['alignment']
    info['training_fits'] = []

    def extract(indices, query):
        if not np.array_equal(np.unique(y[indices]), np.arange(24)):
            raise ValueError('Each Crop inner training fold needs all 24 classes')
        tr = x[indices]
        group = groups[indices] if groups is not None else None
        members = []
        result = np.zeros((len(query), 46, count), 'f')
        for member in range(training.get('members', 1)):
            current_seed = (seed + member) % 2**32
            extractor = _Extract(name, tr)
            features, record = crop_networks._keras(
                s['network'], training, tr, y[indices], query, current_seed, group,
                training['epochs'], extract=extractor)
            if features.shape != result.shape or not np.isfinite(features).all():
                raise ValueError('Incorrect Crop convolution width or missing positions')
            result += features
            members.append(dict(record, seed=current_seed, **extractor.info))
        return result/len(members), members

    for fold, (train, test) in enumerate(cv.split(x, y, groups)):
        if groups is not None and np.intersect1d(groups[train], groups[test]).size:
            raise ValueError('An identical Crop pixel crossed an inner fold')
        out[test], record = extract(train, x[test])
        info['training_fits'].append(record)
        assignment[test] = fold
    if np.any(assignment < 0):
        raise ValueError('Missing Crop out-of-fold activations')
    info['inner_fold_by_training_sample'] = assignment.tolist()
    heldout, info['heldout_fit'] = extract(np.arange(len(y)), z)
    devices = [record['devices'] for records in [*info['training_fits'], info['heldout_fit']]
               for record in records]
    info['device'] = 'cuda' if all(any('GPU:' in d for d in group) for group in devices) else 'cpu'
    label = 'class' if name == 'class_maps' else ('component' if crop_signals.components(name) else 'filter')
    return out, heldout, [f'{label}_{i+1}' for i in range(count)]
