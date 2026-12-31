"""Check admission on training data, replay, identities and the exact input to the model."""
from copy import deepcopy
import os
from types import SimpleNamespace
import hashlib

import numpy as np
import pytest

from test_papers_crop_signals import BECK, CHANGES, STATE, QUANT, standalone
from test_papers_crop_sweep import DIRECT, VECTOR, request, settings_for
from experiments.papers import (crop_additions as additions, crop_data, crop_fit, crop_growth,
                                crop_models, crop_sweep, crop_views, model_sweep, sweep_pairs)


def start(name='raw', s=None):
    return request('quant', QUANT, name, s, split='individual')


def samples():
    y = np.arange(14)
    t = np.arange(46.)
    curve = crop_growth._evaluate(t, 'double_logistic', [.1, .6, *BECK['fit']['initial']])[0]
    x = np.tile(curve, (len(y), 1)) + np.random.default_rng(73).normal(0, .001, (len(y), 46))
    x[0] = .4
    x[3] = np.interp(t, [0, 2, 3, 4, 5, 6, 45], [.8, .8, .4, .6, .9, .2, .4])
    x[2] = np.linspace(.1, .9, 46)
    return SimpleNamespace(y=y, X=x[..., None].astype('f'), X_source=x[..., None], groups=y,
                           digest=crop_data.ARCHIVE_DIGEST)


def build(data, fit, tr, te):
    spec = crop_sweep.specification(DIRECT, fit)
    view = crop_fit.FoldView(spec, data, None)
    a, b = view(tr, te, data.y[tr])
    return a, b, view


PHASE = dict(low=.3, high=.8, coding='indicators', curve=BECK)
CUMULATIVE = dict(baseline=dict(training_quantile=.5), include_available=True)
SETTINGS = [
    ('raw', {}, 'recovery', dict(drop=.1, include_available=True), 2),
    ('changes', CHANGES, 'recovery', dict(drop=.1, include_available=False), 1),
    ('savgol', dict(window=11), 'peak_prominence', dict(prominence=.1, include_peak=True), 2),
    ('raw', {}, 'growth_phase', PHASE, 5),
    ('season', BECK, 'growth_phase', dict(PHASE, coding='integer'), 1),
    ('season_slope', BECK, 'cumulative', dict(CUMULATIVE, baseline=dict(curve=BECK)), 2),
    ('changes', CHANGES, 'cumulative', CUMULATIVE, 2),
    ('season_slope_curvature', BECK, 'curve_uncertainty', {}, 1),
    ('state', STATE, 'state_uncertainty', {}, 2),
    ('minmax', dict(constant='zero'), 'availability', dict(condition='scaling'), 1),
    ('changes', CHANGES, 'availability', dict(condition='centred_curvature'), 1),
    ('changes', CHANGES, 'availability', dict(condition='first_change'), 1),
    ('departure', BECK, 'availability', dict(condition='fit'), 1),
    ('raw', {}, 'possible_interpolation', dict(tolerance=.00001, minimum_run=4), 1),
    ('raw', {}, 'diff1', dict(boundary=-1), 2),
    ('savgol', dict(window=23), 'diff2', dict(boundary=0), 2),
    ('changes', CHANGES, 'raw', {}, 1),
    ('changes', CHANGES, 'z_normalized', dict(ddof=0, constant='zero'), 1),
    ('changes', CHANGES, 'minmax', dict(constant='zero'), 1),
    ('changes', CHANGES, 'savgol', dict(window=11), 1),
    ('changes', CHANGES, 'whittaker', {'lambda': 2}, 1),
    ('changes', CHANGES, 'fourier', dict(harmonics=2), 1),
    ('changes', CHANGES, 'double_logistic', BECK['fit'], 1),
    ('changes', CHANGES, 'asymmetric_gaussian', dict(initial=[23, 7, 3, 9, 4],
        lower=[0, 1, 2.2, 1, 2.2], upper=[45, 20, 7, 20, 7], max_nfev=40), 1),
    ('changes', CHANGES, 'cycles2', {}, 2),
    ('changes', CHANGES, 'season', BECK, 1),
    ('departure', BECK, 'season_slope', BECK, 2),
    ('season_slope', BECK, 'departure', BECK, 1),
]


@pytest.mark.parametrize('base,definition,donor,s,count', SETTINGS)
def test_addition(base, definition, donor, s, count, monkeypatch):
    from kirby import hybrid

    data = samples()
    tr, te = np.arange(11), np.array([12, 13, 11])
    y = data.y[tr]
    original = start(base, definition)
    fit = additions.request(original, donor, s, budget=count)
    a, b, before = build(data, original, tr, te)
    standalone(True, a, y, b, before.names)
    calls = []
    selector = hybrid._select_augmentation_features
    def observed(training, labels, budget, classification):
        np.testing.assert_array_equal(labels, y)
        assert len(training) == len(tr) and classification and budget == count
        calls.append(training.copy())
        return selector(training, labels, budget, classification)
    monkeypatch.setattr(hybrid, '_select_augmentation_features', observed)
    aa, bb, after = build(data, fit, tr, te)
    assert len(calls) == 1
    assert before.scaling == after.scaling and before.rep_factories_id != after.rep_factories_id
    assert before.names == after.names[:-count] and before.info.get('augmentation') is False
    np.testing.assert_array_equal(aa[..., :-count], a)
    np.testing.assert_array_equal(bb[..., :-count], b)
    np.testing.assert_array_equal(aa[..., -count:], calls[0].astype('f'))
    info = after.info['augmentation']
    assert info['names'] == after.names[-count:] and info['selected_indices'] == list(range(count))
    for name, v in [('training', aa), ('heldout', bb)]:
        assert info[name]['added'] == hashlib.sha256(np.ascontiguousarray(v[..., -count:])).hexdigest()
    standalone(True, aa, y, bb, after.names)
    from experiments.papers import crop_evidence
    def metadata(v, train, test):
        return dict(spec=v.spec, preprocessing=v.scaling,
                    view=dict(v.info, input_sha256=crop_fit.input_digests(train, test)))
    initial, augmented = metadata(before, a, b), metadata(after, aa, bb)
    crop_evidence.verify_pair(initial, augmented)
    wrong = deepcopy(initial)
    wrong['view']['input_sha256']['heldout'] = '0'*64
    with pytest.raises(ValueError, match='starting trajectories'):
        crop_evidence.verify_pair(wrong, augmented)
    added = aa[..., -count:]
    if donor not in additions.CONDITIONS:
        left, right, separate = build(data, start(donor, s), tr, te)
        assert info['names'] == separate.names
        np.testing.assert_array_equal(added, left)
        np.testing.assert_array_equal(bb[..., -count:], right)
        standalone(True, left, y, right, separate.names)
        whole = metadata(separate, left, right)
        crop_evidence.verify_pair(initial, augmented, whole)
        whole['view']['input_sha256']['training'] = '0'*64
        with pytest.raises(ValueError, match='added trajectories'):
            crop_evidence.verify_pair(initial, augmented, whole)
    elif donor == 'recovery':
        np.testing.assert_allclose(added[3, :6, 0], [0, 0, 0, 0, .5, 1.25])
    elif donor == 'cumulative':
        assert not added[0].any()
        np.testing.assert_allclose(added[1, -1], 1)
        assert (np.diff(added[..., 0], axis=1) >= 0).all()
        if 'training_quantile' in s['baseline']:
            assert info['evidence']['baseline'] == np.median(data.X_source[tr].min(1))
    elif donor == 'growth_phase':
        assert not added[0].any()
        if count == 5:
            assert np.all(added[1].sum(1) == 1) and added[1].any(0).all()
    elif donor == 'availability' and base == 'minmax':
        assert not added[0].any() and added[1].all()
    elif donor == 'possible_interpolation':
        assert added[2, 1:-1].all() and not added[2, [0, -1]].any()
    elif donor.endswith('uncertainty'):
        assert (added >= 0).all() and np.any(added > 0)
    data.X_source[13] = data.X[13] = -5
    data.y[te] = 23
    again, other, _ = build(data, fit, tr, te[:1])
    np.testing.assert_array_equal(aa, again)
    np.testing.assert_array_equal(bb[:1], other)


def test_reject_unmatched_partial_duplicate_and_incompatible():
    fit = start()
    delta = additions.request(fit, 'diff2', dict(boundary=0), budget=2)
    st = settings_for(DIRECT, fit, delta)
    keys = model_sweep.units(DIRECT, st)
    assert set(model_sweep.units(DIRECT, settings_for(DIRECT, fit))) < set(keys)
    pairs = sweep_pairs.pairs(keys)
    assert len(pairs) == 1 and keys[next(iter(pairs.values()))]['view'] == 'raw'
    for requests in [[delta], [dict(fit, seed=19), delta], [dict(fit, view_seed=8), delta]]:
        with pytest.raises(ValueError, match='exact starting fit'):
            model_sweep.units(DIRECT, settings_for(DIRECT, *requests))
    with pytest.raises(ValueError):
        crop_sweep.specification(VECTOR, delta)
    for rule in (dict(method='all', augmentation_budget=1), dict(method='capped', augmentation_budget=2)):
        bad = deepcopy(delta)
        bad['configuration']['augmentation']['admission'] = rule
        with pytest.raises(ValueError):
            crop_sweep.specification(DIRECT, bad)
    for original, donor, s in [
            (fit, 'raw', {}), (fit, 'cycles3', {}), (start('changes', CHANGES), 'diff1', dict(boundary=0)),
            (fit, 'curve_uncertainty', {}), (start('season', BECK), 'season_slope', BECK),
            (start('state', dict(STATE, variance='training_median')), 'state_uncertainty', {}),
            (start('fourier', dict(harmonics=2)), 'cycles2', {}),
            (dict(fit, split='archive', preprocessing='identity',
                  configuration=dict(fit['configuration'], partition={})), 'diff1', dict(boundary=0))]:
        with pytest.raises(ValueError):
            crop_sweep.specification(DIRECT, additions.request(original, donor, s, budget=4))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_SOURCES'), reason='Needs the Crop archive and causal CNN')
def test_actual_ordered_trajectories():
    from kirby.hybrid import apply_feature_selection
    from experiments.papers import crop_embeddings
    data = crop_data.load()
    tr = np.array([np.flatnonzero(data.train & (data.y == code))[0] for code in range(23, -1, -1)])
    te = np.array([7200, 7301, 7423])
    manual, h_manual, _ = build(data, start('changes', CHANGES), tr, te)
    season, h_season, _ = build(data, start('season_slope_curvature', BECK), tr, te)
    x, z, _ = crop_fit._prepare(crop_sweep.specification(DIRECT, start()), data, tr, te)
    s = dict(crop_embeddings.candidates('sequence'))['t_loss']
    learnt, h_learnt, _ = crop_embeddings.crop_self_supervised._t_loss(x, z, s, 'cpu', iterations=1)
    train = dict(changes=manual, season=season, t_loss=learnt)
    heldout = dict(changes=h_manual, season=h_season, t_loss=h_learnt)
    first = None
    for indices in ([4, 0], [0, 3]):
        chosen = {k: dict(selected_indices=np.array(v))
                  for k, v in zip(train, [indices, [2, 1], [159, 0]])}
        a, b = [apply_feature_selection(inputs, chosen) for inputs in (train, heldout)]
        for actual, inputs in ((a, train), (b, heldout)):
            expected = np.concatenate([v[..., chosen[k]['selected_indices']] for k, v in inputs.items()], -1)
            np.testing.assert_array_equal(actual, expected.astype('f'))
        if first is not None:
            assert not np.array_equal(first[..., :2], b[..., :2])
            np.testing.assert_array_equal(first[..., 2:], b[..., 2:])
        first = b
        standalone(True, a, data.y[tr], b, [str(j) for j in range(6)])
