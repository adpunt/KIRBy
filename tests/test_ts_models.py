#!/usr/bin/env python3
"""The four placeholder models for per-series and per-time-step input.

What one test checks is named in its own docstring. The five things this file
exists for:

1. each of the four models fits and predicts, on a plain
   (samples, time steps, features) array and on a `WindowedView` of a panel;
2. the per-time-step LightGBM reads each sample's own time step, the last step
   of its window, and never gathers a window;
3. her kernel rule fires: a kernel window longer than the time steps per slice
   is cut in half when the layer has no other, and dropped when it has;
4. a classifier keeps its own class labels, whatever they are, and its
   probabilities follow `classes_`;
5. nothing here holds more than a few MB. The largest panel in this file is
   0.8 MB and the test at the end asserts the peak while LightGBM fits is under
   8 MB, where the same samples' windows would be 80 MB.

Every fit runs for 2 epochs or 5 rounds: the table values (2,000 epochs for
FCN, 200 for the LSTM, 1,000 rounds for LightGBM) are named inputs, and a test
passes a small one. These are smoke tests of the wiring, never a score.
"""
import os
import sys
import tracemalloc

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kirby.models.ts_common import (  # noqa: E402
    ClassCoding,
    channels_first,
    gather_rows,
    last_step_matrix,
)
from kirby.models.ts_defaults import (  # noqa: E402
    DEFAULT_PER_SERIES_MODELS,
    DEFAULT_PER_TIME_STEP_MODELS,
    FAST_PER_SERIES_MODELS,
    FAST_PER_TIME_STEP_MODELS,
    MATCH_MAP_ADDITIONS,
    TS_MODEL_NAMES,
    build_model,
    default_internal_evaluators_for,
    default_models_for,
)
from kirby.models.ts_kernels import (  # noqa: E402
    fit_kernel_windows,
    halve_kernel_window,
)
from kirby.timeseries import WindowedView  # noqa: E402

SEED = 0
N_SAMPLES = 24
N_STEPS = 6
N_FEATURES = 3

# ⛔ LIGHTGBM CANNOT BE FITTED IN THIS PROCESS ON THIS MAC ONCE TORCH IS LOADED.
# The Anaconda library folder holds libgomp, libiomp5 and libomp side by side,
# and a LightGBM fit after torch has loaded segfaults the interpreter outright
# -- no traceback, faulthandler prints "Fatal Python error:" from inside
# lightgbm/basic.py. `tests/test_stored_feature_choice.py` records the same
# crash from a two-line fit with none of this code loaded, and `hybrid.py:83`
# `lgbm_n_jobs` exists for it. Under pytest the `torchtyping` plugin imports
# torch before any test is collected, so every LightGBM FIT here is skipped on
# this machine and runs on the server, where there is one OpenMP runtime.
# Nothing that reads the input is skipped: the own-time-step tests and the
# memory ceiling below run everywhere, and they are what this wrapper is for.
#
# To run the skipped fits on this Mac, in a process that imports no torch:
#
#   KIRBY_LGBM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
#       python -m pytest tests/test_ts_models.py -k per_time_step_lightgbm
#
# All six passed that way on 2026-12-16; the other 28 pass in a plain run.
#
# Asked at the start of each fit, not once at import: torch arrives either from
# the pytest plugin before collection or from the first per-series test in this
# file, and the crash follows whichever came first.


def needs_a_lightgbm_fit():
    if sys.platform == 'darwin' and 'torch' in sys.modules:
        pytest.skip('a LightGBM fit after torch is loaded segfaults this Mac '
                    '(libgomp, libiomp5 and libomp side by side); this fit '
                    'runs on the server and in a process that has not '
                    'imported torch')


# ── the small inputs every test uses ──────────────────────────────────────

def per_series_grid(n_samples=N_SAMPLES, n_steps=N_STEPS,
                    n_features=N_FEATURES):
    """A (samples, time steps, features) array, features on the last axis."""
    rng = np.random.default_rng(SEED)
    return rng.standard_normal((n_samples, n_steps, n_features)
                               ).astype(np.float32)


def class_labels(n_samples=N_SAMPLES, labels=(3, 7, 9)):
    """Labels that are not 0..K-1, so the class coding is exercised."""
    return np.array([labels[i % len(labels)] for i in range(n_samples)])


def separable_grid_and_labels(n_samples=N_SAMPLES, n_steps=N_STEPS,
                              n_features=N_FEATURES):
    """A grid whose first feature carries the label, so a fit has signal."""
    y = class_labels(n_samples, labels=(3, 7))
    X = per_series_grid(n_samples, n_steps, n_features)
    X[:, :, 0] += ((y == 7) * 5.0)[:, None]
    return X, y


def small_panel(n_entities=4, n_time_steps=8, n_features=N_FEATURES):
    rng = np.random.default_rng(SEED + 1)
    return rng.standard_normal((n_entities, n_time_steps, n_features)
                               ).astype(np.float32)


def small_view(n_steps=4, n_entities=4, n_time_steps=8):
    """A WindowedView and each sample's period, entity and time step."""
    panel = small_panel(n_entities, n_time_steps)
    entity = np.repeat(np.arange(n_entities), n_time_steps)
    time_step = np.tile(np.arange(n_time_steps), n_entities)
    view = WindowedView(panel, entity, time_step, n_steps,
                        'calendar_ffill_bfill')
    return view, panel, entity, time_step


# ── her kernel rule ───────────────────────────────────────────────────────

def test_a_kernel_window_longer_than_the_slice_is_halved_when_it_is_the_only_one():
    """Her rule's second half: 'if it's for some reason selected as the
    default, cut it in half'. A layer with one kernel window has nothing to
    drop it in favour of, so 8, 5, 3 on 4 time steps become 4, 2, 3."""
    rule = fit_kernel_windows((8, 5, 3), 4, layer_default=True)
    assert rule.kernels == [4, 2, 3]
    assert rule.dropped == []
    assert rule.halved == [(8, 4), (5, 2)]
    assert rule.fired
    assert 'halved 8 to 4' in rule.note()


def test_a_kernel_window_longer_than_the_slice_is_dropped_when_another_fits():
    """Her rule's first half: 'drop that kernel window'. A layer holding
    several lengths keeps the ones that fit."""
    rule = fit_kernel_windows((40, 20, 10), 12, layer_default=False)
    assert rule.kernels == [10]
    assert rule.dropped == [40, 20]
    assert rule.halved == []


def test_a_layer_of_several_too_long_kernel_windows_and_no_default_raises():
    """Her sentence has two halves and neither covers a layer that offers
    several kernel window lengths of which every one is longer than the time
    steps per slice. Her first half drops each of them, which leaves the layer
    with no convolution at all, so the rule raises and names both numbers
    instead of halving one of them, which she did not write."""
    with pytest.raises(ValueError) as raised:
        fit_kernel_windows((40, 20), 8, layer_default=False)
    message = str(raised.value)
    assert '[40, 20]' in message
    assert '8 time steps per slice' in message


def test_the_same_two_lengths_are_halved_when_the_layer_would_use_them_anyway():
    """Her rule's second half on the same two kernel window lengths: as the
    layer's own defaults, 40 and 20 on 8 time steps are cut in half until each
    fits (40, 20, 10, 5 and 20, 10, 5)."""
    rule = fit_kernel_windows((40, 20), 8, layer_default=True)
    assert rule.kernels == [5, 5]
    assert rule.dropped == []
    assert rule.halved == [(40, 5), (20, 5)]


def test_the_kernel_rule_changes_nothing_when_every_window_fits():
    rule = fit_kernel_windows((8, 5, 3), 36, layer_default=True)
    assert rule.kernels == [8, 5, 3]
    assert not rule.fired
    assert rule.note() == ''


def test_halving_floors_at_one_and_refuses_a_slice_of_no_time_steps():
    assert halve_kernel_window(40, 1) == 1
    assert halve_kernel_window(3, 8) == 3
    with pytest.raises(ValueError):
        halve_kernel_window(3, 0)


def test_the_network_records_which_kernel_windows_the_rule_left_it():
    """The rule is applied where the network is built, so a fitted FCN says
    what it was built with."""
    from kirby.models.ts_fcn import TSFCNClassifier
    X, y = separable_grid_and_labels(n_steps=4)
    model = TSFCNClassifier(epochs=2, batch_size=8).fit(X, y)
    assert model.kernels_used_ == [4, 2, 3]
    assert 'halved' in model.training_info_['kernel_rule']


# ── the per-series pair: QUANT and FCN ────────────────────────────────────

def test_quant_classifier_fits_and_predicts_on_a_grid():
    """QUANT takes (samples, features, time steps), so the wrapper transposes
    what the loaders return."""
    from kirby.models.ts_quant import TSQuantClassifier, to_aeon_collection
    X, y = separable_grid_and_labels()
    model = TSQuantClassifier(n_estimators=10).fit(X, y)
    assert list(model.classes_) == [3, 7]
    prediction = model.predict(X)
    assert prediction.shape == (len(y),)
    assert set(np.unique(prediction)) <= {3, 7}
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    collection = to_aeon_collection(X)
    assert collection.shape == (len(y), N_FEATURES, N_STEPS)
    assert np.allclose(collection[0], X[0].T)


def test_quant_regressor_fits_and_predicts_on_a_grid():
    from kirby.models.ts_quant import TSQuantRegressor
    X = per_series_grid()
    y = X[:, :, 0].mean(axis=1).astype(np.float64)
    model = TSQuantRegressor(n_estimators=10).fit(X, y)
    assert model.predict(X).shape == (len(y),)


def test_quant_fits_a_windowed_view():
    """Requirement: every model accepts a WindowedView."""
    from kirby.models.ts_quant import TSQuantClassifier
    view, _, _, _ = small_view()
    y = class_labels(len(view), labels=(0, 1))
    model = TSQuantClassifier(n_estimators=10).fit(view, y)
    assert model.predict(view).shape == (len(view),)


def test_fcn_classifier_fits_and_predicts_on_a_grid():
    """FCN takes (batch, features, time steps); the wrapper transposes per
    batch and keeps the labels the caller gave."""
    from kirby.models.ts_fcn import TSFCNClassifier
    X, y = separable_grid_and_labels()
    model = TSFCNClassifier(epochs=2, batch_size=8).fit(X, y)
    assert list(model.classes_) == [3, 7]
    assert model.predict(X).shape == (len(y),)
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert model.training_info_['epochs_run'] == 2
    assert model.training_info_['selection'].startswith('train_loss')


def test_fcn_regressor_fits_and_predicts_on_a_grid():
    from kirby.models.ts_fcn import TSFCNRegressor
    X = per_series_grid()
    y = X[:, :, 0].mean(axis=1).astype(np.float64) * 10.0
    model = TSFCNRegressor(epochs=2, batch_size=8).fit(X, y)
    prediction = model.predict(X)
    assert prediction.shape == (len(y),)
    assert np.isfinite(prediction).all()


def test_fcn_fits_a_windowed_view():
    from kirby.models.ts_fcn import TSFCNClassifier
    view, _, _, _ = small_view()
    y = class_labels(len(view), labels=(0, 1))
    model = TSFCNClassifier(epochs=2, batch_size=8).fit(view, y)
    assert model.predict(view).shape == (len(view),)


# ── the per-time-step pair: LightGBM and the LSTM ─────────────────────────

def periods_for(n_samples, n_periods=8):
    """One period per sample, in time order, several samples per period."""
    return np.repeat(np.arange(n_periods),
                     int(np.ceil(n_samples / n_periods)))[:n_samples]


def test_the_per_time_step_lightgbm_reads_the_sample_s_own_time_step():
    """The brief: LightGBM on per-time-step input 'gets the features at the
    sample's own time step, the last step of its window'."""
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepRegressor
    view, panel, entity, time_step = small_view()
    model = LightGBMPerTimeStepRegressor()
    own = model.own_time_step(view)
    assert own.shape == (len(view), N_FEATURES)
    assert np.allclose(own, panel[entity, time_step])
    windows = view.materialise()
    assert np.allclose(own, windows[:, -1, :])


def test_the_per_time_step_lightgbm_reads_the_last_step_of_a_plain_grid_too():
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepRegressor
    X = per_series_grid()
    own = LightGBMPerTimeStepRegressor().own_time_step(X)
    assert np.allclose(own, X[:, -1, :])


def test_the_per_time_step_lightgbm_fits_and_predicts_on_a_view():
    needs_a_lightgbm_fit()
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepRegressor
    view, panel, entity, time_step = small_view()
    y = panel[entity, time_step, 0].astype(np.float64)
    groups = periods_for(len(view))
    model = LightGBMPerTimeStepRegressor(n_rounds=5, label_horizon=0,
                                         n_jobs=1).fit(view, y, groups=groups)
    assert model.n_validation_ > 0
    assert model.rounds_run_ <= 5
    assert model.predict(view).shape == (len(view),)


def test_the_per_time_step_lightgbm_classifier_keeps_its_class_labels():
    needs_a_lightgbm_fit()
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepClassifier
    view, panel, entity, time_step = small_view()
    y = np.where(panel[entity, time_step, 0] > 0, 7, 3)
    groups = periods_for(len(view))
    model = LightGBMPerTimeStepClassifier(
        n_rounds=5, label_horizon=0, n_jobs=1).fit(view, y, groups=groups)
    assert list(model.classes_) == [3, 7]
    proba = model.predict_proba(view)
    assert proba.shape == (len(view), 2)
    assert set(np.unique(model.predict(view))) <= {3, 7}


def test_the_per_time_step_lightgbm_carves_a_walk_forward_holdout():
    """The holdout is the last share of the ordered periods, so no period sits
    on both sides of it."""
    needs_a_lightgbm_fit()
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepRegressor
    view, panel, entity, time_step = small_view()
    y = panel[entity, time_step, 0].astype(np.float64)
    groups = periods_for(len(view), n_periods=8)
    model = LightGBMPerTimeStepRegressor(n_rounds=5, label_horizon=1,
                                         n_jobs=1).fit(view, y, groups=groups)
    assert model.n_fit_ + model.n_validation_ < len(view)   # the gap dropped some


def test_a_per_time_step_fit_without_the_label_horizon_is_refused():
    """The label horizon has no default: it belongs to the dataset.

    The carve happens before lightgbm is imported, so the refusal is reached
    without a fit and this test runs everywhere."""
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepRegressor
    X = per_series_grid()
    y = X[:, -1, 0].astype(np.float64)
    with pytest.raises(ValueError, match='label_horizon'):
        LightGBMPerTimeStepRegressor(n_rounds=5, n_jobs=1).fit(X, y)


def test_the_lstm_fits_and_predicts_on_a_view():
    """The LSTM takes the whole window, (batch, time steps, features), which
    is what a WindowedView gathers with no transpose."""
    from kirby.models.ts_lstm import TSLSTMRegressor
    view, panel, entity, time_step = small_view()
    y = panel[entity, time_step, 0].astype(np.float64)
    groups = periods_for(len(view))
    model = TSLSTMRegressor(epochs=2, batch_size=8, label_horizon=0,
                            hidden_size=8).fit(view, y, groups=groups)
    prediction = model.predict(view)
    assert prediction.shape == (len(view),)
    assert np.isfinite(prediction).all()
    assert model.training_info_['n_validation'] > 0


def test_the_lstm_classifier_fits_and_predicts_on_a_grid():
    from kirby.models.ts_lstm import TSLSTMClassifier
    X, y = separable_grid_and_labels()
    groups = periods_for(len(y))
    model = TSLSTMClassifier(epochs=2, batch_size=8, label_horizon=0,
                             hidden_size=8).fit(X, y, groups=groups)
    assert list(model.classes_) == [3, 7]
    proba = model.predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_the_lstm_predicts_one_sample_without_losing_its_shape():
    """f41's copy ends in a bare `.squeeze()`, which turns a batch of one into
    a 0-D tensor. Squeezing the last axis only keeps the shape."""
    from kirby.models.ts_lstm import TSLSTMRegressor
    X = per_series_grid()
    y = X[:, -1, 0].astype(np.float64)
    model = TSLSTMRegressor(epochs=2, batch_size=8, label_horizon=0,
                            hidden_size=8).fit(X, y,
                                               groups=periods_for(len(y)))
    assert model.predict(X[:1]).shape == (1,)


# ── the placeholder lists ─────────────────────────────────────────────────

def test_sequence_defaults_by_tier():
    assert FAST_PER_SERIES_MODELS == ['quant_386', 'gru_84', 'quantiles_rf_620']
    assert DEFAULT_PER_SERIES_MODELS == [
        'quant_386', 'gru_84', 'quantiles_rf_620', 'resnet_453',
        'tsfresh_selected_rf_622', 'litetime_195']
    assert default_models_for('per_series', 'fast') == FAST_PER_SERIES_MODELS
    assert default_models_for('per_series', 'full') == DEFAULT_PER_SERIES_MODELS
    assert DEFAULT_PER_TIME_STEP_MODELS == ['lightgbm_per_time_step', 'lstm']
    assert FAST_PER_TIME_STEP_MODELS == DEFAULT_PER_TIME_STEP_MODELS
    assert default_models_for('per_time_step', 'full') == [
        'lightgbm_per_time_step', 'lstm']


def test_the_internal_evaluators_are_the_same_pair_as_the_models():
    """'The same pair is the downstream models and the internal evaluators'."""
    for kind in ('per_series', 'per_time_step'):
        for speed in ('fast', 'full'):
            assert (default_internal_evaluators_for(kind, speed)
                    == default_models_for(kind, speed))


def test_the_placeholder_lists_are_not_the_vector_lists():
    """'kept in their own list so no vector run changes'. None of the four
    names is in DEFAULT_MODELS, and no entry carries a tier a vector search
    auto-selects."""
    from kirby.find_best_hybrid import AUTO_SELECTED_TIERS, DEFAULT_MODELS
    from kirby.models.ts_defaults import TS_MODELS
    for name, spec in TS_MODELS.items():
        assert name not in DEFAULT_MODELS, name
        assert spec['tier'] not in AUTO_SELECTED_TIERS, name
    with pytest.raises(ValueError, match='vector'):
        default_models_for('vector')


def test_every_placeholder_model_builds_for_both_task_types():
    for name in TS_MODEL_NAMES:
        for task_type in ('regression', 'classification'):
            model = build_model(name, task_type, epochs=2, label_horizon=0)
            assert hasattr(model, 'fit') and hasattr(model, 'predict')
    assert set(MATCH_MAP_ADDITIONS) == set(TS_MODEL_NAMES)
    assert all(k == v for k, v in MATCH_MAP_ADDITIONS.items())


def test_build_model_passes_the_dataset_s_epochs_and_horizon_only_where_taken():
    """QUANT trains no epochs and carves no holdout, so neither reaches it."""
    lstm = build_model('lstm', 'regression', epochs=7, label_horizon=3)
    assert lstm.epochs == 7 and lstm.label_horizon == 3
    quant = build_model('quant', 'classification', epochs=7, label_horizon=3)
    assert not hasattr(quant, 'epochs')
    with pytest.raises(ValueError, match='Unknown'):
        build_model('lightgbm')


# ── the input helpers, and the memory ceiling ─────────────────────────────

def test_the_class_coding_refuses_an_unseen_label_and_round_trips():
    coding = ClassCoding(np.array([3, 7, 9, 3]))
    assert list(coding.classes_) == [3, 7, 9]
    assert list(coding.encode([9, 3])) == [2, 0]
    assert list(coding.decode([2, 0])) == [9, 3]
    with pytest.raises(ValueError, match='not seen in fit'):
        coding.encode([11])


def test_gather_rows_and_channels_first_agree_with_the_view():
    view, panel, entity, time_step = small_view()
    rows = np.array([0, 5, 9])
    block = gather_rows(view, rows)
    assert block.shape == (3, 4, N_FEATURES)
    assert np.allclose(block, view.materialise()[rows])
    assert channels_first(block).shape == (3, N_FEATURES, 4)
    assert np.allclose(channels_first(block)[0], block[0].T)


def big_view():
    """A panel of 0.8 MB whose 20,000 samples' windows would be 80 MB."""
    n_entities, n_time_steps, n_features, n_steps = 20, 1000, 10, 100
    rng = np.random.default_rng(SEED + 2)
    panel = rng.standard_normal((n_entities, n_time_steps, n_features)
                                ).astype(np.float32)
    entity = np.repeat(np.arange(n_entities), n_time_steps)
    time_step = np.tile(np.arange(n_time_steps), n_entities)
    view = WindowedView(panel, entity, time_step, n_steps,
                        'calendar_ffill_bfill')
    return view, panel, entity, time_step


def test_reading_the_own_time_step_never_gathers_the_windows():
    """The whole point of the per-time-step tree wrapper: 20,000 samples whose
    windows would be 80 MB are read in under 4 MB, because only each sample's
    own panel cell is touched."""
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepRegressor
    view, panel, entity, time_step = big_view()
    windows_mb = view.nbytes / 1024 ** 2
    assert windows_mb > 75
    model = LightGBMPerTimeStepRegressor()
    tracemalloc.start()
    try:
        own = model.own_time_step(view)
        peak_mb = tracemalloc.get_traced_memory()[1] / 1024 ** 2
    finally:
        tracemalloc.stop()
    assert own.shape == (len(view), panel.shape[2])
    assert np.allclose(own, panel[entity, time_step])
    assert peak_mb < 4, f'{peak_mb:.1f} MB peak against {windows_mb:.0f} MB'


def test_a_network_reads_the_same_windows_a_batch_at_a_time():
    """A network does gather windows, but only a batch of them: the same
    20,000 samples feed an LSTM inside a few MB."""
    import torch

    from kirby.models.ts_common import WindowFeed
    view, _, _, _ = big_view()
    windows_mb = view.nbytes / 1024 ** 2
    feed = WindowFeed(view, np.arange(len(view)),
                      torch.zeros(len(view)), 'NTF')
    tracemalloc.start()
    try:
        first = feed.x(np.arange(64))
        peak_mb = tracemalloc.get_traced_memory()[1] / 1024 ** 2
    finally:
        tracemalloc.stop()
    assert tuple(first.shape) == (64, 100, 10)
    assert peak_mb < 4, f'{peak_mb:.1f} MB peak against {windows_mb:.0f} MB'


def test_the_per_time_step_lightgbm_fits_a_big_view_inside_a_few_mb():
    """The same 20,000 samples fitted and predicted end to end."""
    needs_a_lightgbm_fit()
    from kirby.models.ts_lightgbm import LightGBMPerTimeStepRegressor
    view, panel, entity, time_step = big_view()
    windows_mb = view.nbytes / 1024 ** 2
    y = panel[entity, time_step, 0].astype(np.float64)
    groups = time_step                       # the time step is the period here
    tracemalloc.start()
    try:
        model = LightGBMPerTimeStepRegressor(
            n_rounds=5, label_horizon=0, n_jobs=1).fit(view, y, groups=groups)
        prediction = model.predict(view)
        peak_mb = tracemalloc.get_traced_memory()[1] / 1024 ** 2
    finally:
        tracemalloc.stop()
    assert prediction.shape == (len(view),)
    assert peak_mb < 8, f'{peak_mb:.1f} MB peak against {windows_mb:.0f} MB'


def test_last_step_of_a_two_axis_matrix_is_the_matrix():
    """A view already reduced to one time step per sample passes through."""
    flat = np.arange(12, dtype=np.float32).reshape(4, 3)
    assert np.allclose(last_step_matrix(flat), flat)
    assert np.allclose(last_step_matrix(flat, rows=[1, 3]), flat[[1, 3]])


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))
