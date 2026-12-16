"""Tests for the per-fold preprocessing of per-series and per-time-step views.

What each test checks, in the order the brief's section 4 asks for them:

- the mean and the SD come from the training samples only, and the weighted
  pass over the panel gives the same numbers as a pass over every gathered
  window;
- a 0 stays 0 under RoBo6's rule;
- the option panel's rank-to-normal-score transform reproduces the source's own
  numbers, with the authors' 47th constant feature dropped;
- an all-missing feature is dropped identically in every fold;
- fitting and transforming a view whose windows are gigabytes never holds more
  than a few MB at once;
- the three remaining rules: Qlib's training-median fill, the corporate bonds'
  within-month median fill, MASTER's "already scaled by the source";
- LOBench cannot be built until Adelaide picks one of the two readings;
- the training-label transforms of Qlib and MASTER: each reproduces its own
  source's lines, the day is the period the walk-forward splitter is given, a
  held-out block's labels have no way through, and Qlib refuses to pick between
  its two transforms.

Nothing here reads a dataset from disk, except the one test that compares the
option panel's transform against the source's own load.py, which is skipped
where the Seagate drive is not mounted.
"""
import importlib.util
import os
import tracemalloc

import numpy as np
import pytest

from kirby.timeseries import WindowedView
from kirby.timeseries.preprocess import (
    LABEL_UNCHANGED,
    LOBENCH_KEEP_SOURCE_SCALING,
    LOBENCH_SOURCE_SCALING_DEFAULT,
    LOBENCH_UNDO_AND_REFIT_PER_FOLD,
    MASTER_DROP_EXTREME_SHARE,
    MISSING_AS_IS,
    SCALING_PER_FOLD_MEAN_SD,
    MISSING_FILLED,
    PREPROCESSING_RULES,
    QLIB_LABEL_CS_RANK_NORM,
    QLIB_LABEL_CS_ZSCORE,
    QLIB_LABEL_TRANSFORM_DEFAULT,
    QLIB_LABEL_TRANSFORMS,
    PerFoldLabelTransform,
    PerFoldPreprocessing,
    TransformedWindowedView,
    cs_rank_norm_per_day,
    cs_zscore_per_day,
    gs25_rank_to_normal_score,
    label_rule_for,
    label_transform_for,
    master_drop_extreme_per_day,
    missing_policy_for_model,
    preprocessing_for,
    rule_for,
)

CALENDAR = 'calendar_ffill_bfill'


# ── helpers ───────────────────────────────────────────────────────────────────


def _panel(n_entities, n_steps, n_features, seed=0, missing_share=0.0):
    rng = np.random.default_rng(seed)
    panel = rng.normal(10.0, 2.0, (n_entities, n_steps, n_features)
                       ).astype(np.float32)
    if missing_share:
        holes = rng.random(panel.shape) < missing_share
        panel[holes] = np.nan
    return panel


def _view(panel, n_steps=4, rule=CALENDAR):
    """Every cell of the panel as one sample, in time order."""
    present = np.isfinite(panel).any(axis=2)
    entity, time_step = np.nonzero(present)
    order = np.lexsort((entity, time_step))
    view = WindowedView(panel, entity[order], time_step[order], n_steps, rule,
                        present=present, panel_id='test-panel')
    return view


def _windows_of(view, idx):
    """The gathered windows of the samples `idx`, as one array."""
    return view.take_samples(np.asarray(idx)).materialise()


# ── the statistics come from the training samples only ────────────────────────


def test_mean_and_sd_come_from_the_training_samples_only():
    panel = _panel(4, 30, 5, seed=1)
    view = _view(panel, n_steps=4)
    train_idx = np.arange(0, view.n_samples, 2)
    prep = preprocessing_for('fi2010').fit(view, train_idx)

    windows = _windows_of(view, train_idx).astype(np.float64)
    expected_mean = windows.mean(axis=(0, 1))
    expected_sd = windows.std(axis=(0, 1))

    assert np.allclose(prep.mean_, expected_mean, rtol=1e-10, atol=1e-10)
    assert np.allclose(prep.scale_, expected_sd, rtol=1e-10, atol=1e-10)

    # The held-out samples are in neither number: fitting on the other half
    # gives a different mean.
    other = preprocessing_for('fi2010').fit(view, np.arange(1, view.n_samples, 2))
    assert not np.allclose(other.mean_, prep.mean_)


def test_transform_standardises_with_the_fitted_numbers():
    panel = _panel(3, 24, 4, seed=2)
    view = _view(panel, n_steps=3)
    train_idx = np.arange(view.n_samples // 2)
    prep = preprocessing_for('fi2010').fit(view, train_idx)
    scaled = prep.transform(view)

    assert isinstance(scaled, TransformedWindowedView)
    assert scaled.shape == view.shape
    raw = view.materialise().astype(np.float64)
    expected = (raw - prep.mean_) / prep.scale_
    assert np.allclose(scaled.materialise(), expected, rtol=1e-5, atol=1e-5)

    # The training samples of the fold are centred, the held-out ones are not
    # re-centred on themselves.
    train_scaled = scaled.take_samples(train_idx).materialise()
    assert np.allclose(train_scaled.mean(axis=(0, 1)), 0.0, atol=1e-5)


def test_selecting_features_keeps_the_preprocessing():
    panel = _panel(3, 20, 6, seed=3)
    view = _view(panel, n_steps=3)
    prep = preprocessing_for('fi2010').fit(view, np.arange(10))
    scaled = prep.transform(view)

    picked = scaled[..., [1, 4]]
    assert isinstance(picked, TransformedWindowedView)
    assert picked.shape[-1] == 2
    assert np.allclose(picked.materialise(),
                       scaled.materialise()[:, :, [1, 4]])

    some = scaled.take_samples([0, 3, 7])
    assert isinstance(some, TransformedWindowedView)
    assert np.allclose(some.materialise(), scaled.materialise()[[0, 3, 7]])


def test_last_step_is_scaled_with_the_same_numbers():
    """The tree path reads one time step; it gets the same mean and SD."""
    panel = _panel(3, 18, 4, seed=4)
    view = _view(panel, n_steps=5)
    prep = preprocessing_for('fi2010').fit(view, np.arange(12))
    scaled = prep.transform(view)
    assert np.allclose(scaled.last_step(),
                       scaled.materialise()[:, -1, :], rtol=1e-5, atol=1e-5)


def test_binary_features_are_left_as_they_are():
    """Adelaide's 0/1 rule of 2026-10-05, on a 3-D view (Speck's four bits)."""
    rng = np.random.default_rng(5)
    arr = rng.normal(size=(40, 6, 3)).astype(np.float32)
    arr[:, :, 1] = (rng.random((40, 6)) > 0.5).astype(np.float32)
    prep = preprocessing_for('speck').fit(arr, np.arange(20))
    out = prep.transform(arr)
    assert prep.binary_mask_.tolist() == [False, True, False]
    assert prep.mean_[1] == 0.0 and prep.scale_[1] == 1.0
    assert np.array_equal(out[:, :, 1], arr[:, :, 1])


# ── RoBo6: a 0 stays 0 ────────────────────────────────────────────────────────


def test_a_zero_stays_zero_under_the_robo6_rule():
    rng = np.random.default_rng(6)
    arr = rng.normal(3.2, 0.7, (50, 40, 2)).astype(np.float32)
    empty = rng.random(arr.shape) < 0.6
    arr[empty] = 0.0
    train_idx = np.arange(0, 50, 2)

    prep = preprocessing_for('robo6').fit(arr, train_idx)
    out = prep.transform(arr)

    assert np.all(out[empty] == 0.0)

    train_values = arr[train_idx]
    non_zero = train_values[train_values != 0]
    # The statistics are over the non-zero values of the training samples only,
    # which is what RoBo6_Model_Comparison/dataset.py:39 standardises.
    for j in range(2):
        column = train_values[:, :, j]
        values = column[column != 0].astype(np.float64)
        assert np.isclose(prep.mean_[j], values.mean(), rtol=1e-10)
        assert np.isclose(prep.scale_[j], values.std(), rtol=1e-10)
    assert non_zero.size > 0

    kept = ~empty
    expected = (arr[kept].astype(np.float64)
                - prep.mean_[np.nonzero(kept)[-1]]) \
        / prep.scale_[np.nonzero(kept)[-1]]
    assert np.allclose(out[kept], expected, rtol=1e-5, atol=1e-5)


# ── the option panel's rank transform ─────────────────────────────────────────


def _authors_transform(X):
    """`gs25_rank_transform` of the option panel's load.py, copied verbatim."""
    from scipy.stats import norm
    N, T, L = X.shape
    Z = np.zeros((N, T, L + 1), dtype=np.float32)
    for t in range(T):
        for l in range(L):  # noqa: E741 - the source's own name, kept verbatim
            c = X[:, t, l]
            ok = np.isfinite(c)
            if not ok.any():
                continue
            _, ia = np.unique(c[ok], return_inverse=True)
            ia = ia + 1
            Z[ok, t, l] = norm.ppf(ia / (ia.max() + 1))
    Z[:, :, L] = 1.0
    return Z


def test_rank_transform_reproduces_the_sources_numbers():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 4, 3)).astype(np.float32)
    X[rng.random(X.shape) < 0.2] = np.nan
    X[:, 2, 1] = np.nan                      # a month with no value at all
    X[:5, 0, 2] = 0.25                       # ties share a rank

    theirs = _authors_transform(X)
    ours = gs25_rank_to_normal_score(X, keep_constant=True)
    assert np.array_equal(ours, theirs)

    # The authors' 47th feature is a constant 1, and it is dropped.
    dropped = gs25_rank_to_normal_score(X)
    assert dropped.shape == X.shape
    assert np.array_equal(dropped, theirs[:, :, :3])
    assert np.all(theirs[:, :, 3] == 1.0)

    # A missing value is 0, which is that month's median.
    assert np.all(dropped[~np.isfinite(X)] == 0.0)


@pytest.mark.skipif(
    not os.path.exists(os.path.join(
        os.environ.get('GRID_DATA_ROOT', '/Volumes/seagate'),
        'grid_t_data', 'option_panel', 'load.py')),
    reason='the option panel folder is not mounted')
def test_rank_transform_matches_the_option_panel_folders_own_load_py():
    path = os.path.join(os.environ.get('GRID_DATA_ROOT', '/Volumes/seagate'),
                        'grid_t_data', 'option_panel', 'load.py')
    spec = importlib.util.spec_from_file_location('option_panel_load', path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    rng = np.random.default_rng(8)
    X = rng.normal(size=(40, 3, 5)).astype(np.float32)
    X[rng.random(X.shape) < 0.15] = np.nan
    assert np.array_equal(gs25_rank_to_normal_score(X, keep_constant=True),
                          source.gs25_rank_transform(X))


def test_the_option_panel_rule_replaces_the_mean_and_sd():
    panel = _panel(20, 10, 4, seed=9, missing_share=0.2)
    view = _view(panel, n_steps=3)
    prep = preprocessing_for('option_panel_ret').fit(view, np.arange(30))

    assert prep.mean_.tolist() == [0.0] * 4
    assert prep.scale_.tolist() == [1.0] * 4

    out = prep.transform(view)
    ranked = gs25_rank_to_normal_score(panel)
    # The same samples and the same window rule, read from the ranked panel:
    # the ranked panel has no missing value, so which cells hold a state has to
    # stay the raw panel's answer, which is what transform keeps.
    expected = WindowedView(ranked, view.entity, view.time_step, 3,
                            view.window_rule, present=view.present
                            ).materialise()
    assert np.allclose(out.materialise(), expected)
    # A tree asking for the missing values as they are gets the same thing:
    # the source has no variant that keeps a missing value.
    assert np.allclose(prep.transform(view, missing=MISSING_AS_IS
                                      ).materialise(), expected)


# ── the all-missing feature ───────────────────────────────────────────────────


def test_an_all_missing_feature_drops_identically_in_every_fold():
    panel = _panel(5, 40, 6, seed=10, missing_share=0.1)
    panel[:, :, 2] = np.nan                 # Qlib's VWAP0, in miniature
    view = _view(panel, n_steps=4)
    folds = (np.arange(0, 60), np.arange(60, 120), np.arange(30, 90))

    kept = []
    widths = []
    for train_idx in folds:
        prep = preprocessing_for('qlib_csi300_alpha158').fit(view, train_idx)
        kept.append(prep.kept_features_.tolist())
        out = prep.transform(view)
        widths.append(out.shape[-1])
        assert out.shape[-1] == prep.n_features_out_
        assert prep.mean_.shape[0] == prep.n_features_out_

    assert kept[0] == [0, 1, 3, 4, 5]
    assert kept[0] == kept[1] == kept[2]
    assert widths == [5, 5, 5]
    assert prep.record()['dropped_features'] == [2]


def test_the_feature_names_of_the_kept_features():
    panel = _panel(3, 20, 3, seed=11)
    panel[:, :, 1] = np.nan
    view = _view(panel, n_steps=2)
    prep = preprocessing_for('qlib_csi300_alpha158').fit(view, np.arange(20))
    assert prep.feature_names(['a', 'b', 'c']) == ['a', 'c']


# ── the fills ─────────────────────────────────────────────────────────────────


def test_qlib_fills_with_each_features_training_median():
    panel = _panel(4, 30, 3, seed=12, missing_share=0.25)
    view = _view(panel, n_steps=4)
    train_idx = np.arange(0, 60)
    prep = preprocessing_for('qlib_csi300_alpha158').fit(view, train_idx)

    own_step = view.take_samples(train_idx).last_step().astype(np.float64)
    for j in range(3):
        column = own_step[:, j]
        expected = np.median(column[np.isfinite(column)])
        assert np.isclose(prep.fill_values_[j], expected)

    filled = prep.transform(view, missing=MISSING_FILLED).materialise()
    as_is = prep.transform(view, missing=MISSING_AS_IS).materialise()
    assert np.isfinite(filled).all()
    assert not np.isfinite(as_is).all()
    # Where nothing was missing the two agree, and the fill is the median
    # standardised with the same mean and SD.
    holes = ~np.isfinite(view.materialise())
    assert np.allclose(filled[~holes], as_is[~holes], equal_nan=False)
    expected_fill = ((prep.fill_values_ - prep.mean_) / prep.scale_)
    assert np.allclose(filled[holes], expected_fill[np.nonzero(holes)[-1]],
                       rtol=1e-5, atol=1e-5)


def test_the_missing_value_policy_comes_from_the_model():
    assert missing_policy_for_model('lightgbm') == MISSING_AS_IS
    assert missing_policy_for_model('xgboost') == MISSING_AS_IS
    assert missing_policy_for_model('catboost') == MISSING_AS_IS
    assert missing_policy_for_model('lstm') == MISSING_FILLED
    assert missing_policy_for_model('rf') == MISSING_FILLED
    assert missing_policy_for_model(None) == MISSING_FILLED


def test_corporate_bonds_fill_with_the_month_median_over_firms():
    panel = _panel(6, 15, 3, seed=13, missing_share=0.3)
    view = _view(panel, n_steps=12)
    prep = preprocessing_for('corporate_bonds').fit(view, np.arange(40))

    filled = prep.transform(view, missing=MISSING_FILLED)
    assert np.isfinite(filled.materialise()).all()
    as_is = prep.transform(view, missing=MISSING_AS_IS)
    assert not np.isfinite(as_is.materialise()).all()

    # One checked cell: entity 0, month 7, feature 1, if it is missing there.
    month = panel[:, 7, 1]
    holes = ~np.isfinite(month)
    if holes.any():
        median = np.median(month[np.isfinite(month)])
        expected = (median - prep.mean_[1]) / prep.scale_[1]
        row = np.flatnonzero((view.entity == np.flatnonzero(holes)[0])
                             & (view.time_step == 7))
        if row.size:
            assert np.isclose(filled[int(row[0])][-1, 1], expected,
                              rtol=1e-4, atol=1e-4)


def test_master_is_not_scaled_because_its_source_already_scaled_it():
    panel = _panel(3, 20, 4, seed=14)
    view = _view(panel, n_steps=8)
    prep = preprocessing_for('master_last_day_h5').fit(view, np.arange(20))
    out = prep.transform(view)
    assert prep.mean_.tolist() == [0.0] * 4
    assert prep.scale_.tolist() == [1.0] * 4
    assert np.array_equal(out.materialise(), view.materialise())


# ── LOBench: the setting that is not decided ──────────────────────────────────


def _lobench_bits(seed=15):
    panel = _panel(2, 12, 40, seed=seed)
    meta = {
        'entities': ['asset_001', 'asset_002'],
        'normalization_training_only': {
            'asset_001': {'price_mean': 9.6, 'price_std': 0.31,
                          'volume_mean': 264811.9, 'volume_std': 256517.9},
            'asset_002': {'price_mean': 24.8, 'price_std': 0.61,
                          'volume_mean': 22141.9, 'volume_std': 38288.9},
        },
    }
    return panel, meta


def test_lobench_takes_her_choice_by_default_and_refuses_an_unknown_one():
    # Adelaide, 2026-12-16: undo the source's scaling and refit it per fold.
    assert rule_for('lobench').undo_source_scaling is True
    assert rule_for('lobench').scaling == SCALING_PER_FOLD_MEAN_SD
    assert preprocessing_for('lobench').rule.undo_source_scaling is True
    assert (rule_for('lobench',
                     lobench_source_scaling=LOBENCH_KEEP_SOURCE_SCALING)
            .undo_source_scaling is False)
    with pytest.raises(ValueError, match='lobench_source_scaling'):
        preprocessing_for('lobench', lobench_source_scaling='per_fold')
    with pytest.raises(ValueError, match='LOBench only'):
        rule_for('corporate_bonds',
                 lobench_source_scaling=LOBENCH_KEEP_SOURCE_SCALING)
    assert LOBENCH_SOURCE_SCALING_DEFAULT == LOBENCH_UNDO_AND_REFIT_PER_FOLD


def test_lobench_keeping_the_sources_scaling_changes_nothing():
    panel, meta = _lobench_bits()
    view = _view(panel, n_steps=4)
    prep = preprocessing_for(
        'lobench', meta=meta,
        lobench_source_scaling=LOBENCH_KEEP_SOURCE_SCALING)
    prep.fit(view, np.arange(10))
    assert np.array_equal(prep.transform(view).materialise(),
                          view.materialise())


def test_lobench_undoing_the_sources_scaling_refits_per_fold():
    panel, meta = _lobench_bits()
    view = _view(panel, n_steps=4)
    prep = preprocessing_for(
        'lobench', meta=meta,
        lobench_source_scaling=LOBENCH_UNDO_AND_REFIT_PER_FOLD)
    train_idx = np.arange(0, view.n_samples, 2)
    prep.fit(view, train_idx)

    # The released values multiplied back out, asset by asset, then
    # standardised on this fold's training samples.
    raw = view.materialise().astype(np.float64)
    undone = np.empty_like(raw)
    for row in range(view.n_samples):
        asset = meta['entities'][view.entity[row]]
        s = meta['normalization_training_only'][asset]
        undone[row, :, :20] = raw[row, :, :20] * s['price_std'] + s['price_mean']
        undone[row, :, 20:] = (raw[row, :, 20:] * s['volume_std']
                               + s['volume_mean'])
    train_windows = undone[train_idx]
    assert np.allclose(prep.mean_, train_windows.mean(axis=(0, 1)), rtol=1e-8)
    assert np.allclose(prep.scale_, train_windows.std(axis=(0, 1)), rtol=1e-8)

    out = prep.transform(view).materialise()
    expected = (undone - prep.mean_) / prep.scale_
    assert np.allclose(out, expected, rtol=1e-4, atol=1e-4)


# ── memory ────────────────────────────────────────────────────────────────────


def test_nothing_materialises_more_than_a_few_megabytes():
    """A view whose windows are 31 MB is fitted and read in 1 MB batches."""
    panel = _panel(10, 2000, 8, seed=16)            # 640 KB
    view = _view(panel, n_steps=50, rule='present')
    view.batch_bytes = 1024 ** 2
    assert view.nbytes > 30 * 1024 ** 2
    train_idx = np.arange(0, view.n_samples, 3)

    prep = preprocessing_for('fi2010')
    tracemalloc.start()
    try:
        prep.fit(view, train_idx, block_bytes=512 * 1024)
        fit_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        scaled = prep.transform(view)
        total = 0.0
        count = 0
        for batch in scaled.batches():
            total += float(np.asarray(batch, dtype=np.float64).sum())
            count += batch.shape[0]
            assert batch.nbytes <= 4 * 1024 ** 2
        read_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert count == view.n_samples
    assert np.isfinite(total)
    assert fit_peak < 4 * 1024 ** 2, fit_peak
    assert read_peak < 4 * 1024 ** 2, read_peak

    # The same numbers whatever the block size: the blocks only bound memory.
    whole = preprocessing_for('fi2010').fit(view, train_idx)
    assert np.allclose(whole.mean_, prep.mean_, rtol=1e-10, atol=1e-10)
    assert np.allclose(whole.scale_, prep.scale_, rtol=1e-10, atol=1e-10)


def test_the_lazy_view_never_holds_the_windows():
    """One sample of a 47 MB set of windows is gathered on its own.

    The fixture drops the samples whose window rule cannot build a full window,
    which is what every loader does (`drop_without_full_window=True`,
    `datasets/per_time_step.py:632`). Without that, the first 100 samples of a
    panel ordered by time step are all inside the first 40 time steps, no
    training window exists, and the fit raises instead of fitting on nothing.
    """
    panel = _panel(10, 3000, 8, seed=17)                      # 960 KB
    whole = _view(panel, n_steps=50, rule='present')
    view = whole.take_samples(whole.valid_mask())
    view.batch_bytes = 1024 ** 2
    assert view.n_samples == 10 * (3000 - 49)
    assert view.nbytes > 40 * 1024 ** 2

    tracemalloc.start()
    try:
        prep = preprocessing_for('fi2010').fit(view, np.arange(100),
                                               block_bytes=512 * 1024)
        scaled = prep.transform(view)
        # Gathering one sample does not gather the rest.
        one = scaled[3]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert one.shape == (50, 8)
    assert np.allclose(one, scaled.take_samples([3]).materialise()[0])
    assert peak < 4 * 1024 ** 2, peak


# ── the rules themselves ──────────────────────────────────────────────────────


def test_every_dataset_entry_name_reaches_a_rule():
    names = [
        'lsst', 'ucr_crop', 'beans_bats', 'robo6', 'speck5', 'speck6',
        'speck7', 'fi2010_k10', 'fi2010_k100',
        'fi2010__mid_price_direction_10_events', 'qlib_csi300_alpha158',
        'qlib_csi300_alpha158__label0', 'master_last_day_h5',
        'master_last_day__horizon_10_days', 'corporate_bonds',
        'corporate_bonds__nextretexcwins', 'option_panel_ret_daily',
        'option_panel__ret_short_60m',
    ]
    for name in names:
        assert rule_for(name).name in PREPROCESSING_RULES, name
    assert rule_for('lobench',
                    lobench_source_scaling=LOBENCH_KEEP_SOURCE_SCALING).name \
        == 'lobench'
    with pytest.raises(ValueError, match='no preprocessing rule'):
        rule_for('herg_ki')


def test_every_rule_quotes_its_source():
    for name, rule in PREPROCESSING_RULES.items():
        assert rule.source.strip(), name
        assert rule.scaling in (
            'per_fold_mean_sd', 'non_zero_mean_sd',
            'within_month_rank_normal', 'source_already_scaled'), name


def test_a_two_dimensional_matrix_is_scaled_with_the_same_numbers():
    """The per-time-step tree path hands over (samples, features)."""
    panel = _panel(3, 20, 4, seed=18)
    view = _view(panel, n_steps=4)
    prep = preprocessing_for('fi2010').fit(view, np.arange(20))
    rows = view.last_step()
    out = prep.transform(rows)
    assert out.shape == rows.shape
    assert np.allclose(out, (rows - prep.mean_) / prep.scale_,
                       rtol=1e-5, atol=1e-5)


def test_transform_before_fit_says_so():
    prep = preprocessing_for('lsst')
    with pytest.raises(RuntimeError, match='has not been fitted'):
        prep.transform(np.zeros((2, 3, 4)))


def test_the_record_of_what_was_done():
    panel = _panel(3, 20, 4, seed=19)
    view = _view(panel, n_steps=4)
    prep = preprocessing_for('fi2010').fit(view, np.arange(20))
    record = prep.record()
    assert record['dataset'] == 'fi2010'
    assert record['scaling'] == 'per_fold_mean_sd'
    assert record['n_features_in'] == 4 and record['n_features_out'] == 4
    assert isinstance(prep.identity_bytes(), bytes)
    # Two folds give two identities, so a cache key tells them apart.
    other = preprocessing_for('fi2010').fit(view, np.arange(20, 40))
    assert prep.identity_bytes() != other.identity_bytes()


def test_the_scaler_of_the_vector_path_refuses_a_grid_view():
    from kirby.scaling import FeatureScaler, binary_feature_mask
    panel = _panel(2, 10, 3, seed=20)
    view = _view(panel, n_steps=4)
    for call in (lambda: FeatureScaler().fit(view),
                 lambda: FeatureScaler().fit(panel),
                 lambda: binary_feature_mask(view)):
        with pytest.raises(ValueError, match='PerFoldPreprocessing'):
            call()


def test_the_vector_path_itself_is_unchanged():
    from kirby.scaling import FeatureScaler, binary_feature_mask
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(21)
    X = rng.normal(size=(50, 7))
    ours = FeatureScaler().fit(X)
    theirs = StandardScaler().fit(X)
    assert np.array_equal(ours.mean_, theirs.mean_)
    assert np.array_equal(ours.scale_, theirs.scale_)
    assert np.array_equal(ours.transform(X), theirs.transform(X))
    assert not binary_feature_mask(X).any()


def test_fitting_without_train_idx_reads_every_sample():
    panel = _panel(3, 20, 4, seed=22)
    view = _view(panel, n_steps=4)
    whole = PerFoldPreprocessing(rule_for('fi2010')).fit(view)
    every = PerFoldPreprocessing(rule_for('fi2010')).fit(
        view, np.arange(view.n_samples))
    assert np.allclose(whole.mean_, every.mean_)
    assert np.allclose(whole.scale_, every.scale_)


# ── the training-label transforms of Qlib and MASTER ──────────────────────────


def _days(n_days, per_day, seed, nan_share=0.0, dtype=np.float64):
    """Labels and the period of each sample: `per_day` stocks on `n_days` days."""
    rng = np.random.default_rng(seed)
    periods = np.repeat(np.arange(n_days), per_day)
    labels = rng.normal(0.001, 0.03, periods.size).astype(dtype)
    if nan_share:
        labels[rng.random(labels.size) < nan_share] = np.nan
    return labels, periods


def test_qlib_day_zscore_is_the_sources_own_two_lines():
    # qlib/utils/data.py:34-35, "(x - x.mean()).div(x.std())", grouped by
    # datetime (processor.py:322). pandas skips a NaN and divides by n-1.
    labels, periods = _days(6, 90, seed=30, nan_share=0.04)
    out = cs_zscore_per_day(labels, periods)
    for day in np.unique(periods):
        rows = periods == day
        kept = labels[rows][np.isfinite(labels[rows])]
        expected = (labels[rows] - kept.mean()) / kept.std(ddof=1)
        assert np.allclose(out[rows], expected, equal_nan=True)
    # Each day's finite labels come out centred, with spread 1 at ddof=1.
    for day in np.unique(periods):
        finite = out[(periods == day) & np.isfinite(out)]
        assert abs(float(finite.mean())) < 1e-12
        assert abs(float(finite.std(ddof=1)) - 1.0) < 1e-12


def test_qlib_day_rank_norm_is_the_sources_own_three_lines():
    # processor.py:355-358: rank(pct=True), minus 0.5, times 3.46.
    labels, periods = _days(5, 60, seed=31, nan_share=0.05)
    labels[periods == 2] = np.round(labels[periods == 2], 2)   # ties
    out = cs_rank_norm_per_day(labels, periods)
    from scipy.stats import rankdata
    for day in np.unique(periods):
        rows = np.flatnonzero(periods == day)
        finite = np.isfinite(labels[rows])
        pct = rankdata(labels[rows][finite]) / finite.sum()
        assert np.allclose(out[rows[finite]], (pct - 0.5) * 3.46)
        assert np.all(np.isnan(out[rows[~finite]]))
    # Ties share one value, which is what rank(pct=True) with the default
    # 'average' method does.
    rows = np.flatnonzero(periods == 2)
    for value in np.unique(labels[rows][np.isfinite(labels[rows])]):
        same = rows[labels[rows] == value]
        assert len(np.unique(out[same])) == 1


def test_master_drops_the_2_5_percent_at_each_end_of_a_day():
    # base_model.py:22, "percent_2_5 = int(0.025*N)", and :24,
    # "filtered_indices = indices[percent_2_5:-percent_2_5]".
    labels, periods = _days(4, 200, seed=32)
    mask = master_drop_extreme_per_day(labels, periods)
    cut = int(MASTER_DROP_EXTREME_SHARE * 200)
    assert cut == 5
    for day in np.unique(periods):
        rows = np.flatnonzero(periods == day)
        assert int(mask[rows].sum()) == 200 - 2 * cut
        order = np.argsort(labels[rows])
        assert not mask[rows[order[:cut]]].any()      # the 5 smallest
        assert not mask[rows[order[-cut:]]].any()     # the 5 largest
        assert mask[rows[order[cut:-cut]]].all()


def test_a_master_day_under_40_labels_empties_as_the_source_empties_it():
    # int(0.025*N) is 0 below 40 labels, and indices[0:-0] is the empty slice,
    # so the source's own code drops every label of such a day.
    labels, periods = _days(3, 12, seed=33)
    mask = master_drop_extreme_per_day(labels, periods)
    assert not mask.any()
    out = PerFoldLabelTransform(label_rule_for('master_last_day')
                               ).training_labels(labels, periods)
    assert out.index.shape[0] == 0
    assert out.n_days == 3 and out.n_days_emptied == 3


def test_master_zscores_the_labels_that_survived_the_drop():
    # base_model.py:110-112: drop_extreme, then zscore, both inside one day.
    labels, periods = _days(5, 120, seed=34)
    out = PerFoldLabelTransform(label_rule_for('master_last_day')
                                ).training_labels(labels, periods)
    cut = int(MASTER_DROP_EXTREME_SHARE * 120)
    assert out.n_dropped == 5 * 2 * cut
    for day in np.unique(periods):
        kept = np.flatnonzero(periods[out.index] == day)
        raw = labels[out.index[kept]]
        assert np.allclose(out.labels[kept],
                           (raw - raw.mean()) / raw.std(ddof=1))


def test_the_day_is_the_period_the_splitter_is_given():
    # The transform groups by the same array WalkForwardGroupSplit takes as
    # groups, so one fold's training labels are normalised within the days that
    # fold trains on, and the statistics of a day read that fold's training
    # samples of that day only.
    from kirby.timeseries import WalkForwardGroupSplit
    labels, periods = _days(12, 50, seed=35)
    folds = WalkForwardGroupSplit(n_splits=5, gap=1).split_list(
        np.zeros(labels.shape[0]), groups=periods)
    transform = label_transform_for('qlib_csi300_alpha158',
                                    qlib_label_transform=QLIB_LABEL_CS_ZSCORE)
    for train_idx, _ in folds:
        out = transform.training_labels(labels, periods, train_idx)
        assert np.array_equal(out.index, train_idx)
        for day in np.unique(periods[train_idx]):
            rows = np.flatnonzero(periods[train_idx] == day)
            raw = labels[train_idx[rows]]
            assert np.allclose(out.labels[rows],
                               (raw - raw.mean()) / raw.std(ddof=1))


def test_a_held_out_block_has_no_way_through_the_transform():
    # There is no method that transforms a held-out label: training_labels is
    # the only entry point, it is given the training positions, and it never
    # writes into the label array it was handed.
    from kirby.timeseries import WalkForwardGroupSplit
    labels, periods = _days(12, 40, seed=36)
    stored = labels.copy()
    train_idx, test_idx = next(iter(WalkForwardGroupSplit(
        n_splits=5, gap=0).split(np.zeros(labels.shape[0]), groups=periods)))
    for transform in (label_transform_for('master_last_day'),
                      label_transform_for(
                          'qlib_csi300_alpha158',
                          qlib_label_transform=QLIB_LABEL_CS_RANK_NORM)):
        out = transform.training_labels(labels, periods, train_idx)
        assert np.array_equal(labels, stored, equal_nan=True)
        assert np.all(np.isin(out.index, train_idx))
        assert not np.any(np.isin(out.index, test_idx))
        assert transform.record()['held_out_labels_transformed'] is False
    public = [name for name in dir(PerFoldLabelTransform)
              if not name.startswith('_')]
    assert sorted(public) == ['record', 'training_labels',
                              'transforms_anything']


def test_qlib_takes_the_zscore_she_chose_and_still_accepts_the_rank():
    # Adelaide, 2026-12-16: "I'd take the z-score - fine do this, implement it
    # now". Her Qlib entry runs LightGBM and LSTM, and Qlib's own rule would
    # give the tree the z-score and the network the rank, so the two models
    # would be fitted to different labels; one value goes to both.
    assert QLIB_LABEL_TRANSFORM_DEFAULT == QLIB_LABEL_CS_ZSCORE
    assert label_rule_for('qlib_csi300_alpha158').transform \
        == QLIB_LABEL_CS_ZSCORE
    assert label_transform_for('qlib_csi300_alpha158__label').rule.transform \
        == QLIB_LABEL_CS_ZSCORE
    assert label_rule_for('qlib_csi300_alpha158',
                          qlib_label_transform=QLIB_LABEL_CS_RANK_NORM
                          ).transform == QLIB_LABEL_CS_RANK_NORM
    with pytest.raises(ValueError, match='cs_zscore_per_day'):
        label_rule_for('qlib_csi300_alpha158', qlib_label_transform='zscore')
    for name in QLIB_LABEL_TRANSFORMS:
        rule = label_rule_for('qlib_csi300_alpha158',
                              qlib_label_transform=name)
        assert rule.transform == name
        assert not rule.drops_samples
    with pytest.raises(ValueError, match='Qlib\'s only'):
        label_rule_for('master_last_day',
                       qlib_label_transform=QLIB_LABEL_CS_ZSCORE)


def test_every_other_dataset_hands_its_labels_back_as_stored():
    labels, periods = _days(6, 30, seed=37, nan_share=0.1)
    for dataset in ('lsst', 'ucr_crop', 'beans_bats', 'robo6', 'speck',
                    'fi2010_k10', 'lobench', 'corporate_bonds',
                    'option_panel__ret_daily'):
        transform = label_transform_for(dataset)
        assert transform.rule.transform == LABEL_UNCHANGED
        assert not transform.transforms_anything
        out = transform.training_labels(labels, periods, np.arange(60))
        assert np.array_equal(out.labels, labels[:60], equal_nan=True)
        assert np.array_equal(out.index, np.arange(60))
        # A dataset with no label transform needs no periods at all.
        assert np.array_equal(
            transform.training_labels(labels).labels, labels, equal_nan=True)


def test_a_transformed_dataset_refuses_to_run_without_the_periods():
    labels, _ = _days(6, 50, seed=38)
    for transform in (label_transform_for('master_last_day'),
                      label_transform_for(
                          'qlib_csi300_alpha158',
                          qlib_label_transform=QLIB_LABEL_CS_ZSCORE)):
        with pytest.raises(ValueError, match='period of every sample'):
            transform.training_labels(labels)
        with pytest.raises(ValueError, match='labels and'):
            transform.training_labels(labels, np.zeros(3))
        with pytest.raises(ValueError, match='one label per sample'):
            transform.training_labels(labels.reshape(6, 50), np.zeros(300))
