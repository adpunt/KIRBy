#!/usr/bin/env python3
"""Her transformations of per-series and per-time-step input into vector views.

What one test checks is named in its own docstring. The four things this file
exists for:

1. the two transformations that were copied from framework experiment f41 --
   the statistic set and the signatures -- return exactly what f41's own
   functions return, on the same input;
2. the four places her tables differ from f41 are her way: QUANT on
   per-time-step input is interval depth 1, the statistic set on per-time-step
   input is 3 features per feature of the panel, tsfresh extracts the
   comprehensive set, and the selected features are chosen inside each fold
   from the fold's training rows alone;
3. a transformation too large to compute, and one that returns 0 features, each
   raise with the feature count and the size in gigabytes in the message, and
   the too-large one raises before a single window is gathered;
4. the lagged targets read only labels known strictly before the sample's own
   time step, and the calendar variables are her six fields with no year.

Every array here is small: the largest panel is 4 entities x 60 time steps x 4
features.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
_F41 = os.path.join(os.path.dirname(__file__), 'experiments', 'framework')

from kirby.timeseries import WindowedView  # noqa: E402
from kirby.timeseries.transform_base import (  # noqa: E402
    KIND_CATCH22,
    KIND_QUANT,
    KIND_SIGNATURES,
    KIND_TSFRESH_ALL,
    KIND_TSFRESH_SELECTED,
    KIND_TSF_SET,
    KINDS_REFUSING_MISSING_VALUES,
    Transformation,
    TransformationGivesNoFeatures,
    TransformationNotAvailable,
    TransformationTooLarge,
    VectorView,
    feature_matrix_gigabytes,
    gather_features_first,
    rows_per_chunk,
)
from kirby.timeseries.transform_calendar import (  # noqa: E402
    CALENDAR_VIEW_NAME,
    DATE_VARIABLES,
    calendar_support,
    calendar_variables,
    calendar_view,
)
from kirby.timeseries.transform_kernels import (  # noqa: E402
    n_signature_features,
    signatures_numpy,
    tsf_bounds_whole_halves_quarters,
    tsf_bounds_whole_window,
    tsf_set,
    tsf_statistic_names,
)
from kirby.timeseries.transform_lagged import (  # noqa: E402
    COORDINATE_GRID,
    LAGGED_TARGET_VIEW_NAME,
    label_rule_for,
    lagged_target_matrix,
    lagged_target_view,
)
from kirby.timeseries.transform_per_series import (  # noqa: E402
    PER_SERIES_TRANSFORMATIONS,
    per_series_transformation,
    per_series_view_factories,
)
from kirby.timeseries.transform_per_time_step import (  # noqa: E402
    PER_TIME_STEP_TRANSFORMATIONS,
    PER_TIME_STEP_WINDOW_TRANSFORMATIONS,
    per_time_step_transformation,
    per_time_step_view_factories,
)


def _f41_per_series():
    """f41's per-series script, imported to compare the two ported functions.

    Importing it takes 0.23 s and loads no heavy library (measured
    2026-12-16). It does turn warnings off for the whole process, which is why
    it is imported inside the tests that need it and not at the top.
    """
    if _F41 not in sys.path:
        sys.path.insert(0, _F41)
    import f41_per_series_model_scores as ps
    return ps


def _f41_transform():
    if _F41 not in sys.path:
        sys.path.insert(0, _F41)
    import f41_transform_to_vector_scores as tv
    return tv


def _series(n_samples=6, n_features=3, n_steps=16, seed=0):
    """(samples, time steps, features), the order a KIRBy view holds."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_samples, n_steps, n_features))


def _features_first(view):
    return np.ascontiguousarray(np.asarray(view).transpose(0, 2, 1),
                                dtype=np.float64)


# ───────────────────────── the two ported transformations ─────────────────


def test_statistic_set_matches_f41_on_the_same_input():
    """Her "TSF set: mean, standard deviation, slope", against f41's own code.

    f41 computes it over the whole series, its two halves and its four
    quarters: 21 features per feature of the panel, which is the number her
    per-series table gives.
    """
    ps = _f41_per_series()
    X = _features_first(_series(n_samples=7, n_features=3, n_steps=24))
    mine = tsf_set(X)
    theirs = ps.tsf_set(X)
    assert mine.shape == theirs.shape == (7, 3 * 21)
    assert np.array_equal(mine, theirs)


def test_statistic_set_over_the_whole_window_only_is_three_per_feature():
    """Brief section 5: "mean, SD and slope over the last N time steps only".

    The first three blocks of f41's output are the whole series, so her
    per-time-step row is f41's output cut to its first 3 features per feature of
    the panel.
    """
    ps = _f41_per_series()
    X = _features_first(_series(n_samples=5, n_features=4, n_steps=12))
    whole_window = tsf_set(X, tsf_bounds_whole_window(12))
    assert whole_window.shape == (5, 4 * 3)
    assert np.array_equal(whole_window, ps.tsf_set(X)[:, :4 * 3])


def test_statistic_set_values_on_a_straight_line():
    """Mean, standard deviation (ddof 0) and slope, checked by hand."""
    steps = np.arange(5, dtype=np.float64)
    X = steps.reshape(1, 1, 5)                       # one sample, one feature
    out = tsf_set(X, [(0, 5)])
    assert out.shape == (1, 3)
    assert out[0, 0] == pytest.approx(2.0)           # mean of 0..4
    assert out[0, 1] == pytest.approx(np.std(steps))
    assert out[0, 2] == pytest.approx(1.0)           # one unit per time step


def test_statistic_set_names_say_statistic_interval_and_feature():
    names = tsf_statistic_names(['price', 'volume'], [(0, 12)])
    assert names == ['price__mean__0_12', 'volume__mean__0_12',
                     'price__standard_deviation__0_12',
                     'volume__standard_deviation__0_12',
                     'price__slope__0_12', 'volume__slope__0_12']


def test_signatures_match_f41_and_the_width_formula():
    """The numpy port of aeon's SignatureTransformer, against f41's own code."""
    ps = _f41_per_series()
    tv = _f41_transform()
    X = _features_first(_series(n_samples=4, n_features=2, n_steps=16))
    mine = signatures_numpy(X)
    theirs = ps.signatures_numpy(X)
    assert np.array_equal(mine, theirs)
    assert mine.shape[1] == n_signature_features(2) == tv.n_signature_features(2)


def test_the_signature_width_is_known_without_any_data():
    """The size check reads the formula, so no window is gathered to count.

    Corporate bonds' 81 features give 686,555,250 features per sample, which is
    the number the chat that mapped f41 recorded.
    """
    assert n_signature_features(81) == 686_555_250
    assert n_signature_features(221) > 36_000_000_000


# ───────────────────────── her tables against f41 ─────────────────────────


def test_her_two_tables_hold_the_rows_this_code_builds():
    """Six rows on per-series input, and two more on per-time-step input."""
    assert PER_SERIES_TRANSFORMATIONS == (
        KIND_QUANT, KIND_TSFRESH_ALL, KIND_TSF_SET, KIND_TSFRESH_SELECTED,
        KIND_CATCH22, KIND_SIGNATURES)
    assert PER_TIME_STEP_WINDOW_TRANSFORMATIONS == PER_SERIES_TRANSFORMATIONS
    assert PER_TIME_STEP_TRANSFORMATIONS[-2:] == (
        LAGGED_TARGET_VIEW_NAME, CALENDAR_VIEW_NAME)


def test_the_statistic_set_differs_between_the_two_tables():
    """21 features per feature of the panel on per-series, 3 on per-time-step."""
    per_series = per_series_transformation(KIND_TSF_SET, 16)
    per_time_step = per_time_step_transformation(KIND_TSF_SET, 16)
    assert per_series.tsf_bounds == tsf_bounds_whole_halves_quarters(16)
    assert per_time_step.tsf_bounds == [(0, 16)]
    assert per_series.n_features_probe(None, 5) == 5 * 21
    assert per_time_step.n_features_probe(None, 5) == 5 * 3


def test_quant_is_interval_depth_6_on_per_series_and_1_on_per_time_step():
    """Brief section 5: "QUANT on T: quantiles over the whole last-N window
    only (interval depth 1)". Her per-series table's first value is 6."""
    assert per_series_transformation(KIND_QUANT, 20).interval_depth == 6
    assert per_time_step_transformation(KIND_QUANT, 20).interval_depth == 1
    assert per_series_transformation(KIND_QUANT, 20).quantile_divisor == 4
    assert per_time_step_transformation(KIND_QUANT, 20).quantile_divisor == 4


def test_tsfresh_extracts_the_comprehensive_set_in_both_tables():
    """Brief section 5: "tsfresh 'all of it' is the comprehensive set", and the
    selected features are "TSFreshRelevant on the comprehensive set". f41
    extracted the efficient set, which she allowed for f41 alone."""
    for build in (per_series_transformation, per_time_step_transformation):
        for kind in (KIND_TSFRESH_ALL, KIND_TSFRESH_SELECTED):
            assert build(kind, 20).tsfresh_parameters == 'comprehensive'


def test_only_the_selected_features_view_reads_labels():
    for kind in PER_SERIES_TRANSFORMATIONS:
        reads = per_series_transformation(kind, 16).reads_labels
        assert reads == (kind == KIND_TSFRESH_SELECTED)


def test_the_three_aeon_kinds_are_named_as_refusing_missing_values():
    """aeon raises on a missing value, so those views need a filled view."""
    assert set(KINDS_REFUSING_MISSING_VALUES) == {
        KIND_QUANT, KIND_CATCH22, KIND_TSFRESH_ALL, KIND_TSFRESH_SELECTED}


# ───────────────────────── reading a view in chunks ─────────────────────────


def _panel_and_view(n_entities=4, n_steps=30, n_features=3, n_window=5,
                    seed=3):
    rng = np.random.default_rng(seed)
    panel = rng.normal(size=(n_entities, n_steps, n_features))
    entity = np.repeat(np.arange(n_entities), n_steps - n_window + 1)
    time_step = np.tile(np.arange(n_window - 1, n_steps), n_entities)
    view = WindowedView(panel, entity, time_step, n_window,
                        'calendar_ffill_bfill')
    return panel, view


def test_a_windowed_view_is_gathered_as_features_first():
    """Every library here reads (samples, features, time steps)."""
    _, view = _panel_and_view()
    block = gather_features_first(view, [0, 1, 2])
    assert block.shape == (3, view.shape[-1], view.n_steps)
    assert np.array_equal(block.transpose(0, 2, 1), view[np.array([0, 1, 2])]
                          .materialise())


def test_one_chunk_of_windows_stays_under_the_chunk_size():
    """f41's rule: one chunk of windows under 256 MiB as float64."""
    assert rows_per_chunk(144, 100, chunk_bytes=256 * 2 ** 20) == 2330
    # The signatures keep their OUTPUT under the limit instead, so a chunk of a
    # wide panel is far smaller.
    assert rows_per_chunk(81, 12, kind=KIND_SIGNATURES,
                          chunk_bytes=256 * 2 ** 20) == 1


def test_a_view_in_many_chunks_equals_the_same_view_in_one():
    """A `WindowedView` is read a batch at a time and never held whole."""
    _, view = _panel_and_view()
    one = Transformation(KIND_TSF_SET, tsf_bounds=[(0, view.n_steps)])
    many = Transformation(KIND_TSF_SET, tsf_bounds=[(0, view.n_steps)],
                          chunk_bytes=view.shape[-1] * view.n_steps * 8)
    index = np.arange(view.shape[0])

    def get_chunk(a, b):
        return gather_features_first(view, index[a:b])

    whole = one.run(get_chunk, len(index), view.shape[-1], view.n_steps, True)
    parts = many.run(get_chunk, len(index), view.shape[-1], view.n_steps, True)
    assert many.notes['chunks_train'] == len(index)
    assert one.notes['chunks_train'] == 1
    assert np.allclose(whole, parts)


# ───────────────────────── the per-fold factory ─────────────────────────


def test_a_label_free_view_is_computed_once_and_sliced_per_fold():
    """The statistic set learns nothing from the data, so every fold's rows are
    rows of one matrix."""
    X = _series(n_samples=20, n_features=2, n_steps=12)
    views = per_series_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_TSF_SET])
    factory = views[KIND_TSF_SET]
    train_idx = np.arange(0, 15)
    val_idx = np.arange(15, 20)
    train_features, held_out_features = factory(train_idx, val_idx, None)
    assert train_features.shape == (15, 2 * 21)
    assert held_out_features.shape == (5, 2 * 21)
    whole = tsf_set(_features_first(X))
    assert np.allclose(train_features, whole[train_idx], atol=1e-6)
    assert np.allclose(held_out_features, whole[val_idx], atol=1e-6)
    assert factory.dtype == np.float32


def test_a_per_fold_prepare_step_is_called_once_per_fold():
    """The seam the per-fold preprocessing needs: with a `prepare` given, a
    transformation is computed on that fold's own view."""
    X = _series(n_samples=12, n_features=2, n_steps=8)
    seen = []

    def prepare(view, train_idx, val_idx):
        seen.append((len(train_idx), len(val_idx)))
        return np.asarray(view) * 2.0

    views = per_series_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_TSF_SET],
        prepare=prepare)
    train_features, _ = views[KIND_TSF_SET](np.arange(9), np.arange(9, 12))
    assert seen == [(9, 3)]
    doubled = tsf_set(_features_first(X * 2.0))
    assert np.allclose(train_features, doubled[np.arange(9)], atol=1e-5)


def test_the_held_out_rows_never_change_the_training_rows():
    """Two folds of the same dataset give the same features for a sample that
    is in the training part of both."""
    X = _series(n_samples=16, n_features=2, n_steps=8)
    views = per_series_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_TSF_SET])
    first, _ = views[KIND_TSF_SET](np.arange(0, 12), np.arange(12, 16))
    views2 = per_series_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_TSF_SET])
    second, _ = views2[KIND_TSF_SET](np.arange(0, 8), np.arange(8, 16))
    assert np.allclose(first[:8], second[:8])


# ───────────────────────── a view that failed ─────────────────────────


class _PanelThatRefusesToBeRead:
    """A stand-in for a panel, to prove the size check reads no window."""

    shape = (10_000, 12, 81)
    ndim = 3
    dtype = np.dtype(np.float32)

    def __getitem__(self, key):
        raise AssertionError('the size check gathered a window')

    def __array__(self, dtype=None):
        raise AssertionError('the size check gathered a window')


def test_a_view_too_large_is_refused_before_a_window_is_gathered():
    """Brief section 5: "Keep f41's size check before computing. A
    transformation too large to compute ... is recorded as failed for that
    dataset with its size"."""
    view = _PanelThatRefusesToBeRead()
    factory = VectorView(KIND_SIGNATURES,
                         Transformation(KIND_SIGNATURES), view,
                         max_feature_matrix_gb=32.0)
    with pytest.raises(TransformationTooLarge) as caught:
        factory.check_size()
    failure = caught.value
    assert failure.n_features == n_signature_features(81)
    assert failure.gigabytes == pytest.approx(
        feature_matrix_gigabytes(n_signature_features(81), 10_000))
    assert 'GB as float64, above the limit' in str(failure)
    assert failure.record()['reason'] == 'too_large'
    assert failure.record()['view'] == KIND_SIGNATURES


def test_with_no_limit_the_size_check_refuses_nothing():
    """f41's own behaviour when its limit is not passed."""
    factory = VectorView(KIND_SIGNATURES, Transformation(KIND_SIGNATURES),
                         _PanelThatRefusesToBeRead(),
                         max_feature_matrix_gb=None)
    n_features, gigabytes = factory.check_size()
    assert n_features == n_signature_features(81)
    assert gigabytes > 0


def test_a_view_of_no_features_is_refused_with_its_size():
    """tsfresh's selection can choose 0 features, as it does on Speck."""

    class _NoFeatures(Transformation):
        def run(self, get_chunk, n, c, T, fit, y=None):
            return np.zeros((n, 0))

    X = _series(n_samples=8, n_features=2, n_steps=8)
    factory = VectorView('empty', _NoFeatures(KIND_TSF_SET,
                                              tsf_bounds=[(0, 8)]), X,
                         max_feature_matrix_gb=None)
    with pytest.raises(TransformationGivesNoFeatures) as caught:
        factory(np.arange(6), np.arange(6, 8))
    assert caught.value.n_features == 0
    assert caught.value.record()['reason'] == 'no_features'


def test_a_failure_carries_what_a_run_records():
    factory = VectorView(KIND_SIGNATURES, Transformation(KIND_SIGNATURES),
                         _PanelThatRefusesToBeRead(),
                         max_feature_matrix_gb=1.0)
    with pytest.raises(TransformationTooLarge) as caught:
        factory(np.arange(5), np.arange(5, 10))
    record = caught.value.record()
    assert set(record) == {'view', 'transformation', 'reason', 'n_features',
                           'feature_matrix_gb_float64', 'error'}
    assert record['transformation'] == KIND_SIGNATURES


# ───────────────────────── lagged targets ─────────────────────────


def test_lagged_targets_use_only_labels_known_strictly_before_t():
    """Corporate bonds' rule: the label at month t is the return during month
    t+1, so it is known at t+1 and a sample at month t reads back from t-2.

    Brief section 5: "only labels whose known time is strictly before t. For
    bonds that is the label from two months back or earlier, as she approved".
    """
    n_entities, n_steps = 2, 8
    entity = np.repeat(np.arange(n_entities), n_steps)
    time_step = np.tile(np.arange(n_steps), n_entities)
    value = entity * 100.0 + time_step            # the label names its own cell
    out = lagged_target_matrix(
        labelled_entity=entity, labelled_time_step=time_step,
        labelled_value=value, query_entity=np.zeros(n_steps, dtype=np.int64),
        query_time_step=np.arange(n_steps), n_lags=3,
        coordinate=COORDINATE_GRID, horizon=1, n_entities=n_entities)
    assert out.shape == (n_steps, 3)
    assert np.all(np.isnan(out[0])) and np.all(np.isnan(out[1]))
    assert out[2, 0] == 0.0 and np.isnan(out[2, 1])
    assert list(out[5]) == [3.0, 2.0, 1.0]
    assert list(out[7]) == [5.0, 4.0, 3.0]


def test_lagged_targets_never_cross_an_entity():
    """Entity 1's oldest lags are missing, not entity 0's labels."""
    n_entities, n_steps = 2, 6
    entity = np.repeat(np.arange(n_entities), n_steps)
    time_step = np.tile(np.arange(n_steps), n_entities)
    value = entity * 100.0 + time_step
    out = lagged_target_matrix(
        labelled_entity=entity, labelled_time_step=time_step,
        labelled_value=value, query_entity=np.ones(3, dtype=np.int64),
        query_time_step=np.array([0, 1, 4]), n_lags=2,
        coordinate=COORDINATE_GRID, horizon=1, n_entities=n_entities)
    assert np.all(np.isnan(out[0])) and np.all(np.isnan(out[1]))
    assert list(out[2]) == [102.0, 101.0]


def test_the_label_rule_of_each_panel_is_f41s():
    """f41's LABEL_RULES, with the horizon of the entry where f41 has none."""
    assert label_rule_for('corporate_bonds')[:2] == (COORDINATE_GRID, 1)
    assert label_rule_for('qlib_csi300_alpha158')[:2] == (COORDINATE_GRID, 2)
    assert label_rule_for('master_last_day')[:2] == (COORDINATE_GRID, 5)
    # The brief makes every MASTER horizon its own dataset entry.
    assert label_rule_for('master_last_day', horizon=10)[:2] == (
        COORDINATE_GRID, 10)
    # FI-2010's delay is the task's own horizon in snapshots.
    with pytest.raises(ValueError):
        label_rule_for('fi2010')
    assert label_rule_for('fi2010', horizon=3)[1] == 3
    # The option panel's delay comes from the label's end date.
    with pytest.raises(ValueError):
        label_rule_for('option_panel', horizon=1)


def test_the_lagged_target_view_is_one_feature_per_lag():
    """Brief section 3: N sets both the "last N time steps" transformations and
    the number of lagged targets."""
    n_entities, n_steps, n_lags = 3, 10, 4
    entity = np.repeat(np.arange(n_entities), n_steps)
    time_step = np.tile(np.arange(n_steps), n_entities)
    value = entity * 100.0 + time_step
    factory = lagged_target_view(
        panel='corporate_bonds', n_lags=n_lags, n_entities=n_entities,
        labelled_entity=entity, labelled_time_step=time_step,
        labelled_value=value, query_entity=entity, query_time_step=time_step)
    train_idx = np.arange(0, 20)
    val_idx = np.arange(20, 30)
    train_features, held_out_features = factory(train_idx, val_idx, value[:20])
    assert train_features.shape == (20, n_lags)
    assert held_out_features.shape == (10, n_lags)
    assert factory.feature_names() == ['lagged_target_1', 'lagged_target_2',
                                       'lagged_target_3', 'lagged_target_4']
    assert factory.settings()['known_strictly_before_t'] is True


# ───────────────────────── calendar variables ─────────────────────────


def test_calendar_variables_are_her_six_fields_and_no_year():
    """Brief section 5: "weekday, day of month, month, quarter, day of year,
    week. No year"."""
    assert DATE_VARIABLES == ('weekday', 'day_of_month', 'month', 'quarter',
                              'day_of_year', 'iso_week')
    assert 'year' not in DATE_VARIABLES
    dates = np.array(['2020-01-01', '2020-07-04', '2021-12-31'],
                     dtype='datetime64[D]')
    out = calendar_variables(dates, np.array([0, 1, 2]))
    assert out.shape == (3, 6)
    # 1 January 2020 was a Wednesday: pandas counts Monday as 0.
    assert list(out[0]) == [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert out[1, 2] == 7.0 and out[1, 3] == 3.0
    assert out[2, 1] == 31.0 and out[2, 2] == 12.0


def test_calendar_variables_of_repeated_time_steps_are_the_same_row():
    """They are computed once per time step the samples use, not once per
    sample: MASTER has 3,649 time steps and 1,056,888 samples."""
    dates = np.array(['2020-03-02', '2020-03-03'], dtype='datetime64[D]')
    out = calendar_variables(dates, np.array([0, 1, 0, 1, 0]))
    assert np.array_equal(out[0], out[2])
    assert np.array_equal(out[0], out[4])
    assert not np.array_equal(out[0], out[1])


def test_the_two_panels_with_no_calendar_view_say_why():
    """FI-2010 has no calendar view at all, which is her decision; LOBench's
    stored time axis holds no date, so her six fields cannot be computed."""
    assert calendar_support('corporate_bonds') == ('date_fields', None)
    support, reason = calendar_support('fi2010')
    assert support == 'none' and 'slot numbers within a day' in reason
    support, reason = calendar_support('lobench')
    assert support == 'no_dates' and 'seconds counted from midnight' in reason
    for panel in ('fi2010', 'lobench'):
        with pytest.raises(TransformationNotAvailable):
            calendar_view(panel=panel, time_of_time_step=None,
                          time_step=np.arange(3))


def test_the_calendar_view_is_a_per_fold_factory():
    dates = np.array(['2020-01-01', '2020-01-02', '2020-01-03'],
                     dtype='datetime64[D]')
    factory = calendar_view(panel='corporate_bonds', time_of_time_step=dates,
                            time_step=np.array([0, 1, 2, 0, 1, 2]))
    train_features, held_out_features = factory(np.arange(4), np.arange(4, 6))
    assert train_features.shape == (4, 6)
    assert held_out_features.shape == (2, 6)
    assert factory.feature_names() == list(DATE_VARIABLES)


# ──────── what the loader records for those two rows, and how it travels ────


def _fake_panel(name, *, n_entities=3, n_time_steps=6, n_features=2,
                time=None, time_end=None):
    """A `_Panel` of the shape the loader builds, with no file read.

    Only the three things `_lagged_and_calendar_inputs` reads are real: the
    panel's first axis, its present cells and its `extra` files.
    """
    from kirby.datasets.per_time_step import _Panel
    X = np.ones((n_entities, n_time_steps, n_features), dtype=np.float32)
    extra = {}
    if time is not None:
        extra['time'] = time
    if time_end is not None:
        extra['time_end'] = time_end
    return _Panel(name=name, folder=None, panel=X,
                  present=np.ones((n_entities, n_time_steps), bool),
                  period_of_time_step=np.arange(n_time_steps),
                  feature_names=[], meta={}, panel_id='fake', extra=extra)


def _inputs_of(entry_name, **panel_kwargs):
    from kirby.datasets.per_time_step import (PER_TIME_STEP_ENTRIES,
                                              _lagged_and_calendar_inputs)
    entry = PER_TIME_STEP_ENTRIES[entry_name]
    panel = _fake_panel(entry.panel, **panel_kwargs)
    entity = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    time_step = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    value = np.arange(6, dtype=np.float64)
    return entry, _lagged_and_calendar_inputs(
        entry, panel, labelled_entity=entity, labelled_time_step=time_step,
        labelled_value=value, query_entity=entity, query_time_step=time_step)


def test_every_entry_records_a_delay_its_own_label_rule_accepts():
    """`label_rule_for` refuses a missing FI-2010 horizon and refuses any
    horizon at all for the option panel, so every one of the 22 entries has to
    carry the right one. The delay recorded is in the rule's own coordinate,
    which is not the walk-forward gap."""
    from kirby.datasets.per_time_step import PER_TIME_STEP_ENTRIES
    expected = {
        'fi2010': ('rank', {1, 2, 3, 5, 10}),
        'lobench': ('rank', {5}),
        'qlib_csi300_alpha158': (COORDINATE_GRID, {2}),
        'master_last_day': (COORDINATE_GRID, {2, 5, 7, 10}),
        'corporate_bonds': (COORDINATE_GRID, {1}),
        'option_panel': ('dates', {0}),
    }
    assert len(PER_TIME_STEP_ENTRIES) == 22
    for name, entry in PER_TIME_STEP_ENTRIES.items():
        _, inputs = _inputs_of(name)
        coordinate, horizon, _ = label_rule_for(
            entry.panel, horizon=inputs['label_horizon'])
        want_coordinate, want_horizons = expected[entry.panel]
        assert coordinate == want_coordinate, name
        assert horizon in want_horizons, (name, horizon)
    # The two numbers that differ from the walk-forward gap on the same entry.
    assert PER_TIME_STEP_ENTRIES[
        'lobench__trend_h5_th0_0003'].label_horizon == 0
    assert PER_TIME_STEP_ENTRIES[
        'fi2010__mid_price_direction_100_events'].label_horizon == 0
    assert _inputs_of('fi2010__mid_price_direction_100_events'
                      )[1]['label_horizon'] == 10
    # The option panel reads the label's own end date, so there is no number.
    assert _inputs_of('option_panel__ret')[1]['label_horizon'] is None


def test_the_rank_array_is_recorded_only_where_the_rule_counts_states():
    """FI-2010 and LOBench count the delay in present states of the entity's own
    stream, so their inputs carry the rank of every cell; the other four count
    time steps of the panel or dates, and carry none."""
    for name in ('fi2010__mid_price_direction_10_events',
                 'lobench__trend_h5_th0_0003'):
        _, inputs = _inputs_of(name, n_entities=3, n_time_steps=6)
        assert inputs['rank'] is not None
        assert inputs['rank'].shape == (3, 6)
        assert inputs['rank'][0, 0] == 0 and inputs['rank'][0, 5] == 5
    for name in ('qlib_csi300_alpha158__label0', 'master_last_day__horizon_5_days',
                 'corporate_bonds__nextretexcwins', 'option_panel__ret'):
        assert _inputs_of(name)[1]['rank'] is None


def test_only_the_option_panel_records_the_end_date_of_every_label():
    """Its rule is the only one of the six that reads dates: a label becomes
    known at the first month whose feature date is at or after the label's own
    end date."""
    dates = np.array(['2020-01-31', '2020-02-29'], dtype='datetime64[D]')
    ends = np.array(['2020-02-26', '2020-03-25'], dtype='datetime64[D]')
    _, inputs = _inputs_of('option_panel__ret', n_time_steps=2, time=dates,
                           time_end=ends)
    assert np.array_equal(inputs['time_begin'], dates)
    assert np.array_equal(inputs['time_end'], ends)
    _, bonds = _inputs_of('corporate_bonds__nextretexcwins', n_time_steps=2,
                          time=dates)
    assert bonds['time_begin'] is None and bonds['time_end'] is None
    # The calendar view reads the same time axis under its own key.
    assert np.array_equal(bonds['time_of_time_step'], dates)


def test_both_rows_build_from_the_dict_the_loader_returns():
    """`tabular_transformation_views` reads that dict as `meta`."""
    from kirby.find_best_hybrid import tabular_transformation_views
    dates = np.array(['2020-01-31', '2020-02-28'], dtype='datetime64[D]')
    _, inputs = _inputs_of('corporate_bonds__nextretexcwins', n_time_steps=2,
                           time=dates)
    failures = []
    built = tabular_transformation_views(
        np.zeros((6, 12, 2)), input_kind='per_time_step',
        transformations=[LAGGED_TARGET_VIEW_NAME, CALENDAR_VIEW_NAME],
        meta=inputs, failures=failures)
    assert failures == []
    assert sorted(built) == [CALENDAR_VIEW_NAME, LAGGED_TARGET_VIEW_NAME]
    assert built[LAGGED_TARGET_VIEW_NAME].n_features_expected() == 12
    assert built[CALENDAR_VIEW_NAME].n_features_expected() == 6


def test_without_that_dict_both_rows_name_the_call_that_did_not_carry_it():
    """A caller holding a dataset name and no loaded dataset cannot supply the
    panel's labelled cells or its time axis. The run goes on with the other six
    rows and records why these two are absent."""
    from kirby.find_best_hybrid import tabular_transformation_views
    failures = []
    built = tabular_transformation_views(
        np.zeros((6, 12, 2)), input_kind='per_time_step',
        transformations=[LAGGED_TARGET_VIEW_NAME, CALENDAR_VIEW_NAME],
        meta=None, failures=failures)
    assert built == {}
    assert [name for name, _ in failures] == [LAGGED_TARGET_VIEW_NAME,
                                              CALENDAR_VIEW_NAME]
    for _, reason in failures:
        assert 'lagged_and_calendar_inputs' in reason
        assert 'transformation_settings' in reason


def test_a_dict_missing_one_key_names_that_key():
    from kirby.find_best_hybrid import tabular_transformation_views
    _, inputs = _inputs_of('corporate_bonds__nextretexcwins', n_time_steps=2)
    inputs['labelled_value'] = None
    failures = []
    tabular_transformation_views(
        np.zeros((6, 12, 2)), input_kind='per_time_step',
        transformations=[LAGGED_TARGET_VIEW_NAME], meta=inputs,
        failures=failures)
    assert 'labelled_value' in failures[0][1]
    assert 'corporate_bonds' in failures[0][1]


# ───────────────────────── the aeon and tsfresh rows ─────────────────────


aeon = pytest.importorskip('aeon', reason='aeon is needed for QUANT, catch22 '
                                          'and tsfresh')


def test_quant_on_per_time_step_input_is_narrower_than_on_per_series():
    """Interval depth 1 against aeon's own 6, on the same window."""
    X = _series(n_samples=6, n_features=2, n_steps=20)
    narrow = per_time_step_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_QUANT])
    wide = per_series_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_QUANT])
    narrow_train, _ = narrow[KIND_QUANT](np.arange(4), np.arange(4, 6))
    wide_train, _ = wide[KIND_QUANT](np.arange(4), np.arange(4, 6))
    assert narrow_train.shape[1] == 2 * 18        # 18 per feature at N = 20
    assert wide_train.shape[1] > narrow_train.shape[1]


def test_catch22_is_22_features_per_feature_of_the_panel():
    X = _series(n_samples=5, n_features=2, n_steps=20)
    views = per_time_step_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_CATCH22])
    factory = views[KIND_CATCH22]
    assert factory.n_features_expected() == 2 * 22
    train_features, _ = factory(np.arange(4), np.arange(4, 5))
    assert train_features.shape == (4, 2 * 22)


def test_an_aeon_row_runs_on_the_windows_a_lazy_view_gathers():
    """The per-time-step path: aeon reads the windows a `WindowedView` gathers,
    and gets the same numbers as it would from the same windows as an array."""
    _, view = _panel_and_view(n_entities=3, n_steps=14, n_features=2,
                              n_window=6)
    views = per_time_step_view_factories(
        view, max_feature_matrix_gb=None, transformations=[KIND_CATCH22])
    train_idx = np.arange(0, 20)
    val_idx = np.arange(20, view.shape[0])
    train_features, held_out_features = views[KIND_CATCH22](train_idx, val_idx)
    assert train_features.shape == (20, 2 * 22)
    assert held_out_features.shape == (len(val_idx), 2 * 22)
    from_array = per_series_view_factories(
        view.materialise(), max_feature_matrix_gb=None,
        transformations=[KIND_CATCH22])[KIND_CATCH22]
    assert np.allclose(train_features,
                       from_array(train_idx, val_idx)[0], equal_nan=True)


def test_tsfresh_all_of_it_is_the_comprehensive_set():
    """Her table's "about 780" per feature of the panel: 783."""
    pytest.importorskip('tsfresh')
    X = _series(n_samples=6, n_features=2, n_steps=20)
    views = per_time_step_view_factories(
        X, max_feature_matrix_gb=None, transformations=[KIND_TSFRESH_ALL],
        task_type='regression')
    factory = views[KIND_TSFRESH_ALL]
    assert factory.n_features_expected() == 2 * 783
    train_features, held_out_features = factory(np.arange(4), np.arange(4, 6))
    assert train_features.shape == (4, 2 * 783)
    assert held_out_features.shape == (2, 2 * 783)


def test_tsfresh_selected_features_are_chosen_inside_the_fold():
    """Brief section 5: "tsfresh selected features: TSFreshRelevant on the
    comprehensive set, fitted inside each fold". The selection reads the fold's
    training labels and nothing else, and the held-out rows keep the features
    the training rows chose."""
    pytest.importorskip('tsfresh')
    rng = np.random.default_rng(5)
    n = 24
    labels = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, 20, 2)) + labels[:, None, None] * 4.0
    views = per_series_view_factories(
        X, max_feature_matrix_gb=None,
        transformations=[KIND_TSFRESH_SELECTED], task_type='classification')
    factory = views[KIND_TSFRESH_SELECTED]
    assert factory.reads_labels
    train_idx = np.concatenate([np.arange(0, 9), np.arange(12, 21)])
    val_idx = np.concatenate([np.arange(9, 12), np.arange(21, 24)])
    train_features, held_out_features = factory(train_idx, val_idx,
                                                labels[train_idx])
    assert train_features.shape[0] == len(train_idx)
    assert held_out_features.shape[0] == len(val_idx)
    assert train_features.shape[1] == held_out_features.shape[1]
    assert 0 < train_features.shape[1] <= 2 * 783
    assert factory.notes['tsfresh_features_before_selection'] == 2 * 783


def test_a_view_that_reads_labels_needs_the_folds_training_labels():
    pytest.importorskip('tsfresh')
    X = _series(n_samples=8, n_features=1, n_steps=12)
    views = per_series_view_factories(
        X, max_feature_matrix_gb=None,
        transformations=[KIND_TSFRESH_SELECTED])
    with pytest.raises(ValueError):
        views[KIND_TSFRESH_SELECTED](np.arange(6), np.arange(6, 8), None)
