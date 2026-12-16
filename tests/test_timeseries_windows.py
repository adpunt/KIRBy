#!/usr/bin/env python3
"""Windows and walk-forward folds for per-time-step input.

What one test checks is named in its own docstring. The three things this file
exists for:

1. the three gap rules pick the same time steps as framework experiment f41,
   at the start of a panel and across a gap of each kind;
2. a `WindowedView` gathers windows in batches and never holds them all, so a
   panel whose windows would be 200 MB is read inside a few MB;
3. the walk-forward folds cut between periods and never inside one, and the
   label-horizon gap drops the training samples whose label would reach into
   the test period.

Every array this file builds is small: the largest panel here is 4 MB.
"""
import os
import sys
import tracemalloc

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kirby.timeseries import (  # noqa: E402
    WalkForwardGroupSplit,
    WindowedView,
    ordered_periods,
    present_cells,
    present_index,
    walk_forward_holdout,
    window_index_calendar_ffill_bfill,
    window_index_present,
    window_index_session_present,
    window_rule,
)

N_ENTITIES = 3
N_TIME_STEPS = 12
N_FEATURES = 4


def make_panel(absent=()):
    """A panel of (entities, time steps, features) with named values.

    panel[e, t, f] is 100*e + 10*t + f, so a gathered window says which cells it
    came from. Every (entity, time step) pair in `absent` holds NaN in every
    feature, which is how a panel marks a cell with no state.
    """
    e = np.arange(N_ENTITIES)[:, None, None]
    t = np.arange(N_TIME_STEPS)[None, :, None]
    f = np.arange(N_FEATURES)[None, None, :]
    panel = (100.0 * e + 10.0 * t + f).astype(np.float32)
    for entity, time_step in absent:
        panel[entity, time_step, :] = np.nan
    return panel


# ---------------------------------------------------------------- gap rules

def test_present_cells_marks_an_all_nan_cell_absent():
    """A cell counts as present when any feature value is finite (f41's rule)."""
    panel = make_panel(absent=[(1, 4)])
    panel[2, 5, 0] = np.nan              # one missing feature, cell still present
    present = present_cells(panel)
    assert present.shape == (N_ENTITIES, N_TIME_STEPS)
    assert not present[1, 4]
    assert present[2, 5]
    assert present.sum() == N_ENTITIES * N_TIME_STEPS - 1


def test_present_rule_at_the_start_of_a_panel():
    """Rule 'present': the first N-1 states of an entity have no full window."""
    present = present_cells(make_panel())
    idx, valid = window_index_present(
        entity=np.array([0, 0, 0, 0]), time_step=np.array([0, 1, 2, 3]),
        n_steps=3, present=present)
    assert list(valid) == [False, False, True, True]
    assert idx[2].tolist() == [0, 1, 2]
    assert idx[3].tolist() == [1, 2, 3]


def test_present_rule_steps_over_an_absent_state():
    """Rule 'present' counts states, so an absent time step is skipped."""
    present = present_cells(make_panel(absent=[(0, 2)]))
    idx, valid = window_index_present(
        entity=np.array([0]), time_step=np.array([4]), n_steps=3,
        present=present)
    assert bool(valid[0])
    assert idx[0].tolist() == [1, 3, 4]


def test_present_rule_window_stays_inside_its_entity():
    """Each entity's states are counted on their own, not across entities."""
    present = present_cells(make_panel())
    idx, valid = window_index_present(
        entity=np.array([1, 2]), time_step=np.array([2, 11]), n_steps=3,
        present=present)
    assert valid.all()
    assert idx[0].tolist() == [0, 1, 2]
    assert idx[1].tolist() == [9, 10, 11]


def test_session_present_rule_refuses_a_window_from_the_previous_session():
    """Rule 'session_present': the oldest state must share the sample's session."""
    present = present_cells(make_panel())
    session = np.array([0] * 6 + [1] * 6)
    shared = dict(entity=np.array([0, 0, 0]),
                  time_step=np.array([7, 8, 11]),
                  n_steps=3, present=present, session=session)
    idx, valid = window_index_session_present(**shared)
    assert list(valid) == [False, True, True]       # 7 reaches back to step 5
    assert idx[1].tolist() == [6, 7, 8]
    without_session, _ = window_index_present(
        entity=shared['entity'], time_step=shared['time_step'], n_steps=3,
        present=present)
    assert without_session[0].tolist() == [5, 6, 7]


def test_calendar_rule_fills_an_absent_cell_from_the_previous_present_one():
    """Rule 'calendar_ffill_bfill' takes N calendar steps, gaps filled forward."""
    present = present_cells(make_panel(absent=[(0, 3), (0, 4)]))
    idx, valid = window_index_calendar_ffill_bfill(
        entity=np.array([0]), time_step=np.array([5]), n_steps=4,
        present=present)
    assert bool(valid[0])
    assert idx[0].tolist() == [2, 2, 2, 5]


def test_calendar_rule_fills_backward_before_the_panel_starts():
    """Steps before the panel start take the next present cell of the window."""
    present = present_cells(make_panel(absent=[(0, 0)]))
    idx, valid = window_index_calendar_ffill_bfill(
        entity=np.array([0]), time_step=np.array([1]), n_steps=3,
        present=present)
    assert bool(valid[0])
    assert idx[0].tolist() == [1, 1, 1]


def test_calendar_rule_keeps_every_labelled_sample():
    """No sample loses its window under the calendar rule, unlike the two LOB rules."""
    present = present_cells(make_panel())
    entity = np.repeat(np.arange(N_ENTITIES), N_TIME_STEPS)
    time_step = np.tile(np.arange(N_TIME_STEPS), N_ENTITIES)
    _, valid = window_index_calendar_ffill_bfill(
        entity=entity, time_step=time_step, n_steps=5, present=present)
    assert valid.all()


def test_window_rule_is_chosen_by_name():
    """The rule comes from its name, and an unknown name names the three rules."""
    assert window_rule('present') is window_index_present
    assert window_rule('session_present') is window_index_session_present
    assert (window_rule('calendar_ffill_bfill')
            is window_index_calendar_ffill_bfill)
    with pytest.raises(ValueError, match='calendar_ffill_bfill'):
        window_rule('ffill')


def test_present_index_counts_states_per_entity():
    """present_index gives each entity's present steps, its offset and its ranks."""
    present = present_cells(make_panel(absent=[(0, 1)]))
    flat, off, rank = present_index(present)
    assert off.tolist() == [0, 11, 23, 35]
    assert rank[0, 0] == 0 and rank[0, 1] == -1 and rank[0, 2] == 1
    assert flat[off[1]] == 0


# ------------------------------------------------------------ WindowedView

def small_view(rule='calendar_ffill_bfill', n_steps=3, absent=(), session=None):
    panel = make_panel(absent=absent)
    entity = np.repeat(np.arange(N_ENTITIES), N_TIME_STEPS)
    time_step = np.tile(np.arange(N_TIME_STEPS), N_ENTITIES)
    return panel, WindowedView(panel, entity, time_step, n_steps, rule,
                               session=session)


def test_view_reports_its_shape_without_gathering():
    """shape is (samples, N, features), ndim is 3, len is the sample count."""
    _, view = small_view(n_steps=5)
    assert view.shape == (N_ENTITIES * N_TIME_STEPS, 5, N_FEATURES)
    assert view.ndim == 3
    assert len(view) == N_ENTITIES * N_TIME_STEPS
    assert view.dtype == np.float32
    assert view.nbytes == N_ENTITIES * N_TIME_STEPS * 5 * N_FEATURES * 4


def test_view_gathers_the_cells_the_rule_names():
    """A gathered window holds the panel's own values, oldest step first."""
    panel, view = small_view(n_steps=4, absent=[(0, 3), (0, 4)])
    window = view[5]                                  # entity 0, time step 5
    assert window.shape == (4, N_FEATURES)
    assert np.array_equal(window, panel[0][[2, 2, 2, 5]])


def test_view_materialises_every_sample_in_batches():
    """materialise gathers in batches and gives the same array as one gather."""
    panel, view = small_view(n_steps=4)
    whole = view.materialise()
    in_batches = np.concatenate(list(view.batches(batch_size=7)))
    assert whole.shape == view.shape
    assert np.array_equal(whole, in_batches)
    idx, _ = view.window_index()
    by_hand = panel[view.entity[:, None], idx]
    assert np.array_equal(whole, by_hand)


def test_sample_indexing_returns_another_view():
    """A slice, an array of positions and a boolean mask each stay lazy."""
    _, view = small_view(n_steps=3)
    for key in (slice(2, 9), np.array([4, 1, 7]),
                np.arange(len(view)) % 3 == 0):
        taken = view[key]
        assert isinstance(taken, WindowedView)
    reordered = view[np.array([4, 1, 7])]
    assert reordered.shape[0] == 3
    assert np.array_equal(reordered.materialise()[0], view[4])
    assert np.array_equal(reordered.materialise()[2], view[7])


def test_feature_selection_on_the_last_axis_returns_another_view():
    """view[..., idx] keeps the view lazy and takes those features, in order."""
    _, view = small_view(n_steps=3)
    narrow = view[..., [2, 0]]
    assert isinstance(narrow, WindowedView)
    assert narrow.shape == (len(view), 3, 2)
    assert narrow.feature_index.tolist() == [2, 0]
    assert np.array_equal(narrow[6], view[6][:, [2, 0]])
    narrower = narrow[..., [1]]
    assert narrower.feature_index.tolist() == [0]
    assert np.array_equal(narrower[6], view[6][:, [0]])


def test_a_single_feature_index_is_refused_with_the_fix_in_the_message():
    """Dropping the feature axis cannot stay lazy, so it raises instead."""
    _, view = small_view()
    with pytest.raises(IndexError, match=r'\[2\]'):
        view[..., 2]


def test_indexing_the_time_step_axis_gives_an_array():
    """A time-step index is the one case that gathers and returns an array."""
    _, view = small_view(n_steps=3)
    last = view[:, -1, :]
    assert isinstance(last, np.ndarray)
    assert last.shape == (len(view), N_FEATURES)
    assert np.array_equal(last, view.last_step())


def test_last_step_is_the_samples_own_cell():
    """The sample's own time step, which a tree model reads instead of a window."""
    panel, view = small_view(n_steps=4)
    own = view.last_step()
    assert np.array_equal(own, panel[view.entity, view.time_step])


def test_valid_mask_marks_the_samples_without_a_full_window():
    """Rule 'present' has no window for an entity's first N-1 states."""
    _, view = small_view(rule='present', n_steps=3)
    mask = view.valid_mask()
    assert mask.sum() == N_ENTITIES * (N_TIME_STEPS - 2)
    assert not mask[0] and not mask[1] and mask[2]


def test_a_view_is_never_gathered_whole_while_reading_it_in_batches():
    """A view whose windows are 200 MB is read inside a few MB of memory."""
    n_entities, n_time_steps, n_features, n_steps = 50, 2000, 10, 50
    rng = np.random.default_rng(0)
    panel = rng.standard_normal(
        (n_entities, n_time_steps, n_features)).astype(np.float32)
    assert panel.nbytes < 5 * 1024 ** 2
    entity = np.repeat(np.arange(n_entities), n_time_steps)
    time_step = np.tile(np.arange(n_time_steps), n_entities)
    view = WindowedView(panel, entity, time_step, n_steps,
                        'calendar_ffill_bfill',
                        batch_bytes=256 * 1024)
    assert view.nbytes > 150 * 1024 ** 2
    tracemalloc.start()
    try:
        seen, widest = 0, 0
        for block in view.batches():
            seen += block.shape[0]
            widest = max(widest, block.nbytes)
            assert block.shape[1:] == (n_steps, n_features)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert seen == len(view)
    assert widest < 2 * 1024 ** 2
    assert peak < 8 * 1024 ** 2


def test_the_identity_changes_with_everything_that_changes_a_window():
    """The cache identity is cheap and separates views whose windows differ."""
    _, view = small_view(n_steps=3)
    panel_2, view_2 = small_view(n_steps=4)
    assert view.kirby_identity_bytes() == view.copy().kirby_identity_bytes()
    assert view.kirby_identity_bytes() != view_2.kirby_identity_bytes()
    assert (view.kirby_identity_bytes()
            != view[..., [0, 1]].kirby_identity_bytes())
    assert (view.kirby_identity_bytes()
            != view[np.arange(5)].kirby_identity_bytes())
    other_rule = WindowedView(panel_2, view.entity, view.time_step, 3,
                              'present')
    assert view.kirby_identity_bytes() != other_rule.kirby_identity_bytes()


def test_a_view_refuses_a_panel_that_is_not_three_axes():
    """The panel is (entities, time steps, features), and nothing else."""
    with pytest.raises(ValueError, match='entities, time steps, features'):
        WindowedView(np.zeros((4, 5)), np.zeros(2, int), np.zeros(2, int),
                     2, 'present')
    with pytest.raises(ValueError, match='session'):
        WindowedView(make_panel(), np.zeros(2, int), np.zeros(2, int), 2,
                     'session_present')


# ------------------------------------------------------- walk-forward folds

def periods_of(n_periods=10, per_period=4):
    """One period per trading day, with several samples in each."""
    return np.repeat(np.arange(n_periods), per_period)


def test_walk_forward_folds_cut_between_periods_and_move_forward():
    """Five folds, each test block after its training block, no period split."""
    groups = periods_of()
    splitter = WalkForwardGroupSplit(gap=0, dataset_name='corporate_bonds')
    folds = list(splitter.split(np.zeros((len(groups), 1)), groups=groups))
    assert splitter.get_n_splits() == 5
    assert len(folds) == 5
    seen_test_periods = []
    for train_idx, test_idx in folds:
        train_periods = set(groups[train_idx].tolist())
        test_periods = set(groups[test_idx].tolist())
        assert train_periods and test_periods
        assert not (train_periods & test_periods)
        assert max(train_periods) < min(test_periods)
        for period in train_periods | test_periods:
            block = np.flatnonzero(groups == period)
            holder = train_idx if period in train_periods else test_idx
            assert set(block.tolist()) <= set(holder.tolist())
        seen_test_periods.append(sorted(test_periods))
    assert seen_test_periods == [[5], [6], [7], [8], [9]]
    assert sorted(set(groups[folds[1][0]].tolist())) == list(range(6))


def test_the_label_horizon_gap_drops_the_training_periods_before_the_test():
    """A training sample whose label reaches into the test period is dropped."""
    groups = periods_of()
    no_gap = list(WalkForwardGroupSplit(gap=0).split(groups=groups))
    with_gap = list(WalkForwardGroupSplit(gap=2).split(groups=groups))
    for (train_0, test_0), (train_2, test_2) in zip(no_gap, with_gap):
        assert np.array_equal(test_0, test_2)
        dropped = sorted(set(train_0.tolist()) - set(train_2.tolist()))
        first_test_period = groups[test_2].min()
        assert sorted(set(groups[dropped].tolist())) == [first_test_period - 2,
                                                         first_test_period - 1]
        assert set(dropped).isdisjoint(set(test_2.tolist()))
    assert sorted(set(groups[with_gap[0][0]].tolist())) == [0, 1, 2]


def test_five_folds_are_impossible_on_five_periods_and_say_so():
    """FI-2010 and LOBench hit this inside an outer fold; no smaller count is picked."""
    groups = periods_of(n_periods=5, per_period=3000)
    splitter = WalkForwardGroupSplit(gap=0, dataset_name='fi2010')
    with pytest.raises(ValueError) as caught:
        list(splitter.split(groups=groups))
    message = str(caught.value)
    assert 'fi2010' in message
    assert '5 ordered' in message and '5 walk-forward folds' in message
    assert 'at least 6' in message


def test_the_folds_need_each_samples_period():
    """Her rule is that the splitter is given groups; without them it raises."""
    with pytest.raises(ValueError, match='period'):
        list(WalkForwardGroupSplit(gap=1, dataset_name='lobench').split(
            np.zeros((8, 1))))


def test_the_gap_has_no_default_and_is_in_the_fold_cache_name():
    """The label horizon is the dataset's, and it changes which samples train."""
    with pytest.raises(TypeError):
        WalkForwardGroupSplit()                      # noqa: it needs gap
    assert WalkForwardGroupSplit(gap=2).cv_splitter_id == 'walkforward5_gap2'
    assert (WalkForwardGroupSplit(gap=0).cv_splitter_id
            != WalkForwardGroupSplit(gap=1).cv_splitter_id)


def test_ordered_periods_puts_the_periods_in_time_order():
    """Day numbers and 'YYYY-MM-DD' strings both sort into time order."""
    periods, position = ordered_periods(
        np.array(['2011-07-01', '2010-06-01', '2011-07-01']))
    assert periods.tolist() == ['2010-06-01', '2011-07-01']
    assert position.tolist() == [1, 0, 1]


def test_the_internal_holdout_is_the_last_share_of_the_periods():
    """The split inside training is walk-forward too, gap included."""
    groups = periods_of()
    train_idx, holdout_idx = walk_forward_holdout(
        groups=groups, validation_split=0.2, gap=1)
    assert sorted(set(groups[holdout_idx].tolist())) == [8, 9]
    assert sorted(set(groups[train_idx].tolist())) == list(range(7))
    assert set(train_idx.tolist()).isdisjoint(set(holdout_idx.tolist()))


def test_the_internal_holdout_without_periods_counts_each_sample_as_one():
    """A caller with no periods gets the last share of the samples in order."""
    train_idx, holdout_idx = walk_forward_holdout(n_samples=10, gap=0)
    assert train_idx.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert holdout_idx.tolist() == [8, 9]


def test_the_internal_holdout_says_when_the_gap_leaves_no_training_period():
    """Too few periods for a holdout and a gap is an error, not a smaller gap."""
    with pytest.raises(ValueError, match='fi2010'):
        walk_forward_holdout(groups=periods_of(n_periods=2), gap=1,
                             dataset_name='fi2010')


def test_the_folds_accept_a_windowed_view_without_gathering_it():
    """A WindowedView is read for its length only, so the folds cost nothing."""
    groups = periods_of(n_periods=12, per_period=3)
    panel = make_panel()
    entity = np.repeat(np.arange(N_ENTITIES), N_TIME_STEPS)
    time_step = np.tile(np.arange(N_TIME_STEPS), N_ENTITIES)
    view = WindowedView(panel, entity, time_step, 3, 'calendar_ffill_bfill')
    assert len(view) == len(groups)
    folds = list(WalkForwardGroupSplit(gap=1).split(view, groups=groups))
    assert len(folds) == 5
    train_idx = folds[-1][0]
    assert isinstance(view[train_idx], WindowedView)
