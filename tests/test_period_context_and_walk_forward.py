"""The walk-forward splitter choice, and the period a metric is scored with.

Four things this checks, each of which failed silently before 2026-12-16:

1. `_make_cv_splitter` returns the walk-forward splitter for per-time-step
   input, with `use_groups` True, so the periods reach it. A caller-supplied
   splitter comes back with `use_groups` False, which is why the walk-forward
   splitter is built inside `_make_cv_splitter` from the kind of input instead
   of being handed in.
2. Vector and per-series input still get exactly the splitter they got before.
3. The daily rank correlation RAISES when no period context is open. It has to
   raise where a test can see it, because the allocation pre-pass catches every
   raising metric into NaN and the budget split then falls back to the
   r2/accuracy scores with nothing printed.
4. `_smoke_subsample` shrinks a lazy per-time-step view with the labels. Under
   the old `isinstance(arr, np.ndarray)` test the labels shrank and the view
   did not, and the row-count guard runs before it, so every sample was paired
   with another sample's label.

Run: python -m pytest tests/test_period_context_and_walk_forward.py -q
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / 'src'), str(_ROOT / 'tests'),
           str(_ROOT / 'tests' / 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kirby import find_best_hybrid as fbh  # noqa: E402
from kirby.registry import period_context  # noqa: E402
from kirby.timeseries import WalkForwardGroupSplit, WindowedView  # noqa: E402


def _periods(n_periods=12, per_period=7):
    """One period per sample: `per_period` samples in each of `n_periods`."""
    return np.repeat(np.arange(n_periods), per_period)


# ── 1 and 2: which splitter each kind of input gets ──────────────────────

def test_per_time_step_gets_the_walk_forward_splitter_with_its_groups():
    groups = _periods()
    splitter, use_groups = fbh._make_cv_splitter(
        groups, 5, seed=42, task_type='regression',
        input_kind=fbh.INPUT_KIND_PER_TIME_STEP, label_horizon=1)
    assert isinstance(splitter, WalkForwardGroupSplit)
    # use_groups must stay True: without the periods the splitter has no time
    # order at all and raises.
    assert use_groups is True
    assert splitter.gap == 1
    folds = list(splitter.split(np.zeros((len(groups), 1)), None, groups))
    assert len(folds) == 5
    for train_idx, test_idx in folds:
        # Every training sample sits in an earlier period than every test
        # sample, and the gap leaves one whole period between them.
        assert groups[train_idx].max() + 1 < groups[test_idx].min()


def test_vector_and_per_series_splitters_are_unchanged():
    groups = _periods()
    for kind in (fbh.INPUT_KIND_VECTOR, fbh.INPUT_KIND_PER_SERIES):
        splitter, use_groups = fbh._make_cv_splitter(
            groups, 5, seed=42, task_type='regression', input_kind=kind)
        assert not isinstance(splitter, WalkForwardGroupSplit)
        assert use_groups is True
        assert type(splitter).__name__ == 'GroupKFold'
    # Classification keeps StratifiedGroupKFold.
    splitter, _ = fbh._make_cv_splitter(
        groups, 5, seed=42, task_type='classification',
        input_kind=fbh.INPUT_KIND_PER_SERIES)
    assert type(splitter).__name__ == 'StratifiedGroupKFold'


def test_per_time_step_without_periods_raises():
    with pytest.raises(ValueError, match="period"):
        fbh._make_cv_splitter(None, 5, seed=42, task_type='regression',
                              input_kind=fbh.INPUT_KIND_PER_TIME_STEP,
                              label_horizon=0)


# ── 3: the daily rank correlation and its periods ────────────────────────

def test_daily_ic_raises_with_no_period_context():
    daily_ic = fbh.BUILTIN_METRICS['daily_ic'][0]
    y = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(RuntimeError, match='period'):
        daily_ic(y, y)


def test_daily_ic_is_scored_inside_each_period_not_pooled():
    daily_ic = fbh.BUILTIN_METRICS['daily_ic'][0]
    # Two periods. Inside each one the prediction order is exactly reversed, so
    # the per-period correlation is -1 and the average is -1. Pooled over both
    # periods the same numbers correlate positively, so this separates the two.
    periods = np.array([0, 0, 0, 1, 1, 1])
    y = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    p = np.array([3.0, 2.0, 1.0, 30.0, 20.0, 10.0])
    with period_context(periods):
        assert daily_ic(y, p) == pytest.approx(-1.0)
    assert float(np.corrcoef(y, p)[0, 1]) > 0


def test_period_rows_takes_the_rows_of_this_fold():
    daily_ic = fbh.BUILTIN_METRICS['daily_ic'][0]
    periods = np.array([0, 0, 1, 1, 2, 2])
    val_idx = np.array([2, 3, 4, 5])
    y = np.array([0.0, 0.0, 1.0, 2.0, 1.0, 2.0])
    p = np.array([0.0, 0.0, 2.0, 1.0, 2.0, 1.0])
    with fbh._period_rows(periods, val_idx):
        assert daily_ic(y[val_idx], p[val_idx]) == pytest.approx(-1.0)
    # Outside the block the context is closed again, so the metric raises.
    with pytest.raises(RuntimeError, match='period'):
        daily_ic(y[val_idx], p[val_idx])


def test_period_rows_opens_nothing_for_vector_input():
    # periods=None is what every vector caller passes, and it must leave the
    # context exactly as it found it.
    from kirby.registry import current_periods
    assert current_periods() is None
    with fbh._period_rows(None):
        assert current_periods() is None
    assert current_periods() is None


def test_a_period_aware_metric_is_recognised_and_others_are_not():
    assert fbh._metric_reads_period(fbh.BUILTIN_METRICS['daily_ic'][0])
    for name in ('r2', 'rmse', 'accuracy', 'f1_macro', 'r2_uncentred'):
        assert not fbh._metric_reads_period(fbh.BUILTIN_METRICS[name][0])


def test_uncentred_r2_is_not_sklearns_r2():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.0, 3.0]) + 1.0
    # 1 - 3/14 by hand; sklearn's r2 on the same pair is 1 - 3/2.
    assert fbh.BUILTIN_METRICS['r2_uncentred'][0](y, p) == pytest.approx(
        1.0 - 3.0 / 14.0)
    assert fbh.BUILTIN_METRICS['r2'][0](y, p) == pytest.approx(1.0 - 3.0 / 2.0)


# ── 4: the smoke-test row cap and a lazy view ────────────────────────────

def _small_windowed_view(n_entities=4, n_steps=20, n_features=3):
    panel = np.arange(n_entities * n_steps * n_features, dtype=np.float32
                      ).reshape(n_entities, n_steps, n_features)
    entity = np.repeat(np.arange(n_entities), n_steps - 5)
    time_step = np.tile(np.arange(5, n_steps), n_entities)
    return WindowedView(panel, entity, time_step, 5, 'calendar_ffill_bfill')


def test_smoke_subsample_shrinks_a_lazy_view_with_the_labels(monkeypatch):
    from experiments import _shared as sh
    view = _small_windowed_view()
    n = view.shape[0]
    data = {'labels': np.arange(n, dtype=np.float64),
            'groups': np.arange(n),
            'reps': {'raw': view}}
    monkeypatch.setenv('KIRBY_SMOKE_N', '17')
    out = sh._smoke_subsample(data)
    assert len(out['labels']) == 17
    assert out['reps']['raw'].shape[0] == 17
    assert isinstance(out['reps']['raw'], WindowedView)


def test_as_rep_dtype_does_not_materialise_a_lazy_view():
    from experiments import _shared as sh
    view = _small_windowed_view()
    out = sh.as_rep_dtype(view)
    assert out is view


def test_importance_failed_is_picklable_and_named():
    import pickle
    sentinel = fbh.ImportanceFailed('deeplift', 2, 'TimeoutError: 20 minutes')
    back = pickle.loads(pickle.dumps(sentinel))
    assert isinstance(back, fbh.ImportanceFailed)
    assert back.method == 'deeplift' and back.fold_idx == 2
    assert '20 minutes' in back.error


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))


# ── the inner split of a short training block ────────────────────────────────
#
# Adelaide, 2026-12-16: FI-2010 holds 10 trading days, so outer fold 0 trains
# on 5 and her five inner folds need 6. Refusing there would drop that outer
# fold, and her standing rule is that a fold is never cut, so the INNER split
# uses as many folds as the block allows and the OUTER split keeps its refusal.

def _n_periods(n_periods, per_period=20):
    return np.repeat(np.arange(n_periods), per_period)


def test_the_outer_split_still_refuses_a_dataset_with_too_few_n_periods():
    groups = _n_periods(5)
    splitter = WalkForwardGroupSplit(gap=0, dataset_name='fi2010')
    assert splitter.shrink_to_fit is False
    with pytest.raises(ValueError, match='need at least 6 periods'):
        list(splitter.split(np.zeros(len(groups)), np.zeros(len(groups)),
                            groups))


def test_the_inner_split_uses_as_many_folds_as_the_block_allows():
    groups = _n_periods(5)
    splitter = WalkForwardGroupSplit(gap=0, dataset_name='fi2010',
                                     shrink_to_fit=True)
    folds = list(splitter.split(np.zeros(len(groups)), np.zeros(len(groups)),
                                groups))
    assert len(folds) == 4
    assert splitter.n_splits_used == 4
    assert splitter.get_n_splits(groups=groups) == 4
    # One test period per fold, in order, and every training block before it.
    for fold, (train_idx, test_idx) in enumerate(folds):
        assert sorted(np.unique(groups[test_idx])) == [fold + 1]
        assert np.unique(groups[train_idx]).max() < np.unique(
            groups[test_idx]).min()


def test_shrinking_changes_nothing_when_the_periods_are_enough():
    groups = _n_periods(10)
    plain = WalkForwardGroupSplit(gap=0, dataset_name='fi2010')
    shrunk = WalkForwardGroupSplit(gap=0, dataset_name='fi2010',
                                   shrink_to_fit=True)
    a = list(plain.split(np.zeros(len(groups)), np.zeros(len(groups)), groups))
    b = list(shrunk.split(np.zeros(len(groups)), np.zeros(len(groups)), groups))
    assert len(a) == len(b) == 5
    assert shrunk.n_splits_used == 5
    for (tr_a, te_a), (tr_b, te_b) in zip(a, b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(te_a, te_b)


def test_shrinking_cannot_go_below_two_folds():
    groups = _n_periods(2)
    splitter = WalkForwardGroupSplit(gap=0, dataset_name='fi2010',
                                     shrink_to_fit=True)
    with pytest.raises(ValueError, match='cannot go below 2 folds'):
        list(splitter.split(np.zeros(len(groups)), np.zeros(len(groups)),
                            groups))


def test_a_shrinking_splitter_has_its_own_fold_cache_name():
    plain = WalkForwardGroupSplit(gap=1, dataset_name='corporate_bonds')
    shrunk = WalkForwardGroupSplit(gap=1, dataset_name='corporate_bonds',
                                   shrink_to_fit=True)
    assert plain.cv_splitter_id == 'walkforward5_gap1'
    assert shrunk.cv_splitter_id == 'walkforward5_gap1_fit'


def test_only_the_inner_split_of_the_search_shrinks():
    from kirby.find_best_hybrid import (INPUT_KIND_PER_TIME_STEP,
                                        _make_cv_splitter)
    groups = _n_periods(10)
    outer, use_groups = _make_cv_splitter(
        groups, 5, 42, input_kind=INPUT_KIND_PER_TIME_STEP, label_horizon=0)
    assert use_groups is True
    assert outer.shrink_to_fit is False
    inner, _ = _make_cv_splitter(
        groups, 5, 42, input_kind=INPUT_KIND_PER_TIME_STEP, label_horizon=0,
        shrink_to_fit=True)
    assert inner.shrink_to_fit is True
