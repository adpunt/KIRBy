"""Walk-forward folds for per-time-step input, over the ordered periods.

One sample is one entity at one time step. A period is the unit the source
splits on: the trading day for FI-2010, LOBench, Qlib and MASTER, the month for
corporate bonds and the option panel. Many samples share one period, and no
period may be cut between training and test.

`WalkForwardGroupSplit` takes each sample's period as `groups`, runs
`sklearn.model_selection.TimeSeriesSplit(n_splits=5)` over the ordered distinct
periods, and maps each period block back to the samples carrying those periods.
It then drops the training samples whose label reaches into the test period:
the gap, counted in periods, is the dataset's label horizon.

`walk_forward_holdout` is the same cut for the splits inside training -- the
internal holdout, and a network's early-stopping split -- and returns the two
index arrays those callers take.

Her words on what the splitter is given: "kirby should just expect groups".
"""
from typing import Iterator, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import TimeSeriesSplit

__all__ = ['WalkForwardGroupSplit', 'walk_forward_holdout',
           'ordered_periods', 'DEFAULT_N_WALK_FORWARD_FOLDS']

# Her rule for the number of folds: "it should always be 5", and for the
# per-time-step folds "5 walk-forward folds".
DEFAULT_N_WALK_FORWARD_FOLDS = 5


def _named(dataset_name: Optional[str]) -> str:
    return dataset_name if dataset_name else 'this dataset'


def ordered_periods(groups) -> Tuple[np.ndarray, np.ndarray]:
    """The distinct periods in time order, and each sample's position in them.

    The period values must sort into time order, which holds for a day number,
    a month index, a time-step index and a 'YYYY-MM-DD' string.
    """
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError('groups must hold one period per sample')
    periods, position = np.unique(groups, return_inverse=True)
    return periods, position.astype(np.int64, copy=False)


class WalkForwardGroupSplit:
    """Walk-forward folds over the ordered distinct periods.

    Arguments
    ---------
    n_splits : how many folds. Her value is 5.
    gap : how many periods before the test block are dropped from training,
        the dataset's label horizon in periods. It has no default: the horizon
        comes from the dataset's loader. 0 drops nothing.
    dataset_name : named in an error message only.
    shrink_to_fit : what to do when the periods given are fewer than
        `n_splits + 1`. False, the default, raises, which is what the outer
        split of a whole dataset does: a dataset with too few periods for her
        five folds is a fault, not something to work around. True uses as many
        folds as the periods allow, `n_periods - 1`, down to 2, and records the
        number it used in `n_splits_used`. The inner split of one outer fold's
        training block passes True, because that block's length follows from
        the outer split and the alternative is not running that outer fold at
        all. Adelaide's standing rule is that a fold is never cut.

    The interface is scikit-learn's: `split(X, y=None, groups=None)` yields
    `(train_idx, test_idx)` and `get_n_splits` gives the fold count. `X` is read
    for its length only, so a `WindowedView` passes through without gathering a
    window.
    """

    def __init__(self, n_splits: int = DEFAULT_N_WALK_FORWARD_FOLDS, *,
                 gap: int, dataset_name: Optional[str] = None,
                 shrink_to_fit: bool = False):
        if int(n_splits) < 2:
            raise ValueError(f'n_splits must be 2 or more, not {n_splits}')
        if int(gap) < 0:
            raise ValueError(f'gap must be 0 or more periods, not {gap}')
        self.n_splits = int(n_splits)
        self.gap = int(gap)
        self.dataset_name = dataset_name
        self.shrink_to_fit = bool(shrink_to_fit)
        # The fold count the last `split` actually used, which is `n_splits`
        # unless `shrink_to_fit` cut it.
        self.n_splits_used: Optional[int] = None

    def __repr__(self) -> str:
        return (f'WalkForwardGroupSplit(n_splits={self.n_splits}, '
                f'gap={self.gap}, dataset_name={self.dataset_name!r}, '
                f'shrink_to_fit={self.shrink_to_fit})')

    @property
    def cv_splitter_id(self) -> str:
        """A name for the fold cache, so a group-aware fold list is not reused.

        The gap is in it, because the gap changes which training samples a fold
        holds.
        """
        suffix = '_fit' if self.shrink_to_fit else ''
        return f'walkforward{self.n_splits}_gap{self.gap}{suffix}'

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """The fold count, which `shrink_to_fit` can cut below `n_splits`.

        With `groups`, the number this splitter would actually yield; without
        them, `n_splits`, because the periods are not known.
        """
        if groups is None or not self.shrink_to_fit:
            return self.n_splits
        periods, _ = ordered_periods(groups)
        return max(2, min(self.n_splits, int(periods.shape[0]) - 1))

    def split(self, X=None, y=None, groups=None
              ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if groups is None:
            raise ValueError(
                'walk-forward folds need each sample\'s period as groups; '
                f'{_named(self.dataset_name)} passed none')
        periods, position = ordered_periods(groups)
        n_samples = position.shape[0]
        if X is not None:
            try:
                n_x = len(X)
            except TypeError:
                n_x = None
            if n_x is not None and n_x != n_samples:
                raise ValueError(
                    f'{n_x} samples in X and {n_samples} periods in groups')
        n_periods = int(periods.shape[0])
        n_splits = self.n_splits
        if n_periods < n_splits + 1:
            if not self.shrink_to_fit:
                raise ValueError(
                    f'{_named(self.dataset_name)} has {n_periods} ordered '
                    f'periods, and {n_splits} walk-forward folds need at '
                    f'least {n_splits + 1} periods (one test period per fold '
                    f'and one training period before the first test period). '
                    f'Nothing here picks a smaller fold count; pass '
                    f'shrink_to_fit=True to use as many as fit, which is what '
                    f"one outer fold's inner split does.")
            n_splits = n_periods - 1
            if n_splits < 2:
                raise ValueError(
                    f'{_named(self.dataset_name)} has {n_periods} ordered '
                    f'periods, and even 2 walk-forward folds need 3 (two test '
                    f'periods and one training period before the first). '
                    f'shrink_to_fit cannot go below 2 folds.')
        self.n_splits_used = n_splits
        if n_periods <= self.gap + 1:
            raise ValueError(
                f'{_named(self.dataset_name)} has {n_periods} ordered periods '
                f'and a label-horizon gap of {self.gap} periods, which leaves '
                f'no training period before a test period.')
        splitter = TimeSeriesSplit(n_splits=n_splits)
        order = np.argsort(position, kind='stable')
        starts = np.searchsorted(position[order], np.arange(n_periods), 'left')
        stops = np.searchsorted(position[order], np.arange(n_periods), 'right')

        def rows_of(period_positions: np.ndarray) -> np.ndarray:
            if period_positions.size == 0:
                return np.zeros(0, dtype=np.int64)
            return np.concatenate([order[starts[p]:stops[p]]
                                   for p in period_positions])

        for fold, (train_periods, test_periods) in enumerate(
                splitter.split(np.arange(n_periods))):
            kept = (train_periods[:train_periods.size - self.gap]
                    if self.gap else train_periods)
            if kept.size == 0:
                raise ValueError(
                    f'fold {fold} of {_named(self.dataset_name)} has '
                    f'{train_periods.size} training periods and the '
                    f'label-horizon gap drops {self.gap} of them, leaving '
                    f'none.')
            train_idx = np.sort(rows_of(kept))
            test_idx = np.sort(rows_of(test_periods))
            yield train_idx, test_idx

    def split_list(self, X=None, y=None, groups=None
                   ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Every fold at once, for a caller that wants a list."""
        return list(self.split(X, y, groups))


def walk_forward_holdout(n_samples: Optional[int] = None,
                         groups=None,
                         validation_split: float = 0.2,
                         *,
                         gap: int,
                         dataset_name: Optional[str] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """The walk-forward internal holdout: the last share of the periods.

    Takes `groups`, the period of each sample, or `n_samples` when the caller
    has no periods. With periods, the holdout is the last
    `validation_split` share of the ordered distinct periods and the gap drops
    the last `gap` training periods, as in `WalkForwardGroupSplit`. Without
    periods each sample counts as its own period, so the holdout is the last
    share of the samples in their stored order and the gap drops the last `gap`
    training samples.

    Returns `(train_idx, holdout_idx)`, both sorted.
    """
    if int(gap) < 0:
        raise ValueError(f'gap must be 0 or more periods, not {gap}')
    gap = int(gap)
    if not 0.0 < float(validation_split) < 1.0:
        raise ValueError('validation_split must sit between 0 and 1, not '
                         f'{validation_split}')
    if groups is None:
        if n_samples is None:
            raise ValueError('walk_forward_holdout needs groups or n_samples')
        groups = np.arange(int(n_samples), dtype=np.int64)
    elif n_samples is not None and int(n_samples) != len(np.asarray(groups)):
        raise ValueError(
            f'n_samples is {int(n_samples)} and groups holds '
            f'{len(np.asarray(groups))} samples')
    periods, position = ordered_periods(groups)
    n_periods = int(periods.shape[0])
    n_holdout = max(1, int(round(float(validation_split) * n_periods)))
    n_train = n_periods - n_holdout
    if n_train - gap < 1:
        raise ValueError(
            f'{_named(dataset_name)} has {n_periods} ordered periods; a '
            f'holdout of {validation_split:g} takes {n_holdout} of them and '
            f'the label-horizon gap drops {gap} more, leaving no training '
            f'period.')
    train_periods = np.arange(n_train - gap)
    holdout_periods = np.arange(n_train, n_periods)
    train_idx = np.flatnonzero(np.isin(position, train_periods))
    holdout_idx = np.flatnonzero(np.isin(position, holdout_periods))
    return train_idx, holdout_idx
