"""Group-aware internal early-stopping holdout split for the neural models.

Every torch model in this package (DNN / CNN / BNN / pretrained-DNN) carves an
80/20 holdout out of the data handed to ``fit()`` and uses it for early
stopping. That holdout is taken from the OUTER CV's training fold, so it never
touches the reported test fold — but if the carve is RANDOM, near-duplicate
scaffolds (or V-gene families, or whatever the group key is) end up on both
sides of it. The early-stopping validation loss then keeps falling on rows the
net has effectively already seen, so training stops too late and the model is
mildly over-fit relative to a group-honest split.

``early_stopping_split`` fixes that: when the caller passes ``groups`` to
``fit()``, the holdout is carved with ``GroupShuffleSplit`` so no group appears
on both sides. When the caller passes nothing, the old random behaviour is kept
(so every existing caller keeps working unchanged) and a one-time warning is
emitted per model class.

Per-time-step input (one label at every time step, so one sample is one entity
at one time step) takes neither of those two carves. Its holdout is the last
share of the ordered periods, and the label-horizon gap drops the training
periods whose label reaches into the holdout: ``input_kind='per_time_step'``
sends the carve to ``kirby.timeseries.walk_forward_holdout``. On per-time-step
input ``groups`` holds each sample's period, which is also what the walk-forward
fold splitter keys on. Vector and per-series input keep the carve they have
always had, so a run on either is unchanged.
"""

import numpy as np

# The three values of the kind of input, copied from find_best_hybrid.py (where
# INPUT_KIND_VECTOR / INPUT_KIND_PER_SERIES / INPUT_KIND_PER_TIME_STEP are
# defined) and from registry._VALID_INPUT_KINDS. They are repeated here, rather
# than imported, because find_best_hybrid imports this package and this module
# holds nothing but numpy. The strings must stay the same in all three places.
INPUT_KIND_VECTOR = 'vector'
INPUT_KIND_PER_SERIES = 'per_series'
INPUT_KIND_PER_TIME_STEP = 'per_time_step'
INPUT_KINDS = (INPUT_KIND_VECTOR, INPUT_KIND_PER_SERIES,
               INPUT_KIND_PER_TIME_STEP)

# Warn at most once per model class, so a 5-fold x N-budget search does not
# print the same line hundreds of times.
_GROUPS_WARNED = set()


def _warn_once(model_name, message):
    if model_name in _GROUPS_WARNED:
        return
    import warnings
    warnings.warn(message, stacklevel=3)
    _GROUPS_WARNED.add(model_name)


def early_stopping_split(y, groups, rng, model_name, test_size=0.2, *,
                         input_kind=INPUT_KIND_VECTOR, label_horizon=None):
    """Return (train_idx, holdout_idx) for the internal early-stopping split.

    Args:
        y: Target vector (only its length and values are used, for the split).
        groups: Optional group key per row (scaffold / cluster / V-gene family).
            When provided, the split is group-disjoint. On per-time-step input
            it holds each sample's period instead, the unit the source splits
            on (a trading day, a month), which is what the walk-forward
            splitter keys on.
        rng: ``np.random.RandomState`` used for the non-group fallback.
        model_name: Used to key the one-time "no groups" warning.
        test_size: Holdout fraction (default 0.2, matching the historic 80/20).
        input_kind: 'vector', 'per_series' or 'per_time_step'. The default is
            vector, so a caller that passes nothing gets the carve this
            function has always made. 'per_time_step' takes the walk-forward
            carve instead: the last ``test_size`` share of the ordered periods,
            with the label-horizon gap.
        label_horizon: The label horizon in periods, the gap dropped from the
            end of the training periods. It has no default, because the number
            belongs to the dataset: per-time-step input without it is an error.

    Returns:
        (train_idx, holdout_idx) as int arrays.
    """
    if input_kind is not None and input_kind not in INPUT_KINDS:
        raise ValueError(
            f"{model_name}: input_kind={input_kind!r}. One of {INPUT_KINDS}.")

    y = np.asarray(y)
    n = len(y)

    if input_kind == INPUT_KIND_PER_TIME_STEP:
        # Her decision of 2026-12-14 on the splits inside training: "yes walk
        # forward". The holdout is the last periods of the training part, and
        # the gap drops the training periods whose label reaches into it.
        if label_horizon is None:
            raise ValueError(
                f"{model_name}: per-time-step input needs label_horizon, the "
                f"dataset's label horizon in periods. It has no default.")
        from kirby.timeseries import walk_forward_holdout
        return walk_forward_holdout(n, groups, test_size,
                                    gap=int(label_horizon),
                                    dataset_name=model_name)

    if groups is not None:
        groups_arr = np.asarray(groups)
        if len(groups_arr) != n:
            raise ValueError(
                f"{model_name}: groups length {len(groups_arr)} != "
                f"n_samples {n}")
        if len(np.unique(groups_arr)) >= 2:
            from sklearn.model_selection import GroupShuffleSplit
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                    random_state=42)
            train_idx, ho_idx = next(
                gss.split(np.zeros((n, 1)), y, groups=groups_arr))
            if len(train_idx) > 0 and len(ho_idx) > 0:
                return np.asarray(train_idx), np.asarray(ho_idx)
        # One group (or a degenerate carve): a group-disjoint holdout does not
        # exist. Fall through to the random carve, but say so.
        _warn_once(
            f'{model_name}__degenerate_groups',
            f"{model_name}.fit: groups has <2 distinct values (or the "
            f"group-aware carve was empty) — falling back to a RANDOM "
            f"early-stopping holdout.")
    else:
        _warn_once(
            model_name,
            f"{model_name}.fit called without groups — internal early-"
            f"stopping split is random and may leak scaffolds.")

    idx = rng.permutation(n)
    split = int((1.0 - test_size) * n)
    return idx[:split], idx[split:]
