"""Canonical per-dataset metric / task / direction registry.

Single source of truth for:
- task_type ('classification' or 'regression')
- metric name (a key of find_best_hybrid.BUILTIN_METRICS, or of EXTRA_METRICS
  below)
- lower_is_better (derived from the metric table; stored here for readability)
- domain — the subject of the data ('molecular', 'antibody', 'dta', 'tcga',
  'reaction', 'nucleotide', 'finance', 'astronomy', 'agriculture',
  'bioacoustics', 'cryptography')
- input_kind — the kind of input the loader returns: 'vector',
  'per_series' (one label for each whole time series) or 'per_time_step'
  (one label at every time step). The subject of the data and the kind of
  input are separate fields.

Every consumer reads from here. There is no other metric-direction table in
the codebase. If you need to override per-experiment, pass `metric=` explicitly
to find_best_hybrid — but that will bypass the registry and force a mismatch
check on load.

Adding a new dataset:
1. Add an entry here with the five required fields, plus input_kind where the
   loader does not return (samples, features).
2. Confirm the loader sets `data['task_type']` identically (load_data cross-
   checks this on every call and raises loudly on mismatch).
3. If the metric isn't in BUILTIN_METRICS, add it there first — or, for a
   metric that cannot have the metric_fn(y_true, y_pred) signature, declare it
   in EXTRA_METRICS below.
4. `verify_registry()` runs automatically inside `register_datasets()` (where the
   experiment layer populates this table), so a broken entry — including a metric
   whose direction disagrees with the metric table — fails immediately at startup.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Optional


# Valid values — any value outside these sets fails verify_registry().
_VALID_TASK_TYPES = ('classification', 'regression')
# The subject of the data. The five added 2026-12-16 are the subjects of the
# per-series and per-time-step datasets: finance (FI-2010, LOBench, Qlib
# CSI300 Alpha158, MASTER, corporate bonds, the option panel), astronomy (LSST
# light curves, RoBo6 rocket-body light curves), agriculture (UCR Crop,
# satellite image series of crop pixels), bioacoustics (BEANS bats) and
# cryptography (Speck).
_VALID_DOMAINS = ('molecular', 'antibody', 'dta', 'tcga', 'reaction',
                  'nucleotide', 'finance', 'astronomy', 'agriculture',
                  'bioacoustics', 'cryptography')
# The kind of input, detected per view at load time and recorded on the entry.
# 'vector' is (samples, features); the other two are (samples, time steps,
# features), named by where the label sits.
_VALID_INPUT_KINDS = ('vector', 'per_series', 'per_time_step')


@dataclass(frozen=True)
class DatasetInfo:
    """Per-dataset metadata. Immutable on purpose — drift must be a code edit."""

    name: str
    task_type: str
    metric: str
    lower_is_better: bool
    domain: str
    # Defaults to 'vector', so every entry written before 2026-12-16 keeps the
    # behaviour it had.
    input_kind: str = 'vector'
    n_samples: Optional[int] = None
    notes: str = ''


# =============================================================================
# METRICS DECLARED HERE RATHER THAN IN BUILTIN_METRICS
# =============================================================================
#
# find_best_hybrid.BUILTIN_METRICS maps a metric name to
# (metric_fn(y_true, y_pred), lower_is_better). Two of the metrics the
# per-series and per-time-step datasets are scored on do not fit that table as
# it stands:
#
# - 'daily_ic', the daily rank correlation, is the Spearman correlation between
#   prediction and label WITHIN one period (a trading day for Qlib and MASTER),
#   averaged over the periods. It needs each sample's period as a third array,
#   which metric_fn(y_true, y_pred) has nowhere to carry; see
#   `period_context` below for the mechanism, and `daily_rank_correlation` for
#   the function itself.
# - 'r2_uncentred', the uncentred R2 of corporate bonds and the option panel,
#   is 1 - sum((y - p)^2) / sum(y^2). It fits the two-argument signature, and
#   `uncentred_r2` below is the source's own formula written once; sklearn's
#   'r2' is a different number (it subtracts the mean of y).
#
# A name in this table is accepted by verify_registry so a dataset can be
# registered on it. When the same name is also a key of BUILTIN_METRICS, the
# two directions must agree, and BUILTIN_METRICS is the one the search reads.
#
# name -> lower_is_better. Both of these are higher-is-better, as is macro F1.
EXTRA_METRICS = {
    # Macro F1: the source metric of FI-2010 and LOBench. Belongs beside
    # 'f1_weighted' in BUILTIN_METRICS (one line, average='macro'); declared
    # here as well so registration does not depend on the order the two edits
    # land in.
    'f1_macro': False,
    'daily_ic': False,
    'r2_uncentred': False,
}

# The metric names that need each sample's period. A scorer must open
# `period_context` around the call for one of these.
PERIOD_CONTEXT_METRICS = ('daily_ic',)

# The periods of the rows currently being scored, set by `period_context`.
# Module-level for the same reason `_cache_root_override` in find_best_hybrid
# is: the two-argument metric contract has nowhere to put a third array, and
# every caller of metric_fn would otherwise have to change.
_PERIOD_CONTEXT: Dict[str, object] = {'periods': None}


@contextmanager
def period_context(periods):
    """Make `periods` — one period per row of the y about to be scored —
    readable by a period-aware metric for the duration of the block.

    The caller passes the periods of THOSE rows, in their order, e.g.
    `with period_context(sample_periods[val_idx]):` around the scoring call.
    Nested blocks restore the outer value on exit.
    """
    previous = _PERIOD_CONTEXT['periods']
    _PERIOD_CONTEXT['periods'] = periods
    try:
        yield
    finally:
        _PERIOD_CONTEXT['periods'] = previous


def current_periods():
    """The periods set by the innermost open `period_context`, or None."""
    return _PERIOD_CONTEXT['periods']


def metric_needs_period(metric_name: Optional[str]) -> bool:
    """True if scoring `metric_name` requires an open `period_context`."""
    return metric_name in PERIOD_CONTEXT_METRICS


def daily_rank_correlation(y_true, y_pred) -> float:
    """Daily rank correlation (IC): the Spearman correlation between
    prediction and label among the samples of one period, averaged over the
    periods. Higher is better.

    Reads each sample's period from the open `period_context`, so it raises
    rather than pooling every period into one correlation when no context is
    open. A period with fewer than 2 samples, or with no spread in the labels
    or in the predictions, contributes nothing.
    """
    import numpy as np
    from scipy.stats import spearmanr

    periods = current_periods()
    if periods is None:
        raise RuntimeError(
            "daily_rank_correlation needs each sample's period and no "
            "kirby.registry.period_context is open. Wrap the scoring call in "
            "`with period_context(periods_of_those_rows):`.")
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    per = np.asarray(periods).ravel()
    if per.shape[0] != y.shape[0]:
        raise ValueError(
            f"daily_rank_correlation: {per.shape[0]} periods for "
            f"{y.shape[0]} labels. The context must hold one period per row "
            f"of y_true, in the same order.")
    per_period = []
    for one in np.unique(per):
        rows = per == one
        if int(rows.sum()) < 2:
            continue
        y_one, p_one = y[rows], p[rows]
        if np.all(y_one == y_one[0]) or np.all(p_one == p_one[0]):
            continue
        rho = spearmanr(y_one, p_one)[0]
        if np.isfinite(rho):
            per_period.append(float(rho))
    if not per_period:
        return 0.0
    return float(np.mean(per_period))


def uncentred_r2(y_true, y_pred) -> float:
    """Uncentred R2: 1 - sum((y - p)^2) / sum(y^2). Higher is better.

    The source metric of corporate bonds (py/bonds_metrics.py r2_score) and of
    the option panel (IPCA_oos.m), pooled over every scored sample. It is NOT
    sklearn's r2_score, which divides by sum((y - mean(y))^2).
    """
    import numpy as np

    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(y_pred, dtype=np.float64).ravel()
    denominator = float((y ** 2).sum())
    if denominator <= 0.0:
        return 0.0
    return float(1.0 - ((y - p) ** 2).sum() / denominator)


# =============================================================================
# REGISTRY
# =============================================================================
#
# The registry ships empty. The experiment layer populates it at startup by
# calling `register_datasets()` with its dataset table — the framework stays
# free of a baked-in dataset list.

DATASET_REGISTRY: Dict[str, DatasetInfo] = {}  # populated by the experiment layer via register_datasets()

# QM9 properties other than the HOMO-LUMO gap, as dataset names 'qm9_<property>'
# (Adelaide, 2026-10-30, for the blueprint transfer). 'qm9' stays the gap. Each
# is the same 10,000 molecules as 'qm9' with a different label; the loader is
# find_best_hybrid_molecular.load_dataset, the pool and decided grid are copies
# of qm9's (complexity_helpers.DATASET_REPS, build_decided_grid.py).
QM9_EXTRA_PROPERTIES = ('mu', 'alpha', 'homo', 'lumo', 'r2', 'zpve',
                        'u0', 'u', 'h', 'g', 'cv')


def register_datasets(mapping):
    """Merge a {name: DatasetInfo} mapping into the registry. Called by the
    experiment layer so the framework ships without a baked-in dataset list.

    Runs verify_registry() after merging so a bad entry (e.g. a metric whose
    direction disagrees with BUILTIN_METRICS) fails loudly at registration —
    the import-time check at the bottom of this module only sees the empty
    table, so this is the check that actually guards real data.
    """
    DATASET_REGISTRY.update(mapping)
    verify_registry()


# =============================================================================
# LOOKUP + VERIFICATION
# =============================================================================

def lookup(dataset_name: str) -> Optional[DatasetInfo]:
    """Return the DatasetInfo for `dataset_name`, or None if not registered.

    Returning None (rather than raising) lets callers decide whether the miss
    is fatal. `find_best_hybrid(cache=True)` requires a registered dataset
    when `metric=` isn't passed explicitly.
    """
    return DATASET_REGISTRY.get(dataset_name)


def require(dataset_name: str) -> DatasetInfo:
    """Like lookup but raises if the dataset is not registered."""
    info = DATASET_REGISTRY.get(dataset_name)
    if info is None:
        raise KeyError(
            f"Dataset '{dataset_name}' is not in DATASET_REGISTRY. "
            f"Add an entry to src/kirby/registry.py or pass metric= "
            f"and task_type= explicitly to find_best_hybrid."
        )
    return info


def crosscheck_task_type(dataset_name: str, loader_task_type: str) -> None:
    """Raise if a loader's task_type disagrees with the registry.

    Use this at the top of any `load_dataset`-style wrapper that
    doesn't route through `_shared.load_data` (which already does the
    cross-check). Silent drift between loader and registry produces
    metric-direction bugs that are expensive to find — fail loud.

    Returns None on match (or unregistered dataset). Raises ValueError
    on mismatch.
    """
    info = DATASET_REGISTRY.get(dataset_name)
    if info is None:
        return  # unregistered is fine — caller is on their own
    if loader_task_type not in ('classification', 'regression'):
        raise ValueError(
            f"crosscheck_task_type({dataset_name!r}): loader returned "
            f"task_type={loader_task_type!r}. Must be 'classification' "
            f"or 'regression'."
        )
    if loader_task_type != info.task_type:
        raise ValueError(
            f"Registry/loader mismatch for {dataset_name!r}: "
            f"loader returned task_type={loader_task_type!r}, but "
            f"DATASET_REGISTRY says {info.task_type!r}. Fix one side — "
            f"they must agree."
        )


def crosscheck_input_kind(dataset_name: str, loader_input_kind: str) -> None:
    """Raise if a loader's input kind disagrees with the registry.

    The counterpart of `crosscheck_task_type` for the kind of input. A loader
    that reorders the stored axes wrongly — the stored per-series files are
    (samples, features, time steps) and KIRBy wants (samples, time steps,
    features) — is the mistake this catches early.

    Returns None on match (or unregistered dataset). Raises ValueError on
    mismatch.
    """
    info = DATASET_REGISTRY.get(dataset_name)
    if info is None:
        return  # unregistered is fine — caller is on their own
    if loader_input_kind not in _VALID_INPUT_KINDS:
        raise ValueError(
            f"crosscheck_input_kind({dataset_name!r}): loader returned "
            f"input_kind={loader_input_kind!r}. Must be one of "
            f"{_VALID_INPUT_KINDS}."
        )
    if loader_input_kind != info.input_kind:
        raise ValueError(
            f"Registry/loader mismatch for {dataset_name!r}: "
            f"loader returned input_kind={loader_input_kind!r}, but "
            f"DATASET_REGISTRY says {info.input_kind!r}. Fix one side — "
            f"they must agree."
        )


def verify_registry() -> None:
    """Assert every entry is internally consistent.

    Called at module import (on the empty table) and again from
    `register_datasets()` after the experiment layer populates the registry —
    the latter is the call that actually validates real entries. Also safe to
    call from tests / precompute scripts as a pre-flight check.

    Raises ValueError on the first offending entry.
    """
    # Import lazily to avoid a hard circular dependency with find_best_hybrid.
    from kirby.find_best_hybrid import BUILTIN_METRICS

    for name, info in DATASET_REGISTRY.items():
        if name != info.name:
            raise ValueError(
                f"Registry key '{name}' does not match info.name '{info.name}'"
            )
        if info.task_type not in _VALID_TASK_TYPES:
            raise ValueError(
                f"Dataset '{name}': invalid task_type {info.task_type!r}. "
                f"Must be one of {_VALID_TASK_TYPES}."
            )
        if info.domain not in _VALID_DOMAINS:
            raise ValueError(
                f"Dataset '{name}': invalid domain {info.domain!r}. "
                f"Must be one of {_VALID_DOMAINS}."
            )
        if info.input_kind not in _VALID_INPUT_KINDS:
            raise ValueError(
                f"Dataset '{name}': invalid input_kind {info.input_kind!r}. "
                f"Must be one of {_VALID_INPUT_KINDS}."
            )
        if info.metric not in BUILTIN_METRICS and info.metric not in EXTRA_METRICS:
            raise ValueError(
                f"Dataset '{name}': metric {info.metric!r} is neither a key of "
                f"BUILTIN_METRICS nor of registry.EXTRA_METRICS. Add it to one "
                f"of them before registering the dataset."
            )
        if info.metric in BUILTIN_METRICS:
            _, table_lib = BUILTIN_METRICS[info.metric]
            table_name = 'BUILTIN_METRICS'
            if (info.metric in EXTRA_METRICS
                    and EXTRA_METRICS[info.metric] != table_lib):
                raise ValueError(
                    f"Metric {info.metric!r} is in both BUILTIN_METRICS "
                    f"(lower_is_better={table_lib}) and registry.EXTRA_METRICS "
                    f"(lower_is_better={EXTRA_METRICS[info.metric]}). The two "
                    f"directions must agree."
                )
        else:
            table_lib = EXTRA_METRICS[info.metric]
            table_name = 'registry.EXTRA_METRICS'
        if info.lower_is_better != table_lib:
            raise ValueError(
                f"Dataset '{name}': lower_is_better={info.lower_is_better} "
                f"does not match {table_name}[{info.metric!r}]={table_lib}. "
                f"Direction must agree."
            )


def all_datasets() -> Dict[str, DatasetInfo]:
    """Return a copy of the registry. Useful for tests / diagnostics."""
    return dict(DATASET_REGISTRY)


def datasets_by_domain(domain: str) -> Dict[str, DatasetInfo]:
    """Return all registry entries in `domain`."""
    if domain not in _VALID_DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}. Expected {_VALID_DOMAINS}.")
    return {k: v for k, v in DATASET_REGISTRY.items() if v.domain == domain}


# Verify at import — if someone edits the registry into an inconsistent state,
# every entry point fails loudly on first import, not later at runtime.
verify_registry()
