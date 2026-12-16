"""Her per-series transformation table, one vector view per row.

With the flag for transformation into vectors on, a per-series dataset is a
vector dataset: "Flag on: the whole run is vector input, with the vector
defaults: vector models, vector internal evaluators, vector importance
methods", and "each transformation in her S or T table is its own vector view of
the same samples. Allocation splits the budget across those views" (brief
section 5). The samples and the folds do not change.

Her table (00_her_documentation_verbatim_2026-12-10.md, lines 38-56), one row
per statistic set, with the features per feature of the panel she recorded:

| her row                                  | features per measurement   | code name          |
|------------------------------------------|----------------------------|--------------------|
| quantiles (QUANT)                        | depends on series length   | `quant`            |
| tsfresh, all of it (FreshPRINCE)         | about 780                  | `tsfresh_all`      |
| TSF set: mean, standard deviation, slope | 3 per window               | `tsf_set`          |
| tsfresh, selected features               | about 780 before selection | `tsfresh_selected` |
| catch22                                  | 22                         | `catch22`          |
| Signatures                               | not reported               | `signatures`       |

Brief section 5: "Transformations follow her tables in 00 exactly: S over fixed
windows of the whole series". So the statistic set is computed over the whole
series, its two halves and its four quarters, which is f41's own seven intervals
and 21 features per feature of the panel, and QUANT keeps aeon's interval depth
of 6, which is also the first value of her QUANT hyperparameter table.

"tsfresh 'all of it' is the comprehensive set", and the selected-features row is
"TSFreshRelevant on the comprehensive set, fitted inside each fold".

The code names above are this file's, not hers: she named no code value for a
transformation, and these are f41's own names
(`f41_transform_to_vector_scores.py:160`).
"""
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .transform_base import (
    KIND_CATCH22,
    KIND_QUANT,
    KIND_SIGNATURES,
    KIND_TSFRESH_ALL,
    KIND_TSFRESH_SELECTED,
    KIND_TSF_SET,
    TSFRESH_PARAMETERS,
    Transformation,
    VectorView,
    view_n_steps,
)
from .transform_kernels import tsf_bounds_whole_halves_quarters

__all__ = [
    'PER_SERIES_TRANSFORMATIONS',
    'PER_SERIES_TABLE_ROW',
    'QUANT_INTERVAL_DEPTH',
    'QUANT_QUANTILE_DIVISOR',
    'per_series_transformation',
    'per_series_view_factories',
]

# Her table's six rows, in her own order.
PER_SERIES_TRANSFORMATIONS = (
    KIND_QUANT,
    KIND_TSFRESH_ALL,
    KIND_TSF_SET,
    KIND_TSFRESH_SELECTED,
    KIND_CATCH22,
    KIND_SIGNATURES,
)

# What her table calls each row, for the run's record.
PER_SERIES_TABLE_ROW: Dict[str, str] = {
    KIND_QUANT: 'quantiles (QUANT)',
    KIND_TSFRESH_ALL: 'tsfresh, all of it (FreshPRINCE)',
    KIND_TSF_SET: 'TSF set: mean, standard deviation, slope',
    KIND_TSFRESH_SELECTED: 'tsfresh, selected features',
    KIND_CATCH22: 'catch22',
    KIND_SIGNATURES: 'Signatures',
}

# aeon's own values, and the first values of her QUANT hyperparameter table
# (interval depth 6, quantile divisor 4). f41 builds `QUANTTransformer()`, which
# is the same two numbers.
QUANT_INTERVAL_DEPTH = 6
QUANT_QUANTILE_DIVISOR = 4

_TASK_TO_ML_TASK = {
    'classification': 'classification',
    'regression': 'regression',
    None: 'auto',
}


def _ml_task(task_type: Optional[str]) -> str:
    """Which test tsfresh's selection uses.

    aeon's own default is 'auto', which reads the label's dtype: an integer,
    boolean or object label is treated as classes and a float label as numbers.
    Every per-series dataset of hers is classification, so passing the task type
    removes the chance of class codes stored as floats being tested as numbers.
    """
    if task_type not in _TASK_TO_ML_TASK:
        raise ValueError(
            f"task_type is 'classification', 'regression' or None, not "
            f'{task_type!r}')
    return _TASK_TO_ML_TASK[task_type]


def per_series_transformation(kind: str, n_steps: int, *,
                              n_jobs: int = 1,
                              task_type: Optional[str] = None
                              ) -> Transformation:
    """One row of her per-series table, with that row's settings."""
    if kind not in PER_SERIES_TRANSFORMATIONS:
        raise ValueError(
            f'{kind!r} is not a row of her per-series table; the rows are '
            + ', '.join(PER_SERIES_TRANSFORMATIONS))
    if kind == KIND_QUANT:
        return Transformation(kind, interval_depth=QUANT_INTERVAL_DEPTH,
                              quantile_divisor=QUANT_QUANTILE_DIVISOR,
                              n_jobs=n_jobs)
    if kind == KIND_TSF_SET:
        # "S over fixed windows of the whole series": the whole series, its two
        # halves and its four quarters.
        return Transformation(
            kind, tsf_bounds=tsf_bounds_whole_halves_quarters(int(n_steps)),
            n_jobs=n_jobs)
    if kind in (KIND_TSFRESH_ALL, KIND_TSFRESH_SELECTED):
        return Transformation(kind, tsfresh_parameters=TSFRESH_PARAMETERS,
                              ml_task=_ml_task(task_type), n_jobs=n_jobs)
    return Transformation(kind, n_jobs=n_jobs)


def per_series_view_factories(view, *,
                              max_feature_matrix_gb: Optional[float],
                              transformations: Optional[Sequence[str]] = None,
                              n_jobs: int = 1,
                              task_type: Optional[str] = None,
                              prepare: Optional[Callable] = None,
                              feature_names: Optional[Sequence[str]] = None,
                              dtype=np.float32,
                              verbose: bool = False) -> Dict[str, VectorView]:
    """One `VectorView` per row of her per-series table, over the same samples.

    `view` is the dataset's (samples, time steps, features) array, which is what
    `kirby.datasets.per_series` loaders return under `reps['raw']`.

    `max_feature_matrix_gb` is f41's size check and has no default: pass a
    number of gigabytes, or None for no limit. A transformation above the limit,
    or one that returns 0 features, raises when the per-fold hook calls it, and
    the hook records it with its size and goes on with the other views.

    `prepare(view, train_idx, val_idx) -> view` is called once per fold before a
    transformation runs; pass the per-fold preprocessing through it. With none,
    every transformation but the selected-features one is computed once for all
    samples and then sliced, which is what f41 does.
    """
    kinds = (tuple(PER_SERIES_TRANSFORMATIONS) if transformations is None
             else tuple(transformations))
    n_steps = view_n_steps(view)
    out: Dict[str, VectorView] = {}
    for kind in kinds:
        transformation = per_series_transformation(
            kind, n_steps, n_jobs=n_jobs, task_type=task_type)
        out[kind] = VectorView(
            kind, transformation, view,
            max_feature_matrix_gb=max_feature_matrix_gb, dtype=dtype,
            prepare=prepare, feature_names=feature_names, verbose=verbose)
    return out
