"""Missing feature values and scaling for per-series and per-time-step views.

One object per dataset, fitted on the TRAINING SAMPLES OF ONE FOLD and applied
to that fold's training and held-out samples. It replaces, for 3-D views, the
three things the vector path uses: `np.nan_to_num`, `kirby.scaling.FeatureScaler`
and the median fill inside `find_best_hybrid._impute_nan`. The vector (2-D) path
is untouched: nothing here runs on it.

WHAT THE BRIEF ASKS FOR (06_brief_for_the_implementing_chat.md section 4,
verbatim):

    "- Missing feature values: copy each dataset's source exactly (03 section
       15). Tree models get missing values as they are where the source does
       that; other models get the source's own fill. Datasets with no missing
       values need no rule.
     - Scaling: one mean and SD per feature, from the training data of each fold
       only. Two exceptions copy the source (03 section 15). Option panel: each
       month, each feature is ranked over stocks and mapped to a normal score,
       and missing values are set to 0; this replaces the mean-and-SD scaling.
       RoBo6: only non-zero values are standardised with the training mean and
       SD, so a 0 stays 0. MASTER's released files are already scaled by the
       source.
     - Qlib: use the copy every script reads, where VWAP0 is empty in every
       sample, not with_vwap/. An all-missing feature is dropped by _impute_nan's
       existing rule."

HOW THE PIECES FIT TOGETHER

`preprocessing_for('<dataset>')` gives the object for one dataset. `fit(view,
train_idx)` reads the training samples only; `transform(view, missing=...)`
gives back the same kind of view it was handed, with the features dropped, the
missing values handled under the policy the MODEL asks for, and the scaling
applied. A `WindowedView` comes back as a `TransformedWindowedView`, which is
still lazy: it applies the fitted numbers inside `_gather`, so FI-2010's 21.15
GiB of windows is never built. A plain 3-D or 2-D array comes back as an array
of the same shape minus the dropped features.

THE STEPS, IN THE ORDER THEY ARE APPLIED

1. The source's own scaling undone, where that is asked for (LOBench only, and
   only on the path Adelaide has not chosen yet; see LOBENCH_SOURCE_SCALING).
2. A panel step, where the source's input is built from the whole cross-section
   of one period: the option panel's within-month rank mapped to a normal score,
   and the corporate bonds' within-month median fill. Both are the source's own
   code, applied to the panel once, because a window of 12 months cannot see the
   other stocks of a month.
3. The features that hold no finite value in THIS FOLD'S TRAINING SAMPLES are
   dropped. This is the brief's "An all-missing feature is dropped by
   _impute_nan's existing rule", and that rule reads the training view alone, so
   the drop is read from the training samples here too. Qlib's VWAP0 (feature
   index 12, NaN in every sample) is the one feature this drops.
4. The missing values still left are either kept as they are, for a model that
   reads them (`MISSING_AS_IS`), or replaced by the source's own fill
   (`MISSING_FILLED`). The policy comes from the model, through
   `missing_policy_for_model`, not from the dataset.
5. The scaling: one mean and one SD per feature from the training samples, or
   one of the three exceptions the brief names.

WHERE THE STATISTICS COME FROM

One mean and one SD per FEATURE, over the samples and time steps of the training
samples only. On a `WindowedView` a panel cell sits in up to N windows, so the
statistic counts it once per window it sits in. The pass does not gather any
window: `_training_cell_weights` counts, per (entity, time step) cell, how many
training windows hold that cell, and the mean and SD are then the weighted ones
over the panel. That is the same number a pass over every gathered window gives,
measured in `tests/test_timeseries_preprocess.py`, for about one fiftieth of the
reading on FI-2010.

Adelaide's 0/1 rule of 2026-10-05 (HANDOFF_EXPERIMENT_ALIGNMENT.md 2.3 item 17,
"0/1 features are never scaled; continuous features are standardised;
everywhere") holds here too, under the plain mean-and-SD rule: a feature whose
every training value is 0 or 1 keeps its centre at 0 and its spread at 1, as
`kirby.scaling.FeatureScaler` does on a matrix. Speck's four ciphertext-word
features are 0/1, so this is the rule that leaves them alone.

ONE SETTING IS NOT DECIDED: LOBENCH
See `LOBENCH_SOURCE_SCALING` below. `preprocessing_for('lobench')` refuses to
build an object until the argument is given a value, so LOBench cannot run under
either reading by accident.

THE TRAINING LABELS OF QLIB AND MASTER, in the last section of this file.
Both sources transform their training labels per day in their own code, and
neither label file holds a transformed label. `label_transform_for(<dataset>)`
gives the object; `training_labels(labels, periods, train_idx)` is the only
entry point it has, so a held-out block's labels cannot pass through it. Which
of Qlib's two transforms it takes is an argument with no default, because
Qlib's own benchmark runs both.
"""
import hashlib
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .windowed_view import WindowedView

__all__ = [
    'LABEL_RULES',
    'LABEL_TRANSFORM_NAMES',
    'LABEL_UNCHANGED',
    'LOBENCH_KEEP_SOURCE_SCALING',
    'LOBENCH_SOURCE_SCALING',
    'LOBENCH_UNDO_AND_REFIT_PER_FOLD',
    'MASTER_DROP_EXTREME_SHARE',
    'MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE',
    'MISSING_AS_IS',
    'MISSING_FILLED',
    'MODELS_READING_MISSING_VALUES',
    'PREPROCESSING_RULES',
    'QLIB_LABEL_CS_RANK_NORM',
    'QLIB_LABEL_CS_ZSCORE',
    'QLIB_LABEL_TRANSFORMS',
    'LabelRule',
    'PerFoldLabelTransform',
    'PerFoldPreprocessing',
    'PreprocessingRule',
    'TrainingLabels',
    'TransformedWindowedView',
    'clear_stepped_panels',
    'cs_rank_norm_per_day',
    'cs_zscore_per_day',
    'gs25_rank_to_normal_score',
    'label_rule_for',
    'label_transform_for',
    'master_drop_extreme_per_day',
    'master_drop_extreme_then_cs_zscore_per_day',
    'missing_policy_for_model',
    'preprocessing_for',
    'rule_for',
]

# ── the names of the rules ────────────────────────────────────────────────────

# Scaling rules. One per dataset; the brief names three exceptions to the first.
SCALING_PER_FOLD_MEAN_SD = 'per_fold_mean_sd'
SCALING_NON_ZERO_MEAN_SD = 'non_zero_mean_sd'          # RoBo6
SCALING_WITHIN_MONTH_RANK_NORMAL = 'within_month_rank_normal'   # option panel
SCALING_SOURCE_ALREADY_SCALED = 'source_already_scaled'         # MASTER

# Missing-value fills. One per dataset; what the source itself fills with.
FILL_NONE = 'none'                       # the dataset holds no missing value
FILL_TRAINING_MEDIAN = 'training_median'          # Qlib
FILL_PERIOD_MEDIAN_THEN_ZERO = 'period_median_then_zero'   # corporate bonds
FILL_ZERO_IN_RANK_TRANSFORM = 'zero_in_rank_transform'     # option panel

# What a model asks for. The brief: "Tree models get missing values as they are
# where the source does that; other models get the source's own fill."
MISSING_AS_IS = 'as_is'
MISSING_FILLED = 'filled'
_MISSING_POLICIES = (MISSING_AS_IS, MISSING_FILLED)

# The model names that read a missing value themselves. Every other model gets
# the source's own fill. These are the DEFAULT_MODELS keys of
# find_best_hybrid.py whose library takes NaN in fit: LightGBM, XGBoost and
# CatBoost each learn a default direction for a missing value. scikit-learn's
# random forest does not take NaN at all, so `rf` and `rf_l1` are not here even
# though the corporate-bond source hands NaN to its own random forest.
MODELS_READING_MISSING_VALUES = frozenset({
    'lightgbm', 'lightgbm_huber', 'xgboost', 'catboost',
    # The per-time-step placeholder tree model
    # (`kirby.models.ts_lightgbm.LightGBMPerTimeStepRegressor`). Its name is not
    # 'lightgbm' -- KIRBy's vector 'lightgbm' is 100 trees at the library's
    # defaults and this one carries Qlib's Alpha158 settings -- so without the
    # name here the ONE model this rule exists for was handed the source's fill.
    # Qlib and the corporate bonds are the two sources whose own tree models
    # take a NaN as it is (03 section 15).
    'lightgbm_per_time_step',
})


def missing_policy_for_model(model_name: Optional[str]) -> str:
    """`MISSING_AS_IS` for a model that reads missing values, else filled.

    The policy is the model's, not the dataset's: the same fitted object serves
    LightGBM with the missing values still in and the LSTM with the source's
    fill. A dataset with no missing value gives the same numbers either way.
    """
    if model_name is not None and str(model_name) in MODELS_READING_MISSING_VALUES:
        return MISSING_AS_IS
    return MISSING_FILLED


# ── LOBench: undo the source's scaling and refit per fold ─────────────────────

# LOBench's stored X was already scaled by its source, with one price mean and
# SD and one volume mean and SD per asset, computed on days 1 to 7
# (meta.json feature_scaling: "already normalized by the source: grouped-affine
# per asset with training-only statistics ...", statistics under
# meta.json normalization_training_only). KIRBy's walk-forward outer folds 0
# and 1 test on days 6 and 7, so those test days sit inside the statistics that
# scaled the data. Adelaide, 2026-12-16, told the two readings below and asked
# which LOBench takes: "yes" to undoing the source's scaling and redoing it per
# fold. `LOBENCH_SOURCE_SCALING_DEFAULT` is that choice:
#
#   'keep_source_scaling'       leave the released values as they are, which is
#                               what "MASTER's released files are already scaled
#                               by the source" does for MASTER;
#   'undo_and_refit_per_fold'   multiply the released values back by the stored
#                               per-asset statistics and fit one mean and SD per
#                               feature on each fold's training samples, which is
#                               what "from the training data of each fold only"
#                               asks for.
#
# Both are written. `preprocessing_for('lobench')` takes the chosen one by
# default and still accepts the other.
LOBENCH_KEEP_SOURCE_SCALING = 'keep_source_scaling'
LOBENCH_UNDO_AND_REFIT_PER_FOLD = 'undo_and_refit_per_fold'
LOBENCH_SOURCE_SCALING = (LOBENCH_KEEP_SOURCE_SCALING,
                          LOBENCH_UNDO_AND_REFIT_PER_FOLD)

# Adelaide, 2026-12-16: "yes" to undoing the source's scaling and redoing it on
# each fold's training days only.
LOBENCH_SOURCE_SCALING_DEFAULT = LOBENCH_UNDO_AND_REFIT_PER_FOLD

# The panel a source's own step built, keyed by (the raw panel's identity, the
# dataset and the rule). Two sources have such a step -- the option panel's
# within-month rank mapped to a normal score and the corporate bonds' within-
# month median fill -- and neither fits a number on a fold, so every fold of one
# search reads the same stepped panel. Holding it here and not on the object is
# what keeps a per-fold object cheap. `clear_stepped_panels()` empties it.
_STEPPED_PANELS: Dict[Tuple[str, str], np.ndarray] = {}


def clear_stepped_panels() -> None:
    """Forget every stepped panel (467 MB for the option panel, 85 MB bonds)."""
    _STEPPED_PANELS.clear()


# ── one rule per dataset ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class PreprocessingRule:
    """What one dataset's source does about missing values and scaling.

    name            the panel or per-series dataset the rule belongs to
    input_kind      'per_series' or 'per_time_step'
    scaling         one of the four SCALING_ names
    fill            one of the four FILL_ names
    source          the source's own code, quoted, and where it was read
    """

    name: str
    input_kind: str
    scaling: str
    fill: str
    source: str
    undo_source_scaling: bool = False
    note: str = ''


_PER_SERIES = 'per_series'
_PER_TIME_STEP = 'per_time_step'


def _lobench_rule(source_scaling: str) -> PreprocessingRule:
    """LOBench's rule under one of the two readings.

    `LOBENCH_SOURCE_SCALING_DEFAULT` is the one Adelaide chose on 2026-12-16.
    """
    if source_scaling not in LOBENCH_SOURCE_SCALING:
        raise ValueError(
            'lobench needs lobench_source_scaling='
            f'{LOBENCH_KEEP_SOURCE_SCALING!r} or '
            f'{LOBENCH_UNDO_AND_REFIT_PER_FOLD!r}, not {source_scaling!r}.')
    undo = source_scaling == LOBENCH_UNDO_AND_REFIT_PER_FOLD
    return PreprocessingRule(
        name='lobench', input_kind=_PER_TIME_STEP,
        scaling=(SCALING_PER_FOLD_MEAN_SD if undo
                 else SCALING_SOURCE_ALREADY_SCALED),
        fill=FILL_NONE, undo_source_scaling=undo,
        source=(
            '0 missing feature values: before release the source forward-fills '
            'at most 30 s and drops any state still holding a NaN '
            '(data_pipeline.py:117-118, 160), and the three window rules take '
            'present states only. meta.json feature_scaling: "already '
            'normalized by the source: grouped-affine per asset with '
            'training-only statistics (one mean/std for all 20 price features, '
            'one for all 20 volume features); stats per asset under '
            'normalization_training_only".'),
        note=('source scaling '
              + ('undone from meta.json and refitted on each fold'
                 if undo else 'left as released')))


# The 11 rules, keyed by the panel (per-time-step) or the dataset (per-series).
# 03 section 15 "Missing feature values: each source's handling (checked
# 2026-12-14 from source code and local files)" is the source of every quote
# below, together with the file it names.
PREPROCESSING_RULES: Dict[str, PreprocessingRule] = {
    'lsst': PreprocessingRule(
        name='lsst', input_kind=_PER_SERIES,
        scaling=SCALING_PER_FOLD_MEAN_SD, fill=FILL_NONE,
        source=('0 missing ("@missing false" in LSST_TRAIN.ts). No rule '
                'needed.')),
    'ucr_crop': PreprocessingRule(
        name='ucr_crop', input_kind=_PER_SERIES,
        scaling=SCALING_PER_FOLD_MEAN_SD, fill=FILL_NONE,
        source=('0 missing (UCR README "Missing value: No"). No rule needed. '
                'The archive already normalised the series (-1.014 to 1.051); '
                'the per-fold mean and SD are fitted on top of that, as they '
                'are for every other dataset.')),
    'beans_bats': PreprocessingRule(
        name='beans_bats', input_kind=_PER_SERIES,
        scaling=SCALING_PER_FOLD_MEAN_SD, fill=FILL_NONE,
        source=('0 missing: the grid is torchaudio MFCC of a real waveform '
                '(beans_bats_published.py mfcc_stats, lines 194-212), which '
                'cannot be NaN. No rule needed.')),
    'robo6': PreprocessingRule(
        name='robo6', input_kind=_PER_SERIES,
        scaling=SCALING_NON_ZERO_MEAN_SD, fill=FILL_NONE,
        source=(
            '0 NaN. 0.0 marks "no observation" in 58.93% of time steps (lcdc '
            'track_to_grid). The source standardises only non-zero values, '
            'using the training mean and SD, so a 0 stays 0 '
            '(RoBo6_Model_Comparison/dataset.py:39, verbatim: '
            '"data[data != 0] = (data[data != 0] - self.mean[column]) / '
            'self.std[column]"). Its own mean and SD are over non-zero values: '
            'raw/mean_std.csv holds mag 3.249605641147699 / 0.733620018883441, '
            'and the first 512 curves give 3.2827 / 0.7479 over the non-zero '
            'values against 1.3316 / 1.6808 over every value (measured '
            '2026-12-16). So the per-fold statistics are over the non-zero '
            'values of the training samples.')),
    'speck': PreprocessingRule(
        name='speck', input_kind=_PER_SERIES,
        scaling=SCALING_PER_FOLD_MEAN_SD, fill=FILL_NONE,
        source=('generated bits, 0 missing (b11_speck_published.py:99-125). No '
                'rule needed. All four features are 0/1, so Adelaide\'s 0/1 '
                'rule leaves every one of them unscaled.')),
    'fi2010': PreprocessingRule(
        name='fi2010', input_kind=_PER_TIME_STEP,
        scaling=SCALING_PER_FOLD_MEAN_SD, fill=FILL_NONE,
        source=('0 missing in the feature values. The 46.4% empty cells are '
                'padding in the local grid, and the window rule takes present '
                'cells only. DeepLOB\'s notebook has no NaN step. meta.json '
                'feature_scale: "Features are not z-scored; any scaling is per '
                'fold, by the test script."')),
    'qlib_csi300_alpha158': PreprocessingRule(
        name='qlib_csi300_alpha158', input_kind=_PER_TIME_STEP,
        scaling=SCALING_PER_FOLD_MEAN_SD, fill=FILL_TRAINING_MEDIAN,
        source=(
            'VWAP0 is 100% missing, and this is the copy every script reads, '
            'never with_vwap/, so VWAP0 (feature index 12) is the feature the '
            'all-missing rule drops. The other 157 features are 1.92% missing. '
            'Tree models (LightGBM, XGBoost, CatBoost): NaN goes to the model '
            'as is. Networks: "training median and MAD scaling, clipped at '
            '+-3, then NaN filled with 0, which equals the training median" '
            '(pyqlib 0.9.7 processor.py RobustZScoreNorm + Fillna(0), and the '
            'workflow yamls). The fill copied here is that value in the '
            'features\' own units, each feature\'s median over the training '
            'samples, which is also the fallback Adelaide accepted on '
            '2026-12-14 ("each feature\'s training median"). The scaling on '
            'top of it is her per-fold mean and SD, not the source\'s median '
            'and MAD.')),
    'master_last_day': PreprocessingRule(
        name='master_last_day', input_kind=_PER_TIME_STEP,
        scaling=SCALING_SOURCE_ALREADY_SCALED, fill=FILL_NONE,
        source=('0 missing in the released pickles. "RobustZScoreNorm fitted '
                '2008-01-01..2020-03-31, clipped to [-3,3], Fillna 0" (MASTER '
                'README:84, repeated in meta.json feature_preprocessing), so '
                'the released files are already scaled by the source and '
                'nothing is scaled here.')),
    'corporate_bonds': PreprocessingRule(
        name='corporate_bonds', input_kind=_PER_TIME_STEP,
        scaling=SCALING_PER_FOLD_MEAN_SD, fill=FILL_PERIOD_MEDIAN_THEN_ZERO,
        source=(
            '5.41% missing. The source drops rows with missing `me`, then fits '
            'StandardScaler on training months. "EBM/RF/XGBoost receive NaN as '
            'is; OLS and LASSO fill NaN with the month\'s cross-sectional '
            'median, then 0" (meta.json missing_features_in_source; Main.ipynb '
            'cells 6, 9, 42). The month median is over the firms of that same '
            'month, which is why it is applied to the panel and not inside a '
            '12-month window.')),
    'option_panel': PreprocessingRule(
        name='option_panel', input_kind=_PER_TIME_STEP,
        scaling=SCALING_WITHIN_MONTH_RANK_NORMAL,
        fill=FILL_ZERO_IN_RANK_TRANSFORM,
        source=(
            '14.9% missing among the authors\' sample cells. "Each month, each '
            'feature is ranked over stocks and mapped to a normal score. '
            'Missing values are then set to 0, which is that month\'s median" '
            '(package_data_all_greeks.m:57-80). meta.json features_note: "raw '
            'characteristics as shipped, NaN where missing. The authors\' '
            'model input is a within-month rank mapped through the inverse '
            'normal, missing set to 0, plus a constant '
            '(package_data_all_greeks.m); load.gs25_rank_transform reproduces '
            'it." The authors\' 47th constant feature is dropped, because a '
            'constant carries no information and KIRBy counts features in its '
            'budget. This replaces the mean-and-SD scaling, so no mean or SD '
            'is fitted, and both missing-value policies get the same values: '
            'the source has no variant that keeps a missing value.')),
}

# How a dataset entry's name reaches its rule. The registry names
# (`dataset_policy.py`) and the loader entry names
# (`kirby.datasets.per_time_step`) spell the same task two ways, so both are
# resolved: 'fi2010_k10', 'fi2010__mid_price_direction_10_events' and 'fi2010'
# all give the FI-2010 rule.
_NAME_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ('qlib_csi300_alpha158', 'qlib_csi300_alpha158'),
    ('master_last_day', 'master_last_day'),
    ('corporate_bonds', 'corporate_bonds'),
    ('option_panel', 'option_panel'),
    ('beans_bats', 'beans_bats'),
    ('ucr_crop', 'ucr_crop'),
    ('fi2010', 'fi2010'),
    ('lobench', 'lobench'),
    ('speck', 'speck'),
    ('robo6', 'robo6'),
    ('lsst', 'lsst'),
)


def _rule_key(dataset: str) -> str:
    """Which rule one dataset entry's name belongs to."""
    name = str(dataset)
    if name in PREPROCESSING_RULES or name == 'lobench':
        return name
    head = name.split('__')[0]
    if head in PREPROCESSING_RULES or head == 'lobench':
        return head
    for prefix, key in _NAME_PREFIXES:
        if name.startswith(prefix):
            return key
    raise ValueError(
        f'{dataset!r} has no preprocessing rule; the rules are '
        f'{", ".join(sorted(set(list(PREPROCESSING_RULES) + ["lobench"])))}, '
        'and a dataset entry is matched by its panel name (for example '
        'fi2010_k10 and fi2010__mid_price_direction_10_events both match '
        'fi2010)')


def rule_for(dataset: str, *, lobench_source_scaling: Optional[str] = None
             ) -> PreprocessingRule:
    """The rule of one dataset entry, panel or per-series dataset."""
    key = _rule_key(dataset)
    if key == 'lobench':
        chosen = lobench_source_scaling or LOBENCH_SOURCE_SCALING_DEFAULT
        if chosen not in LOBENCH_SOURCE_SCALING:
            raise ValueError(
                f'lobench_source_scaling must be one of '
                f'{", ".join(map(repr, LOBENCH_SOURCE_SCALING))}, '
                f'not {lobench_source_scaling!r}')
        return _lobench_rule(chosen)
    if lobench_source_scaling is not None:
        raise ValueError(
            f'lobench_source_scaling is LOBench only, and {dataset!r} is not '
            f'LOBench')
    return PREPROCESSING_RULES[key]


def preprocessing_for(dataset: str, *, meta: Optional[dict] = None,
                      entities: Optional[Sequence[str]] = None,
                      lobench_source_scaling: Optional[str] = None
                      ) -> 'PerFoldPreprocessing':
    """The preprocessing object of one dataset entry, before it is fitted.

    Arguments
    ---------
    dataset : a dataset entry's name, a panel's name or a per-series dataset's
        name. Both spellings reach the same rule.
    meta : the source's meta.json, needed only by LOBench on the
        `undo_and_refit_per_fold` path, which reads
        `meta['normalization_training_only']` and `meta['entities']`.
    entities : the entity name of each entity index, where meta does not carry
        them in panel order.
    lobench_source_scaling : LOBench only. None takes
        `LOBENCH_SOURCE_SCALING_DEFAULT`, Adelaide's choice of 2026-12-16.
    """
    rule = rule_for(dataset, lobench_source_scaling=lobench_source_scaling)
    return PerFoldPreprocessing(rule, dataset=str(dataset), meta=meta,
                                entities=entities)


# ── the option panel's transform, ported from the data folder's load.py ───────


def gs25_rank_to_normal_score(panel, *, keep_constant: bool = False,
                              dtype=np.float32) -> np.ndarray:
    """The option panel's own input transform, per month over the stocks.

    Ported from `<grid_t_data>/option_panel/load.py` `gs25_rank_transform`,
    which the folder's meta.json names as the reproduction of the authors'
    `package_data_all_greeks.m`. That function, verbatim:

        N, T, L = X.shape
        Z = np.zeros((N, T, L + 1), dtype=np.float32)
        for t in range(T):
            for l in range(L):
                c = X[:, t, l]
                ok = np.isfinite(c)
                if not ok.any():
                    continue
                _, ia = np.unique(c[ok], return_inverse=True)
                ia = ia + 1
                Z[ok, t, l] = norm.ppf(ia / (ia.max() + 1))
        Z[:, :, L] = 1.0
        return Z

    So: within one month, the stocks holding a finite value are ranked, ties
    share a rank, the rank is divided by the number of DISTINCT values plus one,
    and the quotient goes through the inverse normal. A missing value stays 0,
    which is that month's median. The arithmetic here is the same; the only
    change is that the authors' 47th constant feature is dropped unless
    `keep_constant` is set, because a constant carries no information and
    KIRBy's budget counts features.
    """
    from scipy.stats import norm

    arr = np.asarray(panel)
    if arr.ndim != 3:
        raise ValueError(
            f'the option panel transform takes (entities, time steps, '
            f'features), not shape {arr.shape}')
    n_entities, n_steps, n_features = arr.shape
    width = n_features + 1 if keep_constant else n_features
    out = np.zeros((n_entities, n_steps, width), dtype=dtype)
    for t in range(n_steps):
        block = np.asarray(arr[:, t, :])
        for feature in range(n_features):
            column = block[:, feature]
            ok = np.isfinite(column)
            if not ok.any():
                continue
            _, ia = np.unique(column[ok], return_inverse=True)
            ia = np.ravel(ia) + 1
            out[ok, t, feature] = norm.ppf(ia / (ia.max() + 1))
    if keep_constant:
        out[:, :, n_features] = 1.0
    return out


def _nanmedian(values, axis=None):
    """`np.nanmedian` without the all-missing warning, which is expected here.

    A feature with no value in one month, or in a fold's training samples, is
    normal in these panels: the caller turns the NaN that comes back into the
    source's own second fill.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _period_median_then_zero(panel, present, dtype=np.float32) -> np.ndarray:
    """The corporate bonds' fill: that month's median over firms, then 0.

    Main.ipynb cell 42 fills each missing feature value with the median of that
    feature over the firms of the SAME month, and anything still missing with 0.
    One month of a 12-month window cannot see the other firms of that month, so
    the fill is applied to the panel once and the windows are gathered from the
    filled panel. The median of a month is over that month's firms only, as the
    source computes it, so no value of another month ever reaches a sample.
    """
    arr = np.asarray(panel)
    if arr.ndim != 3:
        raise ValueError(
            f'the period-median fill takes (entities, time steps, features), '
            f'not shape {arr.shape}')
    out = np.array(arr, dtype=dtype, copy=True)
    present = np.asarray(present, dtype=bool)
    width = int(arr.shape[2])
    for t in range(arr.shape[1]):
        month = out[:, t, :]
        missing = ~np.isfinite(month)
        if not missing.any():
            continue
        rows = present[:, t]
        median = np.full(width, np.nan)
        if rows.any():
            values = month[rows]
            values = np.where(np.isfinite(values), values, np.nan)
            median = _nanmedian(values, axis=0)
        median = np.where(np.isfinite(median), median, 0.0)
        month[missing] = median[np.nonzero(missing)[1]]
    return out


# ── the fitted object ─────────────────────────────────────────────────────────

# How many bytes one block of the panel may hold while the statistics are
# accumulated in float64. Memory and speed only, never a score.
_STATS_BLOCK_BYTES = 64 * 1024 ** 2


def _blocks(n: int, per_unit_bytes: int, block_bytes: int):
    """Ranges of `n` whose block holds at most `block_bytes` bytes."""
    step = max(1, int(max(1, block_bytes) // max(1, per_unit_bytes)))
    for start in range(0, n, step):
        yield start, min(start + step, n)


class _Accumulator:
    """Weighted sums per feature, for the mean and the SD.

    The sums are of `value - shift`, where the shift is the weighted mean of
    the first block added. Summing the raw values instead loses the SD of a
    feature whose values are far from zero and close to each other: the
    cancellation in `E[x^2] - E[x]^2` costs about `(mean / SD)^2 * 2.2e-16` of
    the variance, which is 2e-6 of it at a mean 100,000 times the SD. With the
    shift the same quotient is of order 1.
    """

    def __init__(self, width: int):
        self.total = np.zeros(width, np.float64)
        self.total_sq = np.zeros(width, np.float64)
        self.count = np.zeros(width, np.float64)
        self.non_binary = np.zeros(width, bool)
        self.shift = np.zeros(width, np.float64)
        self._shift_set = False

    @classmethod
    def zeros(cls, width: int) -> '_Accumulator':
        return cls(width)

    def add(self, values: np.ndarray, weight=None, non_zero_only: bool = False):
        """One block of values, with one weight per sample and time step."""
        x = np.asarray(values, dtype=np.float64)
        counted = np.isfinite(x)
        if non_zero_only:
            counted &= x != 0.0
        xv = np.where(counted, x, 0.0)
        if weight is None:
            w = counted.astype(np.float64)
        else:
            w = np.asarray(weight, dtype=np.float64) * counted
        axes = tuple(range(x.ndim - 1))
        # The 0/1 test reads the values themselves, before any shift.
        self.non_binary |= ((w > 0) & (xv != 0.0) & (xv != 1.0)).any(axis=axes)
        block_count = w.sum(axis=axes)
        if not self._shift_set:
            block_total = (xv * w).sum(axis=axes)
            with np.errstate(invalid='ignore', divide='ignore'):
                shift = np.where(block_count > 0, block_total / block_count, 0.0)
            self.shift = np.where(np.isfinite(shift), shift, 0.0)
            self._shift_set = True
        centred = np.where(counted, x - self.shift, 0.0)
        self.total += (centred * w).sum(axis=axes)
        self.total_sq += (centred * centred * w).sum(axis=axes)
        self.count += block_count

    def mean_and_scale(self, binary_unscaled: bool) -> Tuple[np.ndarray,
                                                             np.ndarray]:
        """The mean and the spread each feature is divided by.

        A feature with no counted value keeps mean 0 and spread 1, so it passes
        through: there is nothing to fit it on. A feature whose spread is 0
        keeps spread 1, which is what scikit-learn's StandardScaler does
        (`_handle_zeros_in_scale`), so a constant feature becomes a column of
        zeros instead of NaN. A 0/1 feature keeps mean 0 and spread 1 under
        Adelaide's rule of 2026-10-05.
        """
        count = self.count
        safe = count > 0
        centred_mean = np.zeros_like(self.total)
        centred_mean[safe] = self.total[safe] / count[safe]
        mean = np.where(safe, centred_mean + self.shift, 0.0)
        variance = np.zeros_like(self.total)
        variance[safe] = (self.total_sq[safe] / count[safe]
                          - centred_mean[safe] ** 2)
        variance[variance < 0] = 0.0            # float noise on a constant
        scale = np.sqrt(variance)
        scale[~(scale > 0)] = 1.0
        if binary_unscaled:
            binary = safe & ~self.non_binary
            mean = np.where(binary, 0.0, mean)
            scale = np.where(binary, 1.0, scale)
        return mean, scale


class PerFoldPreprocessing:
    """One dataset's missing-value and scaling rule, fitted on one fold.

    `fit(view, train_idx)` reads the training samples only. `transform(view,
    missing=...)` gives back the same kind of view, with the all-missing
    features dropped, the missing values under the model's policy, and the
    scaling applied.

    After fit:
        kept_features_   which features of the view survive, in view order
        mean_            one mean per kept feature, 0 where nothing is scaled
        scale_           one spread per kept feature, 1 where nothing is scaled
        fill_values_     the source's own fill per kept feature, or None
        binary_mask_     the kept features whose every training value is 0 or 1
    """

    def __init__(self, rule: PreprocessingRule, *, dataset: Optional[str] = None,
                 meta: Optional[dict] = None,
                 entities: Optional[Sequence[str]] = None):
        self.rule = rule
        self.dataset = dataset or rule.name
        self.meta = meta or {}
        self._entities = list(entities) if entities is not None else None
        self.n_features_in_: Optional[int] = None
        self.kept_features_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.fill_values_: Optional[np.ndarray] = None
        self.binary_mask_: Optional[np.ndarray] = None
        # Panel-wide arrays, in the panel's own feature numbering, which is what
        # a WindowedView's `feature_index` indexes into.
        self._mean_full: Optional[np.ndarray] = None
        self._scale_full: Optional[np.ndarray] = None
        self._fill_full: Optional[np.ndarray] = None
        self._undo_mean: Optional[np.ndarray] = None     # (entities, features)
        self._undo_scale: Optional[np.ndarray] = None
        self._panel_cache: Dict[str, np.ndarray] = {}
        self._fitted = False

    # ---- what the rule needs ----

    @property
    def scales(self) -> bool:
        return self.rule.scaling in (SCALING_PER_FOLD_MEAN_SD,
                                     SCALING_NON_ZERO_MEAN_SD)

    @property
    def non_zero_only(self) -> bool:
        return self.rule.scaling == SCALING_NON_ZERO_MEAN_SD

    @property
    def has_panel_step(self) -> bool:
        """Whether the source builds its input from a whole month at a time.

        Two sources do. The option panel ranks each feature over the stocks of
        one month, which is its input and its scaling in one, so that step runs
        whatever the model asks for. The corporate bonds fill a missing value
        with the median over the firms of the same month, which is a fill, so
        that step runs only for a model that asks for the fill. A window of 12
        months cannot see the other firms of a month, which is why both are
        applied to the panel.
        """
        return (self.rule.scaling == SCALING_WITHIN_MONTH_RANK_NORMAL
                or self.rule.fill == FILL_PERIOD_MEDIAN_THEN_ZERO)

    def _panel_step_applies(self, missing: str) -> bool:
        if self.rule.scaling == SCALING_WITHIN_MONTH_RANK_NORMAL:
            return True
        return (self.rule.fill == FILL_PERIOD_MEDIAN_THEN_ZERO
                and missing == MISSING_FILLED)

    def __repr__(self) -> str:
        return (f'PerFoldPreprocessing(dataset={self.dataset!r}, '
                f'scaling={self.rule.scaling!r}, fill={self.rule.fill!r}, '
                f'fitted={self._fitted})')

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                f'the preprocessing of {self.dataset!r} has not been fitted; '
                'call fit(view, train_idx) on this fold\'s training samples '
                'first')

    # ---- the LOBench undo ----

    def _load_undo(self, n_entities: int, n_features: int) -> None:
        """The per-asset statistics that scaled LOBench's released X.

        meta.json feature_scaling: "grouped-affine per asset with training-only
        statistics (one mean/std for all 20 price features, one for all 20
        volume features); stats per asset under normalization_training_only".
        The 40 features are 20 prices (BidPrice10..BidPrice1, AskPrice1..10)
        then 20 volumes, in meta.json feature_names order, so the first 20 take
        the price statistics and the last 20 the volume statistics.
        """
        stats = self.meta.get('normalization_training_only')
        if not stats:
            raise ValueError(
                f'{self.dataset}: undoing the source\'s scaling needs '
                "meta.json's normalization_training_only; pass the source's "
                'meta.json as preprocessing_for(..., meta=meta)')
        names = self._entities or self.meta.get('entities')
        if not names or len(names) != n_entities:
            raise ValueError(
                f'{self.dataset}: the per-asset statistics are keyed by asset '
                f'name, so the name of each of the {n_entities} entities is '
                'needed; pass entities=... or a meta.json holding "entities"')
        if n_features != 40:
            raise ValueError(
                f'{self.dataset}: the source scaled 20 price features and 20 '
                f'volume features, and this panel holds {n_features}')
        mean = np.zeros((n_entities, n_features), np.float64)
        scale = np.ones((n_entities, n_features), np.float64)
        for e, name in enumerate(names):
            try:
                s = stats[name]
            except KeyError:
                raise ValueError(
                    f'{self.dataset}: meta.json holds no '
                    f'normalization_training_only for {name!r}') from None
            mean[e, :20] = float(s['price_mean'])
            scale[e, :20] = float(s['price_std'])
            mean[e, 20:] = float(s['volume_mean'])
            scale[e, 20:] = float(s['volume_std'])
        self._undo_mean, self._undo_scale = mean, scale

    def _undo_block(self, block: np.ndarray, entity, feature_index
                    ) -> np.ndarray:
        """The source's own scaling multiplied back out of one block."""
        if self._undo_mean is None:
            return block
        rows = np.asarray(entity, dtype=np.int64)
        mean = self._undo_mean[rows][:, feature_index]
        scale = self._undo_scale[rows][:, feature_index]
        if block.ndim == 3:
            mean, scale = mean[:, None, :], scale[:, None, :]
        return block * scale.astype(block.dtype) + mean.astype(block.dtype)

    # ---- the panel step ----

    def _stepped_panel(self, view: WindowedView) -> Tuple[np.ndarray, str, str]:
        """The panel the source's own input is built from, and what names it.

        One panel is stepped once and kept, because every fold and every model
        of one dataset reads the same stepped panel: the option panel's ranks
        and the corporate bonds' month medians are the source's own input, with
        no number fitted on a fold. The copy is 467 MB for the option panel and
        85 MB for the bonds.
        """
        panel = view.panel
        key = view._source.panel_identity().hex()
        tag = f'{self.dataset}|{self.rule.scaling}|{self.rule.fill}'
        # The cache sits on the MODULE, not on this object, so the five folds of
        # one search share one stepped panel. One object per fold is what the
        # search builds (the mean, the SD and the fill are this fold's), and a
        # per-object cache would rank the option panel's 7,862 stocks over each
        # of its 323 months once per fold per view.
        cache_key = (key, tag)
        if cache_key not in _STEPPED_PANELS:
            if self.rule.scaling == SCALING_WITHIN_MONTH_RANK_NORMAL:
                _STEPPED_PANELS[cache_key] = gs25_rank_to_normal_score(
                    panel, dtype=np.float32)
            elif self.rule.fill == FILL_PERIOD_MEDIAN_THEN_ZERO:
                _STEPPED_PANELS[cache_key] = _period_median_then_zero(
                    panel, view.present, dtype=np.float32)
            else:                               # pragma: no cover - guarded
                raise RuntimeError(
                    f'{self.dataset}: no panel step to build')
        self._panel_cache[cache_key] = _STEPPED_PANELS[cache_key]
        return _STEPPED_PANELS[cache_key], tag, key

    def _view_over_stepped_panel(self, view: WindowedView) -> WindowedView:
        """`view`'s samples, read from the panel the source's step built."""
        if not np.array_equal(view.feature_index,
                              np.arange(view.panel.shape[2])):
            raise ValueError(
                f'{self.dataset}: the source builds its input from a whole '
                'month of the panel, so the preprocessing has to be given the '
                'view of every feature, not a view with features already '
                'selected')
        panel, tag, identity = self._stepped_panel(view)
        # The stepped panel is named by the raw panel's own identity and the
        # rule that built it, so a cache key never hashes 467 MB of values and
        # two rules never give one name.
        return WindowedView(panel, view.entity, view.time_step, view.n_steps,
                            view.window_rule, present=view.present,
                            session=view.session, dtype=panel.dtype,
                            panel_id=f'{self.dataset}|{tag}|{identity}',
                            batch_bytes=view.batch_bytes)

    # ---- fit ----

    def fit(self, view, train_idx=None, *,
            block_bytes: int = _STATS_BLOCK_BYTES) -> 'PerFoldPreprocessing':
        """Read this fold's training samples and fit the rule's numbers.

        `view` is a `WindowedView`, a 3-D array of (samples, time steps,
        features) or a 2-D array of (samples, features). `train_idx` holds the
        positions of the training samples; None means every sample, which is
        what a run with no held-out samples asks for.

        GIVE THE WHOLE VIEW AND THE TRAINING POSITIONS where the caller holds
        both: a `WindowedView` then reads the panel in blocks and gathers no
        window at all. Handed the training samples on their own with
        `train_idx=None`, it reads the same cells and gives the same numbers,
        because every number here -- the drop, the mean, the SD and the fill --
        is read from the training samples and nothing else.

        `block_bytes` is how many bytes one block of the reading may hold. It
        bounds memory and nothing else: every block gives the same sums, so the
        mean, the SD and the fill do not depend on it.
        """
        self._panel_cache.clear()
        block_bytes = int(block_bytes)
        if isinstance(view, WindowedView):
            self.n_features_in_ = int(view.panel.shape[2])
            self._fit_windowed(view, train_idx, block_bytes)
        else:
            arr = np.asarray(view)
            self.n_features_in_ = int(arr.shape[-1])
            self._fit_array(arr, train_idx, block_bytes)
        self._fitted = True
        return self

    def _finish(self, keep: np.ndarray, acc: Optional[_Accumulator],
                fill_full: Optional[np.ndarray]) -> None:
        width = keep.shape[0]
        if acc is None:
            self._mean_full = np.zeros(width, np.float64)
            self._scale_full = np.ones(width, np.float64)
            binary = np.zeros(width, bool)
        else:
            self._mean_full, self._scale_full = acc.mean_and_scale(
                binary_unscaled=self.rule.scaling == SCALING_PER_FOLD_MEAN_SD)
            binary = (acc.count > 0) & ~acc.non_binary
        self._fill_full = fill_full
        self.kept_features_ = np.flatnonzero(keep).astype(np.int64)
        self.mean_ = self._mean_full[self.kept_features_]
        self.scale_ = self._scale_full[self.kept_features_]
        self.binary_mask_ = binary[self.kept_features_]
        self.fill_values_ = (None if fill_full is None
                             else fill_full[self.kept_features_])

    @property
    def n_features_out_(self) -> int:
        self._check_fitted()
        return int(self.kept_features_.shape[0])

    # fit on a lazy per-time-step view

    def _training_cell_weights(self, view: WindowedView, train_idx,
                               block_bytes: int) -> np.ndarray:
        """How many training windows hold each (entity, time step) cell.

        A statistic over the samples and time steps of the training windows is
        the statistic over the panel cells weighted by these counts, and the
        counts are read from the window indices, which cost no feature values.
        FI-2010's windows are 21.15 GiB and its weights are 5.9 MB.
        """
        panel_shape = view.panel.shape[:2]
        weights = np.zeros(panel_shape, np.int64)
        n_train = view.n_samples if train_idx is None else len(train_idx)
        # One block holds the window indices, the cell numbers and the copy
        # `[valid]` makes of them, so the budget is shared four ways.
        rows = max(1, int(max(1, block_bytes) // max(1, 32 * view.n_steps)))
        flat = weights.ravel()
        for start in range(0, n_train, rows):
            stop = min(start + rows, n_train)
            sel = (slice(start, stop) if train_idx is None
                   else np.asarray(train_idx)[start:stop])
            idx, valid = view.window_index(sel)
            entity = (view.entity[sel] if train_idx is not None
                      else view.entity[start:stop])
            cells = (entity[:, None] * panel_shape[1] + idx)[valid]
            flat += np.bincount(cells.ravel(), minlength=flat.shape[0])
        return weights

    def _fit_windowed(self, view: WindowedView, train_idx,
                      block_bytes: int) -> None:
        """The statistics of one fold, from the panel's own values.

        The mean and the SD are fitted on the values the panel holds, with the
        source's own scaling undone first where that is asked for, and with a
        missing value counted in no sum. They are NOT fitted on filled values,
        so one fold has one mean and one SD per feature whichever
        missing-value policy a model asks for, and the two policies stay
        comparable. The option panel fits no mean and no SD at all: its
        within-month rank mapped to a normal score replaces them.
        """
        panel = view.panel
        n_entities, n_steps_panel, width = (int(panel.shape[0]),
                                            int(panel.shape[1]),
                                            int(panel.shape[2]))
        if self.has_panel_step and not np.array_equal(
                view.feature_index, np.arange(width)):
            raise ValueError(
                f'{self.dataset}: the source builds its input from a whole '
                'month of the panel, so the preprocessing has to be fitted on '
                'the view of every feature, not one with features already '
                'selected')
        # How many of THIS FOLD'S TRAINING windows hold each panel cell. The
        # drop and the statistics are both read from these cells and from no
        # other: a held-out period's values are in neither.
        weights = self._training_cell_weights(view, train_idx, block_bytes)
        if not weights.any():
            # No training window holds any cell of the panel, so this fold has
            # no training value to fit anything on: every feature would be
            # dropped as all-missing and the fold would come back nought
            # features wide. Said here rather than there, because the cause is
            # the samples and not the features.
            raise ValueError(
                f'{self.dataset}: not one of the '
                f'{view.n_samples if train_idx is None else len(train_idx)} '
                f'training samples of this fold can build a full window of '
                f'{view.n_steps} time steps under the {view.window_rule!r} '
                f'rule, so the fold holds no training value at all. The '
                f'dataset loaders drop a sample with no full window '
                f'(drop_without_full_window=True); a view built by hand keeps '
                f'them.')
        keep = self._all_missing_keep_windowed(view, block_bytes, weights)
        if self.rule.undo_source_scaling:
            self._load_undo(n_entities, width)
        fill_full = self._training_fill(view, train_idx, width)
        acc: Optional[_Accumulator] = None
        if self.scales:
            acc = _Accumulator.zeros(width)
            # Four float64 temporaries per block inside `_Accumulator.add`.
            per_step = max(1, n_entities * width * 8 * 4)
            every_feature = np.arange(width, dtype=np.int64)
            every_entity = np.arange(n_entities, dtype=np.int64)
            for t0, t1 in _blocks(n_steps_panel, per_step, block_bytes):
                w = weights[:, t0:t1]
                if not w.any():
                    continue
                if self._undo_mean is None:
                    block = np.asarray(panel[:, t0:t1, :])
                else:
                    block = np.asarray(panel[:, t0:t1, :], dtype=np.float64)
                    block = self._undo_block(block, every_entity, every_feature)
                acc.add(block, weight=w[:, :, None],
                        non_zero_only=self.non_zero_only)
        self._finish(keep, acc, fill_full)

    def _all_missing_keep_windowed(self, view: WindowedView, block_bytes: int,
                                   train_weights: np.ndarray) -> np.ndarray:
        """Which features hold a finite value in this fold's training windows.

        THE FOLD'S TRAINING SAMPLES AND NOTHING ELSE. The brief calls this drop
        "_impute_nan's existing rule", and that rule reads `X_train` alone
        (find_best_hybrid.py `_impute_nan`, the `np.isnan(X_train).all(...)`
        line), so a feature that holds a value only in a held-out period is
        dropped here as it is there. Until 2026-12-16 this read every present
        cell of the panel, test periods included, which let a held-out period
        decide that a feature stays.

        `train_weights` is `_training_cell_weights`: how many training windows
        hold each (entity, time step) cell. A cell no training window holds is
        read by nothing. The windows hold present cells only, so a feature with
        no finite value in a training cell has none in any training window.

        A feature all-missing in one fold's training samples and present in
        another's leaves the two folds different widths. That is a property of
        the data, and it is the same property the vector path has.
        """
        panel = view.panel
        n_entities, n_steps, width = (int(panel.shape[0]), int(panel.shape[1]),
                                      int(panel.shape[2]))
        keep = np.zeros(width, bool)
        per_step = max(1, n_entities * width * 4 * 2)
        for t0, t1 in _blocks(n_steps, per_step, block_bytes):
            rows = train_weights[:, t0:t1] > 0
            if not rows.any():
                continue
            block = np.asarray(panel[:, t0:t1, :])
            keep |= np.isfinite(block[rows]).any(axis=0)
            if keep.all():
                break
        return keep

    def _training_fill(self, view: WindowedView, train_idx, width
                       ) -> Optional[np.ndarray]:
        """Each feature's median over the training samples' own time steps.

        Qlib is the one dataset whose source fills a missing value with a number
        fitted on the training data. The source fills with 0 after its own
        median-and-MAD scaling, "which equals the training median" (03 section
        15), and the median is over the training rows, each stock-day once,
        which is a sample's own time step here.
        """
        if self.rule.fill != FILL_TRAINING_MEDIAN:
            return None
        rows = view.take_samples(train_idx) if train_idx is not None else view
        values = rows.last_step()
        # One feature at a time: the median needs every value of a feature at
        # once, and a column of Qlib's 600,000 training samples is 2.4 MB where
        # the whole block of them is 380 MB.
        median = np.empty(values.shape[1], np.float64)
        for j in range(values.shape[1]):
            column = values[:, j]
            column = column[np.isfinite(column)]
            median[j] = _nanmedian(column) if column.size else np.nan
        fill = np.where(np.isfinite(median), median, 0.0).astype(np.float64)
        if fill.shape[0] != width:
            raise ValueError(
                f'{self.dataset}: the fill holds {fill.shape[0]} features and '
                f'the panel {width}')
        return fill

    # fit on a plain array

    def _fit_array(self, arr: np.ndarray, train_idx,
                   block_bytes: int) -> None:
        if arr.ndim not in (2, 3):
            raise ValueError(
                f'{self.dataset}: a view is 2-D (samples, features) or 3-D '
                f'(samples, time steps, features), not shape {arr.shape}')
        width = int(arr.shape[-1])
        if self.has_panel_step:
            raise ValueError(
                f'{self.dataset}: the source builds its input from a whole '
                'month of the panel, so this rule needs a WindowedView of the '
                'panel, not an array of samples')
        keep = np.zeros(width, bool)
        per_sample = max(1, int(np.prod(arr.shape[1:])) * 8 * 4)
        for start, stop in _blocks(int(arr.shape[0]), per_sample, block_bytes):
            keep |= np.isfinite(arr[start:stop]).any(
                axis=tuple(range(arr.ndim - 1)))
            if keep.all():
                break
        acc: Optional[_Accumulator] = None
        if self.scales:
            acc = _Accumulator.zeros(width)
            n_train = arr.shape[0] if train_idx is None else len(train_idx)
            for start, stop in _blocks(int(n_train), per_sample, block_bytes):
                block = (arr[start:stop] if train_idx is None
                         else arr[np.asarray(train_idx)[start:stop]])
                acc.add(block, non_zero_only=self.non_zero_only)
        fill = None
        if self.rule.fill == FILL_TRAINING_MEDIAN:
            raise ValueError(
                f'{self.dataset}: the training-median fill is fitted on a '
                'sample\'s own time step, which only a per-time-step view has')
        self._finish(keep, acc, fill)

    # ---- transform ----

    def fit_transform(self, view, train_idx=None, *,
                      missing: str = MISSING_FILLED):
        return self.fit(view, train_idx).transform(view, missing=missing)

    def transform(self, view, *, missing: str = MISSING_FILLED):
        """This fold's numbers applied to a view, of the kind it was given.

        `missing` is `MISSING_AS_IS` for a model that reads a missing value
        itself and `MISSING_FILLED` for every other model;
        `missing_policy_for_model(name)` picks it from the model's name.
        """
        self._check_fitted()
        if missing not in _MISSING_POLICIES:
            raise ValueError(
                f'missing must be {MISSING_AS_IS!r} or {MISSING_FILLED!r}, '
                f'not {missing!r}')
        if isinstance(view, WindowedView):
            source_view = (self._view_over_stepped_panel(view)
                           if self._panel_step_applies(missing) else view)
            kept = source_view
            if self.kept_features_.shape[0] != source_view.n_features:
                # `select_features` numbers features as the VIEW holds them, so
                # the kept list, which numbers them as the PANEL holds them,
                # only lines up on a view of every feature.
                if not np.array_equal(source_view.feature_index,
                                      np.arange(self.n_features_in_)):
                    raise ValueError(
                        f'{self.dataset}: {self.n_features_in_ - len(self.kept_features_)} '
                        'feature(s) of this dataset hold no finite value and '
                        'are dropped, so the preprocessing has to be given the '
                        'view of every feature, not one with features already '
                        'selected')
                kept = source_view.select_features(self.kept_features_)
            if not self._applies_values(missing):
                return kept
            # `view._source` is the panel this transform started from,
            # which is not `kept._source` where the source makes a step on
            # the panel under one policy only. with_missing_policy needs
            # both to rebuild over the right one.
            return TransformedWindowedView.wrap(kept, self, missing,
                                               raw_source=view._source)
        arr = np.asarray(view)
        if arr.ndim not in (2, 3):
            raise ValueError(
                f'{self.dataset}: a view is 2-D (samples, features) or 3-D '
                f'(samples, time steps, features), not shape {arr.shape}')
        if arr.shape[-1] == self.n_features_in_:
            out = arr[..., self.kept_features_]
        elif arr.shape[-1] == self.n_features_out_:
            out = np.array(arr, copy=True)
        else:
            raise ValueError(
                f'{self.dataset}: this view holds {arr.shape[-1]} features and '
                f'the rule was fitted on {self.n_features_in_}, of which '
                f'{self.n_features_out_} are kept')
        return self.apply_block(out, None, self.kept_features_, missing)

    def _applies_values(self, missing: str) -> bool:
        """Whether any number changes once the features are selected."""
        if self.scales or self._undo_mean is not None:
            return True
        return missing == MISSING_FILLED and self._fill_full is not None

    def apply_block(self, block: np.ndarray, entity, feature_index,
                    missing: str = MISSING_FILLED) -> np.ndarray:
        """The fitted numbers applied to one gathered block of values.

        `block` is (samples, time steps, features) or (samples, features), with
        the features in `feature_index`, which numbers them as the panel does.
        `entity` is the entity of each sample, needed only where the source's
        own scaling is undone.
        """
        self._check_fitted()
        out = np.asarray(block)
        if out.dtype.kind != 'f':
            out = out.astype(np.float32)
        else:
            out = np.array(out, copy=True)
        index = np.asarray(feature_index, dtype=np.int64)
        if self._undo_mean is not None:
            if entity is None:
                raise ValueError(
                    f'{self.dataset}: undoing the source\'s scaling needs the '
                    'entity of each sample, and this block carries none')
            out = self._undo_block(out, entity, index)
        if missing == MISSING_FILLED and self._fill_full is not None:
            fill = self._fill_full[index].astype(out.dtype)
            holes = ~np.isfinite(out)
            if holes.any():
                out[holes] = fill[np.nonzero(holes)[-1]]
        if self.scales:
            mean = self._mean_full[index].astype(out.dtype)
            scale = self._scale_full[index].astype(out.dtype)
            if self.non_zero_only:
                # RoBo6_Model_Comparison/dataset.py:39, verbatim:
                #     data[data != 0] = (data[data != 0]
                #                        - self.mean[column]) / self.std[column]
                # so a 0, which marks "no observation" in 58.93% of RoBo6's
                # time steps, passes through as a 0.
                touched = out != 0.0
                where = np.nonzero(touched)[-1]
                out[touched] = (out[touched] - mean[where]) / scale[where]
            else:
                out -= mean
                out /= scale
        return out

    # ---- what the record of a run needs ----

    def feature_names(self, names: Sequence[str]) -> list:
        """The names of the kept features, from the loader's full list."""
        self._check_fitted()
        names = list(names)
        if len(names) != self.n_features_in_:
            raise ValueError(
                f'{self.dataset}: {len(names)} feature names for '
                f'{self.n_features_in_} features')
        return [names[i] for i in self.kept_features_]

    def identity_bytes(self) -> bytes:
        """Bytes naming this fitted rule, for a cache key of a fold's view."""
        self._check_fitted()
        h = hashlib.sha1()
        h.update(b'kirby.timeseries.preprocess|v1|')
        h.update(f'{self.dataset}|{self.rule.scaling}|{self.rule.fill}|'
                 f'{self.rule.undo_source_scaling}|'.encode())
        h.update(np.ascontiguousarray(self.kept_features_).tobytes())
        h.update(np.ascontiguousarray(self._mean_full).tobytes())
        h.update(np.ascontiguousarray(self._scale_full).tobytes())
        if self._fill_full is not None:
            h.update(b'|fill|')
            h.update(np.ascontiguousarray(self._fill_full).tobytes())
        return h.digest()

    def record(self) -> dict:
        """What this object did, in one dict, for the run's record."""
        self._check_fitted()
        return {
            'dataset': self.dataset,
            'rule': self.rule.name,
            'scaling': self.rule.scaling,
            'fill': self.rule.fill,
            'undo_source_scaling': self.rule.undo_source_scaling,
            'n_features_in': self.n_features_in_,
            'n_features_out': self.n_features_out_,
            'dropped_features': [int(i) for i in
                                 np.setdiff1d(np.arange(self.n_features_in_),
                                              self.kept_features_)],
            'n_binary_features': int(np.count_nonzero(self.binary_mask_)),
            'source': self.rule.source,
        }


# ── the lazy view that applies the numbers as it gathers ──────────────────────


class TransformedWindowedView(WindowedView):
    """A `WindowedView` that applies a fitted rule to every batch it gathers.

    Every window this view hands out is already scaled, filled and feature-
    selected, and no window is built until it is asked for: `batches()`,
    `materialise()`, `last_step()` and indexing all go through the same step.
    Indexing the sample axis or the feature axis gives another view of this same
    class, so a blueprint's `view[..., idx]` keeps the preprocessing.
    """

    _prep: PerFoldPreprocessing
    _missing: str
    _raw_source: object

    @classmethod
    def wrap(cls, view: WindowedView, prep: PerFoldPreprocessing,
             missing: str, raw_source=None) -> 'TransformedWindowedView':
        """`view` under `prep` and `missing`.

        `raw_source` is the panel source the transform STARTED from, before any
        step the source itself makes on the panel. It is what
        `with_missing_policy` rebuilds over when the two policies read different
        panels (the corporate bonds). None means `view` is already that source.
        """
        new = cls.__new__(cls)
        new._init(view._source, view.entity, view.time_step, view.n_steps,
                  view._feature_index, view.dtype, view.batch_bytes)
        new._prep = prep
        new._missing = missing
        new._raw_source = raw_source if raw_source is not None else view._source
        return new

    def _derive(self, entity, time_step, feature_index
                ) -> 'TransformedWindowedView':
        new = type(self).__new__(type(self))
        new._init(self._source, entity, time_step, self.n_steps, feature_index,
                  self._dtype, self.batch_bytes)
        new._prep = self._prep
        new._missing = self._missing
        new._raw_source = self._raw_source
        return new

    @property
    def preprocessing(self) -> PerFoldPreprocessing:
        return self._prep

    @property
    def missing_policy(self) -> str:
        return self._missing

    def with_missing_policy(self, missing: str) -> 'TransformedWindowedView':
        """The same fold, the same numbers, one consumer's missing-value policy.

        One fitted `PerFoldPreprocessing` serves every consumer of a fold: the
        mean, the SD, the fill and the dropped features are the fold's, and the
        only thing that differs between a tree that reads a missing value and a
        network that refuses one is whether the fill is applied. This hands back
        a second view over the same panel with the other policy, so the
        downstream model and the internal evaluator can each be given its own
        ("Tree models get missing values as they are where the source does
        that; other models get the source's own fill", brief section 4, brief
        line 102). Nothing is gathered and nothing is copied: the object holds
        the panel, the entity and the time step of each sample, as this one
        does.

        A view that is a plain array and not a `WindowedView` cannot be asked
        this, because its values were already written; every per-series dataset
        of her list holds 0 missing values (03 section 15), so the two policies
        give it the same numbers.

        THE CORPORATE BONDS READ A DIFFERENT PANEL UNDER EACH POLICY. Their
        source fills each month's missing values with that month's median over
        firms, which is a step on the PANEL and not on a window, so
        `_panel_step_applies` is True for the fill and False for the tree: the
        filled view reads the stepped panel and the tree's view reads the raw
        one. The swap therefore rebuilds over the right panel, and the stepped
        panel is the one the module cache already holds, so no month is
        recomputed. The option panel's rank-to-normal-score step applies under
        both policies and the swap keeps its panel.
        """
        if missing not in _MISSING_POLICIES:
            raise ValueError(
                f'missing must be {MISSING_AS_IS!r} or {MISSING_FILLED!r}, '
                f'not {missing!r}')
        if missing == self._missing:
            return self
        prep = self._prep
        _want_step = prep._panel_step_applies(missing)
        if _want_step == prep._panel_step_applies(self._missing):
            source = self._source
        elif _want_step:
            # The source's own panel step, read through a view of EVERY feature,
            # which is what `_view_over_stepped_panel` asks for.
            raw_full = WindowedView.__new__(WindowedView)
            raw_full._init(self._raw_source, self.entity, self.time_step,
                           self.n_steps, None, self._dtype, self.batch_bytes)
            source = prep._view_over_stepped_panel(raw_full)._source
        else:
            source = self._raw_source
        new = type(self).__new__(type(self))
        new._init(source, self.entity, self.time_step, self.n_steps,
                  self._feature_index, self._dtype, self.batch_bytes)
        new._prep = prep
        new._raw_source = self._raw_source
        new._missing = missing
        return new

    def _gather(self, sel) -> np.ndarray:
        block = super()._gather(sel)
        return self._prep.apply_block(block, self.entity[sel],
                                      self.feature_index, self._missing)

    def last_step(self, batch_size: Optional[int] = None) -> np.ndarray:
        block = super().last_step(batch_size)
        return self._prep.apply_block(block, self.entity, self.feature_index,
                                      self._missing)

    def kirby_identity_bytes(self) -> bytes:
        h = hashlib.sha1()
        h.update(b'kirby.timeseries.preprocess.TransformedWindowedView|v1|')
        h.update(super().kirby_identity_bytes())
        h.update(self._prep.identity_bytes())
        h.update(f'|{self._missing}'.encode())
        return h.digest()

    def __repr__(self) -> str:
        return (f'TransformedWindowedView(shape={self.shape}, '
                f'dataset={self._prep.dataset!r}, '
                f'scaling={self._prep.rule.scaling!r}, '
                f'missing={self._missing!r})')


# ── the training-label transform each source applies, ported from its code ────
#
# TWO OF THE SIX PANELS TRANSFORM THEIR TRAINING LABELS IN THEIR OWN CODE, and
# the label files under grid_t_data hold raw labels. Both transforms are per
# day, over the cross-section of stocks of that day, and both run during
# training only: the held-out labels are left on the source's own scale,
# because that is the scale the metric is computed on.
#
# QLIB. Its benchmark configuration files apply one of TWO label transforms,
# and which one depends on the model family, not on the dataset:
#
#   examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml and the
#   XGBoost, CatBoost, DoubleEnsemble and TFT ones name no learn_processors, so
#   Alpha158 takes its own defaults, qlib/contrib/data/handler.py:37-40:
#       _DEFAULT_LEARN_PROCESSORS = [
#           {"class": "DropnaLabel"},
#           {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
#       ]
#
#   LSTM_workflow_config_lstm_Alpha158.yaml:27-31, and the GRU, ALSTM, GATs,
#   Localformer, TCN, Transformer, TRA, Linear and TabNet ones:
#       learn_processors:
#           - class: DropnaLabel
#           - class: CSRankNorm
#             kwargs:
#                 fields_group: label
#
#   MLP_workflow_config_mlp_Alpha158.yaml:22-34 goes back to CSZScoreNorm.
#
# So Qlib's own code and configuration do not pick one: 6 of its 15 Alpha158
# yamls z-score the training labels per day and 9 rank-normalise them, and
# KIRBy's model list does not divide the way Qlib's yamls do. Adelaide has not
# written a value. `QLIB_LABEL_TRANSFORMS` holds both and
# `label_rule_for('qlib_csi300_alpha158')` refuses to build a rule until the
# argument is given a value, as `rule_for` does for LOBench.
#
# MASTER. One transform, in MASTER's own training loop, base_model.py:110-112:
#       mask, label = drop_extreme(label)
#       feature = feature[mask, :, :]
#       label = zscore(label) # CSZscoreNorm
# `drop_extreme` is base_model.py:19-26 and `zscore` base_model.py:16-17. One
# batch is one day (`DailyBatchSamplerRandom`, base_model.py:32-40), and
# base_model.py's own `predict` (lines 186-199) hands the label to `calc_ic`
# untouched, which is where "training only" comes from.

# The two Qlib transforms, and the one MASTER transform.
QLIB_LABEL_CS_ZSCORE = 'cs_zscore_per_day'
QLIB_LABEL_CS_RANK_NORM = 'cs_rank_norm_per_day'
QLIB_LABEL_TRANSFORMS = (QLIB_LABEL_CS_ZSCORE, QLIB_LABEL_CS_RANK_NORM)
MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE = 'drop_extreme_then_cs_zscore_per_day'
# What every other panel and every per-series dataset does to its labels.
LABEL_UNCHANGED = 'unchanged'

LABEL_TRANSFORM_NAMES = (LABEL_UNCHANGED, QLIB_LABEL_CS_ZSCORE,
                         QLIB_LABEL_CS_RANK_NORM,
                         MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE)

# The share of a day's labels `drop_extreme` takes off each end, MASTER's
# base_model.py:22, verbatim: `percent_2_5 = int(0.025*N)`.
MASTER_DROP_EXTREME_SHARE = 0.025


def _period_blocks(periods, index):
    """The positions of `index`, grouped by the period each one carries.

    `periods` is one period per SAMPLE, the array the walk-forward splitter is
    given as `groups` (`walk_forward.WalkForwardGroupSplit.split`), so the day
    a label is normalised within is the day the splitter splits on and not a
    second notion of a day. Yields (period value, positions into `index`).
    """
    group = np.asarray(periods)[index]
    if group.shape[0] == 0:
        return
    order = np.argsort(group, kind='stable')
    sorted_group = group[order]
    starts = np.flatnonzero(np.concatenate(
        ([True], sorted_group[1:] != sorted_group[:-1])))
    stops = np.concatenate((starts[1:], [sorted_group.shape[0]]))
    for start, stop in zip(starts, stops):
        yield sorted_group[start], order[start:stop]


def cs_zscore_per_day(labels, periods) -> np.ndarray:
    """Qlib's `CSZScoreNorm(fields_group='label')`, one day at a time.

    Ported from pyqlib 0.9.7 `qlib/data/dataset/processor.py:300-323`:

        df[cols] = df[cols].groupby("datetime", group_keys=False).apply(
            self.zscore_func)

    whose `zscore_func` is `qlib/utils/data.py:34-35`, verbatim:

        def zscore(x: Union[pd.Series, pd.DataFrame]):
            return (x - x.mean()).div(x.std())

    pandas' `mean` and `std` skip a NaN and its `std` divides by n-1, so the
    mean and the SD here are over the finite labels of that day with ddof=1, a
    NaN label stays NaN, and a day whose labels are all one value comes back
    0/0, which is NaN, as it does in pandas.
    """
    out = np.asarray(labels, dtype=np.float64).copy()
    index = np.arange(out.shape[0])
    for _, rows in _period_blocks(periods, index):
        values = out[rows]
        finite = np.isfinite(values)
        if not finite.any():
            continue
        kept = values[finite]
        mean = kept.mean()
        sd = kept.std(ddof=1) if kept.size > 1 else np.nan
        with np.errstate(invalid='ignore', divide='ignore'):
            out[rows] = (values - mean) / sd
    return out


def cs_rank_norm_per_day(labels, periods) -> np.ndarray:
    """Qlib's `CSRankNorm(fields_group='label')`, one day at a time.

    Ported from pyqlib 0.9.7 `qlib/data/dataset/processor.py:352-360`,
    verbatim:

        cols = get_group_columns(df, self.fields_group)
        t = df[cols].groupby("datetime", group_keys=False).rank(pct=True)
        t -= 0.5
        t *= 3.46  # NOTE: towards unit std
        df[cols] = t

    `rank(pct=True)` gives each label its average rank among that day's finite
    labels divided by how many finite labels the day has, ties sharing the
    average rank, and leaves a NaN as NaN. The 0.5 and the 3.46 are the
    source's own constants, its comment calling 3.46 "towards unit std".
    """
    from scipy.stats import rankdata

    out = np.asarray(labels, dtype=np.float64).copy()
    index = np.arange(out.shape[0])
    for _, rows in _period_blocks(periods, index):
        values = out[rows]
        finite = np.isfinite(values)
        if not finite.any():
            continue
        ranks = rankdata(values[finite], method='average')
        out[rows] = np.nan
        out[rows[finite]] = ranks / float(finite.sum())
    out -= 0.5
    out *= 3.46
    return out


def master_drop_extreme_per_day(labels, periods) -> np.ndarray:
    """MASTER's `drop_extreme`, one day at a time: which labels survive.

    Ported from MASTER's `base_model.py:19-26`, verbatim:

        def drop_extreme(x):
            sorted_tensor, indices = x.sort()
            N = x.shape[0]
            percent_2_5 = int(0.025*N)
            # Exclude top 2.5% and bottom 2.5% values
            filtered_indices = indices[percent_2_5:-percent_2_5]
            mask = torch.zeros_like(x, device=x.device, dtype=torch.bool)
            mask[filtered_indices] = True
            return mask, x[mask]

    `x` is one batch, and one batch is one day
    (`DailyBatchSamplerRandom`, base_model.py:32-40), so N is how many stocks
    that day holds.

    HOW CLOSE THE PORT IS TO THE SOURCE, measured 2026-12-16 by running the
    source's own six lines under torch against this function on 50 days of 40
    to 400 labels, ties and NaNs included: the same number of labels is kept
    every time, and the same multiset of finite labels. The POSITIONS can
    differ, in two places and only there, because `torch.sort` is called
    without `stable=True`, so the source's own choice among equal elements is
    not reproducible by anything: where the cut falls between two labels of the
    same value, the source and this port drop a different one of the two, and
    `torch.sort` and `np.argsort` order the NaNs of the dropped top end
    differently. Both drop the same values, and a surviving NaN label is
    counted in no statistic (MASTER's own loss masks it, base_model.py:86).

    TWO THINGS THE SOURCE'S OWN SLICE DOES, kept here because they are what the
    published code does:
      - a day of fewer than 40 labels has `int(0.025*N) == 0`, and
        `indices[0:-0]` is the EMPTY slice, so every label of that day is
        dropped. Checked against the source on a day of 4 labels: it keeps 0 of
        the 4, and so does this. MASTER never meets it, because one CSI300 day
        holds about 300 stocks, and `PerFoldLabelTransform.training_labels`
        counts the days it empties.
      - a NaN label sits in the dropped top end as far as the count of NaNs
        reaches, and any NaN past that survives the drop, which is why the
        z-score that follows skips a NaN.
    """
    labels = np.asarray(labels, dtype=np.float64)
    mask = np.zeros(labels.shape[0], dtype=bool)
    index = np.arange(labels.shape[0])
    for _, rows in _period_blocks(periods, index):
        values = labels[rows]
        n = int(values.shape[0])
        cut = int(MASTER_DROP_EXTREME_SHARE * n)
        order = np.argsort(values, kind='stable')
        keep = order[cut:-cut] if cut else order[0:0]
        mask[rows[keep]] = True
    return mask


def master_drop_extreme_then_cs_zscore_per_day(labels, periods):
    """MASTER's two label lines, `base_model.py:110-112`, verbatim:

        mask, label = drop_extreme(label)
        feature = feature[mask, :, :]
        label = zscore(label) # CSZscoreNorm

    So the day's 2.5% largest and 2.5% smallest labels are dropped, the samples
    carrying them go with them (`feature = feature[mask, :, :]`), and the
    z-score is over the labels that survived, within that same day. `zscore` is
    `base_model.py:16-17`, `(x - x.mean()).div(x.std())`, the same two lines as
    Qlib's, over a pandas Series, so ddof=1 and NaN-skipping again.

    Returns `(mask, transformed)`: the surviving positions, and the z-scored
    labels at those positions.
    """
    labels = np.asarray(labels, dtype=np.float64)
    mask = master_drop_extreme_per_day(labels, periods)
    kept = np.flatnonzero(mask)
    transformed = cs_zscore_per_day(labels[kept], np.asarray(periods)[kept])
    return mask, transformed


# ── one label rule per dataset ───────────────────────────────────────────────


@dataclass(frozen=True)
class LabelRule:
    """What one dataset's source does to its TRAINING labels.

    name        the panel or per-series dataset the rule belongs to
    transform   one of `LABEL_TRANSFORM_NAMES`
    source      the source's own code, quoted, and where it was read
    """

    name: str
    transform: str
    source: str

    @property
    def drops_samples(self) -> bool:
        """Whether the transform takes training samples away with the labels."""
        return self.transform == MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE


_LABEL_UNCHANGED_SOURCE = (
    'no label transform in the source: the stored labels go to the model as '
    'they are.')

# One rule per panel and per per-series dataset, keyed as PREPROCESSING_RULES
# is. Qlib is not here: its rule needs the argument that picks between its two
# transforms, so `label_rule_for` builds it, as it builds LOBench's.
LABEL_RULES: Dict[str, LabelRule] = {
    'lsst': LabelRule('lsst', LABEL_UNCHANGED, _LABEL_UNCHANGED_SOURCE),
    'ucr_crop': LabelRule('ucr_crop', LABEL_UNCHANGED,
                          _LABEL_UNCHANGED_SOURCE),
    'beans_bats': LabelRule('beans_bats', LABEL_UNCHANGED,
                            _LABEL_UNCHANGED_SOURCE),
    'robo6': LabelRule('robo6', LABEL_UNCHANGED, _LABEL_UNCHANGED_SOURCE),
    'speck': LabelRule('speck', LABEL_UNCHANGED, _LABEL_UNCHANGED_SOURCE),
    'fi2010': LabelRule('fi2010', LABEL_UNCHANGED, _LABEL_UNCHANGED_SOURCE),
    'lobench': LabelRule('lobench', LABEL_UNCHANGED, _LABEL_UNCHANGED_SOURCE),
    'corporate_bonds': LabelRule('corporate_bonds', LABEL_UNCHANGED,
                                 _LABEL_UNCHANGED_SOURCE),
    'option_panel': LabelRule('option_panel', LABEL_UNCHANGED,
                              _LABEL_UNCHANGED_SOURCE),
    'master_last_day': LabelRule(
        'master_last_day', MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE,
        source=(
            'MASTER base_model.py:110-112, inside train_epoch, verbatim: '
            '"mask, label = drop_extreme(label)" / '
            '"feature = feature[mask, :, :]" / '
            '"label = zscore(label) # CSZscoreNorm". drop_extreme is '
            'base_model.py:19-26 ("percent_2_5 = int(0.025*N)", '
            '"filtered_indices = indices[percent_2_5:-percent_2_5]") and '
            'zscore is base_model.py:16-17 ("(x - x.mean()).div(x.std())"). '
            'One batch is one day (DailyBatchSamplerRandom, '
            'base_model.py:32-40). base_model.py predict (lines 186-199) hands '
            'the label to calc_ic untouched, so the transform is training '
            'only. grid_t_data/master/last_day/meta.json '
            'label_preprocessing_in_MASTER_code says the same and adds "y.npy '
            'holds raw labels".')),
}


def _qlib_label_rule(transform: str) -> LabelRule:
    """Qlib's label rule under one of its two transforms."""
    if transform not in QLIB_LABEL_TRANSFORMS:
        raise ValueError(
            'qlib_csi300_alpha158 needs qlib_label_transform='
            f'{QLIB_LABEL_CS_ZSCORE!r} or {QLIB_LABEL_CS_RANK_NORM!r}, not '
            f'{transform!r}.')
    if transform == QLIB_LABEL_CS_ZSCORE:
        quote = (
            'CSZScoreNorm(fields_group="label"), which pyqlib 0.9.7 '
            'contrib/data/handler.py:37-40 gives Alpha158 as its own default '
            'and which the LightGBM, XGBoost, CatBoost, DoubleEnsemble, TFT '
            'and MLP Alpha158 yamls therefore run. The code is '
            'qlib/data/dataset/processor.py:300-323, grouping by "datetime" '
            'and applying qlib/utils/data.py:34-35, "(x - x.mean()).div('
            'x.std())".')
    else:
        quote = (
            'CSRankNorm(fields_group="label"), named in the learn_processors '
            'of the LSTM, GRU, ALSTM, GATs, Localformer, TCN, Transformer, '
            'TRA, Linear and TabNet Alpha158 yamls (for example '
            'LSTM_workflow_config_lstm_Alpha158.yaml:27-31). The code is '
            'qlib/data/dataset/processor.py:352-360: '
            '"t = df[cols].groupby(\'datetime\', group_keys=False).rank('
            'pct=True)" / "t -= 0.5" / "t *= 3.46".')
    return LabelRule(
        name='qlib_csi300_alpha158', transform=transform,
        source=(
            quote + ' Both transforms are in the published benchmark and the '
            'source picks between them by model family, not by dataset: 6 of '
            'the 15 Alpha158 yamls z-score and 9 rank-normalise. '
            'grid_t_data/qlib_csi300_alpha158/meta.json '
            'processors_by_source records the same split, and '
            'build.py stores the label raw ("Features and label are stored '
            'RAW (no processors)").'))


def label_rule_for(dataset: str, *, qlib_label_transform: Optional[str] = None
                   ) -> LabelRule:
    """The training-label rule of one dataset entry, panel or dataset.

    `qlib_label_transform` is Qlib's only, and it has NO DEFAULT: Qlib's own
    benchmark runs both of its transforms, so nothing in the source picks one.
    """
    key = _rule_key(dataset)
    if key == 'qlib_csi300_alpha158':
        if qlib_label_transform is None:
            raise ValueError(
                f'{dataset!r} needs qlib_label_transform, and there is no '
                f'default. Qlib transforms its TRAINING labels per day and its '
                f'own benchmark does it two ways: '
                f'{QLIB_LABEL_CS_ZSCORE!r} is CSZScoreNorm, Alpha158\'s own '
                f'default (contrib/data/handler.py:37-40), which the LightGBM, '
                f'XGBoost, CatBoost, DoubleEnsemble, TFT and MLP yamls run; '
                f'{QLIB_LABEL_CS_RANK_NORM!r} is CSRankNorm, which the LSTM, '
                f'GRU, ALSTM, GATs, Localformer, TCN, Transformer, TRA, Linear '
                f'and TabNet yamls run. Which one Qlib takes here is not '
                f'written in her documents and is not settled by the source, '
                f'so it is an argument with no default.')
        return _qlib_label_rule(qlib_label_transform)
    if qlib_label_transform is not None:
        raise ValueError(
            f'qlib_label_transform is Qlib\'s only, and {dataset!r} is not '
            f'Qlib')
    return LABEL_RULES[key]


def label_transform_for(dataset: str, *,
                        qlib_label_transform: Optional[str] = None
                        ) -> 'PerFoldLabelTransform':
    """The training-label transform of one dataset entry, ready for a fold."""
    return PerFoldLabelTransform(
        label_rule_for(dataset, qlib_label_transform=qlib_label_transform),
        dataset=str(dataset))


@dataclass(frozen=True)
class TrainingLabels:
    """One fold's TRAINING labels after the source's own transform.

    index       the positions, in the dataset's own sample numbering, of the
                training samples that survive. MASTER's drop takes samples
                away, so this can be shorter than the `train_idx` it was given,
                and the caller indexes its training view with it.
    labels      one transformed label per position in `index`, in that order.
    n_given     how many training samples the fold handed in.
    n_days      how many distinct periods those training samples cover.
    n_days_emptied  how many of those days came back with no surviving sample.
    transform   the rule's transform name.
    """

    index: np.ndarray
    labels: np.ndarray
    n_given: int
    n_days: int
    n_days_emptied: int
    transform: str

    @property
    def n_dropped(self) -> int:
        return int(self.n_given - self.index.shape[0])


class PerFoldLabelTransform:
    """One dataset's training-label rule, applied to one fold.

    THERE IS NO METHOD HERE THAT TRANSFORMS A HELD-OUT LABEL. `training_labels`
    is the only entry point, it takes the fold's training positions, and it
    gives back the training positions that survive and their transformed
    labels. A held-out block's labels are never passed through this object at
    all, which is what keeps the metric on the source's own scale: both sources
    do the same -- MASTER's `predict` (base_model.py:186-199) hands the label
    to `calc_ic` untouched, and Qlib's label processors sit in
    `learn_processors`, the list `DataHandlerLP` applies to the LEARNING copy
    of the data only, not to the inference copy the prediction is scored on.
    """

    def __init__(self, rule: LabelRule, *, dataset: Optional[str] = None):
        self.rule = rule
        self.dataset = dataset or rule.name

    def __repr__(self) -> str:
        return (f'PerFoldLabelTransform(dataset={self.dataset!r}, '
                f'transform={self.rule.transform!r})')

    @property
    def transforms_anything(self) -> bool:
        return self.rule.transform != LABEL_UNCHANGED

    def training_labels(self, labels, periods=None, train_idx=None
                        ) -> TrainingLabels:
        """The transformed TRAINING labels of one fold, and which samples keep.

        Arguments
        ---------
        labels : the dataset's stored label of every sample, as the loader
            returns it.
        periods : the period of every sample -- the SAME array the walk-forward
            splitter is given as `groups`. Both transforms are per day, and
            this is where the day comes from, so a rule that transforms
            anything refuses to run without it.
        train_idx : the positions of this fold's training samples. None means
            every sample, which is what a run with no held-out samples asks
            for.
        """
        y = np.asarray(labels)
        if y.ndim != 1:
            raise ValueError(
                f'{self.dataset}: training_labels takes one label per sample, '
                f'not shape {y.shape}')
        index = (np.arange(y.shape[0], dtype=np.int64) if train_idx is None
                 else np.asarray(train_idx, dtype=np.int64))
        if not self.transforms_anything:
            return TrainingLabels(index=index, labels=y[index].copy(),
                                  n_given=int(index.shape[0]),
                                  n_days=0, n_days_emptied=0,
                                  transform=self.rule.transform)
        if periods is None:
            raise ValueError(
                f'{self.dataset}: its source transforms the training labels '
                f'per day ({self.rule.transform}), so the period of every '
                f'sample is needed -- the same array the walk-forward splitter '
                f'is given as groups')
        periods = np.asarray(periods)
        if periods.shape[0] != y.shape[0]:
            raise ValueError(
                f'{self.dataset}: {y.shape[0]} labels and '
                f'{periods.shape[0]} periods')
        train_periods = periods[index]
        n_days = int(np.unique(train_periods).shape[0])
        train_y = y[index].astype(np.float64)
        if self.rule.transform == QLIB_LABEL_CS_ZSCORE:
            out, keep = cs_zscore_per_day(train_y, train_periods), None
        elif self.rule.transform == QLIB_LABEL_CS_RANK_NORM:
            out, keep = cs_rank_norm_per_day(train_y, train_periods), None
        elif self.rule.transform == MASTER_LABEL_DROP_EXTREME_THEN_CS_ZSCORE:
            keep, out = master_drop_extreme_then_cs_zscore_per_day(
                train_y, train_periods)
        else:                                 # pragma: no cover - guarded
            raise RuntimeError(
                f'{self.dataset}: no label transform named '
                f'{self.rule.transform!r}')
        if keep is None:
            kept_index = index
            emptied = 0
        else:
            kept_index = index[keep]
            emptied = n_days - int(np.unique(periods[kept_index]).shape[0])
        return TrainingLabels(index=kept_index,
                              labels=np.asarray(out, dtype=np.float64),
                              n_given=int(index.shape[0]), n_days=n_days,
                              n_days_emptied=int(emptied),
                              transform=self.rule.transform)

    def record(self) -> dict:
        """What this rule is, in one dict, for the run's record."""
        return {
            'dataset': self.dataset,
            'rule': self.rule.name,
            'label_transform': self.rule.transform,
            'drops_training_samples': self.rule.drops_samples,
            'held_out_labels_transformed': False,
            'source': self.rule.source,
        }
