"""The placeholder default models for per-series and per-time-step input.

Brief section 6, her decisions:

    "Placeholder defaults, kept in their own list so no vector run changes:
    S = QUANT + FCN; T = LightGBM + LSTM."
    "The same pair is the downstream models and the internal evaluators ('that
    goes for internal and external evaluators')."
    "Fast and full tiers for S and T both use the placeholder pair until her
    framework experiments choose the real defaults. Allocation methods and view
    counts keep the vector lists."

So this module holds four model entries and six lists, and `DEFAULT_MODELS` in
`find_best_hybrid.py` holds none of them. That separation is the point: a model
entry carrying the tier 'fast' or 'full' inside `DEFAULT_MODELS` is fitted on
every molecular dataset, because `_resolve_models` selects on the tier and
nothing else. Nothing here can be reached by a vector run.

Allocation methods and representation counts are NOT in this file. They keep
the vector lists (`DEFAULT_ALLOCATION_METHODS`, `FAST_ALLOCATION_METHODS`,
`DEFAULT_REP_COUNTS`, `FAST_REP_COUNTS`), as her decision says.

The real defaults come from her framework experiments; until then this pair is
what both tiers run, and `PLACEHOLDER_UNTIL` says so in one line a reader
cannot miss.

The per-time-step models carry two named inputs the dataset owns: `epochs`,
which is per dataset in her words ("It's dataset sepcific - there is no rule"),
and `label_horizon`, the label horizon in periods, which the walk-forward
carve inside training needs and which has no default. `build_model` passes both
through, so the search path gives them per dataset rather than this file
guessing.
"""
from typing import Any, Dict, List, Optional

from ._es_split import INPUT_KIND_PER_SERIES, INPUT_KIND_PER_TIME_STEP

__all__ = [
    'PLACEHOLDER_UNTIL', 'PER_SERIES_MODELS', 'PER_TIME_STEP_MODELS',
    'TS_MODELS', 'TS_MODEL_NAMES', 'MATCH_MAP_ADDITIONS',
    'DEFAULT_PER_SERIES_MODELS', 'FAST_PER_SERIES_MODELS',
    'DEFAULT_PER_TIME_STEP_MODELS', 'FAST_PER_TIME_STEP_MODELS',
    'DEFAULT_PER_SERIES_INTERNAL_EVALUATORS',
    'FAST_PER_SERIES_INTERNAL_EVALUATORS',
    'DEFAULT_PER_TIME_STEP_INTERNAL_EVALUATORS',
    'FAST_PER_TIME_STEP_INTERNAL_EVALUATORS',
    'build_model', 'default_models_for', 'default_internal_evaluators_for',
    'is_ts_model', 'ts_model_input_kind',
]

PLACEHOLDER_UNTIL = (
    'Placeholder pair. The real per-series and per-time-step defaults come '
    'from her framework experiments; until then the fast tier and the full '
    'tier both run this pair.')


# ── the four model entries ────────────────────────────────────────────────
#
# Each entry has the same three keys a `DEFAULT_MODELS` entry has -- a
# classifier factory, a regressor factory and a tier -- so a caller can treat
# the two dictionaries the same way. The tier is 'placeholder' and not 'fast'
# or 'full', so the string cannot pass `AUTO_SELECTED_TIERS` even if an entry
# reached the vector path by accident.

def _quant_classifier(**settings):
    from .ts_quant import TSQuantClassifier
    return TSQuantClassifier(**_kept(settings, TSQuantClassifier))


def _quant_regressor(**settings):
    from .ts_quant import TSQuantRegressor
    return TSQuantRegressor(**_kept(settings, TSQuantRegressor))


def _fcn_classifier(**settings):
    from .ts_fcn import TSFCNClassifier
    return TSFCNClassifier(**_kept(settings, TSFCNClassifier))


def _fcn_regressor(**settings):
    from .ts_fcn import TSFCNRegressor
    return TSFCNRegressor(**_kept(settings, TSFCNRegressor))


def _lstm_classifier(**settings):
    from .ts_lstm import TSLSTMClassifier
    return TSLSTMClassifier(**_kept(settings, TSLSTMClassifier))


def _lstm_regressor(**settings):
    from .ts_lstm import TSLSTMRegressor
    return TSLSTMRegressor(**_kept(settings, TSLSTMRegressor))


def _lightgbm_classifier(**settings):
    from .ts_lightgbm import LightGBMPerTimeStepClassifier
    return LightGBMPerTimeStepClassifier(
        **_kept(settings, LightGBMPerTimeStepClassifier))


def _lightgbm_regressor(**settings):
    from .ts_lightgbm import LightGBMPerTimeStepRegressor
    return LightGBMPerTimeStepRegressor(
        **_kept(settings, LightGBMPerTimeStepRegressor))


# The two settings `build_model` offers every model and that not every model
# takes: QUANT trains no epochs and carves no holdout, and the per-series
# models need no label horizon.
_PASSED_WHEN_TAKEN = ('epochs', 'label_horizon')


def _kept(settings: Dict[str, Any], cls) -> Dict[str, Any]:
    """The settings handed to one model's constructor.

    `build_model` offers the dataset's epochs and label horizon to all four
    models, and two of them take neither; each of those two is dropped when
    this class does not take it, or when it is None. Every other setting is
    passed on untouched, so a misspelled name raises in the constructor instead
    of being swallowed here.
    """
    import inspect
    allowed = set(inspect.signature(cls.__init__).parameters)
    out = {}
    for name, value in settings.items():
        if name in _PASSED_WHEN_TAKEN and (name not in allowed
                                           or value is None):
            continue
        out[name] = value
    return out


PER_SERIES_MODELS: Dict[str, Dict[str, Any]] = {
    # Her per-series pair, 02 line 215: "I recommend QUANT + FCN for S".
    'quant': dict(classifier=_quant_classifier, regressor=_quant_regressor,
                  tier='placeholder', input_kind=INPUT_KIND_PER_SERIES),
    'fcn': dict(classifier=_fcn_classifier, regressor=_fcn_regressor,
                tier='placeholder', input_kind=INPUT_KIND_PER_SERIES),
}

PER_TIME_STEP_MODELS: Dict[str, Dict[str, Any]] = {
    # Her per-time-step pair, 02 line 215: "LightGBM + LSTM for T".
    #
    # The LightGBM entry's name is not 'lightgbm'. KIRBy's vector 'lightgbm' is
    # 100 trees at LightGBM's own defaults and this one carries Qlib's Alpha158
    # settings; a model is filed in every cache key under its name alone, so
    # one name for both would mean two different models sharing one set of
    # stored scores.
    'lightgbm_per_time_step': dict(classifier=_lightgbm_classifier,
                                   regressor=_lightgbm_regressor,
                                   tier='placeholder',
                                   input_kind=INPUT_KIND_PER_TIME_STEP),
    'lstm': dict(classifier=_lstm_classifier, regressor=_lstm_regressor,
                 tier='placeholder', input_kind=INPUT_KIND_PER_TIME_STEP),
}

TS_MODELS: Dict[str, Dict[str, Any]] = dict(PER_SERIES_MODELS,
                                            **PER_TIME_STEP_MODELS)
TS_MODEL_NAMES = tuple(sorted(TS_MODELS))

# The internal evaluator of each of these models is the model itself, so the
# 'match' map in `_run_search` keys each name to itself. Kept beside the
# entries so the two cannot drift apart.
MATCH_MAP_ADDITIONS: Dict[str, str] = {name: name for name in TS_MODELS}


# ── the default lists ─────────────────────────────────────────────────────
#
# Her order, QUANT then FCN and LightGBM then LSTM. The fast list IS the full
# list: "Fast and full tiers for S and T both use the placeholder pair".

DEFAULT_PER_SERIES_MODELS: List[str] = ['quant', 'fcn']
FAST_PER_SERIES_MODELS: List[str] = list(DEFAULT_PER_SERIES_MODELS)

DEFAULT_PER_TIME_STEP_MODELS: List[str] = ['lightgbm_per_time_step', 'lstm']
FAST_PER_TIME_STEP_MODELS: List[str] = list(DEFAULT_PER_TIME_STEP_MODELS)

# "The same pair is the downstream models and the internal evaluators." So the
# evaluator lists are the model lists, and 'match' is not needed to reach them.
DEFAULT_PER_SERIES_INTERNAL_EVALUATORS: List[str] = list(
    DEFAULT_PER_SERIES_MODELS)
FAST_PER_SERIES_INTERNAL_EVALUATORS: List[str] = list(
    DEFAULT_PER_SERIES_MODELS)
DEFAULT_PER_TIME_STEP_INTERNAL_EVALUATORS: List[str] = list(
    DEFAULT_PER_TIME_STEP_MODELS)
FAST_PER_TIME_STEP_INTERNAL_EVALUATORS: List[str] = list(
    DEFAULT_PER_TIME_STEP_MODELS)

_MODELS_BY_KIND = {
    INPUT_KIND_PER_SERIES: (DEFAULT_PER_SERIES_MODELS,
                            FAST_PER_SERIES_MODELS),
    INPUT_KIND_PER_TIME_STEP: (DEFAULT_PER_TIME_STEP_MODELS,
                               FAST_PER_TIME_STEP_MODELS),
}
_EVALUATORS_BY_KIND = {
    INPUT_KIND_PER_SERIES: (DEFAULT_PER_SERIES_INTERNAL_EVALUATORS,
                            FAST_PER_SERIES_INTERNAL_EVALUATORS),
    INPUT_KIND_PER_TIME_STEP: (DEFAULT_PER_TIME_STEP_INTERNAL_EVALUATORS,
                               FAST_PER_TIME_STEP_INTERNAL_EVALUATORS),
}


def _one_of(table, input_kind: str, speed: str, what: str) -> List[str]:
    if input_kind not in table:
        raise ValueError(
            f'{what} are listed here for per-series and per-time-step input '
            f'only, not for {input_kind!r}; vector input keeps its own lists '
            f'in find_best_hybrid.py')
    if speed not in ('fast', 'full'):
        raise ValueError(f"speed must be 'fast' or 'full', not {speed!r}")
    full, fast = table[input_kind]
    return list(fast if speed == 'fast' else full)


def default_models_for(input_kind: str, speed: str = 'full') -> List[str]:
    """The downstream models for this kind of input. Both tiers: the pair."""
    return _one_of(_MODELS_BY_KIND, input_kind, speed, 'Default models')


def default_internal_evaluators_for(input_kind: str, speed: str = 'full'
                                    ) -> List[str]:
    """The internal evaluators for this kind of input: the same pair."""
    return _one_of(_EVALUATORS_BY_KIND, input_kind, speed,
                   'Default internal evaluators')


def is_ts_model(name: str) -> bool:
    """True for one of the four placeholder models."""
    return name in TS_MODELS


def ts_model_input_kind(name: str) -> str:
    """Which kind of input a placeholder model is for."""
    return TS_MODELS[name]['input_kind']


def build_model(name: str, task_type: str = 'regression', *,
                epochs: Optional[int] = None,
                label_horizon: Optional[int] = None,
                **settings):
    """One placeholder model, built.

    `epochs` and `label_horizon` belong to the dataset: epochs because her
    answer on the number is "It's dataset sepcific - there is no rule", and the
    label horizon because the walk-forward carve inside training has no default
    for it. Either left as None keeps the model's own named value -- the table
    value for epochs, and no horizon, which a per-time-step network refuses at
    fit time rather than guessing.
    """
    if name not in TS_MODELS:
        raise ValueError(
            f'Unknown per-series or per-time-step model {name!r}. '
            f'Available: {list(TS_MODEL_NAMES)}')
    if task_type not in ('regression', 'classification'):
        raise ValueError(
            f"task_type must be 'regression' or 'classification', not "
            f'{task_type!r}')
    key = 'classifier' if task_type == 'classification' else 'regressor'
    return TS_MODELS[name][key](epochs=epochs, label_horizon=label_horizon,
                                **settings)
