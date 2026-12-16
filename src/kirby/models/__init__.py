"""KIRBy's models.

This file exists so the per-series and per-time-step placeholder models have
one name to be imported from. Everything here is loaded lazily: reading a name
off `kirby.models` imports the module that defines it and nothing else, so
importing this package still imports neither torch, aeon nor lightgbm. The
existing modules keep their own import paths (`from kirby.models.dnn import
DNNRegressor` and the rest are untouched).

    from kirby.models import TSQuantClassifier, build_model

The four placeholder models and the lists they belong to:

    per-series      quant  (ts_quant.TSQuantClassifier / TSQuantRegressor)
                    fcn    (ts_fcn.TSFCNClassifier / TSFCNRegressor)
    per-time-step   lightgbm_per_time_step
                           (ts_lightgbm.LightGBMPerTimeStepClassifier /
                            LightGBMPerTimeStepRegressor)
                    lstm   (ts_lstm.TSLSTMClassifier / TSLSTMRegressor)

`ts_defaults` holds the lists, and they are separate from the vector lists in
`find_best_hybrid.py` so no vector run changes.
"""
import importlib

__all__ = [
    # the placeholder models
    'TSQuantClassifier', 'TSQuantRegressor',
    'TSFCNClassifier', 'TSFCNRegressor',
    'TSLSTMClassifier', 'TSLSTMRegressor',
    'LightGBMPerTimeStepClassifier', 'LightGBMPerTimeStepRegressor',
    # their networks, for the importance methods that read a network
    'FCNNetwork', 'LSTMNetwork',
    # the lists and the lookup
    'PER_SERIES_MODELS', 'PER_TIME_STEP_MODELS', 'TS_MODELS',
    'TS_MODEL_NAMES', 'MATCH_MAP_ADDITIONS',
    'DEFAULT_PER_SERIES_MODELS', 'FAST_PER_SERIES_MODELS',
    'DEFAULT_PER_TIME_STEP_MODELS', 'FAST_PER_TIME_STEP_MODELS',
    'DEFAULT_PER_SERIES_INTERNAL_EVALUATORS',
    'FAST_PER_SERIES_INTERNAL_EVALUATORS',
    'DEFAULT_PER_TIME_STEP_INTERNAL_EVALUATORS',
    'FAST_PER_TIME_STEP_INTERNAL_EVALUATORS',
    'build_model', 'default_models_for', 'default_internal_evaluators_for',
    'is_ts_model', 'ts_model_input_kind',
    # her kernel rule
    'fit_kernel_windows', 'halve_kernel_window',
]

# name -> the module inside this package that defines it.
_HOME = {
    'TSQuantClassifier': 'ts_quant',
    'TSQuantRegressor': 'ts_quant',
    'TSFCNClassifier': 'ts_fcn',
    'TSFCNRegressor': 'ts_fcn',
    'FCNNetwork': 'ts_fcn',
    'TSLSTMClassifier': 'ts_lstm',
    'TSLSTMRegressor': 'ts_lstm',
    'LSTMNetwork': 'ts_lstm',
    'LightGBMPerTimeStepClassifier': 'ts_lightgbm',
    'LightGBMPerTimeStepRegressor': 'ts_lightgbm',
    'fit_kernel_windows': 'ts_kernels',
    'halve_kernel_window': 'ts_kernels',
}
_HOME.update({name: 'ts_defaults' for name in (
    'PER_SERIES_MODELS', 'PER_TIME_STEP_MODELS', 'TS_MODELS',
    'TS_MODEL_NAMES', 'MATCH_MAP_ADDITIONS', 'PLACEHOLDER_UNTIL',
    'DEFAULT_PER_SERIES_MODELS', 'FAST_PER_SERIES_MODELS',
    'DEFAULT_PER_TIME_STEP_MODELS', 'FAST_PER_TIME_STEP_MODELS',
    'DEFAULT_PER_SERIES_INTERNAL_EVALUATORS',
    'FAST_PER_SERIES_INTERNAL_EVALUATORS',
    'DEFAULT_PER_TIME_STEP_INTERNAL_EVALUATORS',
    'FAST_PER_TIME_STEP_INTERNAL_EVALUATORS',
    'build_model', 'default_models_for', 'default_internal_evaluators_for',
    'is_ts_model', 'ts_model_input_kind')})


def __getattr__(name):
    module = _HOME.get(name)
    if module is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    return getattr(importlib.import_module(f'{__name__}.{module}'), name)


def __dir__():
    return sorted(set(list(globals()) + list(_HOME)))
