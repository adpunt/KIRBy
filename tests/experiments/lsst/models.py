"""Single-view LSST candidates. No estimator is constructed while planning.

Each candidate describes one source or proposed setting. The fit script
validates the complete candidate against this catalogue before prediction.
"""
from copy import deepcopy
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
import warnings


_EXPERIMENTS = Path(__file__).resolve().parents[1]
MULTIVERSE = "adc21c11e42c32ab981f7edb2b0d45e1a38f812a"
TSML = "3ac0e860b0aebebbd8e3f1b04c1cbd10ded55704"
MANTIS = "bc7d5ab40c02133386a28e2c127f35c17c86901d"
MANTIS_WEIGHTS = "d5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8"


def _script(relative):
    """Isolate the benchmark scripts' path, warning and environment changes."""
    path = _EXPERIMENTS / relative
    spec = spec_from_file_location("_lsst_" + path.stem, path)
    module = module_from_spec(spec)
    before = list(sys.path)
    b12_name = "b12_lsst_views"
    b12_before = sys.modules.get(b12_name)
    env = {key: os.getenv(key) for key in ("NUMBA_DISABLE_CUDA", "KMP_DUPLICATE_LIB_OK")}
    try:
        with warnings.catch_warnings():
            if path.name == "b12_lsst_published.py":
                sys.modules[b12_name] = _vectors()
            spec.loader.exec_module(module)
    finally:
        sys.path[:] = before
        if path.name == "b12_lsst_published.py":
            if b12_before is None:
                sys.modules.pop(b12_name, None)
            else:
                sys.modules[b12_name] = b12_before
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return module


def _series():
    # Each fit can set a seed and worker count without changing another run.
    return _script("framework/f41_per_series_model_scores.py")


@lru_cache(maxsize=1)
def _published():
    return _script("benchmarks/b12_lsst_published.py")


@lru_cache(maxsize=1)
def _vectors():
    return _script("benchmarks/b12_lsst_views.py")


_DNN = dict(hidden_sizes=[256, 128, 64], dropout=0.2, lr=0.001,
            epochs=200, batch_size=256, patience=20)


def _shared():
    series = _series()
    for name, model in series.MODELS.items():
        if model["family"] == "transform":
            # These six comparisons are the six vector views with rf.
            continue
        for config in series.expand(model["rows"], "cross"):
            values = series._jsonable(series.resolve(name, config))
            if model["family"] == "kirby_dnn":
                values = dict(values, **_DNN)
            candidate = dict(name=name, kind="grid", family=model["family"],
                             source="final_lists_2026-12-02.md", settings=values,
                             f41_config=config)
            yield candidate
            if values.get("arch") == "mlp":
                yield dict(kind="vector", name="Wang MLP", family="network",
                           source="Wang MLP on a vector", settings=values)
                if values["optimizer"]["name"] == "adamw":
                    # The list says Adam. The executable reference uses AdamW.
                    settings = dict(values, optimizer=dict(name="adam", lr=0.001, schedule=None))
                    for kind in ("grid", "vector"):
                        yield dict(name=name if kind == "grid" else "Wang MLP",
                                   kind=kind, family="network", source="final_lists_2026-12-02.md (Adam)",
                                   settings=settings)


# Key parameters of the exact, versioned constructors in b12. Keep the
# comparison settings in the fit identity even where aeon supplies them.
_B12_PARAMETERS = {
    "dummy": dict(strategy="prior"),
    "catch22": dict(features="all", catch24=True, outlier_norm=False, replace_nans=True),
    "quant": dict(interval_depth=6, quantile_divisor=4),
    "minirocket": dict(n_kernels=10000, max_dilations_per_kernel=32),
    "rocket": dict(n_kernels=10000),
    "hydra": dict(n_kernels=8, n_groups=64),
    "multirocket": dict(n_kernels=10000, max_dilations_per_kernel=32, n_features_per_kernel=4),
    "mrhydra": dict(n_kernels=8, n_groups=64),
    "rdst": dict(max_shapelets=10000, proba_normalization=0.8, alpha_similarity=0.5),
    "freshprince": dict(default_fc_parameters="comprehensive", n_estimators=200, pca_solver="auto"),
    "1nn-dtw": dict(distance="dtw", n_neighbors=1),
    "rist": dict(estimator__n_estimators=500, estimator__criterion="entropy"),
    "arsenal": dict(n_kernels=2000, n_estimators=25, rocket_transform="rocket", time_limit_in_minutes=0),
    "cif-500": dict(n_estimators=500, att_subsample_size=8, time_limit_in_minutes=0),
    "drcif-500": dict(n_estimators=500, att_subsample_size=10, time_limit_in_minutes=0),
    "tde": dict(n_parameter_samples=250, max_ensemble_size=50, min_window=10, time_limit_in_minutes=0),
    "stc": dict(n_shapelet_samples=10000, batch_size=100, time_limit_in_minutes=0),
    "hc2": dict(stc_params=None, drcif_params=None, arsenal_params=None,
                tde_params=None, time_limit_in_minutes=0),
}

# aeon 1.3.0 consumes one random sequence over the entire prediction call
# when these classifiers encounter ties. Prefer the first maximum outside
# the original benchmark, retaining the exact source comparison separately.
_B12_TIES = {"arsenal", "tde", "hc2"}


# The named constructors are in tsml-eval's _get_classifier.py. The LITE
# and Inception variants here are distinct from the torch implementations.
_INTERVAL = dict(n_jobs=1, n_estimators=200, time_limit_in_minutes=0, min_interval_length=3)
_MUSE = dict(n_jobs=1, anova=True, variance=False, bigrams=True, window_inc=2, alphabet_size=4,
             use_first_order_differences=True, feature_selection="chi2", p_threshold=0.05)
_ENSEMBLE = dict(n_classifiers=5, n_filters=32, kernel_size=40, batch_size=64, n_epochs=1500)
_AEON = {
    "summary": ("feature_based", "SummaryClassifier", dict(n_jobs=1, summary_stats="default")),
    "tsf": ("interval_based", "TimeSeriesForestClassifier", dict(_INTERVAL, n_intervals="sqrt")),
    "stsf": ("interval_based", "SupervisedTimeSeriesForest", _INTERVAL),
    "cif": ("interval_based", "CanonicalIntervalForestClassifier",
            dict(_INTERVAL, n_intervals="sqrt", att_subsample_size=8)),
    "drcif": ("interval_based", "DrCIFClassifier",
              dict(_INTERVAL, att_subsample_size=10, max_interval_length=0.5)),
    "muse": ("dictionary_based", "MUSE", dict(_MUSE, support_probabilities=False)),
    "muse-logistic": ("dictionary_based", "MUSE", dict(_MUSE, support_probabilities=True)),
    "litetime": ("deep_learning", "LITETimeClassifier", dict(_ENSEMBLE, use_litemv=False)),
    "litetime-mv": ("deep_learning", "LITETimeClassifier", dict(_ENSEMBLE, use_litemv=True)),
    "h-inceptiontime": ("deep_learning", "InceptionTimeClassifier",
                        dict(_ENSEMBLE, use_custom_filters=True, depth=6, bottleneck_size=32)),
    "disjointcnn-aeon": ("deep_learning", "DisjointCNNClassifier",
                         dict(n_layers=4, n_filters=64, n_epochs=2000, batch_size=16)),
}

_ATTENTION = dict(emb_size=16, dim_ff=256, num_heads=8, dropout=0.01,
                  n_epochs=100, batch_size=16, learning_rate=0.001, validation_size=0.2)
_ENCODER = dict(output_dims=320, hidden_dims=64, depth=10, n_iters=None,
                n_epochs=None, max_train_length=3000, temporal_unit=0)
_PORTS = {
    "convtran": ("ConvTranClassifier", dict(_ATTENTION, gradient_clip_norm=4.0)),
    "patchmtsc": ("PatchMTSCClassifier", dict(
        _ATTENTION, patch_len=16, stride=8, d_model_patch=16, graph_decay=0.0005,
        head_dropout=0.0, pap_dropout=0.0, gradient_clip_norm=None)),
    "disjointcnn": ("DisjointCNNClassifier", dict(
        n_layers=4, n_filters=64, n_epochs=500, batch_size=8,
        validation_size=0.1, use_class_weights=True)),
    "xcm": ("XCMClassifier", dict(
        window_size=0.8, max_window=100, n_filters=128, n_epochs=100, batch_size=32, cv_folds=5)),
    "timesnet": ("TimesNetClassifier", dict(
        e_layers=2, d_model=32, d_ff=64, top_k=3, num_kernels=6, dropout=0.1,
        batch_size=16, n_epochs=30, learning_rate=0.001, lr_adjust=None, patience=10,
        validation_size=0.2, gradient_clip=4.0, standardise=True)),
    "ts2vec": ("TS2VecClassifier", dict(_ENCODER, probe="svm", batch_size=16, learning_rate=0.001)),
    "timesurl": ("TimesURLClassifier", dict(
        _ENCODER, eval_protocol="svm", batch_size=8, learning_rate=0.0001, standardise=True,
        sgd=False, temperature=1.0, lmd=0.01, segment_num=3, mask_ratio_per_seg=0.05, probe_n_jobs=1)),
}


def _source_models():
    b12 = _published()
    for name in b12.ORDER:
        # b12 uses raw strings and predict. tsml-eval encodes the strings
        # first and uses the largest probability, including in a tie.
        common = dict(name=name, kind="grid", family="published", seed=b12.SEED,
                      settings=dict(constructor=name, aeon="1.3.0", n_jobs=1,
                                    parameters=_B12_PARAMETERS[name]))
        yield dict(common, source="b12_lsst_published.py", archive_labels=True,
                   source_only=name in _B12_TIES or name == "freshprince")
        yield dict(common, source="tsml-eval@" + TSML, lexicographic=True,
                   source_only=name not in _B12_TIES, raw_only=name not in _B12_TIES)
    for name, (module, cls, kwargs) in _AEON.items():
        yield dict(name=name, kind="grid", family="aeon", seed=0,
                   settings=dict(module=module, constructor=cls, parameters=kwargs, aeon="1.3.0"),
                   source="tsml-eval@" + TSML, lexicographic=True)
    for name, (cls, kwargs) in _PORTS.items():
        item = dict(name=name, kind="grid", family="multiverse", seed=0,
                    settings=dict(constructor=cls, parameters=kwargs),
                    source="multiverse@" + MULTIVERSE, lexicographic=True)
        if name == "timesnet":
            # Source periods depend on other curves in each prediction batch.
            yield dict(item, source_only=True, raw_only=True)
            yield dict(item, name="TimesNet per curve", source=item["source"] + " (adapted)",
                       settings=dict(item["settings"], validation_and_prediction_batch_size=1))
        else:
            yield item
    yield dict(name="ConvTran 64", kind="grid", family="multiverse",
               source="arXiv:2305.16642 Section 5.3 (adapted on multiverse@" + MULTIVERSE + ")",
               settings=dict(constructor="ConvTranClassifier", temporal_filters=64,
                             temporal_kernel=8, optimizer="Adam", selection="lowest validation loss",
                             parameters=dict(_ATTENTION, emb_size=64, gradient_clip_norm=4.0)))
    for distance in ("euclidean", "dtw_independent", "dtw"):
        for normalise in (False, True):
            if distance == "dtw" and not normalise:
                continue  # already present as b12's 1nn-dtw
            yield dict(name="1nn-" + distance, kind="grid", family="distance",
                       settings=dict(distance=distance, normalise_per_channel=normalise,
                                     n_neighbors=1),
                       source="Bagnall et al. 2018, Table 3")
    yield dict(name="Mantis v1", kind="grid", family="mantis", source="arXiv:2502.15637v1 Table 6",
               settings=dict(checkpoint="paris-noah/Mantis-8M", revision=MANTIS,
                             sha256=MANTIS_WEIGHTS, steps=512, interpolation="linear, endpoints included",
                             adapter=None, head="LayerNorm + Linear", fine_tuning_type="full",
                             criterion="cross_entropy", optimizer="AdamW", weight_decay=0.05,
                             learning_rate=0.0002, warmup_epochs=10, schedule="cosine",
                             epochs=100, batch_size=256, selection="last"))


_KIRBY = {
    "rf": dict(n_estimators=100, max_features="sqrt"),
    "lightgbm": dict(n_estimators=100, verbose=-1),
    "xgboost": dict(n_estimators=100, colsample_bytree=0.5, verbosity=0),
    "svm": dict(probability=True, kernel="rbf", gamma="scale", C=1.0),
    "dnn": _DNN,
}
_VECTOR = {
    "rotf": ("rotf", dict(n_estimators=200)),
    "rf_200": ("rf", dict(n_estimators=200, max_features="sqrt")),
    "extratrees": ("extratrees", dict(n_estimators=200, max_features=0.1, criterion="entropy")),
    "1nn": ("1nn", dict(n_neighbors=1, distance="euclidean")),
    "ridgecv": ("ridgecv", dict(with_mean=False, logspace=[-3, 3, 10])),
    "logreg": ("logreg", dict(with_mean=True, max_iter=1000)),
    "logreg_500": ("logreg", dict(with_mean=True, max_iter=500)),
    "ts2vec_svm": ("svm", dict(kernel="rbf", gamma="scale", max_iter=10000000, cv=5,
                               C=[1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000, "inf"])),
}


def registered_series():
    """Carry the full per-series registry's fixed settings into each fit ID."""
    from kirby.models import ts_defaults

    for name in ts_defaults.default_models_for("per_series", "full"):
        entry = ts_defaults.PER_SERIES_MODELS[name]
        # The shared registration binds (estimator family, classifier, settings).
        # Keep planning independent of torch, weights and estimator construction.
        args = getattr(entry["classifier"], "args", ())
        if (len(args) != 3 or args[1] is not True or not isinstance(args[2], dict)
                or args[0] not in ("quant", "network", "forest")):
            raise ValueError(f"Check the registered per-series settings for {name}")
        yield dict(name=name, kind="grid", family="kirby_series",
                   source="kirby.models.ts_defaults.DEFAULT_PER_SERIES_MODELS",
                   settings=dict(estimator=args[0], parameters=deepcopy(args[2])))


def candidates():
    """Return independent JSON specifications, including the source settings."""
    from . import historical, model_legacy_nets, model_references, model_rocket

    result = [*registered_series(), *_shared(), *_source_models(), *historical.candidates(), *model_references.candidates(),
              *model_legacy_nets.candidates(), *model_rocket.candidates()]
    for name, settings in _KIRBY.items():
        result.append(dict(name=name, kind="vector", family="kirby",
                           source="find_best_hybrid.DEFAULT_MODELS", settings=settings,
                           accept_sparse=name != "dnn"))
    for name, (constructor, settings) in _VECTOR.items():
        item = dict(name=name, kind="vector", family="benchmark_vector",
                    source="b12_lsst_views.py", constructor=constructor, settings=settings,
                    accept_sparse=constructor not in ("rotf", "logreg"))
        if name == "logreg_500":
            item["source"] = "arXiv:2602.17868 Section 5.3"
        if name in ("rf_200", "logreg"):
            item["published_seeds"] = [0, 1, 2] if name == "rf_200" else [0]
        result.append(item)
    return [deepcopy(candidate) for candidate in result]


def predict(candidate, X_train, y_train, X_test, seed, device):
    """Fit once without any held-out labels, then return predictions and timing."""
    from .model_predict import predict as run

    return run(candidate, X_train, y_train, X_test, seed, device)
