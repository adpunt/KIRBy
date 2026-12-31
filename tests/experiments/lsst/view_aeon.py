"""Complete vector views for one LSST split. aeon expects channels first."""
from itertools import product

import numpy as np


_SOURCE = "https://github.com/aeon-toolkit/aeon/tree/v1.3.0/aeon/"
_KIRBY = "src/kirby/timeseries/transform_per_series.py"
_MULTIROCKET = dict(n_kernels=6250, n_features_per_kernel=4,
                    max_dilations_per_kernel=32, normalise=False)
_HYDRA = dict(n_kernels=8, n_groups=64, max_num_channels=8)
_SERIES = ["flux", "difference", "periodogram", "autoregressive"]


def candidates():
    def view(name, settings, source=_KIRBY, **other):
        return dict(name=name, kind="vector", settings=settings, source=source, aeon=True, **other)

    collection = _SOURCE + "transformations/collection/"
    conv = collection + "convolution_based"
    shape = collection + "shapelet_based"
    intervals = _SOURCE + "classification/interval_based"
    supervised = dict(n_intervals=50, min_interval_length=3, metric="fisher",
                      randomised_split_point=True, normalise_for_search=True)
    fresh = dict(parameters="comprehensive", imputation="training_min_max_median")
    return [
        view("quant", dict(interval_depth=6, quantile_divisor=4)),
        view("tsfresh_all", dict(**fresh, selected=False)),
        view("tsf_set", dict(intervals="whole_halves_quarters")),
        view("tsfresh_selected", dict(**fresh, selected=True, ml_task="classification")),
        view("tsfresh_selected_efficient",
             dict(fresh, parameters="efficient", selected=True, ml_task="auto"),
             "tests/experiments/framework/f41_score_job.sh#L59"),
        view("catch22", dict(catch24=False, outlier_norm=True, replace_nans=False)),
        view("signatures", dict(depth=4, window_depth=3, basepoint=True, add_time=True)),
        view("catch22_benchmark", dict(catch24=False, outlier_norm=False, replace_nans=True),
             collection + "feature_based/_catch22.py"),
        view("catch24", dict(catch24=True, outlier_norm=False, replace_nans=True),
             "tests/experiments/benchmarks/b12_lsst_views.py"),
        view("catch22_plus", dict(pycatch22="0.4.5", patches=8, ddof=0),
             "https://arxiv.org/pdf/2602.17868#page=23", requires=["patch_lengths"]),
        *[view(f"{name}_intervals_{count}", dict(n_estimators=count, replace_nans=True, **options),
               intervals)
          for name, options in [
              ("tsf", dict(n_intervals="sqrt", min_interval_length=3)),
              ("cif", dict(n_intervals="sqrt", min_interval_length=3, att_subsample_size=8)),
              ("drcif", dict(n_intervals=[4, "sqrt-div"], min_interval_length=3,
                             max_interval_length=0.5, att_subsample_size=10))]
          for count in (200, 500)],
        view("supervised_intervals", dict(supervised), collection + "interval_based"),
        view("rstsf_intervals", dict(**supervised, series=_SERIES.copy(), ar_order=9), intervals),
        view("rocket", dict(n_kernels=10000, normalise=True), conv),
        view("minirocket", dict(n_kernels=10000, max_dilations_per_kernel=32), conv),
        view("multirocket", dict(_MULTIROCKET), conv),
        view("hydra", dict(_HYDRA), conv),
        view("mrhydra", dict(multirocket=dict(_MULTIROCKET), hydra=dict(_HYDRA)), conv),
        view("stc_shapelets", dict(n_shapelet_samples=10000, min_shapelet_length=3,
                                   max_shapelets=None, remove_self_similar=True), shape),
        view("rdst", dict(max_shapelets=10000, proba_normalization=0.8,
                          alpha_similarity=0.5), shape),
    ]


def _tsfresh(name, x, y, z, settings):
    """Retain aeon feature names. Fit imputation and any selection on training only."""
    from aeon.transformations.collection.feature_based._tsfresh import _from_3d_numpy_to_long
    from tsfresh import extract_features
    from tsfresh.feature_extraction.settings import ComprehensiveFCParameters, EfficientFCParameters
    from tsfresh.utilities.dataframe_functions import (
        get_range_values_per_column, impute_dataframe_range,
    )
    from .views import _missing

    parameters = {"comprehensive": ComprehensiveFCParameters,
                  "efficient": EfficientFCParameters}[settings["parameters"]]

    def extract(values):
        data = extract_features(
            _from_3d_numpy_to_long(values), column_id="index", column_value="value",
            column_kind="column", column_sort="time_index", impute_function=None,
            default_fc_parameters=parameters(), n_jobs=0,
            disable_progressbar=True, show_warnings=False)
        if not data.index.is_unique or set(data.index) != set(range(len(values))):
            raise ValueError("tsfresh changed the LSST sample IDs")
        return data.loc[range(len(values))]

    a, b = extract(x), extract(z)
    if not a.columns.is_unique or set(a.columns) != set(b.columns):
        raise ValueError("tsfresh returned different LSST features on held-out samples")
    b = b.loc[:, a.columns]
    names = a.columns.tolist()
    labels = [name + "__" + s for s in names]
    missing = {label: _missing(m.to_numpy(), labels)
               for label, m in (("train", a), ("heldout", b))}
    training_range = get_range_values_per_column(a)
    for m in (a, b):
        impute_dataframe_range(m, *training_range)
    train, test = a.to_numpy(), b.to_numpy()
    if settings["selected"]:
        from tsfresh.transformers.feature_selector import FeatureSelector

        selector = FeatureSelector(ml_task=settings["ml_task"], n_jobs=1)
        train = selector.fit_transform(train, y)
        test = selector.transform(test)
        names = [names[j] for j in selector.relevant_features]
    return train, test, names, dict(undefined=missing, before_selection=len(a.columns))


def _patches(x, settings):
    import pycatch22
    from importlib.metadata import version

    if version("pycatch22") != settings["pycatch22"]:
        raise ImportError("Catch22+ requires pycatch22==" + settings["pycatch22"])
    bounds = np.cumsum([0, *settings["patch_lengths"]])
    results = [pycatch22.catch22_all(series.tolist()) for sample in x for series in sample]
    values = np.array([r["values"] for r in results]).reshape(len(x), 6, 22)
    names = list(results[0]["names"])
    parts = [values]
    for a, b in zip(bounds[:-1], bounds[1:]):
        window = x[:, :, a:b]
        parts.extend((window.mean(-1, keepdims=True), window.std(-1, keepdims=True)))
        names.extend([f"{s}_{a}_{b}" for s in ("mean", "std")])
    return np.concatenate(parts, axis=-1).reshape(len(x), -1), [
        f"channel{i}_{s}" for i in range(6) for s in names]


def _quant_names(t, channels):
    labels = []
    for kind, intervals in zip(("flux", "mean_diff", "second_diff", "fft_magnitude"),
                               t.intervals_):
        for index, (a, b) in enumerate(intervals.tolist()):
            count = 1 + (b - a - 1) // t.quantile_divisor
            for j in range(count):
                q = "median" if count == 1 else f"q{j}_of_{count - 1}"
                if j % 2:
                    q += "_minus_mean"
                labels.append(f"{kind}_{index}_{a}_{b}_{q}")
    return [f"{c}_{s}" for c in channels for s in labels]


def _signature_names(steps, depth, window_depth, channels):
    channels = ["index", *channels]
    words = [".".join(word) for n in range(1, depth + 1)
             for word in product(channels, repeat=n)]
    length = steps + 1
    return [f"{j * length // n}_{(j + 1) * length // n}_{word}"
            for level in range(window_depth + 1) for n in [2 ** level]
            for j in range(n) for word in words]


def _kirby(name, x, z, settings, feature_names=None):
    from kirby.timeseries.transform_per_series import per_series_transformation

    trans = per_series_transformation(name, x.shape[-1], task_type="classification")
    channels = feature_names or [f"channel{i}" for i in range(x.shape[1])]

    def matrix(values, fit):
        return trans.run(lambda a, b: values[a:b], *values.shape, fit=fit)

    train, test = matrix(x, True), matrix(z, False)
    if name == "tsf_set":
        from kirby.timeseries.transform_kernels import tsf_statistic_names
        names = tsf_statistic_names(channels, trans.tsf_bounds)
    elif name == "quant":
        if (trans.interval_depth != settings["interval_depth"]
                or trans.quantile_divisor != settings["quantile_divisor"]):
            raise ValueError("KIRBy QUANT no longer matches LSST settings")
        names = _quant_names(trans.t, channels)
    elif name == "catch22":
        if any(trans.t.get_params()[k] != v for k, v in settings.items()):
            raise ValueError("KIRBy Catch22 no longer matches LSST settings")
        names = [f"{c}_{s}" for c in channels for s in trans.t.get_features_arguments]
    else:
        labels = feature_names or [f"c{i}" for i in range(x.shape[1])]
        names = _signature_names(x.shape[-1], settings["depth"], settings["window_depth"], labels)
    return train, test, names, dict(backend=trans.backend)


def _interval_names(selector, prefix):
    for i, (start, end, channel, fn, *dilation) in enumerate(selector.intervals_):
        stride = dilation[0] if dilation else 1
        labels = (fn.get_features_arguments if hasattr(fn, "get_features_arguments")
                  else [fn.__name__.removeprefix("row_")])
        for label in labels:
            yield f"{prefix}_{i}_channel{channel}_{start}_{end}_{stride}_{label}"


def _forest(name, x, y, z, seed, settings):
    """Keep every sampled attribute before aeon's decision-tree feature masking."""
    from aeon.classification.interval_based import (
        CanonicalIntervalForestClassifier, DrCIFClassifier, TimeSeriesForestClassifier,
    )
    from sklearn.base import BaseEstimator

    class ExtractOnly(BaseEstimator):
        def fit(self, X, y):
            return self

    cls = {"tsf": TimeSeriesForestClassifier, "cif": CanonicalIntervalForestClassifier,
           "drcif": DrCIFClassifier}[name.split("_")[0]]
    options = {k: v for k, v in settings.items() if k != "replace_nans"}
    extractor = cls(base_estimator=ExtractOnly(), random_state=seed, n_jobs=1, **options)
    # Count nonfinite results in both splits before applying the same replacement.
    extractor.replace_nan = None
    train = extractor._fit_forest(x, y, save_transformed_data=True)
    inputs = extractor._predict_setup(z)
    names, test, retained = [], [], {}
    for i, selectors in enumerate(extractor.intervals_):
        for series, values, selector in zip(_SERIES, inputs, selectors):
            retained[series] = retained.get(series, 0) + int(selector.n_intervals_)
            names.extend(_interval_names(selector, f"{i}_{series}"))
            test.append(selector.transform(values))
    return np.hstack(train), np.hstack(test), names, dict(members=len(train),
                                                         retained_intervals=retained)


def _supervised(name, x, y, z, seed, settings):
    from aeon.transformations.collection.interval_based import SupervisedIntervals

    options = dict(settings)
    series = [("flux", x, z)]
    if name == "rstsf_intervals":
        from aeon.transformations.collection import ARCoefficientTransformer, PeriodogramTransformer
        from aeon.utils.numba.general import first_order_differences_3d
        options.pop("series")
        ar = ARCoefficientTransformer(order=options.pop("ar_order"), replace_nan=True)
        series.append(("difference", first_order_differences_3d(x), first_order_differences_3d(z)))
        for key, extractor in (("periodogram", PeriodogramTransformer()), ("autoregressive", ar)):
            series.append((key, extractor.fit_transform(x), extractor.transform(z)))

    train, test, names = [], [], []
    for key, a, b in series:
        extractor = SupervisedIntervals(random_state=seed, n_jobs=1, **options)
        train.append(extractor.fit_transform(a, y))
        test.append(extractor.transform(b))
        names.extend(_interval_names(extractor, key))
    return np.hstack(train), np.hstack(test), names, {}


def _convolution(name, x, z, settings, seed):
    from aeon.transformations.collection import convolution_based as cb

    lookup = {"rocket": cb.Rocket, "minirocket": cb.MiniRocket,
              "multirocket": cb.MultiRocket, "hydra": cb.HydraTransformer}
    if name == "mrhydra":
        parts = [_convolution(k, x, z, settings[k], seed) for k in ("multirocket", "hydra")]
        return (np.hstack([p[0] for p in parts]), np.hstack([p[1] for p in parts]),
                [s for p in parts for s in p[2]], {})
    obj = lookup[name](n_jobs=1, random_state=seed, **settings)
    obj.fit(x)
    train, test = np.asarray(obj.transform(x)), np.asarray(obj.transform(z))
    if name == "rocket":
        names = [f"kernel{j}_{stat}" for j in range(train.shape[1] // 2)
                 for stat in ("proportion_positive", "maximum")]
    elif name == "minirocket":
        names = [f"proportion_positive_{j}" for j in range(train.shape[1])]
    elif name == "multirocket":
        names = [f"multirocket_{series}_{stat}_{j}"
                 for series in ("flux", "difference")
                 for stat in ("proportion_positive", "max_stretch", "positive_mean", "mean_index")
                 for j in range(train.shape[1] // 8)]
    else:
        h = obj._hydra
        names = [f"hydra_d{d}_{series}_{stat}_group{g}_kernel{j}"
                 for d in h.dilations.tolist() for series in ("flux", "difference")
                 for stat in ("max_sum", "min_count") for g in range(h.h) for j in range(h.k)]
    return train, test, names, {}


def _shapelets(name, x, y, z, settings, seed):
    from aeon.transformations.collection.shapelet_based import (
        RandomDilatedShapeletTransform, RandomShapeletTransform,
    )
    cls = RandomShapeletTransform if name == "stc_shapelets" else RandomDilatedShapeletTransform
    obj = cls(random_state=seed, n_jobs=1, **settings).fit(x, y)
    if name == "stc_shapelets":
        names = [f"min_distance_{i}_sample{s[4]}_channel{s[3]}_start{s[2]}_length{s[1]}"
                 for i, s in enumerate(obj.shapelets)]
    else:
        _, starts, lengths, dilations, *_ = obj.shapelets_
        names = [f"{stat}_{i}_start{starts[i]}_length{length}_dilation{dilations[i]}"
                 for i, length in enumerate(lengths)
                 for stat in ("min_distance", "index_of_min", "count")]
    return obj.transform(x), obj.transform(z), names, {}


def extract(candidate, x, y, z, seed):
    name, settings = candidate["name"], candidate["settings"]
    if name in ("tsf_set", "signatures", "quant", "catch22"):
        return _kirby(name, x, z, settings)
    if name in ("tsfresh_all", "tsfresh_selected", "tsfresh_selected_efficient"):
        return _tsfresh(name, x, y, z, settings)
    if name in ("catch22_benchmark", "catch24"):
        from aeon.transformations.collection.feature_based import Catch22
        transform = Catch22(**dict(settings, replace_nans=False), n_jobs=1)
        labels = [f"channel{i}_{s}" for i in range(6) for s in transform.get_features_arguments]
        return transform.fit_transform(x), transform.transform(z), labels, {}
    if name == "catch22_plus":
        train, labels = _patches(x, settings)
        test, _ = _patches(z, settings)
        return train, test, labels, {}
    if name in ("supervised_intervals", "rstsf_intervals"):
        return _supervised(name, x, y, z, seed, settings)
    if "_intervals_" in name:
        return _forest(name, x, y, z, seed, settings)
    if name in ("stc_shapelets", "rdst"):
        return _shapelets(name, x, y, z, settings, seed)
    return _convolution(name, x, z, settings, seed)
