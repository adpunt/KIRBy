"""Earlier UEA comparisons. Resample means are separate from archive accuracy."""
from time import perf_counter

import numpy as np


_TSML = "https://github.com/uea-machine-learning/tsml/blob/2fee42c5ca73d0f920c26d7be118597cb7de151c/src/main/java/tsml/classifiers/multivariate/"
_RUIZ = "https://ueaeprints.uea.ac.uk/77815/7/Ruiz2020_Article_TheGreatMultivariateTimeSeries.pdf#page=26"


def candidates():
    from . import gta, svp

    def grid(name, source, **settings):
        return dict(name=name, family="historical", kind="grid", source=source, settings=settings)

    return [
        svp.candidate(),
        *gta.candidates(),
        *[grid("DTW_A", _TSML + "NN_DTW_A.java", normalise_per_channel=normalise,
               window="full", n_neighbors=1, selection="leave_one_out", epsilon=1e-9)
          for normalise in (False, True)],
        grid("MrSEQL", _RUIZ, seql_mode="fs", symrep=["sax", "sfa"], mrseql="0.0.4",
             order="channel_then_step"),
        grid("gRSF", "https://github.com/vishalbelsare/sktime-shapelets-forest/tree/"
             "48fdf26509236524f3ff51574a3bbc71e1818d6d", n_estimators=100,
             max_depth=None, min_samples_split=2, n_shapelets=10, min_shapelet_size=0,
             max_shapelet_size=1, metric="euclidean", bootstrap=True),
        grid("cBOSS", _TSML + "MultivariateSingleEnsemble.java", aeon="1.3.0",
             n_parameter_samples=250, max_ensemble_size=50, min_window=10,
             weighting="per-channel train accuracy to power 4", estimate="cBOSS fit_predict"),
        grid("HC1", _TSML + "MultivariateHiveCote.java", aeon="1.3.0",
             weighting="per-channel train accuracy to power 4", estimate="aeon fit_predict",
             stc_params={"n_shapelet_samples": 10000}, tsf_params={"n_estimators": 500},
             rise_params={"n_estimators": 500},
             cboss_params={"n_parameter_samples": 250, "max_ensemble_size": 50}),
    ]


def _cutoff(dependent, independent):
    """TSML tests the successful ratios in order, dependent first on ties."""
    if not len(dependent):
        return float(independent.min() - .1) if len(independent) else 1.
    if not len(independent):
        return float(dependent.max() + .1)
    candidates = np.concatenate([dependent, independent])
    errors = (len(dependent) - np.searchsorted(np.sort(dependent), candidates)
              + np.searchsorted(np.sort(independent), candidates))
    return float(candidates[errors.argmin()]) if errors.min() < len(candidates) else 0.


def _nearest(x, y, z, epsilon):
    from aeon.distances.elastic import dtw_pairwise_distance

    def costs(values, other):
        d = np.sqrt(dtw_pairwise_distance(values, other))
        if not np.isfinite(d).all():
            raise FloatingPointError("Invalid DTW distance")
        if other is None:
            np.fill_diagonal(d, np.inf)
        return d

    dep = costs(x if z is None else z, None if z is None else x)
    ind = np.zeros_like(dep)
    for i in range(x.shape[1]):
        a = x[:, i:i+1]
        ind += costs(a if z is None else z[:, i:i+1], None if z is None else a)
    return y[dep.argmin(1)], y[ind.argmin(1)], dep.min(1) / (ind.min(1) + epsilon)


def _adaptive(a, y, b, settings):
    def prep(x):
        if not settings["normalise_per_channel"]:
            return x
        sd = x.std(axis=-1, keepdims=True)
        return (x - x.mean(axis=-1, keepdims=True)) / np.where(sd > 0, sd, 1)

    start = perf_counter()
    x = prep(a)
    dep, ind, ratio = _nearest(x, y, None, settings["epsilon"])
    cutoff = _cutoff(ratio[(dep == y) & (ind != y)], ratio[(dep != y) & (ind == y)])
    fitted = perf_counter()
    dep, ind, ratio = _nearest(x, y, prep(b), settings["epsilon"])
    return np.where(ratio > cutoff, ind, dep), dict(
        cutoff=cutoff, fit_seconds=fitted-start, predict_seconds=perf_counter()-fitted)


def _ensemble(name, settings, a, y, b, seed):
    import aeon
    from aeon.classification.dictionary_based import ContractableBOSS
    from aeon.classification.hybrid import HIVECOTEV1

    if aeon.__version__ != settings["aeon"]:
        raise ValueError(f"Expected aeon {settings['aeon']} for {name}")
    if name == "HC1":
        for i in range(a.shape[1]):
            values = a[:, i]
            if (np.all(values == values[:1]) or
                    (np.isin(values, [0, 1]).all() and np.all(values == values[:, :1]))):
                raise ValueError(f"HC1 feature {i} gives constant shapelet distances in this fold")
    params = {k: v for k, v in settings.items() if k not in ("aeon", "weighting", "estimate")}
    constructor = ContractableBOSS if name == "cBOSS" else HIVECOTEV1
    order = np.unique(y)
    votes = np.zeros((len(b), len(order)))
    weights = []
    fit_s = pred_s = 0.
    for i in range(a.shape[1]):
        start = perf_counter()
        estimator = constructor(random_state=seed, n_jobs=1, **params)
        estimate = estimator.fit_predict(a[:, i:i+1], y)
        weight = float(np.mean(estimate == y) ** 4)
        weights.append(weight)
        fitted = perf_counter()
        probs = estimator.predict_proba(b[:, i:i+1])
        if (not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1)
                or (probs < 0).any() or not np.array_equal(np.sort(estimator.classes_), order)):
            raise ValueError(f"Invalid {name} probabilities or labels on channel {i}")
        votes[:, np.searchsorted(order, estimator.classes_)] += weight * probs
        fit_s += fitted - start
        pred_s += perf_counter() - fitted
    if not sum(weights):
        raise ValueError(f"{name}: no channel has a positive training weight")
    return order[votes.argmax(1)], dict(weights=weights, fit_seconds=fit_s, predict_seconds=pred_s)


def predict(candidate, X_train, y_train, X_test, seed, device):
    """Input layout matches the LSST adapter, with features last."""
    name, settings = candidate["name"], candidate["settings"]
    if name == "SVP-T":
        from . import svp
        return svp.predict(settings, X_train, y_train, X_test, seed, device)
    if candidate.get("gta_tps"):
        from . import gta
        return gta.predict(settings, X_train, y_train, X_test, seed, device)
    a, b = (np.ascontiguousarray(x.transpose(0, 2, 1), dtype=np.float64)
            for x in (X_train, X_test))
    if name == "DTW_A":
        return _adaptive(a, y_train, b, settings)
    if name in ("HC1", "cBOSS"):
        return _ensemble(name, settings, a, y_train, b, seed)
    if name == "MrSEQL":
        import mrseql
        from aeon.classification.dictionary_based import MrSEQLClassifier

        if mrseql.__version__ != settings["mrseql"]:
            raise ValueError(f"Expected mrseql {settings['mrseql']}")
        estimator = MrSEQLClassifier(seql_mode=settings["seql_mode"], symrep=settings["symrep"])
        a, b = (x.reshape(len(x), 1, -1) for x in (a, b))
    elif name == "gRSF":
        from pathlib import Path
        import pandas as pd
        import shapeletForest
        from .build_grsf import SOURCE_SHA256

        marker = Path(shapeletForest.__file__).with_name("lsst_source.sha256")
        if not marker.is_file() or marker.read_text().strip() != SOURCE_SHA256:
            raise ImportError("Build the pinned gRSF release with build_grsf.py")
        from shapeletForest.ensemble import ShapeletForestClassifier

        estimator = ShapeletForestClassifier(**settings, random_state=seed, n_jobs=1)
        a, b = (pd.DataFrame({i: [pd.Series(s) for s in x[:, i]] for i in range(x.shape[1])})
                for x in (a, b))
    else:
        raise ValueError(name)
    start = perf_counter()
    estimator.fit(a, y_train)
    fitted = perf_counter()
    pred = estimator.predict(b)
    return pred, dict(fit_seconds=fitted-start, predict_seconds=perf_counter()-fitted)
