"""One fit at a time, with no candidate selection."""
import time

import numpy as np

from .catalog import require

REFERENCE = {"lr": ("C", (.1, 1., 10.)), "svm": ("C", (.1, 1., 10.)),
             "decisiontree": ("max_depth", (None, 5, 10, 20, 30)),
             "gbdt": ("n_estimators", (10, 50, 100, 200)),
             "xgboost": ("n_estimators", (10, 50, 100, 200))}


def defaults(kind):
    from experiments.lsst.models import registered_series, _KIRBY

    if kind == "sequence":
        for m in registered_series():
            yield dict(name=m["name"], family="series", settings=m["settings"])
    elif kind == "vector":
        for name, settings in _KIRBY.items():
            yield dict(name=name, family="vector", settings=dict(settings))
    else:
        raise ValueError("Unknown BEANS input kind")


def references():
    for name, (key, choices) in REFERENCE.items():
        for value in choices:
            yield dict(name=name, family="beans", settings={key: value})


def series_request(title, choice):
    from experiments.papers.crop_models import shared_configuration
    name, settings = shared_configuration(title, choice)
    return dict(name=name, family="additional_series", settings=settings, title=title, choice=choice)


def validate(model, view, device, smoke=False, paired=False):
    from .data import encode
    name, family, s = (model[k] for k in ("name", "family", "settings"))
    kind = view["kind"]
    require(device in ("cpu", "cuda"), "Specify device")
    require(isinstance(s, dict), "Specify model settings")
    require(model.keys() == ({"name", "family", "settings", "title", "choice"}
                             if family == "additional_series" else {"name", "family", "settings"}),
            "Check BEANS model request")
    if family in ("series", "vector"):
        require(encode(model) in {encode(m) for m in defaults(kind)}, "Incompatible KIRBy model or settings")
        if s.get("estimator") != "network" and name != "dnn":
            require(device == "cpu", f"{name} uses CPU")
    elif family == "beans":
        require(kind == "vector" and model in references() and device == "cpu",
                "Check the BEANS classifier and its published settings")
    elif family == "additional_series":
        require(kind == "sequence" and model == series_request(model["title"], model["choice"])
                and name != "random_forest", "Check additional per-series settings")
        # aeon 1.3.0 advertises multivariate support for all six interval estimators.
        # The instance capability is rechecked at the fit boundary.
    elif family == "gmm":
        from .supervised import validate_gmm
        require(view["request"]["name"] in ("prat1", "prat10") and kind == "sequence"
                and not paired and name == "gmm_ubm" and device == "cpu", "Use voiced MFCCs for GMM-UBM")
        validate_gmm(s)
    else:
        from .networks import validate_model
        validate_model(model, view, paired)


def _estimator(model, seed, device, count, diagnostic):
    from experiments.lsst.model_predict import _registered_series, _kirby
    name, family, s = (model[k] for k in ("name", "family", "settings"))
    if family == "series":
        clf = _registered_series(model, seed, device)
        if diagnostic and s["estimator"] == "network":
            clf.set_params(epochs=1)
        return clf
    if family == "vector":
        clf = _kirby(name, s, seed, device, count)
        if diagnostic and name == "dnn":
            clf.set_params(epochs=1)
        return clf
    if family == "beans":
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier

        if name == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(random_state=seed, n_jobs=1, **s)
        if name == "lr":
            return LogisticRegression(random_state=seed, max_iter=1000, **s)
        return dict(svm=SVC, decisiontree=DecisionTreeClassifier,
                    gbdt=GradientBoostingClassifier)[name](random_state=seed, **s)
    if family == "additional_series":
        from experiments.papers import crop_models as cm
        if name in cm._INTERVALS:
            return cm._interval_model(name, dict(s, trees=2) if diagnostic else s, seed)
        if name in ("quant", "fcn"):
            params = dict(s, epochs=1) if name == "fcn" and diagnostic else s
            return cm._sequence_model(name, params, seed)
        if name == "dnn":
            from kirby.models.dnn import DNNClassifier
            return DNNClassifier(random_state=seed, **(dict(s, epochs=1) if diagnostic else s))
        return None
    raise ValueError("Unknown BEANS estimator")


def check_prediction(prediction, order, n):
    result = np.asarray(prediction)
    if (result.shape != (n,) or result.dtype.kind not in "iu"
            or not np.array_equal(np.asarray(order), np.arange(10))
            or not np.isin(result, order).all()):
        raise ValueError("Invalid BEANS predictions or class order")
    return result


def predict(model, batch, y, groups, seed, device, diagnostic, view, other=None):
    from experiments.lsst.model_predict import _device

    n, name, family = len(y), model["name"], model["family"]
    x, z = batch.x[:n], batch.x[n:]
    if not np.array_equal(np.unique(y), np.arange(10)) or len(groups) != n or not len(z):
        raise ValueError("BEANS fits require all ten emitters and a held-out input")
    if family == "gmm":
        from .supervised import classify_gmm
        return classify_gmm(batch, y, model["settings"], seed)
    if family not in ("beans", "series", "vector", "additional_series"):
        from .networks import fit
        return fit(model, batch, y, seed, device, diagnostic, view, other)
    with _device(device):
        clf = _estimator(model, seed, device, n, diagnostic)
        if family == "additional_series" and name not in ("quant", "fcn"):
            from experiments.papers import crop_models as cm
            x, z = (np.ascontiguousarray(v.transpose(0, 2, 1)) for v in (x, z))
            if name in ("wang_mlp", "dnn"):
                x, z = (v.reshape(len(v), -1) for v in (x, z))
                if name == "wang_mlp":
                    x, z = x[:, None], z[:, None]
            if name in cm._INTERVALS:
                if x.shape[1] > 1 and not clf.get_tag("capability:multivariate"):
                    raise ValueError(f"{name} needs a single trajectory")
                x, z = x.astype(np.float64), z.astype(np.float64)
            if clf is None:
                settings = model["settings"]
                if diagnostic:
                    settings = dict(settings, epochs=1)
                require(str(cm._reference()._device()).split(":")[0] == device,
                        "Requested device differs from per-series training")
                pred, meta = cm._network(settings, x, y, z, seed, groups)
                order = meta["prediction_order"][:10]
                return check_prediction(pred, order, len(z)), dict(
                    estimator=name, class_order=order, fit_seconds=meta["fit_seconds"],
                    predict_seconds=meta["predict_seconds"], estimator_input=list(x.shape))
        start = time.perf_counter()
        clf.fit(x, y, **({"groups": groups} if family == "series" or name in ("fcn", "quant", "dnn") else {}))
        fitted = time.perf_counter()
        pred = clf.predict(z)
        order = np.asarray(clf.classes_)
        elapsed = time.perf_counter() - fitted
    return check_prediction(pred, order, len(z)), dict(
        estimator=type(clf).__name__, class_order=order.tolist(), fit_seconds=fitted-start,
        predict_seconds=elapsed, estimator_input=list(x.shape))
