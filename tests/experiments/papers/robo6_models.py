"""RoBo6 classifiers for one complete view. No data access during planning."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import warnings


SERIES = Path(__file__).resolve().parents[1] / "framework" / "f41_per_series_model_scores.py"
SHARED = "final_lists_2026-12-02.md"
COMPARISON = "RoBo6_Model_Comparison@8d0e6f9bcd0399e334b1fe2b1d09e110e8cba4b5"
TRUMMER = "arXiv:2411.18231 Table 4"
DNN = dict(hidden_sizes=[256, 128, 64], dropout=0.2, lr=0.001, epochs=200,
           batch_size=256, patience=20, input_kind="per_series")
SOURCE_VIEWS = dict(astroconformer="magnitude", resnet20="magnitude",
                    yao="yao", allworth="allworth", furfaro="furfaro")
VECTOR = {
    "rf": dict(n_estimators=100, max_features="sqrt"),
    "lightgbm": dict(n_estimators=100, verbose=-1),
    "dnn": DNN,
    "xgboost": dict(n_estimators=100, colsample_bytree=0.5, verbosity=0),
    "svm": dict(probability=True, kernel="rbf", gamma="scale", C=1.0),
}
CONVOLUTION = {
    "MiniRocket": dict(n_kernels=10000, max_dilations_per_kernel=32, estimator=None),
    "MultiRocket": dict(n_kernels=10000, max_dilations_per_kernel=32,
                        n_features_per_kernel=4, estimator=None),
    "Hydra": dict(n_groups=64, n_kernels=8),
}


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def _series():
    """Use the per-series definitions without running an experiment.

    Each fit has its own seed, thread count and network constructor. Importing
    the comparison definitions must not change the ledger environment.
    """
    spec = importlib.util.spec_from_file_location("_robo6_series", SERIES)
    mod = importlib.util.module_from_spec(spec)
    before = {k: os.environ.get(k) for k in ("NUMBA_DISABLE_CUDA", "KMP_DUPLICATE_LIB_OK")}
    try:
        with warnings.catch_warnings():
            spec.loader.exec_module(mod)
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return mod


def _candidate(name, family, kind, source, settings, **extra):
    return dict(name=name, family=family, kind=kind, source=source,
                settings=settings, **extra)


def _shared():
    ref = _series()
    for title, entry in ref.MODELS.items():
        family = entry["family"]
        if family == "transform":
            # The six transformations have distinct names on robo6_tabular.
            continue
        for choice in ref.expand(entry["rows"], "cross"):
            v = ref._jsonable(ref.resolve(title, choice))
            if family == "kirby_dnn":
                yield _candidate("dnn", "kirby", "sequence", SHARED, DNN,
                                 reference=title, flatten="channel_first")
                continue
            if title == "QUANT":
                yield _candidate("quant", "kirby", "sequence", SHARED,
                                 dict(n_estimators=v["trees (extra trees)"],
                                      max_features=v["features per split"],
                                      interval_depth=v["interval depth"],
                                      quantile_divisor=v["quantile divisor"]),
                                 reference=title, option=choice)
                continue
            if title == "FCN":
                yield _candidate("fcn", "kirby", "sequence", SHARED,
                                 dict(filters=v["filters"], kernels=v["kernels"],
                                      batch_size=v["batch"], predict_batch_size=v["batch"],
                                      epochs=v["epochs"], learning_rate=v["optimizer"]["lr"],
                                      adam_eps=v["optimizer"]["eps"]),
                                 reference=title, option=choice)
                continue
            name = title if family == "interval" else (
                v["cell"] if v["arch"] == "rnn" else v["arch"])
            if name == "inception" and v["networks in ensemble"] > 1:
                name = "inceptiontime"
            if name == "lite" and v["networks in ensemble"] > 1:
                name = "litetime"
            if name == "tst":
                name = "transformer"
            candidate = _candidate(name, family, "sequence", SHARED, v,
                                   reference=title, option=choice)
            if v.get("arch") == "mlp":
                candidate["flatten"] = "channel_first"
                # The list specifies Adam. The executable option labelled Adam uses AdamW.
                if v["optimizer"]["name"] == "adamw":
                    adam = dict(name="adam", lr=0.001, schedule=None)
                    yield dict(candidate, settings=dict(v, optimizer=adam),
                               source=SHARED + " (Adam as written)", reference=None)
            if v.get("arch") == "rnn":
                yield dict(candidate, state="last_observed", source="RoBo6 proposal",
                           reference=None)
                candidate["state"] = "last"
            yield candidate


def full_series():
    """Expose the named Full settings and keep the F41 alternatives identifiable."""
    from kirby.models import ts_defaults as defaults

    for name in defaults.DEFAULT_PER_SERIES_MODELS:
        constructor = defaults.PER_SERIES_MODELS[name]["classifier"]
        family, classification, settings = constructor.args
        if not classification:
            raise ValueError("Expected a per-series classifier")
        yield _candidate(name, "full_series", "sequence", "kirby.models.ts_defaults",
                         dict(settings), constructor=family)


def candidates():
    """Yield every specified model variant. Open architecture inputs stay explicit."""
    from . import robo6_networks as networks
    from . import robo6_transfer as transfer

    yield from full_series()
    yield from transfer.candidates(_candidate)
    yield from _shared()
    for name in networks.NETWORKS:
        settings = networks.network_settings(name)
        if name in SOURCE_VIEWS:
            yield _candidate(name, "network_source", "sequence", COMPARISON,
                             settings, required_view=SOURCE_VIEWS[name], source_only=True)
            yield _candidate(name, "network_source", "sequence", COMPARISON + " adapted",
                             settings, source_only=False)
            if name in ("furfaro", "astroconformer"):
                yield _candidate(name, "network_source", "sequence",
                                 "arXiv:2412.00544 Tables 3 and 4 adapted",
                                 networks.network_settings(name, variant="paper"),
                                 source_only=False)
        else:
            for kind in (("sequence", "vector") if name == "furfaro_dense" else ("sequence",)):
                yield _candidate(name, "network_source", kind, "RoBo6 proposal: " + name,
                                 settings, source_only=False)
    for name in networks.OPEN_NETWORKS:
        if name == "trummer_cnn":
            for kind in ("sequence", "vector"):
                yield _candidate(name, "network_source", kind, "arXiv:2411.18231 Fig. 3 adapted",
                                 {}, requires=networks.OPEN_REQUIRED[name])
        elif name.startswith("kerr_"):
            yield _candidate(name, "network_source", "sequence", "Kerr et al. 2021 adapted",
                             {}, requires=networks.OPEN_REQUIRED[name], fixed_view="minmax")
        elif name == "qashoa_lstm":
            yield _candidate(name, "network_source", "sequence", "Qashoa thesis Ch. 2 adapted",
                             {}, requires=networks.OPEN_REQUIRED[name])
        else:
            yield _candidate(name, "network_source", "sequence", "Tsaprailis et al. §3.3.3 adapted",
                             {}, requires=networks.OPEN_REQUIRED[name])
    for name, settings in CONVOLUTION.items():
        yield _candidate(name, "convolution", "sequence", "aeon convolution_based", settings)
    for name, settings in VECTOR.items():
        yield _candidate(name, "kirby", "vector", "kirby.find_best_hybrid.DEFAULT_MODELS", settings)
    # The original tasks differ. The folded and two-feature inputs retain their time order.
    yield _candidate("rf", "tree", "sequence", "Yao and Zhao 2020 §§4 and 5.2 adapted",
                     VECTOR["rf"], flatten="time_first")
    yield _candidate("svm", "kirby", "sequence", "Allworth et al. 2021 adapted with KIRBy RBF",
                     VECTOR["svm"], flatten="time_first")
    yield _candidate("rf", "tree", "vector", "Dao et al. 2019 §3.2 adapted",
                     dict(VECTOR["rf"], n_estimators=500))
    for kind in ("sequence", "vector"):
        extra = dict(flatten="time_first") if kind == "sequence" else {}
        yield _candidate("rf", "tree", kind, TRUMMER, dict(
            n_estimators=200, criterion="entropy", bootstrap=False, max_depth=10,
            max_features="log2"), **extra)
        yield _candidate("xgboost", "tree", kind, TRUMMER, dict(
            n_estimators=200, objective="multi:softprob", tree_method="hist", eta=0.25,
            gamma=0.3, subsample=0.8, enable_categorical=True), **extra)
        yield _candidate("1nn_euclidean", "neighbor", kind, TRUMMER,
                         dict(n_neighbors=1, metric="euclidean"), **extra)
    yield _candidate("1nn_dtw", "neighbor", "sequence", TRUMMER,
                     dict(n_neighbors=1, distance="dtw"))
    yield _candidate("svm", "quadratic", "vector", "Qashoa and Lee 2023 adapted",
                     dict(kernel="poly", degree=2, decision_function_shape="ovo"),
                     requires=["C", "gamma", "coef0"])
    yield _candidate("gradient_boosting", "tree", "vector", "Shrive et al. rzag095 adapted",
                     dict(n_estimators=500, learning_rate=0.01, max_depth=6))
    yao = "Yao and Zhao 2020 adapted"
    yield _candidate("yao_5nn", "neighbor", "vector", yao, dict(n_neighbors=5, metric="euclidean"))
    yield _candidate("yao_gini", "tree", "vector", yao, dict(criterion="gini"))
    yield _candidate("yao_rf", "tree", "vector", yao, VECTOR["rf"])
    yield _candidate("yao_svm", "tree", "vector", yao, dict(kernel="rbf", C=1., gamma="scale"))
    yield _candidate("badura_balanced_rf", "tree", "vector", "Badura et al. unweighted input adaptation",
                     {}, requires=["n_estimators", "max_features"])


@lru_cache(maxsize=1)
def catalogue():
    index = {}
    for model in candidates():
        key = identity(model)
        if key in index:
            raise ValueError(f"Duplicate RoBo6 model {model}")
        index[key] = json.loads(encoded(model))
    return index


def resolve(key, inputs):
    import math
    from . import robo6_networks as networks

    if not isinstance(key, str) or key not in catalogue():
        raise ValueError("Unknown RoBo6 model variant")
    model = catalogue()[key]
    if not isinstance(inputs, dict) or inputs.keys() != set(model.get("requires", ())):
        raise ValueError(f"{model['name']} needs {model.get('requires', [])}")
    if model["family"] in ("transfer", "vote", "finetune"):
        from .robo6_transfer import resolve as resolve_transfer
        return resolve_transfer(model, inputs)
    if model["family"] == "quadratic":
        if (any(type(z) not in (float, int) or not math.isfinite(z) for z in inputs.values())
                or inputs["C"] <= 0 or inputs["gamma"] <= 0 or inputs["coef0"] < 0):
            raise ValueError("Supply positive C and gamma, and nonnegative coef0")
        return dict(model, settings=dict(model["settings"], **inputs))
    if model["name"] == "badura_balanced_rf":
        if (type(inputs["n_estimators"]) is not int or inputs["n_estimators"] < 1
                or inputs["max_features"] not in ("sqrt", "log2", None)):
            raise ValueError("Specify a positive tree count and the features to try per split")
        return dict(model, settings=dict(inputs))
    if inputs:
        settings = networks.network_settings(model["name"], **inputs)
        networks.validate_settings(model["name"], settings)
        return dict(model, settings=settings)
    return model


@contextmanager
def check_fused(details, phase):
    """Require the actual CUDA operator used on the first batch of each pass."""
    import torch

    events = details.setdefault("fused_attention", {})
    if phase in events:
        yield
        return
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        yield
    operators = sorted({event.key for event in trace.key_averages()
                        if "attention" in event.key or "sdp" in event.key})
    events[phase] = operators
    fused = ("_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
             "_scaled_dot_product_cudnn_attention")
    if (not any(op.endswith(fused) for op in operators)
            or any("attention_math" in op or "_native_multi_head_attention" in op
                   for op in operators)):
        raise RuntimeError(f"Fused CUDA attention unverified during {phase}: {operators}")


def _network(ref, model, train, y, heldout, groups, seed, device, masks, *, evidence=None):
    """Use the shared constructors with held-out tracks kept outside training."""
    import numpy as np
    import torch
    from sklearn.model_selection import GroupShuffleSplit

    settings = model["settings"]
    cfg = dict(settings)
    arch = cfg["arch"]
    tr, te = (np.ascontiguousarray(a.transpose(0, 2, 1), dtype=np.float32)
              for a in (train, heldout))
    if evidence is None:
        evidence = {}
    if arch in ("tst", "gohr") and device == "cuda":
        cfg["_robo6_memory"] = True
    if cfg["select"] == "val_loss":
        def split(labels, fraction, split_seed):
            splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=split_seed)
            a, b = next(splitter.split(labels, labels, groups))
            evidence["validation_indices_in_training"] = b.tolist()
            return a, b
        ref._split_val = split

    builder = ref.build_network
    if model.get("state") == "last_observed":
        # Carry indices through shuffling in a separate channel removed before the RNN.
        def with_mask(x, mask):
            if mask is None or mask.shape != (len(x), x.shape[2]) or not mask.any(1).all():
                raise ValueError("Last observed state requires an observed step in every sample")
            return np.concatenate((x, mask[:, None].astype(np.float32)), axis=1)

        tr, te = with_mask(tr, masks[0]), with_mask(te, masks[1])

        def build(v, c, steps, outputs):
            net, notes = builder(v, c - 1, steps, outputs)

            def forward(x):
                observed = x[:, -1].bool()
                last = steps - 1 - observed.flip(1).long().argmax(1)
                states, _ = net.rnn(x[:, :-1].transpose(1, 2))
                return net.out(net.drop(states[torch.arange(len(x), device=x.device), last]))

            net.forward = forward
            return net, notes
        ref.build_network = build
    elif arch == "tst" and device == "cuda":
        def build(v, c, steps, outputs):
            net, notes = builder(v, c, steps, outputs)
            run = net.forward

            def forward(x):
                phase = "training" if net.training else "prediction"
                with check_fused(evidence, phase):
                    out = run(x)
                if phase not in evidence:
                    torch.cuda.synchronize()
                    evidence[phase] = dict(shape=list(x.shape), dtype=str(x.dtype),
                                           peak_cuda_bytes=torch.cuda.max_memory_allocated())
                return out

            net.forward = forward
            return net, notes
        ref.build_network = build

    ref.SEED = seed
    start = time.perf_counter()
    proba, info = ref.fit_network(cfg, tr, y, te, 6, cfg["epochs"], float("inf"),
                                  torch.device(device))
    info["fit_seconds"] = time.perf_counter() - start - info["predict_seconds"]
    return proba, dict(info, **evidence)


def _estimator(model, seed, device):
    """Build the named classifier. Missing libraries must never change the model."""
    name, family = model["name"], model["family"]
    kw = dict(model["settings"])
    if family == "full_series":
        from kirby.models.ts_defaults import build_model
        if model["constructor"] == "network":
            from kirby.models.ts_common import select_device
            if select_device().type != device:
                raise ValueError("Set CUDA visibility to match the requested Full classifier device")
        else:
            kw["n_jobs"] = 1
        return build_model(name, "classification", random_state=seed, **kw)
    if name == "yao_gini":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(**kw, random_state=seed)
    if name == "yao_svm":
        from sklearn.svm import SVC
        return SVC(**kw, random_state=seed)
    if name == "badura_balanced_rf":
        from .robo6_transfer import BalancedForest
        return BalancedForest(random_state=seed, **kw)
    if family == "kirby":
        from kirby.find_best_hybrid import _resolve_models
        if name in ("fcn", "quant"):
            kw["random_state"] = seed
            if name == "fcn":
                kw["device"] = device
            else:
                kw["n_jobs"] = 1
            return _resolve_models([name], "classification", input_kind="per_series",
                                   model_settings=kw)[name]
        if name in ("lightgbm", "xgboost"):
            __import__(name)
        clf = _resolve_models([name], "classification", input_kind="vector")[name]
        if name != "rf" and type(clf).__name__ == "RandomForestClassifier":
            raise ImportError(f"KIRBy could not load {name}")
        if name in ("rf", "lightgbm", "xgboost"):
            kw["n_jobs"] = 1
        return clf.set_params(random_state=seed, **kw)
    if family == "interval":
        ref = _series()
        ref.NCPU, ref.SEED = 1, seed
        if kw.get("max interval") == "inf":
            kw["max interval"] = float("inf")
        return ref.make_interval(name, kw, None)
    if family == "convolution":
        from aeon.classification import convolution_based
        constructor = getattr(convolution_based, name + "Classifier")
        return constructor(**kw, n_jobs=1, random_state=seed)
    if family == "quadratic":
        from sklearn.svm import SVC
        return SVC(**kw, random_state=seed)
    if name == "1nn_dtw":
        from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
        return KNeighborsTimeSeriesClassifier(**kw, n_jobs=1)
    if name in ("1nn_euclidean", "yao_5nn"):
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(**kw, n_jobs=1)
    if name in ("rf", "yao_rf"):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**kw, n_jobs=1, random_state=seed)
    if name == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(**kw, random_state=seed)
    if name == "xgboost":
        from kirby.hybrid import xgb_classifier_renumbering_classes
        return xgb_classifier_renumbering_classes(**kw, n_jobs=1, random_state=seed)
    raise ValueError(f"Unknown classifier {name}")


def _probabilities(clf, x):
    import numpy as np

    p = np.asarray(clf.predict_proba(x))
    # XGBoost's classes_ holds the internal codes after KIRBy renumbers labels.
    classes = np.asarray(getattr(clf, "kirby_classes_", clf.classes_))
    if (p.shape != (len(x), len(classes)) or classes.dtype.kind not in "iu"
            or len(np.unique(classes)) != len(classes) or not np.isin(classes, np.arange(6)).all()):
        raise ValueError("Invalid RoBo6 class order or probability shape")
    aligned = np.zeros((len(x), 6), dtype=p.dtype)
    aligned[:, classes] = p
    return aligned


def predict(model, train, labels, heldout, *, groups, seed, device, masks=(None, None)):
    """Fit on the given training samples only. Return predictions in input order."""
    import numpy as np

    name, family = model["name"], model["family"]
    y = np.asarray(labels)
    if (train.ndim not in (2, 3) or train.ndim != heldout.ndim or not len(heldout)
            or train.shape[1:] != heldout.shape[1:] or train.shape[-1] == 0
            or y.shape != (len(train),) or len(groups) != len(y)
            or y.dtype.kind not in "iu" or len(np.unique(y)) < 2
            or not np.isin(y, np.arange(6)).all()
            or not np.isfinite(train).all() or not np.isfinite(heldout).all()):
        raise ValueError("Invalid RoBo6 training or held-out view")
    if device not in ("cpu", "cuda"):
        raise ValueError("Unknown device")
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")
    logits = proba = None
    if family == "finetune":
        from .robo6_transfer import finetune
        if device != "cpu":
            raise ValueError("The pinned TensorFlow encoder runs on CPU")
        logits, info = finetune(model["settings"], train, y, heldout, seed)
        pred = logits.argmax(1)
    elif family == "transfer":
        from .robo6_transfer import train as train_transfer
        logits, info = train_transfer(model, train, y, heldout, masks, groups, seed, device)
        pred = logits.argmax(1)
    elif family == "vote":
        from .robo6_transfer import vote
        pred, info = vote(model["settings"], train, y, heldout, seed)
    elif family == "network_source":
        from .robo6_networks import fit_predict
        logits, info = fit_predict(name, train, y, heldout, settings=model["settings"],
                                   seed=seed, device=device)
        if logits.shape != (len(heldout), 6) or not np.isfinite(logits).all():
            raise ValueError("Invalid six-class RoBo6 logits")
        pred = logits.argmax(1)
    elif family == "network":
        proba, info = _network(_series(), model, train, y, heldout, groups, seed, device, masks)
    else:
        clf = _estimator(model, seed, device)
        if "flatten" in model:
            def flatten(x):
                if model["flatten"] == "channel_first":
                    x = x.transpose(0, 2, 1)
                return x.reshape(len(x), -1)
            train, heldout = flatten(train), flatten(heldout)
        if family in ("interval", "convolution") or name == "1nn_dtw":
            if train.shape[2] > 1 and not clf.get_tag("capability:multivariate"):
                raise ValueError(f"{name} cannot use multiple features per time step")
            train, heldout = (np.ascontiguousarray(x.transpose(0, 2, 1), dtype=np.float64)
                              for x in (train, heldout))
        if name == "xgboost" and model["settings"].get("objective") == "multi:softprob":
            clf.set_params(num_class=len(np.unique(y)))
        info = dict(estimator=type(clf).__name__, estimator_input=list(train.shape))
        start = time.perf_counter()
        if name == "dnn":
            old = os.environ.get("KIRBY_DNN_DEVICE")
            try:
                os.environ["KIRBY_DNN_DEVICE"] = device
                clf.fit(train, y, groups=groups)
            finally:
                if old is None:
                    os.environ.pop("KIRBY_DNN_DEVICE", None)
                else:
                    os.environ["KIRBY_DNN_DEVICE"] = old
        else:
            clf.fit(train, y)
        info["fit_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        if name in ("svm", "yao_svm"):
            # KIRBy measures accuracy on the SVM votes. Calibrated probabilities can disagree.
            pred = clf.predict(heldout)
            info["label_rule"] = "SVC.predict"
        else:
            proba = _probabilities(clf, heldout)
        info["predict_seconds"] = time.perf_counter() - start
        if hasattr(clf, "training_info_"):
            info["training"] = clf.training_info_
    if proba is not None:
        if (proba.shape != (len(heldout), 6) or not np.isfinite(proba).all()
                or (proba < 0).any() or not np.allclose(proba.sum(1), 1)):
            raise ValueError("Invalid RoBo6 probabilities")
        pred = proba.argmax(1)
    pred = np.asarray(pred)
    if (pred.shape != (len(heldout),) or pred.dtype.kind not in "iu"
            or not np.isin(pred, np.arange(6)).all()):
        raise ValueError("Invalid RoBo6 predictions")
    if logits is not None:
        info["logits"] = logits.tolist()
    if proba is not None:
        info["probabilities"] = proba.tolist()
    return pred, info
