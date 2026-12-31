"""Fit one LSST classifier on the supplied training samples and one view."""
from contextlib import contextmanager
import hashlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np

from . import models


def _classes(probability, order, size):
    """Validate before argmax. A missing class in training leaves a gap in order."""
    p, labels = np.asarray(probability), np.asarray(order)
    if p.shape != (size, len(labels)) or np.unique(labels).size != len(labels):
        raise ValueError("LSST probabilities disagree with sample count or class order")
    if (not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1)):
        raise FloatingPointError("Invalid LSST probabilities")
    return labels[np.argmax(p, axis=1)]


def _svm_selection(estimator):
    """Retain every inner score and the winning C, including an unbounded C."""
    result = estimator.cv_results_
    scores = result["mean_test_score"]
    if not np.isfinite(scores).all():
        raise FloatingPointError("Missing LSST SVM inner score")
    values = ["inf" if np.isinf(c) else float(c) for c in result["param_C"]]
    return dict(selected_C=values[estimator.best_index_], C=values, accuracy=scores.tolist())


def _fit(estimator, train, y, test, *, probabilities):
    start = perf_counter()
    estimator.fit(train, y)
    fitted = perf_counter()
    order = getattr(estimator, "kirby_classes_", estimator.classes_)
    if probabilities:
        predicted = _classes(estimator.predict_proba(test), order, test.shape[0])
    else:
        predicted = estimator.predict(test)
    timing = dict(fit_seconds=fitted - start, predict_seconds=perf_counter() - fitted,
                  estimator=type(estimator).__name__, class_order=np.asarray(order).tolist())
    if hasattr(estimator, "training_info_"):
        timing["training"] = estimator.training_info_
    if hasattr(estimator, "best_epoch_"):
        timing["best_epoch"] = int(estimator.best_epoch_)
    if hasattr(estimator, "cv_results_") and "param_C" in estimator.cv_results_:
        timing["inner_selection"] = _svm_selection(estimator)
    if "ridgeclassifiercv" in getattr(estimator, "named_steps", {}):
        timing["selected_ridge_penalty"] = float(estimator.named_steps["ridgeclassifiercv"].alpha_)
    return predicted, timing


@contextmanager
def _device(device):
    previous = os.environ.get("KIRBY_DNN_DEVICE")
    os.environ["KIRBY_DNN_DEVICE"] = device
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("KIRBY_DNN_DEVICE", None)
        else:
            os.environ["KIRBY_DNN_DEVICE"] = previous


@contextmanager
def _tensorflow(device):
    import tensorflow as tf

    if device == "cuda" and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Requested a TensorFlow GPU fit on a host without a visible GPU")
    with tf.device("/GPU:0" if device == "cuda" else "/CPU:0"):
        yield


def _kirby(name, settings, seed, device, n_train):
    from kirby.find_best_hybrid import _resolve_models

    if name == "QUANT":
        values = dict(n_estimators=settings["trees (extra trees)"],
                      max_features=settings["features per split"],
                      interval_depth=settings["interval depth"],
                      quantile_divisor=settings["quantile divisor"], n_jobs=1)
    elif name == "FCN":
        values = dict(filters=settings["filters"], kernels=settings["kernels"],
                      batch_size=settings["batch"], epochs=settings["epochs"],
                      learning_rate=settings["optimizer"]["lr"],
                      adam_eps=settings["optimizer"]["eps"], device=device,
                      predict_batch_size=min(n_train, settings["batch"]))
    else:
        # The general factories may return a random forest when a package
        # is absent. An unavailable comparison must remain a failure.
        if name in ("lightgbm", "xgboost"):
            importlib.import_module(name)
        estimator = _resolve_models([name], "classification")[name]
        values = dict(settings)
        # JSON serialises the DNN constructor's tuple as a list.
        if name == "dnn" and "hidden_sizes" in values:
            values["hidden_sizes"] = tuple(values["hidden_sizes"])
        if name in ("lightgbm", "xgboost", "rf"):
            if type(estimator).__name__ == "RandomForestClassifier" and name != "rf":
                raise ImportError(f"KIRBy did not supply the requested {name} classifier")
            values["n_jobs"] = 1
        return estimator.set_params(random_state=seed, **values)

    key = name.lower()
    return _resolve_models([key], "classification", input_kind="per_series",
                           model_settings=dict(values, random_state=seed))[key]


def _registered_series(candidate, seed, device):
    from kirby.find_best_hybrid import _resolve_models

    name = candidate["name"]
    form = candidate["settings"]["estimator"]
    if form == "network":
        from kirby.models.ts_common import select_device
        if select_device().type != device:
            raise ValueError(f"{name} would use {select_device().type}, requested {device}")
    elif device != "cpu":
        raise ValueError(f"The registered {name} estimator uses CPU")
    estimator = _resolve_models([name], "classification", input_kind="per_series")[name]
    params = estimator.get_params(deep=False)
    if any(params[k] != v for k, v in candidate["settings"]["parameters"].items()):
        raise ValueError(f"Registered LSST settings changed for {name}")
    return estimator.set_params(random_state=seed, **({"n_jobs": 1} if "n_jobs" in params else {}))


def _network(settings, train, y, test, seed, device):
    series = models._series()
    series.SEED = seed
    order, encoded = np.unique(y, return_inverse=True)
    start = perf_counter()
    # The single-view process enforces the total time limit, including
    # transformation and prediction. Never accept a partial ensemble.
    proba, info = series.fit_network(settings, train, encoded, test, len(order),
                                     settings["epochs"], float("inf"), device)
    info["fit_seconds"] = perf_counter() - start - info["predict_seconds"]
    info["class_order"] = order.tolist()
    return _classes(proba, order, test.shape[0]), info


def _distance(settings, train, y, test):
    """Reproduce the sums in TSML's EuclideanDistance_I and DTW_I."""
    from scipy.spatial.distance import cdist

    def prepare(x):
        if not settings["normalise_per_channel"]:
            return x
        centered = x - x.mean(axis=2, keepdims=True)
        sd = x.std(axis=2, keepdims=True)
        return centered / np.where(sd == 0, 1, sd)

    start = perf_counter()
    train = prepare(train)
    fitted = perf_counter()
    test = prepare(test)
    distance = settings["distance"]
    if distance == "euclidean":
        # The TSML implementation transposes each curve before summing.
        total = np.zeros((len(test), len(train)))
        for t in range(train.shape[2]):
            total += cdist(test[:, :, t], train[:, :, t], metric="euclidean")
    else:
        from aeon.distances.elastic import dtw_pairwise_distance

        if distance == "dtw":
            total = dtw_pairwise_distance(test, train)
        elif distance == "dtw_independent":
            total = np.zeros((len(test), len(train)))
            for c in range(train.shape[1]):
                costs = dtw_pairwise_distance(test[:, c:c+1], train[:, c:c+1])
                total += np.sqrt(costs)
        else:
            raise ValueError(f"Unknown LSST distance {distance}")
    if not np.isfinite(total).all():
        raise FloatingPointError("Nonfinite LSST distance")
    predicted = y[total.argmin(axis=1)]
    return predicted, dict(fit_seconds=fitted - start, predict_seconds=perf_counter() - fitted,
                           class_order=np.unique(y).tolist())


def _multiverse():
    root = os.environ.get("KIRBY_MULTIVERSE_ROOT")
    if not root:
        raise ValueError("Set KIRBY_MULTIVERSE_ROOT to the Multiverse source checkout")
    source = Path(root).resolve() / "multiverse" / "classification"
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        if "tests" not in path.parts and not path.name.startswith("._"):
            digest.update(str(path.relative_to(source)).encode())
            digest.update(path.read_bytes())
    if digest.hexdigest() != "6619e99429cc251cec2dc141fa083f80b316d20a9b6d2538be99d558a47cfa14":
        raise ValueError(f"Expected Multiverse classifiers from {models.MULTIVERSE}")
    sys.path.insert(0, str(source.parents[1]))
    try:
        module = importlib.import_module("multiverse.classification")
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve().parent != source:
        raise ImportError("Loaded a different Multiverse checkout")
    return module


def _convtran_64(cls, settings):
    """Section 5.3 specifies 64 temporal and spatial filters and Adam."""
    import torch
    from torch import nn

    class PaperConvTran(cls):
        def _build_model(self):
            net = super()._build_model()
            filters = settings["temporal_filters"]
            net.embed_layer[0] = nn.Conv2d(1, filters, kernel_size=(1, settings["temporal_kernel"]),
                                           padding="same")
            net.embed_layer[1] = nn.BatchNorm2d(filters)
            net.embed_layer2[0] = nn.Conv2d(filters, self.emb_size, kernel_size=(self.n_channels_, 1),
                                            padding="valid")
            return net

        def _build_optimizer(self):
            return torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)

    return PaperConvTran


def _timesnet_per_curve(cls, settings):
    """Keep the source training batches. Choose frequencies per held-out curve."""
    from torch.utils.data import DataLoader

    class TimesNetPerCurve(cls):
        def _make_loader(self, x, mask, y=None, shuffle=False):
            loader = super()._make_loader(x, mask, y, shuffle)
            if shuffle:
                return loader
            # In the pinned classifier only training shuffles. Both the inner
            # validation and the final predictions must use individual curves.
            return DataLoader(loader.dataset, batch_size=settings["validation_and_prediction_batch_size"],
                              shuffle=False, generator=loader.generator)

    return TimesNetPerCurve


def _source(candidate, train, y, test, seed, device):
    import aeon

    name, family, values = candidate["name"], candidate["family"], candidate["settings"]
    if "aeon" in values and aeon.__version__ != values["aeon"]:
        raise RuntimeError(f"LSST {name} requires aeon {values['aeon']}, found {aeon.__version__}")
    if family == "published":
        estimator = models._published().make(name)
        supplied = estimator.get_params()
        if any(supplied[k] != v for k, v in values["parameters"].items()):
            raise ValueError(f"LSST {name} differs from the recorded b12 parameters")
    else:
        if family == "multiverse":
            module = _multiverse()
        else:
            module = importlib.import_module("aeon.classification." + values["module"])
        cls = getattr(module, values["constructor"])
        if name == "ConvTran 64":
            cls = _convtran_64(cls, values)
        elif name == "TimesNet per curve":
            cls = _timesnet_per_curve(cls, values)
        parameters = dict(values["parameters"])
        if family == "multiverse" and name not in ("disjointcnn", "xcm"):
            parameters["device"] = device
        estimator = cls(random_state=seed, **parameters)

    # aeon 1.3.0 MUSE uses a ridge classifier without predict_proba.
    probabilities = candidate.get("lexicographic", False) and name != "muse"
    if values.get("module") == "deep_learning":
        # aeon writes a checkpoint even with save_best_model=False.
        with _tensorflow(device), tempfile.TemporaryDirectory(prefix="lsst-") as directory:
            estimator.set_params(file_path=directory + os.sep)
            return _fit(estimator, train, y, test, probabilities=probabilities)
    if family == "multiverse" and name in ("disjointcnn", "xcm"):
        with _tensorflow(device):
            return _fit(estimator, train, y, test, probabilities=probabilities)
    return _fit(estimator, train, y, test, probabilities=probabilities)


def load_mantis_v1(settings, device):
    """Load the original checkpoint for either the frozen or fine-tuned model."""
    from huggingface_hub import hf_hub_download
    from mantis.architecture import MantisV1
    from safetensors.torch import load_file

    path = hf_hub_download(settings["checkpoint"], "model.safetensors",
                           revision=settings["revision"], local_files_only=True)
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != settings["sha256"]:
        raise ValueError("Unexpected Mantis v1 checkpoint")
    encoder = MantisV1(device=device)
    state = load_file(path)
    # mantis-tsfm 1.1 registers the fixed scalar scales as buffers. The
    # original Mantis-8M checkpoint predates those two state entries.
    for i in (0, 1):
        key = f"tokgen_unit.scalar_encoders.{i}.scales"
        state.setdefault(key, encoder.get_buffer(key))
    encoder.load_state_dict(state, strict=True)
    return encoder


def _mantis(settings, train, y, test, seed, device):
    import torch
    from mantis.trainer import MantisTrainer

    def interpolate(x):
        return torch.nn.functional.interpolate(
            torch.as_tensor(x, dtype=torch.float32),
            size=settings["steps"], mode="linear", align_corners=True)

    start = perf_counter()
    torch.manual_seed(seed)
    encoder = load_mantis_v1(settings, device)
    order, encoded = np.unique(y, return_inverse=True)
    width = encoder.hidden_dim * train.shape[1]
    head = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Linear(width, len(order)))
    trainer = MantisTrainer(device=device, network=encoder)
    trainer.fit(interpolate(train), torch.as_tensor(encoded, dtype=torch.long),
                fine_tuning_type=settings["fine_tuning_type"], head=head,
                num_epochs=settings["epochs"], batch_size=settings["batch_size"],
                base_learning_rate=settings["learning_rate"], learning_rate_adjusting=True,
                criterion=torch.nn.CrossEntropyLoss(),
                init_optimizer=lambda params: torch.optim.AdamW(
                    params, lr=settings["learning_rate"], weight_decay=settings["weight_decay"]))
    fitted = perf_counter()
    probs = trainer.predict_proba(interpolate(test), batch_size=settings["batch_size"])
    return _classes(probs, order, len(test)), dict(
        fit_seconds=fitted - start, predict_seconds=perf_counter() - fitted,
        class_order=order.tolist(), epochs_run=settings["epochs"], selection="last")


def _vector_estimator(candidate, seed, device, n_train):
    """The same estimator for internal validation and the final vector fit."""
    values, name = candidate["settings"], candidate["name"]
    if candidate["family"] == "kirby":
        return _kirby(name, values, seed, device, n_train)
    if candidate["family"] == "benchmark_vector":
        estimator = models._vectors().make_model(candidate["constructor"])
        if candidate["constructor"] == "logreg":
            estimator.set_params(logisticregression__random_state=seed,
                                 logisticregression__max_iter=values["max_iter"])
        elif name == "ts2vec_svm":
            estimator.set_params(estimator__random_state=seed, error_score="raise")
        if "random_state" in estimator.get_params(deep=False):
            estimator.set_params(random_state=seed)
        if "n_jobs" in estimator.get_params(deep=False):
            estimator.set_params(n_jobs=1)
        return estimator
    raise ValueError("No vector estimator for " + name)


def predict(candidate, X_train, y_train, X_test, seed, device):
    """Decode predictions using the class order fitted on training samples only."""
    family, name, values = candidate["family"], candidate["name"], candidate["settings"]
    train, y, test = X_train, np.asarray(y_train), X_test
    dimensions = 3 if candidate["kind"] == "grid" else 2
    if (train.ndim != dimensions or test.ndim != dimensions or train.shape[1:] != test.shape[1:]
            or train.shape[-1] < 1 or y.shape != (train.shape[0],) or test.shape[0] < 1
            or (dimensions == 3 and train.shape[1] != 36)):
        raise ValueError("LSST training and test inputs must share the requested feature order")
    if candidate.get("seed", seed) != seed:
        raise ValueError(f"{name} has a fixed source seed")
    if np.unique(y).size < 2:
        raise ValueError("LSST needs at least two training classes")
    if family == "kirby_series":
        estimator = _registered_series(candidate, seed, device)
        result = _fit(estimator, train, y, test, probabilities=True)
        result[1]["registered_model"] = name
        if hasattr(estimator, "history_"):
            result[1]["training"] = estimator.history_
    elif family == "historical":
        from . import historical

        result = historical.predict(candidate, train, y, test, seed, device)
    elif name in ("FCN", "QUANT"):
        estimator = _kirby(name, values, seed, device, len(y))
        result = _fit(estimator, train, y, test, probabilities=True)
    elif family == "kirby":
        estimator = _vector_estimator(candidate, seed, device, len(y))
        with _device(device):
            result = _fit(estimator, train, y, test, probabilities=name != "svm")
    elif family == "benchmark_vector":
        estimator = _vector_estimator(candidate, seed, device, len(y))
        result = _fit(estimator, train, y, test, probabilities=name in ("rotf", "rf_200", "extratrees"))
    else:
        dtype = np.float32 if family in ("network", "kirby_dnn") else np.float64
        if dimensions == 3:
            train, test = train.transpose(0, 2, 1), test.transpose(0, 2, 1)
        else:
            train, test = train[:, None, :], test[:, None, :]
        train = np.ascontiguousarray(train, dtype=dtype)
        test = np.ascontiguousarray(test, dtype=dtype)
        if family == "network":
            result = _network(values, train, y, test, seed, device)
        elif family == "kirby_dnn":
            settings = {k: values[k] for k in models._DNN}
            estimator = _kirby("dnn", settings, seed, device, len(y))
            with _device(device):
                result = _fit(estimator, train.reshape(len(y), -1), y,
                              test.reshape(len(test), -1), probabilities=True)
        elif family == "interval":
            series = models._series()
            series.SEED, series.NCPU = seed, 1
            if values.get("max interval") == "inf":
                values = dict(values, **{"max interval": np.inf})
            estimator = series.make_interval(name, values, trees_override=None)
            result = _fit(estimator, train, y, test, probabilities=True)
        elif family == "distance":
            result = _distance(values, train, y, test)
        elif family == "mantis":
            result = _mantis(values, train, y, test, seed, device)
        elif family == "reference":
            from . import model_references

            result = model_references.predict(candidate, train, y, test, seed, device)
        elif family == "legacy_network":
            from . import model_legacy_nets

            result = model_legacy_nets.predict(candidate, train, y, test, seed, device)
        elif family == "rocket":
            from . import model_rocket

            result = model_rocket.predict(candidate, train, y, test, seed)
        elif family in ("published", "multiverse", "aeon"):
            result = _source(candidate, train, y, test, seed, device)
        else:
            raise ValueError(f"Unknown LSST model family {family}")
    predicted, info = result
    predicted = np.asarray(predicted)
    if predicted.shape != (test.shape[0],) or not np.isin(predicted, y).all():
        raise ValueError(f"{name} did not predict one training class per held-out sample")
    if y.dtype.kind in "iu":
        predicted = predicted.astype(np.int64)
    return predicted, info
