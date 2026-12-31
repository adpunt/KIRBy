"""Build one named view of one split, in the supplied sample order."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from .adapter import SCALER, VERSION, _split, encoded, identity
from .data import accuracy


def indices(data, membership):
    """Validation partitions only the original training file, in recorded order."""
    _split(membership)
    if membership["name"] == "archive":
        return np.flatnonzero(data["is_train"]), np.flatnonzero(~data["is_train"])
    digest = membership["sha256"]
    path = Path(os.environ["KIRBY_LSST_FOLDS"]) / (digest + ".json")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("LSST fold contents changed")
    return _partition(data, membership, json.loads(payload))


def validation_membership(data, folder, number, train_ids, validation_ids):
    """Pin an externally supplied split. Do not sample, shuffle or pick a fold."""
    record = dict(fold=number, archive_sha256=data["digest"], train=list(train_ids),
                  heldout=list(validation_ids))
    membership = dict(name="validation", fold=number, sha256=identity(record))
    _split(membership)
    _partition(data, membership, record)
    path = Path(folder) / (membership["sha256"] + ".json")
    payload = encoded(record).encode()
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError("LSST fold contents changed")
    return membership


def _partition(data, membership, record):
    if (not isinstance(record, dict) or record.keys() != {"fold", "archive_sha256", "train", "heldout"}
            or record["archive_sha256"] != data["digest"]
            or type(record["fold"]) is not int or record["fold"] != membership["fold"]):
        raise ValueError("LSST fold identity mismatch")
    validation = membership["name"] == "validation"
    by_id = {name: i for i, name in enumerate(data["ids"]) if not validation or data["is_train"][i]}
    train, test = record["train"], record["heldout"]
    if (not isinstance(train, list) or not isinstance(test, list) or not train or not test
            or len(train) + len(test) != len(by_id) or not all(isinstance(k, str) for k in train + test)
            or set(train + test) != set(by_id)):
        scope = "original training" if validation else "complete archive"
        raise ValueError(f"LSST fold must partition the ordered {scope} IDs")
    tr, te = (np.asarray([by_id[i] for i in ids]) for ids in (train, test))
    if np.intersect1d(data["groups"][tr], data["groups"][te]).size:
        raise ValueError("LSST group overlap")
    return tr, te


def prepare(train, test, rule):
    if rule == "raw_float64":
        return train, test, {}
    train, test = train.astype(np.float32), test.astype(np.float32)
    if rule == "raw_float32":
        return train, test, {}
    if rule != "train_mean_sd":
        raise ValueError("Unknown LSST preprocessing")
    from kirby.find_best_hybrid import fit_fold_preprocessing, transform_fold_views

    fitted, key = fit_fold_preprocessing({"raw": train}, dataset_name="lsst")
    meta = dict(identity=key, mean=fitted["raw"].mean_.tolist(), sd=fitted["raw"].scale_.tolist())
    return (transform_fold_views({"raw": train}, fitted)["raw"],
            transform_fold_views({"raw": test}, fitted)["raw"], meta)


def _bytes(a):
    return (a.data.nbytes + a.indices.nbytes + a.indptr.nbytes if sparse.issparse(a)
            else a.nbytes)


def _dense(a, b, evidence):
    """Retain both sizes even if the conversion cannot be made in this job."""
    if not sparse.issparse(a):
        return a, b
    needed = sum(int(np.prod(m.shape)) * m.dtype.itemsize for m in (a, b))
    evidence["dense_bytes"] = needed
    if max(needed, evidence["estimated_float64_bytes"]) > evidence["max_feature_matrix_gb"] * 2**30:
        raise MemoryError(f"Dense LSST matrices require {needed} bytes")
    return a.toarray(), b.toarray()


def factory_id(digest, membership, view, task, preprocessing, seed, device):
    """Identify the same fitted input across classifiers and verification."""
    return identity([VERSION, digest, membership, view, task, preprocessing, seed, device])


class FoldView:
    """One factory per view. train_labels already follows train_idx order."""

    def __init__(self, data, spec):
        self.data = data
        self.spec = spec
        c = spec["configuration"]
        self.view = c["view"]
        self.rep_factories_id = factory_id(data["digest"], spec["comparison"]["membership"], self.view,
                                           spec["task"], spec["preprocessing"], c["view_seed"], c["device"])
        self.evidence = {}

    def __call__(self, train_idx, val_idx, train_labels):
        from kirby.find_best_hybrid import check_input_kind
        from . import views

        start = time.perf_counter()
        x = self.data["X"]
        preprocessing = self.spec["preprocessing"]
        train_idx, val_idx = map(np.asarray, (train_idx, val_idx))
        for idx in (train_idx, val_idx):
            if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
                    or idx.min() < 0 or idx.max() >= len(x) or len(np.unique(idx)) != len(idx)):
                raise ValueError("LSST needs distinct valid sample indices in each partition")
        if np.intersect1d(self.data["groups"][train_idx], self.data["groups"][val_idx]).size:
            raise ValueError("LSST training and held-out groups overlap")
        if (self.spec["comparison"]["membership"]["name"] == "validation"
                and not self.data["is_train"][np.r_[train_idx, val_idx]].all()):
            raise ValueError("LSST validation cannot use final test objects")
        if (self.spec["comparison"].get("checkpoint_exposure")
                and self.data["is_train"][val_idx].any()):
            raise ValueError("Held-out LSST samples may have entered checkpoint pretraining")
        a, b, scaling = prepare(x[train_idx], x[val_idx], preprocessing.removesuffix(SCALER))
        if len(train_labels) != len(a):
            raise ValueError("LSST training labels do not match the training curves")
        view = self.view
        source = views.source_view(view)
        vector = view["kind"] == "vector"
        c = self.spec["configuration"]
        self.evidence = dict(rep_factories_id=self.rep_factories_id, requested_view=view["name"],
                             view_seed=c["view_seed"], input_bytes=_bytes(a) + _bytes(b),
                             preprocessing=scaling, raw_train_shape=list(a.shape),
                             raw_test_shape=list(b.shape))
        width = views.estimated_width(view)
        count = len(train_idx) + len(val_idx)
        estimate = None if width is None else count * width * (1 if vector else 36) * 8
        self.evidence.update(expected_features=width, prefit_float64_bytes=estimate)
        if vector or source.get("learned_grid"):
            from experiments.dataset_policy import transformation_settings
            limits = transformation_settings("lsst_tabular", data=self.data)
            self.evidence.update(limits)
            needed = estimate or 0
            if "sequence" in view:
                original = views.estimated_width(source)
                if original is None:
                    raise ValueError("Resolve LSST sequence dimensions before vector conversion")
                needed = max(needed, count * 36 * original * 8)
                if view["transformation"] == "tsfresh_selected":
                    full = views.estimated_width(dict(name="tsfresh_all", settings={}))
                    if full is not None:
                        needed = max(needed, count * original * (full // 6) * 8)
            self.evidence["largest_prefit_matrix_bytes"] = needed
            if needed > limits["max_feature_matrix_gb"] * 2**30:
                raise MemoryError(f"{view['name']} needs {width} features for {count} curves, "
                                  f"{needed} bytes as float64 before fitting")
        try:
            kwargs = {}
            if source.get("original_observations"):
                kwargs["ids"] = (self.data["ids"][train_idx], self.data["ids"][val_idx])
            a, b, names, meta = views.transform(view, a, train_labels, b, c["view_seed"],
                                                c["device"], **kwargs)
        finally:
            self.evidence["extraction_seconds"] = time.perf_counter() - start
        names = list(names)
        self.evidence.update(view=meta, sparse=bool(sparse.issparse(a)),
                             train_shape=list(a.shape), heldout_shape=list(b.shape),
                             matrix_bytes=_bytes(a) + _bytes(b), dtype=str(a.dtype),
                             estimated_float64_bytes=int(a.size + b.size) * 8 if not sparse.issparse(a)
                             else int(np.prod(a.shape) + np.prod(b.shape)) * 8)
        if width is not None and len(names) != width:
            raise ValueError(f"{view['name']} produced {len(names)} features, expected {width}")
        if vector and not sparse.issparse(a) and (
                self.evidence["estimated_float64_bytes"] > limits["max_feature_matrix_gb"] * 2**30):
            raise MemoryError(f"{view['name']} returned {len(names)} features for {count} curves, "
                              f"{self.evidence['estimated_float64_bytes']} bytes as float64")
        if (not names or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("Expected distinct nonempty LSST feature names")
        for matrix, size in ((a, len(train_idx)), (b, len(val_idx))):
            expected = (size, len(names)) if vector else (size, 36, len(names))
            if matrix.shape != expected:
                raise ValueError(f"{view['name']}: expected {expected}, received {matrix.shape}")
            check_input_kind("per_series", {view["name"]: matrix},
                             train_labels if matrix is a else np.zeros(size, dtype=int),
                             tabular_transformation=vector)
            values = matrix.data if sparse.issparse(matrix) else matrix
            if not np.isfinite(values).all():
                raise ValueError(f"{view['name']}: nonfinite features after preprocessing")
        self.evidence["feature_names"] = names
        if preprocessing.endswith(SCALER):
            from kirby.find_best_hybrid import _scale_and_fill_fold

            if not vector:
                raise ValueError("FeatureScaler expects LSST vectors")
            start = time.perf_counter()
            a, b = _dense(a, b, self.evidence)
            a, b, imputed = _scale_and_fill_fold(a, b)
            if (a.shape != (len(train_idx), len(names)) or b.shape != (len(val_idx), len(names))
                    or not np.isfinite(a).all() or not np.isfinite(b).all()):
                raise ValueError("KIRBy vector scaling changed LSST geometry or returned nonfinite values")
            self.evidence["vector_scaling"] = dict(
                method="FeatureScaler", imputed=bool(imputed), seconds=time.perf_counter() - start,
                matrix_bytes=_bytes(a) + _bytes(b), dtype=str(a.dtype))
        return a, b


def _predict(model, a, target, b, seed, device, labels):
    from . import models

    labels = np.asarray(labels)
    order = labels.argsort()
    if model.get("archive_labels"):
        y = labels[target]
    elif model.get("lexicographic"):
        y = order.argsort()[target]
    else:
        y = target
    pred, info = models.predict(model, a, y, b, seed, device)
    pred = np.asarray(pred)
    if pred.shape != (b.shape[0],) or not np.isin(pred, np.unique(y)).all():
        raise ValueError("Expected one prediction from the training classes per held-out curve")
    if model.get("archive_labels"):
        lookup = {s: i for i, s in enumerate(labels)}
        pred = np.asarray([lookup[p] for p in pred])
    else:
        if pred.dtype.kind not in "iu":
            raise ValueError("Expected integer class predictions")
        if model.get("lexicographic"):
            pred = order[pred]
    return pred, info


def evaluate(data, spec, evidence):
    from sklearn.metrics import balanced_accuracy_score

    tr, te = indices(data, spec["comparison"]["membership"])
    c = spec["configuration"]
    model = c["model"]
    y = data["y"]
    evidence.update(train_ids=data["ids"][tr].tolist(), heldout_ids=data["ids"][te].tolist(),
                    classes=list(data["labels"]))
    factory = FoldView(data, spec)
    try:
        a, b = factory(tr, te, y[tr])
    finally:
        evidence.update(factory.evidence)
    if not model.get("accept_sparse") or "augmentation" in c:
        a, b = _dense(a, b, evidence)
    if "augmentation" in c:
        from . import augment

        a, b = augment.apply(data, spec, tr, te, a, b, evidence)
    started = time.perf_counter()
    try:
        pred, details = _predict(model, a, y[tr], b, spec["seed"], c["device"], data["labels"])
    finally:
        evidence["model_seconds"] = time.perf_counter() - started
    score = accuracy(y[te], pred)
    evidence.update(model=details, prediction=pred.tolist(), target=y[te].tolist(),
                    predicted_counts=np.bincount(pred, minlength=len(data["labels"])).tolist(),
                    constant_prediction=bool(np.unique(pred).size == 1),
                    correct=int((pred == y[te]).sum()), accuracy=score,
                    balanced_accuracy=float(balanced_accuracy_score(y[te], pred)))
    return score
