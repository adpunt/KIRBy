"""Build exactly one RoBo6 view, preserving the supplied sample and feature order."""
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

import numpy as np

from . import robo6_sweep as sweep
from .robo6_models import identity


def indices(data, member):
    """Use the release or the exact ordered sample IDs supplied for a KIRBy fold."""
    sweep._split(member)
    if member["name"] == "release":
        return data.train, data.test
    digest = member["sha256"]
    payload = (Path(os.environ["KIRBY_ROBO6_FOLDS"]) / (digest + ".json")).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("RoBo6 fold contents changed")
    record = json.loads(payload)
    if (not isinstance(record, dict)
            or record.keys() != {"fold", "release_sha256", "train", "heldout"}
            or record["release_sha256"] != data.digest
            or type(record["fold"]) is not int or record["fold"] != member["fold"]):
        raise ValueError("RoBo6 fold identity mismatch")
    allowed = data.train if member["name"] == "validation" else np.arange(len(data.ids))
    lookup = {data.ids[i]: i for i in allowed}
    a, b = record["train"], record["heldout"]
    if (not all(isinstance(ids, list) and ids and all(isinstance(i, str) for i in ids)
                for ids in (a, b)) or len(a) + len(b) != len(allowed)
            or set(a + b) != set(lookup)):
        raise ValueError("RoBo6 fold must partition every sample ID exactly once")
    train, heldout = (np.asarray([lookup[i] for i in ids]) for ids in (a, b))
    if np.intersect1d(data.groups[train], data.groups[heldout]).size:
        raise ValueError("RoBo6 fold has overlapping tracks")
    return train, heldout


def _finite(train, heldout, names, notes):
    """Use training medians for undefined statistics and record every affected feature."""
    a, b = np.isfinite(train), np.isfinite(heldout)
    if a.all() and b.all():
        return train, heldout, names
    notes["undefined"] = {
        label: {names[i]: int(count) for i, count in enumerate((~mask).sum(0)) if count}
        for label, mask in (("train", a), ("heldout", b))}
    keep = a.any(0)
    notes["all_missing_in_training"] = [name for name, yes in zip(names, keep) if not yes]
    if not keep.any():
        raise ValueError("No finite features in the training split")
    train, heldout = train[:, keep], heldout[:, keep]
    names = [name for name, yes in zip(names, keep) if yes]
    train[~a[:, keep]] = np.nan
    median = np.nanmedian(train, axis=0)
    for matrix in (train, heldout):
        missing, feature = np.where(~np.isfinite(matrix))
        matrix[missing, feature] = median[feature]
    return train, heldout, names


def _pca(a, b, names, notes):
    """Fit at most 42 components and record when the training rank is smaller."""
    from sklearn.decomposition import PCA

    rank = int(np.linalg.matrix_rank(a - a.mean(0)))
    n = min(42, rank)
    notes.update(requested_components=42, training_rank=rank, components=n,
                 before_pca=names)
    if n == 0:
        raise ValueError("Training features have zero rank")
    transform = PCA(n_components=n, svd_solver="full").fit(a)
    notes["components_sha256"] = hashlib.sha256(transform.components_.tobytes()).hexdigest()
    notes["center_sha256"] = hashlib.sha256(transform.mean_.tobytes()).hexdigest()
    return transform.transform(a), transform.transform(b), [f"PC{i+1}" for i in range(n)]


def _tsfresh(values, train, heldout, labels, factory, method, notes):
    """Extract named features without aeon's independent imputation on held-out samples."""
    import pandas as pd
    from tsfresh import extract_features
    from tsfresh.feature_extraction.settings import ComprehensiveFCParameters
    from tsfresh.transformers.feature_selector import FeatureSelector
    from kirby.timeseries.transform_base import rows_per_chunk

    cfg = factory.transformation.settings()
    if cfg["tsfresh_parameters"] != "comprehensive":
        raise ValueError("RoBo6 needs comprehensive tsfresh")
    notes["transformation_settings"] = cfg
    notes["imputation"] = "training median"
    notes["backend"] = "tsfresh.extract_features"
    _, steps, width = values.shape
    chunk = rows_per_chunk(width, steps, kind=cfg["transformation"])
    names = None

    def extract(indices):
        nonlocal names
        parts = []
        for start in range(0, len(indices), chunk):
            x = values[indices[start:start + chunk]]
            # A unique case index preserves duplicate track parts and the requested order.
            frame = pd.DataFrame(x.reshape(-1, width).astype(np.float64),
                                 columns=[f"dim_{i}" for i in range(width)])
            frame["sample"] = np.repeat(np.arange(len(x)), steps)
            frame["step"] = np.tile(np.arange(steps), len(x))
            features = extract_features(frame, column_id="sample", column_sort="step",
                                        default_fc_parameters=ComprehensiveFCParameters(),
                                        n_jobs=0, impute_function=None, disable_progressbar=True)
            if (not features.index.is_unique or set(features.index) != set(range(len(x)))
                    or not features.columns.is_unique):
                raise ValueError("tsfresh returned misaligned sample IDs or features")
            if names is None:
                names = list(features.columns)
            if set(names) != set(features.columns):
                raise ValueError("tsfresh changed feature definitions across samples")
            parts.append(features.loc[np.arange(len(x)), names].to_numpy(np.float64))
        return np.concatenate(parts)

    a, b = extract(train), extract(heldout)
    notes["extracted_features"] = len(names)
    if len(names) != factory.notes["n_features_expected"]:
        raise ValueError("Comprehensive tsfresh count differs from the KIRBy size check")
    a, b, names = _finite(a, b, names, notes)
    if method != "tsfresh_all":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            selection = FeatureSelector(ml_task="classification", n_jobs=0).fit(a, labels)
        selected = [int(i) for i in selection.relevant_features]
        notes.update(selected_features=len(selected), selector="tsfresh.FeatureSelector")
        if not selected:
            raise ValueError("tsfresh selected no training features")
        a, b, names = a[:, selected], b[:, selected], [names[i] for i in selected]
    if method == sweep.PCA:
        a, b, names = _pca(a, b, names, notes)
    return a, b, names


def vectors(view, train, heldout, labels, method, limit, notes):
    from kirby.timeseries.transform_per_series import per_series_view_factories

    kind = "tsfresh_selected" if method == sweep.PCA else method
    factories = per_series_view_factories(
        view.values, transformations=[kind], task_type="classification", n_jobs=1,
        max_feature_matrix_gb=limit, feature_names=view.names,
        prepare=lambda x, train_idx, val_idx: x)
    if list(factories) != [kind]:
        raise ValueError(f"RoBo6 transformation {kind} missing")
    factory = factories[kind]
    notes["transformation_settings"] = factory.transformation.settings()
    notes.update(transformation=method, attempted_samples=len(train) + len(heldout))
    if kind == "tsf_set":
        notes["statistics"] = ["mean", "standard deviation", "slope"]
    try:
        factory.check_size(len(train) + len(heldout), view=view.values[train[:2]])
        if kind.startswith("tsfresh"):
            a, b, names = _tsfresh(view.values, train, heldout, labels, factory, method, notes)
        else:
            a, b = factory(train, heldout, labels)
            a, b, names = _finite(a, b, factory.feature_names(a.shape[1]), notes)
    finally:
        notes.update(factory.notes)
    return np.asarray(a, np.float32), np.asarray(b, np.float32), names


def _feature_units(view, method, names):
    """Keep the units in output order, including after dropping missing statistics."""
    if method is None:
        return list(view.units)
    if method == "tsf_set":
        source = dict(zip(view.names, view.units))
        units = []
        for name in names:
            channel, statistic, _ = name.rsplit("__", 2)
            unit = source[channel]
            units.append(f"{unit} per grid step" if statistic == "slope" else unit)
        return units
    # These transforms mix channels or statistics with different dimensions.
    return [f"physical unit unspecified for {method}"] * len(names)


class FoldView:
    """One input, one transformation and one split. Labels already follow train_idx."""

    def __init__(self, data, spec):
        self.data = data
        self.spec = spec
        self.evidence = {}
        self.masks = (None, None)
        self.downstream = None
        self.heldout = None
        self.support = {}
        cfg = spec["configuration"]
        self.rep_factories_id = identity([spec["comparison"], data.digest, cfg["view"], cfg.get("augmentation"),
                                          spec["preprocessing"], cfg["device"], spec["seed"]])

    def __call__(self, train_idx, val_idx, train_labels):
        start = time.perf_counter()
        self.evidence = dict(rep_factories_id=self.rep_factories_id, view=self.spec["view"],
                             split=self.spec["comparison"]["membership"],
                             cached_read_seconds=None)
        self.masks = (None, None)
        self.downstream = None
        self.heldout = None
        try:
            result = self._build(train_idx, val_idx, train_labels)
            if "augmentation" in self.spec["configuration"]:
                from .robo6_pairs import paired
                return paired(self, result, np.asarray(train_idx), np.asarray(val_idx),
                              np.asarray(train_labels))
            return result
        except Exception as exc:
            self.evidence["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.evidence["extraction_seconds"] = time.perf_counter() - start

    def _build(self, train_idx, val_idx, train_labels):
        from kirby.find_best_hybrid import check_input_kind
        from . import robo6_views as views

        data, spec, notes = self.data, self.spec, self.evidence
        train, test = map(np.asarray, (train_idx, val_idx))
        labels = np.asarray(train_labels)
        if (any(i.dtype.kind not in "iu" or i.ndim != 1 or not len(i) for i in (train, test))
                or labels.shape != train.shape
                or not np.array_equal(np.sort(np.concatenate((train, test))), np.arange(len(data.y)))
                or np.intersect1d(data.groups[train], data.groups[test]).size):
            raise ValueError("Expected aligned labels and a complete partition of RoBo6 tracks")
        config = spec["configuration"]
        view = config["view"]
        source_name = view.get("source_name", view["name"])
        method = view["transformation"]
        kwargs = dict(preprocessing=spec["preprocessing"], settings=view["settings"], train=train)
        notes.update(coordinates=view["coordinates"], track_fields=sweep.track_fields(config))
        downstream = train
        if view["embedding"]:
            from .robo6_embeddings import make_embedding
            # The encoder sees only this fold's supplied training labels.
            from dataclasses import replace
            y = np.full_like(data.y, -1)
            y[train] = labels
            built, downstream = make_embedding(
                source_name, replace(data, y=y), **kwargs, test=test, seed=spec["seed"],
                device=config["device"])
        else:
            built = views.make_view(source_name, data.x, data.period,
                                    sample_ids=data.ids, evidence=notes, groups=data.groups,
                                    parts=data.parts, train_labels=labels, **kwargs)
        self.support = built.support or {}
        self.downstream = downstream
        self.heldout = test.copy()
        if (len(built.values) != len(data.y) or not np.isin(downstream, train).all()
                or built.details.get("sample_order_sha256") != identity(data.ids.tolist())):
            raise ValueError("RoBo6 view changed sample membership")
        notes.update(definition=built.details, input_names=list(built.names),
                     input_units=list(built.units), shape_before_transformation=list(built.values.shape))
        vector = spec["comparison"]["tabular_transformation"]
        if vector:
            from experiments.dataset_policy import transformation_settings
            meta = dict(reps={source_name: built.values}, labels=labels, groups=data.groups,
                        period=data.period, input_kind="per_series")
            limits = transformation_settings(spec["task"], data=meta)
            notes.update(limits)
        if method is not None:
            a, b, names = vectors(built, downstream, test, labels[np.isin(train, downstream)], method,
                                  limits["max_feature_matrix_gb"], notes)
        else:
            a, b, names = built.values[downstream], built.values[test], list(built.names)
            if built.observed is not None:
                if built.observed.shape != built.values.shape[:2]:
                    raise ValueError("Misaligned observation mask")
                self.masks = built.observed[downstream], built.observed[test]
                notes["samples_without_observations"] = int((~built.observed.any(1)).sum())
                notes["samples_with_trailing_padding"] = int((~built.observed[:, -1]).sum())
        if (not names or len(set(names)) != len(names)
                or not all(isinstance(n, str) and n for n in names)):
            raise ValueError("Expected distinct nonempty RoBo6 feature names")
        for x, count in ((a, len(downstream)), (b, len(test))):
            expected = (count, len(names)) if vector else (count, view["steps"], len(names))
            if x.shape != expected or not np.isfinite(x).all():
                raise ValueError(f"{spec['view']} expected finite values of shape {expected}")
            check_input_kind("per_series", {spec["view"]: x}, labels, tabular_transformation=vector)
        units = _feature_units(built, method, names)
        if len(units) != len(names) or not all(isinstance(v, str) and v for v in units):
            raise ValueError("Missing RoBo6 feature units")
        if method is not None:
            names = [spec["view"] + "." + name for name in names]
        notes.update(train_shape=list(a.shape), heldout_shape=list(b.shape),
                     feature_names=names, feature_units=units, features=len(names),
                     matrix_bytes=a.nbytes + b.nbytes, dtype=str(a.dtype))
        return a, b
