"""Pair one full LSST view with its KIRBy augmentation on the same samples."""
import math
import time
from types import SimpleNamespace

import numpy as np

from . import adapter, views


def _positive(n):
    return type(n) is int and n > 0


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _check(rule, kind):
    if not isinstance(rule, dict):
        raise ValueError("Supply an LSST augmentation method")
    fields = {"method", "validation_split"}
    if not _number(rule.get("validation_split")) or not 0 < rule["validation_split"] < 1:
        raise ValueError("Supply the internal validation fraction")
    method = rule.get("method")
    if method == "all":
        fields.add("augmentation_budget")
        if not _positive(rule.get("augmentation_budget")):
            raise ValueError("Supply an augmentation budget per set")
    elif method in ("capped", "uncapped"):
        if kind == "grid":
            raise ValueError("KIRBy capped and uncapped augmentation require vector features")
        fields.update(("candidate_ranking", "max_candidates", "margin", "fraction"))
        fraction = rule.get("fraction")
        if (rule.get("candidate_ranking") not in ("residual_correlation", "rf_importance")
                or not _positive(rule.get("max_candidates"))
                or not _number(rule.get("margin")) or rule["margin"] < 0
                or fraction is not None and (not _number(fraction) or not 0 <= fraction <= 1
                                            or rule["margin"] != 0)):
            raise ValueError("Check the C21 admission settings")
        if method == "capped":
            fields.add("budget")
            if not _positive(rule.get("budget")):
                raise ValueError("Supply the capped budget")
    if method not in ("all", "uncapped", "capped") or set(rule) != fields:
        raise ValueError("Check the LSST augmentation method and settings")


def _date_fields(view):
    if view["kind"] == "grid" and view.get("original_observations"):
        from .observations import BANDS, _names

        if view.get("visit_embedding"):
            return ["mjd", "epoch_valid"]
        common = {"mjd", "epoch_valid"} | {f"{b}_{field}" for b in BANDS for field in ("visits", "observed")}
        # A GP residual and a Bazin residual have different meanings even
        # where the short field names are identical.
        return [f if f in common else view["name"] + "__" + f for f in _names(view["settings"])]
    return []


def _offer(base, donors, rule):
    """Dates, masks and visit counts shared by two inputs enter only once."""
    seen = set(_date_fields(base))
    histories = set()
    names = set()
    for v in [base, *(d["view"] for d in donors)]:
        source = views.source_view(v)
        if v["name"] in names:
            raise ValueError("Repeated LSST input in an augmentation test")
        names.add(v["name"])
        if views.coordinates(v) != views.coordinates(base):
            raise ValueError("A sequence needs the same positions for every LSST feature")
        if not source.get("original_observations"):
            histories.add("boundary")
        elif "history" in source["settings"]:
            histories.add(source["settings"]["history"])
    if len(histories) > 1:
        raise ValueError("Match the LSST visit histories")
    for d in donors:
        v = d["view"]
        if v["name"] in ("plasticc_context", "plasticc_context_specz"):
            for other in [base, *(a["view"] for a in donors if a is not d)]:
                if views.source_view(other)["settings"].get("family") in (
                        "context", "context_specz", "distance_scaled", "avocado"):
                    raise ValueError("This LSST input already uses host information")
        fields = _date_fields(v)
        d["shared"] = [i for i, f in enumerate(fields) if f in seen]
        seen.update(fields)
        width = views.estimated_width(v)
        if width is not None and width <= len(d["shared"]):
            raise ValueError("No additional LSST features")
        if v["kind"] == "grid" and (width is None or width - len(d["shared"]) > rule["augmentation_budget"]):
            raise ValueError("Use complete trajectories. Vector FeatureScaler cannot rank a sequence subset")


def pairs(task, options, requests, standalone):
    _, index = adapter.catalogue()
    kind = adapter.KINDS[task]
    by_base = {}
    for number, test in enumerate(requests):
        if not isinstance(test, dict) or set(test) != {"base", "donors", "model_ids", "admission"}:
            raise ValueError("Supply a base, donors, model IDs and admission settings")
        if test["base"] not in options["views"]:
            raise ValueError("An LSST augmentation test needs the exact starting view")
        rule = test["admission"]
        _check(rule, kind)
        donors = [dict(request=req, view=adapter._resolve(views, index, req, kind, model=False))
                  for req in adapter._sequence(test, "donors")]
        base = adapter._resolve(views, index, test["base"], kind, model=False)
        _offer(base, donors, rule)
        for mid in adapter._sequence(test, "model_ids"):
            key = (adapter.encoded(test["base"]), mid, number)
            by_base[key] = dict(admission=rule, donors=donors)
    used = set()
    for spec in standalone:
        yield spec
        c = spec["configuration"]
        base = dict(id=c["view_id"], inputs=c["view_inputs"], seed=c["view_seed"])
        for key, extra in by_base.items():
            if key[:2] != (adapter.encoded(base), c["model_id"]):
                continue
            model = c["model"]
            if model.get("source_only") or model.get("raw_only"):
                raise ValueError("A raw source comparison cannot accept augmented inputs")
            if extra["admission"]["method"] != "all" and model["family"] not in ("kirby", "benchmark_vector"):
                raise ValueError("C21 needs a compatible vector estimator for internal validation")
            width = views.estimated_width(c["view"])
            for d in extra["donors"]:
                issue = adapter.incompatible(model, d["view"], spec["split"], spec["preprocessing"])
                if issue:
                    raise ValueError(issue)
                size = views.estimated_width(d["view"])
                width = width + size - len(d["shared"]) if None not in (size, width) else None
            if model["name"] == "SVP-T" and (width is None or width * 6 > model["settings"]["centers"]):
                raise ValueError("SVP-T needs enough centers for the augmented input")
            used.add(key)
            yield specification(spec, extra)
    if used != by_base.keys():
        raise ValueError("An LSST augmentation test has no matching model and view")


def specification(spec, extra):
    """Format an independently requested comparison with its starting fit."""
    additions = [d["view"] for d in extra["donors"]]
    exposure = spec["comparison"]["checkpoint_exposure"] or any(map(views.has_archive_exposure, additions))
    original = spec["comparison"]["additional_observations"] or any(
        views.source_view(v).get("original_observations") for v in additions)
    comparison = dict(spec["comparison"], unaugmented_sha256=adapter.identity(spec),
                      checkpoint_exposure=exposure, additional_observations=original,
                      augmentation="kirby_c21_admission_1")
    return dict(spec, configuration=dict(spec["configuration"], augmentation=extra), comparison=comparison,
                source="PLAsTiCC on UEA LSST objects" if original else spec["source"])


def donor_spec(spec, donor):
    c = spec["configuration"]
    req, view = donor["request"], donor["view"]
    comparison = dict(spec["comparison"], input_coordinates=list(views.coordinates(views.source_view(view))),
                      checkpoint_exposure=views.has_archive_exposure(view))
    return dict(spec, comparison=comparison, view=view["name"],
                configuration=dict(c, view=view, view_id=req["id"], view_inputs=req["inputs"],
                                   view_seed=req["seed"]))


def _extract(data, spec, train, test):
    from .fold import FoldView, _dense

    factory = FoldView(data, spec)
    a, b = factory(train, test, data["y"][train])
    a, b = _dense(a, b, factory.evidence)
    return a, b, factory.evidence


def _matrices(data, spec, train, test, a, b, base):
    # Recheck all common measurements before omitting duplicate date fields.
    common = {f: (a[..., i], b[..., i]) for i, f in enumerate(_date_fields(spec["configuration"]["view"]))}
    offered, heldout, records = {}, {}, {}
    for d in spec["configuration"]["augmentation"]["donors"]:
        v = d["view"]
        k = v["name"]
        x, z, record = _extract(data, donor_spec(spec, d), train, test)
        if x.shape[:-1] != a.shape[:-1] or z.shape[:-1] != b.shape[:-1]:
            raise ValueError("Mismatched LSST augmentation samples or positions")
        if v["kind"] == "grid" and v.get("original_observations"):
            if record["view"]["epoch_sha256"] != base["view"]["epoch_sha256"]:
                raise ValueError("The LSST augmentation dates changed")
            for i, f in enumerate(_date_fields(v)):
                pair = x[..., i], z[..., i]
                if i in d["shared"] and any(not np.array_equal(u, w) for u, w in zip(pair, common[f])):
                    raise ValueError(f"Conflicting shared measurement {f}")
                common[f] = pair
        kept = [i for i in range(x.shape[-1]) if i not in d["shared"]]
        offered[k], heldout[k] = x[..., kept], z[..., kept]
        records[k] = dict(input=record, offered=kept)
    return offered, heldout, records


def internal(data, train, rule, kind):
    from kirby.hybrid import internal_holdout_split

    groups, labels = data["groups"][train], data["y"][train]
    fit, valid = internal_holdout_split(len(train), labels, groups=groups,
                                        validation_split=rule["validation_split"],
                                        input_kind="per_series" if kind == "grid" else "vector")
    if (not len(fit) or not len(valid) or np.intersect1d(groups[fit], groups[valid]).size
            or not np.array_equal(np.sort(np.r_[fit, valid]), np.arange(len(train)))):
        raise ValueError("Invalid internal LSST augmentation split")
    return fit, valid


def apply(data, spec, train, test, a, b, base):
    """Ask the Papers C21 rule which features to admit, without a hybrid search."""
    from experiments.papers.c21_hybrid import _admit
    from kirby.hybrid import apply_augmentation_selection
    from sklearn.metrics import accuracy_score
    from .model_predict import _device, _vector_estimator

    started = time.perf_counter()
    c = spec["configuration"]
    rule = c["augmentation"]["admission"]
    method = rule["method"]
    fit, valid = internal(data, train, rule, c["view"]["kind"])
    x, z, records = _matrices(data, spec, train, test, a, b, base)
    whole = method == "all" and all(v.shape[-1] <= rule["augmentation_budget"] for v in x.values())
    if method == "capped" and rule["budget"] < a.shape[-1]:
        raise ValueError("A capped test must fit the complete starting view")
    if whole:
        # The complete-set rule never computes importances.
        starting, inputs, order = a, x, train
    else:
        # Refit every learned transformation using only the internal training samples.
        left, right = train[fit], train[valid]
        m, n, inner = _extract(data, spec, left, right)
        u, v, info = _matrices(data, spec, left, right, m, n, inner)
        if (inner["feature_names"] != base["feature_names"] or any(
                r["input"]["feature_names"] != records[k]["input"]["feature_names"]
                for k, r in info.items())):
            raise ValueError("Features changed between the internal and final LSST fits")
        starting = np.concatenate([m, n])
        inputs = {k: np.concatenate([u[k], v[k]]) for k in u}
        order = np.r_[left, right]
        fit, valid = np.arange(len(left)), np.arange(len(left), len(order))
    bp = SimpleNamespace(task_type="classification", lower_is_better=False, budget=rule.get("budget"),
                         augmentation_fraction=rule.get("fraction"), augmentation_margin=rule.get("margin"))

    def factory():
        return _vector_estimator(c["model"], spec["seed"], c["device"], len(fit))

    with _device(c["device"]):
        chosen, removed = _admit(method, rule, bp, starting, inputs, data["y"][order],
                                 data["groups"][order], fit, valid, factory, accuracy_score)
    if set(chosen) - x.keys() or removed and method != "capped":
        raise ValueError("Unexpected LSST augmentation selection")
    selected = {k: np.asarray(item["selected_indices"], dtype=int).tolist() for k, item in chosen.items()}
    names = [name for i, name in enumerate(base["feature_names"]) if i not in removed]
    for k, indices in selected.items():
        names.extend(records[k]["input"]["feature_names"][records[k]["offered"][i]] for i in indices)
    if len(names) != len(set(names)):
        raise ValueError("Repeated LSST feature after augmentation")
    if c["view"]["kind"] == "vector" and (
            len(names) * len(data["y"]) * 8 > base["max_feature_matrix_gb"] * 2**30):
        raise MemoryError("The augmented LSST vectors exceed the configured feature matrix limit")

    def build(original, donors):
        extra = apply_augmentation_selection(donors, chosen)
        if extra is None:
            if removed:
                raise ValueError("Removed LSST features without admitting an addition")
            return original
        expected = np.concatenate([donors[k][..., idx] for k, idx in selected.items()], axis=-1)
        if not np.array_equal(expected.astype(np.float32), extra):
            raise ValueError("KIRBy clipped or reordered LSST augmentation features")
        result = np.concatenate([np.delete(original, removed, axis=-1) if removed else original, extra], axis=-1)
        if result.shape[-1] != len(names) or not np.isfinite(result).all():
            raise ValueError("Invalid LSST augmented input")
        return result

    a, b = build(a, x), build(b, z)
    base["augmentation"] = dict(method=method, donors=records, selected=selected, removed=removed,
                                selection_order=list(selected), feature_names=names, whole_sets=whole,
                                train_shape=list(a.shape), heldout_shape=list(b.shape),
                                matrix_bytes=a.nbytes + b.nbytes, dtype=str(a.dtype),
                                fit_ids=data["ids"][order[fit]].tolist(),
                                validation_ids=data["ids"][order[valid]].tolist(),
                                seconds=time.perf_counter() - started)
    return a, b
