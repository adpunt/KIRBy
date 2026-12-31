"""Read one completed LSST measurement and check it against the archive and ledger."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments.papers import ledger, model_sweep
from . import adapter, data, fold, inventory


def _read(path):
    return json.loads(path.read_text())


def _checked_view(values, spec, details, train, test):
    from . import views

    c = spec["configuration"]
    factory = fold.FoldView(values, spec)
    names = details["feature_names"]
    view = c["view"]
    source = views.source_view(view)
    meta = details["view"]
    if meta.get("coordinates") != list(views.coordinates(view)):
        raise ValueError("LSST evidence changed the output coordinates")
    if "sequence" in view:
        if (meta.get("source_view") != source["name"]
                or meta.get("transformation") != view["transformation"]
                or meta.get("sequence", {}).get("features") != len(meta.get("source_features", []))):
            raise ValueError("LSST vector lost the source sequence")
        meta = meta["sequence"]
    if meta.get("coordinates") != spec["comparison"]["input_coordinates"]:
        raise ValueError("LSST evidence changed the source coordinates")
    if source.get("original_observations"):
        cfg = source["settings"]
        if (meta.get("history") != cfg.get("history") or meta.get("epochs") != cfg.get("epochs")
                or meta.get("mapping_sha256") != cfg["mapping_sha256"]
                or meta.get("data_sha256") != cfg.get("lightcurves_sha256", cfg.get("metadata_sha256"))
                or meta.get("object_ids_used_as_features") is not False
                or cfg.get("family") in ("distance_scaled", "avocado")
                and meta.get("metadata_sha256") != cfg["metadata_sha256"]
                or source["kind"] == "grid" and len(meta.get("epoch_sha256", "")) != 64):
            raise ValueError("PLAsTiCC evidence changed the measurements, dates or object mapping")
    shape = [len(names)] if c["view"]["kind"] == "vector" else [36, len(names)]
    if (details["requested_view"] != spec["view"] or details["view_seed"] != c["view_seed"]
            or details["rep_factories_id"] != factory.rep_factories_id
            or details["view"]["features"] != len(names) or not names
            or not all(isinstance(name, str) and name.startswith(spec["view"] + "__") for name in names)
            or len(names) != len(set(names))
            or details["train_shape"] != [len(train), *shape]
            or details["heldout_shape"] != [len(test), *shape]):
        raise ValueError("LSST evidence disagrees with the requested view")
    post = details.get("vector_scaling", {})
    if ((post.get("method") == "FeatureScaler") != spec["preprocessing"].endswith(adapter.SCALER)
            or (post and (not math.isfinite(post["seconds"]) or post["seconds"] < 0))):
        raise ValueError("LSST vector scaling disagrees with the planned preprocessing")


def _checked_augmentation(values, spec, details, train, test):
    from . import augment

    c = spec["configuration"]
    request, measured = c["augmentation"], details["augmentation"]
    rule = request["admission"]
    fit, valid = augment.internal(values, train, rule, c["view"]["kind"])
    if (measured["method"] != rule["method"] or not math.isfinite(measured["seconds"])
            or measured["seconds"] < 0 or measured["fit_ids"] != values["ids"][train[fit]].tolist()
            or measured["validation_ids"] != values["ids"][train[valid]].tolist()):
        raise ValueError("Changed internal LSST augmentation split or method")
    offers = {}
    for d in request["donors"]:
        name = d["view"]["name"]
        record = measured["donors"][name]
        _checked_view(values, augment.donor_spec(spec, d), record["input"], train, test)
        if (spec["task"] == "lsst" and record["input"]["view"].get("epoch_sha256")
                != details["view"].get("epoch_sha256")):
            raise ValueError("Changed LSST augmentation dates")
        names = record["input"]["feature_names"]
        if record["offered"] != [i for i in range(len(names)) if i not in d["shared"]]:
            raise ValueError("Changed LSST augmentation offer")
        offers[name] = [names[i] for i in record["offered"]]
    selected, order, removed = measured["selected"], measured["selection_order"], measured["removed"]
    if (measured["donors"].keys() != offers.keys() or not selected.keys() <= offers.keys()
            or set(order) != selected.keys() or len(order) != len(selected)
            or removed and rule["method"] != "capped"):
        raise ValueError("Unexpected LSST augmentation sources or replacements")
    original = details["feature_names"]
    if len(set(removed)) != len(removed) or any(type(i) is not int or not 0 <= i < len(original) for i in removed):
        raise ValueError("Unexpected starting features removed")
    names = [name for i, name in enumerate(original) if i not in removed]
    for k in order:
        indices = selected[k]
        if (any(type(i) is not int or not 0 <= i < len(offers[k]) for i in indices)
                or len(indices) != len(set(indices))):
            raise ValueError("Invalid LSST augmentation indices")
        names.extend(offers[k][i] for i in indices)
    whole = False
    if rule["method"] == "all":
        budget = rule["augmentation_budget"]
        whole = all(len(v) <= budget for v in offers.values())
        for k, v in offers.items():
            if (len(selected.get(k, [])) != min(budget, len(v))
                    or len(v) <= budget and selected[k] != list(range(len(v)))):
                raise ValueError("Incorrect LSST augmentation budget or order")
    elif sum(map(len, selected.values())) > rule["max_candidates"]:
        raise ValueError("Too many LSST augmentation features")
    if rule["method"] == "capped" and len(names) > rule["budget"]:
        raise ValueError("Exceeded LSST capped budget")
    if (measured["whole_sets"] != whole or measured["feature_names"] != names
            or measured["matrix_bytes"] <= 0 or any(
                measured[key] != details[key][:-1] + [len(names)] for key in ("train_shape", "heldout_shape"))):
        raise ValueError("Changed LSST augmentation features or shape")


def _checked_details(values, spec, details, score):
    from sklearn.metrics import balanced_accuracy_score

    train, test = fold.indices(values, spec["comparison"]["membership"])
    if (details["train_ids"] != values["ids"][train].tolist()
            or details["heldout_ids"] != values["ids"][test].tolist()
            or details["classes"] != list(values["labels"])
            or details["target"] != values["y"][test].tolist()):
        raise ValueError("LSST evidence disagrees with the ordered source IDs or labels")
    _checked_view(values, spec, details, train, test)
    if ("augmentation" in details) != ("augmentation" in spec["configuration"]):
        raise ValueError("Unmatched LSST augmentation evidence")
    if "augmentation" in details:
        _checked_augmentation(values, spec, details, train, test)
    prediction = np.asarray(details["prediction"])
    target = values["y"][test]
    accuracy = data.accuracy(target, prediction)
    if (not np.isin(prediction, values["y"][train]).all()
            or accuracy != details["accuracy"] or accuracy != score
            or details["correct"] != int((target == prediction).sum())
            or details["predicted_counts"] != np.bincount(prediction, minlength=len(data.LABELS)).tolist()
            or details["constant_prediction"] != bool(np.unique(prediction).size == 1)
            or details["balanced_accuracy"] != float(balanced_accuracy_score(target, prediction))):
        raise ValueError("LSST scores disagree with predictions")
    for seconds in (details["extraction_seconds"], details["model"]["fit_seconds"],
                    details["model"]["predict_seconds"]):
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid LSST timing")
    if details["matrix_bytes"] <= 0 or details["peak_rss_bytes"] <= 0:
        raise ValueError("Missing LSST memory measurement")


def published_attempt(path, result):
    """The atomic move out of the attempt is the publication point."""
    attempts = list((path.parent / "evidence" / path.stem).glob("*/attempt.json"))
    completed = [p for p in attempts if _read(p)["status"] == "ok"
                 and not p.with_name("result.json").exists()]
    if not path.is_file() or len(completed) != 1:
        raise ValueError(f"Expected one published LSST attempt, found {len(completed)}")
    attempt = _read(completed[0])
    for name in ("task", "unit", "spec", "seconds"):
        if adapter.encoded(attempt[name]) != adapter.encoded(result[name]):
            raise ValueError(f"LSST attempt differs in {name}")
    return completed[0].parent, len(attempts)


def _read_details(published):
    attempt = _read(published / "attempt.json")
    payload = (published / "details.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != attempt.get("details_sha256"):
        raise ValueError("LSST evidence missing its publication checksum or changed after publication")
    return json.loads(payload)


def checked_result(root, task, key):
    inventory.require_registration(task)
    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    step = current.stage_of(current.row(model_sweep.PREFIX + task), model_sweep.STEP)
    if step["units"][key]["status"] != "ok":
        raise ValueError(f"No completed LSST claim for {key}")
    path = model_sweep.result_file(root, task, key)
    result = _read(path)
    model_sweep.validate(result, task, key, settings)
    spec = result["spec"]
    adapter.validate(task, spec)
    published, count = published_attempt(path, result)
    details = _read_details(published)
    values = data.load(os.environ["KIRBY_LSST_DIR"])
    _checked_details(values, spec, details, result["heldout_score"])
    measured = details.get("augmentation", details)
    result_info = {}
    if "augmentation" in details:
        result_info["augmentation"] = dict(
            base_sha256=spec["comparison"]["unaugmented_sha256"], method=measured["method"],
            base_shape=details["train_shape"], removed=len(measured["removed"]), seconds=measured["seconds"],
            offered={k: len(d["offered"]) for k, d in measured["donors"].items()},
            admitted={k: len(measured["selected"].get(k, [])) for k in measured["donors"]})
    return dict(**result_info, task=task, unit=key, isolated=model_sweep.SMOKE in settings,
                model=spec["model"], view=spec["view"], split=spec["split"],
                result=str(path), evidence=str(published), attempts=count,
                correct=details["correct"], heldout=len(details["target"]),
                accuracy=details["accuracy"], balanced_accuracy=details["balanced_accuracy"],
                constant_prediction=details["constant_prediction"], train_shape=measured["train_shape"],
                heldout_shape=measured["heldout_shape"], seconds=result["seconds"],
                extraction_seconds=details["extraction_seconds"],
                vector_scaling=details.get("vector_scaling"),
                fit_seconds=details["model"]["fit_seconds"],
                predict_seconds=details["model"]["predict_seconds"],
                matrix_bytes=measured["matrix_bytes"], peak_rss_bytes=details["peak_rss_bytes"],
                cuda=details.get("cuda"))


def paired(before_root, after_root, task, before_unit, after_unit):
    """Use the isolated or production ledger and recheck both published attempts."""
    from .compare_predictions import counts

    before = checked_result(before_root, task, before_unit)
    after = checked_result(after_root, task, after_unit)
    left, right = [_read(Path(item["result"]))["spec"] for item in (before, after)]
    a, b = [_read_details(Path(item["evidence"])) for item in (before, after)]
    if ("augmentation" in before or "augmentation" not in after
            or after["augmentation"]["base_sha256"] != adapter.identity(left)
            or before["isolated"] != after["isolated"]
            or right["configuration"]["model"] != left["configuration"]["model"]
            or any(a[key] != b[key] for key in ("train_ids", "heldout_ids", "classes", "target",
                                               "feature_names", "rep_factories_id"))):
        raise ValueError("Unmatched LSST augmentation results")
    labels = np.asarray(a["target"])
    by_class = {}
    for i, label in enumerate(a["classes"]):
        use = labels == i
        if not use.any():
            continue
        x, y = [int((np.asarray(d["prediction"])[use] == i).sum()) for d in (a, b)]
        by_class[label] = dict(heldout=int(use.sum()), before=x, after=y, change=y - x)
    records = b["augmentation"]
    added = {k: [records["donors"][k]["input"]["feature_names"][records["donors"][k]["offered"][i]]
                 for i in positions] for k, positions in records["selected"].items()}
    return dict(before=before, after=after, by_class=by_class, additions=added,
                removed=[a["feature_names"][i] for i in records["removed"]],
                accuracy_change=after["accuracy"] - before["accuracy"],
                balanced_accuracy_change=after["balanced_accuracy"] - before["balanced_accuracy"],
                **counts(a["target"], a["prediction"], b["prediction"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=adapter.KINDS)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--before-unit", help="Compare this augmented fit with the complete starting view")
    parser.add_argument("--before-run", type=Path, help="Separate isolated ledger for the starting view")
    args = parser.parse_args()
    if args.before_run and not args.before_unit:
        parser.error("--before-run requires --before-unit")
    if args.before_unit:
        report = paired(args.before_run or args.run, args.run, args.task, args.before_unit, args.unit)
    else:
        report = checked_result(args.run, args.task, args.unit)
    print(adapter.encoded(report))
