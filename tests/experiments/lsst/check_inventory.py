"""Read back both closed LSST plans without importing the ledger or the adapter."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product, zip_longest
import json
from pathlib import Path


def _digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _candidates(path):
    entries = {}
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            key = item.pop("id")
            if key in entries or _digest(item) != key:
                raise ValueError(f"Invalid or repeated ID {key} in {path}")
            entries[key] = item
    return entries


def _sizes(path, views):
    missing, sizes = [], {}
    with path.open(newline="") as stream:
        for item, expected in zip_longest(csv.DictReader(stream), views.items()):
            if not item or not expected:
                raise ValueError("Incomplete LSST size list")
            key, candidate = expected
            name = candidate["name"]
            positions = 36 if candidate["kind"] == "grid" else 1
            if (key != item["view_id"] or name != item["view"] or candidate["kind"] != item["kind"]
                    or int(item["positions"]) != positions or int(item["samples"]) != 4925):
                raise ValueError(f"Wrong LSST size entry for {name}")
            if item["features"] == "" and item["estimated_dense_float64_bytes"] == "":
                missing.append(name)
                continue
            size = 4925 * positions * int(item["features"]) * 8
            if size <= 0 or size != int(item["estimated_dense_float64_bytes"]):
                raise ValueError(f"Inconsistent matrix size for {name}")
            sizes[name] = size
    return dict(unmeasured_width=missing, known=len(sizes),
                largest=sorted(sizes.items(), key=lambda pair: -pair[1])[:10])


def _read_reports(directory, split, preprocessing, version, models, views, seen):
    remaining = {}
    tasks = ["lsst_tabular"] if preprocessing.endswith("_feature_scaler") else ["lsst", "lsst_tabular"]
    if set(p.name for p in directory.iterdir() if p.is_dir()) != set(tasks):
        raise ValueError(f"Unexpected reports in {directory}")
    for task in tasks:
        with (directory / task / "sweep-report.jsonl").open() as stream:
            for line in stream:
                entry = json.loads(line)
                spec = entry["spec"]
                key = "fit__" + _digest(["papers_model_sweep_v1", task, version, spec])
                settings = spec["configuration"]
                m, v = settings["model_id"], settings["view_id"]
                if (key in seen or key != entry["unit"] or (m, v) in remaining or task != entry["task"]
                        or entry["attempts"] or entry["status"] != "missing" or entry["review_id"] is not None
                        or entry["heldout_score"] is not None or entry["seconds"] is not None):
                    raise ValueError(f"Unexpected, attempted or duplicate fit {key}")
                membership = dict(name="archive") if split == "archive" else dict(name="kirby", fold=0, sha256="0"*64)
                if (spec["task"] != task or spec["comparison"]["version"] != version
                        or spec["comparison"]["membership"] != membership or spec["split"] != split
                        or spec["preprocessing"] != preprocessing or spec["metric"] != "accuracy"
                        or spec["lower_is_better"] is not False or spec["fit_limit_seconds"] != 1
                        or settings["view"] != views[v] or settings["model"] != models[m]
                        or spec["model"] != models[m]["name"] or spec["view"] != views[v]["name"]
                        or settings["device"] != "cpu" or settings["model_inputs"] or settings["view_inputs"]
                        or settings["view_seed"] != 0 or spec["seed"] != models[m].get("seed", 0)):
                    raise ValueError(f"Unexpected LSST planning settings for {key}")
                seen.add(key)
                remaining[m, v] = task, key
    return remaining


def _check_list(path, models, views, remaining, diagnostics):
    counts, reasons, diagnostic_status = Counter(), Counter(), {}
    with path.open(newline="") as stream:
        entries = csv.reader(stream)
        header = next(entries)
        if header != ["task", "model", "model_id", "view", "view_id", "status", "reason", "planning_test_key"]:
            raise ValueError(f"Changed fields in {path}")
        for expected, entry in zip_longest(product(models, views), entries):
            if not expected or not entry:
                raise ValueError(f"Incomplete or oversized list {path}")
            task, model, m, view, v, status, reason, key = entry
            actual_task = "lsst" if views[v]["kind"] == "grid" else "lsst_tabular"
            if (expected != (m, v) or task != actual_task
                    or models[m]["name"] != model or views[v]["name"] != view):
                raise ValueError(f"Wrong comparison order or name {expected}")
            if status == "compatible":
                if reason or remaining.pop(expected, None) != (task, key):
                    raise ValueError(f"Unmatched fit {expected}")
            elif status in ("incompatible", "pending") and reason and not key:
                reasons[status + " | " + reason] += 1
            else:
                raise ValueError(f"Missing reason or unexpected key for {expected}")
            if expected in diagnostics:
                diagnostic_status[view] = status
            counts[task + " " + status] += 1
    if remaining or len(diagnostic_status) != len(diagnostics):
        raise ValueError(f"Unused fits or missing diagnostics for {path}")
    return dict(counts=counts, reasons=reasons, measured=diagnostic_status)


def check(archive, kirby, verified, measurements):
    models = _candidates(archive / "models.jsonl")
    views = _candidates(archive / "views.jsonl")
    result = dict(models=len(models), views=len(views), source_only=sum(bool(m.get("source_only")) for m in models.values()),
                  sizes=_sizes(archive / "matrix_sizes.csv", views), comparisons={})
    for name in ("models.jsonl", "views.jsonl", "matrix_sizes.csv"):
        if (archive / name).read_bytes() != (kirby / name).read_bytes():
            raise ValueError(f"Split lists differ for {name}")
    scored = Counter()
    for record in _read(verified)["f41"]["entries"]:
        item = record["candidate"]
        model, view = models[item["model_id"]], views[item["view_id"]]
        if (model["name"] != item["model"] or view["name"] != item["view"]
                or item["view_settings"] != view["settings"]):
            raise ValueError(f"F41 candidate changed for {item}")
        scored[view["kind"] + " " + record["status"]] += 1
    result["f41"] = scored
    diagnostics = set()
    for path in measurements:
        for record in _read(path)["measurements"]:
            fit = _read(record["result"])
            cfg = fit["spec"]["configuration"]
            m, v = cfg["model_id"], cfg["view_id"]
            if (models[m]["name"] != record["model"] or views[v]["name"] != record["view"]
                    or fit["unit"] != record["unit"] or fit["heldout_score"] != record["accuracy"]
                    or fit["spec"]["preprocessing"] != "raw_float64" or fit["spec"]["split"] != "archive"):
                raise ValueError(f"Changed diagnostic comparison for {record['view']}")
            diagnostics.add((m, v))
    seen = set()
    totals = Counter()
    for split, directory in [("archive", archive), ("kirby", kirby)]:
        summary = _read(directory / "summary.json")
        names = {split + "_" + p + suffix for p in ["raw_float64", "raw_float32", "train_mean_sd"]
                 for suffix in ["", "_feature_scaler"]}
        if (set(summary["comparisons"]) != names or summary["models"] != len(models)
                or summary["views"] != len(views) or not summary["planning_only"]
                or summary["version"] != _read(archive / "summary.json")["version"]):
            raise ValueError(f"Unexpected closed comparison in {directory}")
        for name in sorted(names):
            planned = _read_reports(directory / "planning" / name, split, name[len(split)+1:],
                                    summary["version"], models, views, seen)
            values = _check_list(directory / (name + ".csv"), models, views, planned,
                                 diagnostics if name == "archive_raw_float64" else set())
            if values["counts"] != summary["comparisons"][name]:
                raise ValueError(f"Unexpected counts for {name}")
            result["comparisons"][name] = values
            totals.update(values["counts"])
            print(name, dict(values["counts"]), flush=True)
    result.update(totals=totals, entries=sum(totals.values()), unique_keys=len(seen))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "kirby", "verified", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--measurements", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    report = check(args.archive, args.kirby, args.verified, args.measurements)
    with args.out.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
    print(report["totals"], report["unique_keys"], "distinct planning keys")
