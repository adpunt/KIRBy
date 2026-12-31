"""Compare errors from matched, isolated LSST workers. No feature or model selection."""
import argparse
from contextlib import nullcontext
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from unittest.mock import patch

from experiments.papers import lsst_step2_sweep, model_sweep
from . import adapter, read_result


def counts(target, first, second):
    a = b = both = neither = different = 0
    for y, x, z in zip(target, first, second, strict=True):
        different += x != z
        if x == y and z == y:
            both += 1
        elif x == y:
            a += 1
        elif z == y:
            b += 1
        else:
            neither += 1
    return dict(first_only=a, second_only=b, both=both, neither=neither, different_predictions=different)


def summarize(paths):
    common = None
    by_task = {}
    reviewed = []
    for path in paths:
        previous = json.loads(path.read_text())
        d = read_result.checked_result(path.parent / "isolated", previous["task"], previous["unit"])
        if not d["isolated"] or d != previous:
            raise ValueError(f"Changed or non-isolated LSST worker result in {path}")
        spec = json.loads(Path(d["result"]).read_text())["spec"]
        if "augmentation" in spec["configuration"]:
            raise ValueError("Compare LSST augmentation with its matched starting view separately")
        payload = (Path(d["evidence"]) / "details.json").read_bytes()
        evidence = json.loads(payload)
        ids = [evidence[key] for key in ("train_ids", "heldout_ids", "target", "classes")]
        if common is None:
            common = ids
        if common != ids or spec["comparison"]["membership"] != {"name": "archive"}:
            raise ValueError("LSST comparisons need identical ordered archive IDs, targets and classes")
        c = spec["configuration"]
        settings = [c["model"], c["view_seed"], c["device"], spec["seed"], spec["preprocessing"]]
        expected, preds = by_task.setdefault(d["task"], (settings, {}))
        if settings != expected or d["view"] in preds:
            raise ValueError("Compare each view once with identical model, seeds, device and preprocessing")
        preds[d["view"]] = pred = evidence["prediction"]
        targets, classes = ids[2:]
        by_class = {}
        for i, label in enumerate(classes):
            correct = sum(y == i and x == i for y, x in zip(targets, pred, strict=True))
            total = targets.count(i)
            by_class[label] = dict(heldout=total, correct=correct, recall=correct / total)
        reviewed.append(dict(d, by_class=by_class, path=str(path), view_id=c["view_id"],
                             details_sha256=hashlib.sha256(payload).hexdigest(),
                             coordinates=spec["comparison"]["input_coordinates"],
                             additional_observations=spec["comparison"]["additional_observations"]))
    if not reviewed:
        raise ValueError("No LSST worker results supplied")
    comparisons = []
    settings = {}
    for task, (params, preds) in sorted(by_task.items()):
        settings[task] = dict(zip(("model", "view_seed", "device", "seed", "preprocessing"), params))
        for a, b in combinations(sorted(preds), 2):
            comparisons.append(dict(task=task, first=a, second=b, **counts(common[2], preds[a], preds[b])))
    return dict(isolated=True, settings=settings, ordered_ids_and_targets_sha256=adapter.identity(common),
                heldout=len(common[1]), measurements=reviewed, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("checks", type=Path, nargs="+", help="checked.json for each isolated worker")
    args = parser.parse_args()
    permanent = os.getenv("KIRBY_LSST_REQUIRE_REGISTERED") == "1"
    with nullcontext() if permanent else patch.dict(model_sweep.ADAPTERS, lsst_step2_sweep.ADAPTERS):
        report = summarize(args.checks)
    report["registration"] = "permanent" if permanent else "temporary"
    with args.out.open("x") as f:
        f.write(adapter.encoded(report) + "\n")
    print(args.out, len(report["measurements"]), "verified workers", len(report["comparisons"]), "pairs")
