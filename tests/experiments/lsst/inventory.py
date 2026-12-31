"""List LSST model and view settings, compatibility, and isolated ledger checks."""
import argparse
from collections import Counter
from contextlib import nullcontext, redirect_stdout
import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

from experiments.papers import lsst_step2_sweep, model_sweep
from . import adapter


def pairs(models, views, split, preprocessing):
    """Include every reason for a missing comparison, including incompatible inputs."""
    for mid, model in models.items():
        for vid, view in views.items():
            why = adapter.incompatible(model, view, split, preprocessing)
            pending = [*model.get("requires", []), *view.get("requires", [])]
            yield (mid, vid, "incompatible" if why else "pending" if pending else "compatible",
                   why or ", ".join(pending))


def expected_pairs(task, models, views, split, preprocessing):
    """Independent cross-check of the two input lists and source restrictions."""
    from .views import estimated_width
    kind = adapter.KINDS[task]
    for m, model in models.items():
        if model["kind"] != kind or model.get("requires"):
            continue
        # These conditions refer to the actual source implementations.
        # Do not infer the expected comparisons from the adapter's filter.
        # These three benchmark .predict methods use a stream of random
        # choices for ties. The first maximum is independent of other curves.
        random_tie = model["name"] in {"arsenal", "hc2", "tde"}
        archive_only = (
            model["family"] == "published" and (
                model["name"] == "freshprince"
                or (model["source"].startswith("tsml-eval@") and not random_tie)
                or (model["source"] == "b12_lsst_published.py" and random_tie))
            or (model["family"] == "multiverse" and model["name"] == "timesnet"))
        for v, view in views.items():
            if view["kind"] != kind or view.get("requires"):
                continue
            if archive_only and (split, preprocessing, view["name"]) != ("archive", "raw_float64", "raw"):
                continue
            input_name = view["name"].split("__", 1)[0]
            # PLAsTiCC training metadata include a measurement which can be
            # missing at prediction. Preserve the original archive comparison.
            if split == "validation" and input_name == "plasticc_context_specz":
                continue
            if (input_name.startswith("plasticc_")
                    and preprocessing not in ("raw_float64", "raw_float64_feature_scaler")):
                continue
            if split != "archive" and (model["name"] == "Mantis v1" or input_name in (
                    "mantis", "mantis_grid", "moment", "moment_layer10", "moment_grid", "nutime")):
                continue
            if model["name"] == "SVP-T" and not 2 <= estimated_width(view) <= 150:
                continue
            if model["name"] == "HC1":
                available = {"raw", "trend_grid", "shapelet_profiles", "ts2vec_grid",
                             "mantis_grid", "mantisv2_grid", "mantisplus_grid"}
                if split in ("kirby", "validation") and preprocessing == "train_mean_sd":
                    available.add("excursions")
                if input_name not in available:
                    continue
            yield m, v


def require_registration(task):
    cls = lsst_step2_sweep.ADAPTERS[task]
    registered = model_sweep.ADAPTERS.get(task)
    if (getattr(registered, "TASK", None), getattr(registered, "SCRIPT", None),
            getattr(registered, "VERSION", None)) != (task, cls.SCRIPT, cls.VERSION):
        raise ValueError(f"The LSST Step 2 registration for {task} is pending")


def check(task, models, views, split, preprocessing, directory=None):
    """Cross-check complete fit lists. Optionally save a closed planning check."""
    from experiments.papers import plan

    expected = set(expected_pairs(task, models, views, split["name"], preprocessing))
    mids, vids = {m for m, _ in expected}, {v for _, v in expected}
    # Only for checking JSON expansion. None of these values authorize a fit.
    options = dict(models=[dict(id=m, inputs={}, seeds=[models[m].get("seed", 0)])
                           for m in sorted(mids)],
                   views=[dict(id=v, inputs={}, seed=0) for v in sorted(vids)],
                   splits=[split], preprocessing=[preprocessing], device="cpu", fit_limit_seconds=1)
    if os.environ.get("KIRBY_LSST_REQUIRE_REGISTERED") == "1":
        require_registration(task)
        context = nullcontext()
    else:
        context = patch.dict(model_sweep.ADAPTERS, lsst_step2_sweep.ADAPTERS)
    with context:
        settings = {model_sweep.STEP: {task: options}}
        fitted = model_sweep.units(task, settings)
        planned = dict(plan.sweep_rows(settings))
        step, = planned[model_sweep.PREFIX + task]["stages"]
        if set(step["units"]) != fitted.keys():
            raise ValueError(f"{task} LSST plan differs from generated fits")
        if directory is not None:
            _closed_report(directory, task, settings, planned, fitted)
    actual = {(spec["configuration"]["model_id"], spec["configuration"]["view_id"]): key
              for key, spec in fitted.items()}
    if len(actual) != len(fitted) or actual.keys() != expected:
        raise ValueError(f"{task} LSST pair mismatch: {actual.keys() ^ expected}")
    return actual


def _closed_report(root, task, block, planned, fitted):
    """Keep each check outside the production run, with a separate cache and no pointer."""
    from experiments.papers import ledger

    if root.exists():
        raise FileExistsError(root)
    settings = ledger.default_settings(root / "cache", None)
    settings.update(block)
    settings["open"] = {name: False for name in [*settings["open"], model_sweep.STEP]}
    ledger.PapersLedger(root).init(planned, settings, pointer=False)
    report = root / "sweep-report.jsonl"
    with report.open("x") as stream, redirect_stdout(stream):
        ledger.main(["--run", str(root), "sweep-report", task])
    remaining = set(fitted)
    with report.open() as stream:
        for line in stream:
            item = json.loads(line)
            key = item["unit"]
            if (key not in remaining or item["task"] != task or item["status"] != "missing"
                    or item["review_id"] is not None
                    or adapter.encoded(item["spec"]) != adapter.encoded(fitted[key])):
                raise ValueError(f"Unexpected LSST planning record {key}")
            remaining.remove(key)
    if remaining:
        raise ValueError(f"{len(remaining)} missing LSST planning records")


def preview(settings, task, report=None):
    """Compare the ledger's permanent registration with an explicit approved list.

    This read-only check also accepts the JSON lines from sweep-report TASK.
    It never changes the registry or reads a current-run pointer.
    """
    from experiments.papers import plan

    if task not in settings[model_sweep.STEP]:
        raise ValueError(f"Missing settings for {task}")
    cls = lsst_step2_sweep.ADAPTERS[task]
    require_registration(task)
    options = {k: v for k, v in settings[model_sweep.STEP][task].items() if k != "selection"}
    expected = {}
    for spec in cls.units(options):
        key = "fit__" + adapter.identity([model_sweep.SCHEMA, task, cls.VERSION, spec])
        if key in expected:
            raise ValueError(f"Repeated LSST fit {key}")
        expected[key] = spec
    generated = model_sweep.units(task, settings)
    planned = dict(plan.sweep_rows(settings))[model_sweep.PREFIX + task]
    step, = planned["stages"]
    if (step["name"] != model_sweep.STEP or set(step["units"]) != expected.keys()
            or adapter.encoded(generated) != adapter.encoded(expected)):
        raise ValueError("The LSST settings, generated fits and plan differ")
    if report is not None:
        records = [json.loads(line) for line in report]
        seen = {item["unit"]: item["spec"] for item in records}
        if (len(seen) != len(records) or any(item["task"] != task for item in records)
                or adapter.encoded(seen) != adapter.encoded(expected)):
            raise ValueError("The LSST plan and sweep-report differ")
    return generated


def check_inputs(fitted):
    """Check actual archive and fold membership before sending any fit to a worker."""
    from . import data, fold

    values = data.load(os.environ["KIRBY_LSST_DIR"])
    checked = {}
    for spec in fitted.values():
        membership = spec["comparison"]["membership"]
        if spec["comparison"]["archive_sha256"] != values["digest"]:
            raise ValueError("LSST settings refer to a different archive")
        key = adapter.identity(membership)
        if key in checked:
            continue
        train, heldout = fold.indices(values, membership)
        if membership["name"] == "validation":
            # Verify against original file positions, independently of is_train.
            expected = {f"LSST_TRAIN.ts:{i}" for i in range(data.N_TRAIN)}
            ordered = values["ids"][train].tolist() + values["ids"][heldout].tolist()
            if len(ordered) != len(expected) or set(ordered) != expected:
                raise ValueError("Validation membership differs from the LSST training file")
        result = dict(archive_sha256=values["digest"], membership=membership)
        for name, idx in (("train", train), ("heldout", heldout)):
            ordered = values["ids"][idx].tolist()
            counts = Counter(values["y"][idx].tolist())
            result[name] = dict(samples=len(ordered), first=ordered[0], last=ordered[-1],
                                ordered_ids_sha256=adapter.identity(ordered),
                                class_counts={label: counts[i] for i, label in enumerate(values["labels"])})
        checked[key] = result
    if not checked:
        raise ValueError("No planned LSST splits to check")
    return list(checked.values())


def write(directory, *, split_name=None):
    from .data import N_TRAIN, N_TEST
    from .views import estimated_width

    directory.mkdir(parents=True, exist_ok=False)
    models, views = adapter.catalogue()
    if len({v["name"] for v in views.values()}) != len(views):
        raise ValueError("Repeated LSST view names")
    for name, entries in (("models", models), ("views", views)):
        with (directory / f"{name}.jsonl").open("x") as stream:
            for key, entry in entries.items():
                print(adapter.encoded(dict(id=key, **entry)), file=stream)
    with (directory / "matrix_sizes.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["view", "view_id", "kind", "features", "positions",
                         "samples", "estimated_dense_float64_bytes"])
        for key, view in views.items():
            width = estimated_width(view)
            positions = 36 if view["kind"] == "grid" else 1
            samples = N_TRAIN + N_TEST
            size = None if width is None else samples * positions * width * 8
            writer.writerow([view["name"], key, view["kind"], width, positions, samples, size])
    summary = {}
    # A fold identity for planning checks only. No sample membership is invented.
    for split in [dict(name="archive"), dict(name="kirby", fold=0, sha256="0"*64)]:
        if split_name is not None and split["name"] != split_name:
            continue
        for preprocessing in adapter.VECTOR_PREPROCESSING:
            name = f"{split['name']}_{preprocessing}"
            generated = {}
            for task in adapter.KINDS:
                if task == "lsst" and preprocessing not in adapter.PREPROCESSING:
                    generated[task] = {}
                else:
                    generated[task] = check(task, models, views, split, preprocessing,
                                            directory / "planning" / name / task)
            counts = Counter()
            with (directory / f"{name}.csv").open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["task", "model", "model_id", "view", "view_id", "status",
                                 "reason", "planning_test_key"])
                for m, v, status, reason in pairs(models, views, split["name"], preprocessing):
                    task = "lsst" if views[v]["kind"] == "grid" else "lsst_tabular"
                    counts[task + " " + status] += 1
                    key = generated[task].get((m, v), "")
                    if bool(key) != (status == "compatible"):
                        raise ValueError(f"Inconsistent LSST compatibility for {m}, {v}")
                    writer.writerow([task, models[m]["name"], m, views[v]["name"], v,
                                     status, reason, key])
            summary[name] = dict(counts)
            if sum(counts.values()) != len(models) * len(views):
                raise ValueError("LSST model and view list is incomplete")
            print(name, dict(counts), flush=True)
    if not summary:
        raise ValueError("No LSST split to check")
    report = dict(version=adapter.VERSION, models=len(models), views=len(views), comparisons=summary,
                  planning_only=True, model_seed="source seed where fixed, otherwise 0",
                  view_seed=0, device="cpu", fit_limit_seconds=1,
                  fold="placeholder 0 with an all-zero digest",
                  registration="permanent" if os.environ.get("KIRBY_LSST_REQUIRE_REGISTERED") == "1"
                  else "temporary")
    (directory / "summary.json").write_text(adapter.encoded(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--settings", type=Path)
    parser.add_argument("--split", choices=("archive", "kirby"), help="Check one split with --out")
    parser.add_argument("--task", choices=adapter.KINDS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--report", type=Path)
    action.add_argument("--check-inputs", action="store_true", help="Read and validate each planned split")
    args = parser.parse_args()
    if args.out:
        if args.task or args.report or args.check_inputs:
            parser.error("--task, --report and --check-inputs require --settings")
        print(adapter.encoded(write(args.out, split_name=args.split)))
    else:
        if args.split:
            parser.error("--split requires --out")
        if not args.task:
            parser.error("--settings requires --task")
        settings = json.loads(args.settings.read_text())
        report = args.report.read_text().splitlines() if args.report else None
        fits = preview(settings, args.task, report)
        if args.check_inputs:
            for record in check_inputs(fits):
                print(adapter.encoded(dict(task=args.task, **record)))
        else:
            for key, spec in fits.items():
                print(adapter.encoded(dict(task=args.task, unit=key, spec=spec)))
