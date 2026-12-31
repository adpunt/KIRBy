"""Read a completed BEANS measurement, including the fitted width, without fitting again."""
import hashlib
import json
from pathlib import Path

from . import catalog, data, fit, inventory
from .catalog import require


def width(spec):
    """For the ledger's independent inventory. Recheck conversions after fitting."""
    value = spec["configuration"]["view"]["width"]
    return value if value is not None else "fitted"


def _shape(batch, view, ids):
    train, valid = batch["train_shape"], batch["heldout_shape"]
    names = batch["names"]
    sequence = view["kind"] == "sequence"
    require(len(train) == len(valid) == (3 if sequence else 2) and train[1:] == valid[1:]
            and all(catalog.positive(i) for i in (*train, *valid))
            and (train[0], valid[0]) == (len(ids[0]), len(ids[1]))
            and batch["ids_sha256"] == data.digest(ids[0]+ids[1])
            and len(names) == len(set(names)) == train[-1], "Invalid BEANS input dimensions, IDs or names")
    if sequence:
        counts = batch["valid_counts"]
        require(len(counts) == train[0]+valid[0] and all(0 <= n <= train[1] for n in counts)
                and batch["positions_sha256"] and batch["valid_sha256"], "Missing BEANS position evidence")
    else:
        require("positions_sha256" not in batch, "Unexpected clock for a BEANS vector")
    return names


def _input(batch, view, ids):
    names = _shape(batch, view, ids)
    req = view["request"]
    if req["transform"] is None:
        expected = catalog.names_for(req["name"], req["settings"])
        if req["settings"].get("background"):
            expected = tuple("background_"+k for k in expected)
        require(len(names) == view["width"] and tuple(names) == expected, "Unexpected BEANS feature order")
    else:
        require(batch["transformation"] == req["transform"], "Wrong BEANS conversion")
        require(view["width"] in (None, len(names)), "Unexpected BEANS conversion width")
        _input(batch["source"], catalog.describe(dict(req, transform=None)), ids)
    inventory.roles(req, len(names))
    return names


def verify_inputs(spec, details):
    """Check the original starting input, the added set and both partitions."""
    cfg, batch = spec["configuration"], details["input"]
    view = cfg["view"]
    ids = details["train_ids"], details["heldout_ids"]
    require(details["membership"] == data.digest(ids), "BEANS split evidence changed")
    if "second_view" in cfg["model"]["settings"]:
        other = catalog.describe(cfg["model"]["settings"]["second_view"])
        _input(details["second_input"], other, ids)
    if "augmentation" in cfg:
        rule = cfg["augmentation"]
        donor, = rule["donors"]
        names = _shape(batch, view, ids)
        addition = batch["augmentation"]
        start = _input(addition["starting"], view, ids)
        offered = _input(addition["donor"], donor["view"], ids)
        for part in ("starting", "donor"):
            require(batch.get("positions_sha256") == addition[part].get("positions_sha256"),
                    "BEANS time positions differ")
        budget = rule["admission"]["augmentation_budget"]
        indices = addition["selected"]
        require(len(offered) == addition["offered_width"]
                and len(indices) == len(set(indices)) == min(budget, len(offered))
                and all(type(i) is int and 0 <= i < len(offered) for i in indices)
                and addition["added"] == [offered[i] for i in indices]
                and names == start+addition["added"], "Unexpected BEANS addition")
        if budget >= len(offered) or len(offered) <= 2:
            require(addition["intact"] and indices == list(range(len(offered))),
                    "BEANS whole input was reduced or reordered")
        else:
            require(not addition["intact"] and view["kind"] == "vector",
                    "Only a wider BEANS vector supports a smaller budget")
    else:
        names = _input(batch, view, ids)
    report = dict(features_used=len(names))
    if width(spec) == "fitted" and len(names) <= 2:
        report["selection_hold"] = "A fitted BEANS vector is narrow. Check its separate intact addition."
    return report


def read(path, calls, planned, *, with_details=False, published=None):
    """For the ledger owner to call from the shared measurement check."""
    from experiments.papers import model_sweep
    path = Path(path)
    require(not path.is_symlink(), "Expected a local BEANS result")
    result = json.loads(path.read_text())
    require(published is None or data.encode(result) == data.encode(published),
            "BEANS result changed during verification")
    task, spec = result["task"], result["spec"]
    require(task in catalog.KINDS and data.encode(spec) == data.encode(planned),
            "BEANS result differs from the planned measurement")
    model_sweep._check(result, task, path.stem, planned)
    root = path.parent / "evidence" / path.stem
    require(root.resolve() == root.absolute(), "Expected local BEANS evidence")
    matches = []
    for file in root.glob("*/attempt.json"):
        require(not file.is_symlink() and not file.parent.is_symlink(), "Expected local BEANS attempts")
        item = json.loads(file.read_text())
        if (item["status"] == "ok" and item["unit"] == path.stem and item["task"] == task
                and item["seconds"] == result["seconds"] and item["spec_sha256"] == data.digest(spec)):
            matches.append((file.with_name("details.json"), item["details_sha256"]))
    require(len(matches) == 1, "Missing or ambiguous successful BEANS measurement")
    detail_path, digest = matches[0]
    require(not detail_path.is_symlink(), "Expected local BEANS prediction evidence")
    content = detail_path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == digest, "BEANS prediction evidence changed")
    details = json.loads(content)
    require(fit.score(details, spec, calls) == details["accuracy"] == result["heldout_score"],
            "BEANS accuracy differs from the saved predictions")
    report = verify_inputs(spec, details)
    return (report, details) if with_details else report
