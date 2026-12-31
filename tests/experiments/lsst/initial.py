"""Independent LSST list for the Papers sweep inventory.

Input is the separately reviewed request, before generation of ledger fits.
Share the single-fit JSON format with the worker. Determine membership,
compatibility, model coverage and the added features without reading a plan.
"""
from itertools import product
from pathlib import Path
import shutil
import tempfile

from experiments.papers import model_sweep, sweep_inventory
from . import adapter, augment, inventory, models, views


def _role(view):
    if view["name"] == "excursions":
        return "excursions"
    if view["name"] == "plasticc_context":
        return "context"
    if view.get("original_observations") and view["settings"]["family"] == "cadence":
        return "cadence"
    return None


def _default_ids(task, index):
    return {i for i, model in index.items() if model["kind"] == adapter.KINDS[task]
            and model["family"] in ("kirby", "kirby_series")}


def require_pairs(task, request, *, validation_fits=None):
    """Check the additions after the starting views have been supplied.

    The initial standalone request can precede the choice of starting view.
    Check the later request against the standalone inputs independently of
    the additions that the adapter has been asked to generate.
    """
    model_index, index = adapter.catalogue()
    candidates = {adapter.identity(r): adapter._resolve(views, index, r, adapter.KINDS[task], model=False)
                  for r in request["views"]}
    required = {i for i, view in candidates.items() if _role(view)}
    found = set()
    for comparison in request.get("augmentation_tests", ()):
        if not comparison["model_ids"] or len(comparison["donors"]) != 1:
            raise ValueError("List models for each separate addition")
        start = adapter.identity(comparison["base"])
        addition = adapter.identity(comparison["donors"][0])
        if start not in candidates or addition not in required:
            raise ValueError("Both inputs need a matching standalone LSST request")
        _shared(candidates[start], candidates[addition], comparison["admission"])
        found.add(addition)
    if required - found:
        missing = sorted(candidates[i]["name"] for i in required - found)
        raise ValueError("Missing LSST comparison with and without " + ", ".join(missing))
    if validation_fits is not None:
        present = {s["configuration"]["model_id"] for s in validation_fits.values()
                   if not s["comparison"].get("source_only") and "augmentation" not in s["configuration"]}
        missing = _default_ids(task, model_index) - present
        if missing:
            names = sorted(model_index[i]["name"] for i in missing)
            raise ValueError("Missing LSST Full default validation fits for " + ", ".join(names))
        _check_validation_pairs(task, request, validation_fits, candidates)
    return {i: candidates[i]["name"] for i in sorted(required)}


def _check_validation_pairs(task, request, fits, candidates):
    """Check validation coverage before approving any LSST model selection."""
    if any(spec["split"] != "validation" for spec in fits.values()
           if not spec["comparison"].get("source_only")):
        raise ValueError("Use LSST validation fits for selection. Keep archive comparisons separate.")
    # Rebuild the exact requested additions from the verified starting fits.
    # This also checks the shared dates and visit counts for each fold.
    extras = request.get("augmentation_tests", ())
    by_base = {}
    for test in extras:
        for model in test["model_ids"]:
            by_base.setdefault((model, adapter.identity(test["base"])), []).append(test)
    expected, actual = set(), set()
    used = set()
    for key, spec in fits.items():
        c = spec["configuration"]
        if "augmentation" in c:
            actual.add(key)
        elif not spec["comparison"].get("source_only"):
            base = dict(id=c["view_id"], inputs=c["view_inputs"], seed=c["view_seed"])
            start = (c["model_id"], adapter.identity(base))
            for test in by_base.get(start, ()):
                expected.add(_fit_key(task, _additional(spec, test, candidates)))
                used.add(start)
    if used != by_base.keys() or actual != expected:
        raise ValueError("Check the requested LSST additions against the validation fits")


def _shared(start, view, rule):
    """Only the three separately agreed, whole additions satisfy this check."""
    role = _role(view)
    source = views.source_view(start)
    if start["name"] == view["name"] or views.coordinates(start) != views.coordinates(view):
        raise ValueError("Use a different starting view with the same coordinates")
    if role == "excursions" and not source.get("original_observations"):
        shared, width = [], 18
    elif role == "cadence" and start.get("original_observations"):
        # Two date fields, then a count at the start of each five-feature band.
        shared, width = [0, 1], 30
        if start["settings"]["family"] == "measurements":
            shared += list(range(2, 32, 5))
            width = 24
    elif role == "context" and source["settings"].get("family") not in (
            "context", "context_specz", "distance_scaled", "avocado"):
        shared, width = [], 11
    else:
        raise ValueError("Check the proposed LSST addition and starting input")
    if rule["method"] != "all" or rule["augmentation_budget"] < width:
        raise ValueError(f"Expected all {width} distinct additional LSST features")
    return shared


def _additional(base, request, candidates):
    extra, = request["donors"]
    view = candidates[adapter.identity(extra)]
    rule = request["admission"]
    shared = _shared(base["configuration"]["view"], view, rule)
    return augment.specification(base, dict(admission=rule, donors=[
        dict(view=view, request=extra, shared=shared)]))


def _fit_key(task, spec):
    return "fit__" + adapter.identity([model_sweep.SCHEMA, task, adapter.VERSION, spec])


def fitted_inputs(values, evidence):
    """Read existing fold evidence without fitting a model or reading a score.

    Each item contains the standalone fit specification and FoldView evidence.
    Retain feature order so a second measurement of the same input must agree.
    """
    from . import fold, read_result

    result = {}
    for spec, details in evidence:
        if "augmentation" in spec["configuration"] or spec["comparison"]["archive_sha256"] != values["digest"]:
            raise ValueError("Supply standalone evidence for the same LSST archive")
        tr, te = fold.indices(values, spec["comparison"]["membership"])
        read_result._checked_view(values, spec, details, tr, te)
        for field, indices in (("train_ids", tr), ("heldout_ids", te)):
            if field in details and details[field] != values["ids"][indices].tolist():
                raise ValueError("LSST fitted input has different sample IDs")
        identity = details["rep_factories_id"]
        names = list(details["feature_names"])
        if result.setdefault(identity, names) != names:
            raise ValueError("LSST fitted feature names differ for the same input")
    return result


def variable_width(view):
    """Only training-dependent vector counts can differ across LSST folds."""
    if view.get("kind") != "vector" or view.get("requires"):
        return False
    transform = view.get("transformation", view["name"])
    return (transform in {"tsfresh_selected", "tsfresh_selected_efficient", "rdst", "stc_shapelets",
                          "supervised_intervals", "rstsf_intervals", "boss", "cboss", "tde",
                          "weasel", "muse", "weasel_v2"}
            or transform.startswith(("tsf_intervals_", "cif_intervals_", "drcif_intervals_")))


def _fitted_dimensions(task, request, view, seed, features):
    from .data import DIGEST
    from .fold import factory_id

    measured = {}
    for split, prep in product(request["splits"], request["preprocessing"]):
        # The view restrictions here are independent of a particular classifier.
        if adapter.input_restriction(view, split["name"], prep):
            continue
        key = factory_id(DIGEST, split, view, task, prep, seed, request["device"])
        names = features.get(key)
        if (not isinstance(names, list) or not names
                or any(not isinstance(n, str) or not n.startswith(view["name"] + "__") for n in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"Supply fitted LSST feature names for {view['name']} ({key})")
        measured[key] = dict(width=len(names), names_sha256=adapter.identity(names))
    if not measured:
        raise ValueError(f"No compatible measurements for {view['name']}")
    counts = {item["width"] for item in measured.values()}
    if task == "lsst_tabular" and variable_width(view):
        # Retain a single exact width when possible. Each input still carries
        # its own feature order. Review unexpected narrow fits before selection.
        width = next(iter(counts)) if len(counts) == 1 and min(counts) > 2 else "fitted"
        return dict(width=width, fitted_inputs=measured)
    if len(counts) != 1:
        raise ValueError(f"Check the fixed LSST width for {view['name']}")
    return dict(width=counts.pop())


def reviewed(task, request, *, fitted_features=None):
    """Return the v2 inventory record and expected fit keys for one task.

    Supply fitted_inputs() for any dictionary or selector of unknown width.
    Never deduce the output width from an unfitted transformation.
    """
    return _review(task, request, fitted_features, None)


def write_expected(task, request, path, *, fitted_features=None):
    """Write the independent input to sweep-preview --expected, one fit per line.

    Keep the request separate from run settings. Return the same task record
    and keys as reviewed(). Do not publish an incomplete review or replace a file.
    """
    path = Path(path)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=path.parent) as pending:
        result = _review(task, request, fitted_features, pending)
        pending.seek(0)
        with path.open("x", encoding="utf-8") as out:
            shutil.copyfileobj(pending, out)
    return result


def _review(task, request, fitted_features, stream):
    kind = adapter.KINDS[task]
    mi, vi = adapter.catalogue()
    defaults = _default_ids(task, mi)
    model_requests = {m["id"]: m for m in request["models"]}
    if not defaults <= model_requests.keys() or len(model_requests) != len(request["models"]):
        raise ValueError("List every LSST Full default and each model setting once")
    classifiers = {i: adapter._resolve(models, mi, r, kind, model=True)
                   for i, r in model_requests.items()}
    inputs = {adapter.identity(r): r for r in request["views"]}
    if len(inputs) != len(request["views"]):
        raise ValueError("Duplicate standalone input")
    candidates = {k: adapter._resolve(views, vi, r, kind, model=False) for k, r in inputs.items()}
    dimensions, ids = {}, {}
    for k, view in candidates.items():
        r = inputs[k]
        ids[k] = adapter.identity([view["name"], view, r["id"], r["inputs"], r["seed"]])
        dimensions_for_view = dict(width=views.estimated_width(view))
        if dimensions_for_view["width"] is None:
            dimensions_for_view = _fitted_dimensions(task, request, view, r["seed"], fitted_features or {})
        width = dimensions_for_view["width"]
        if width != "fitted":
            if type(width) is not int or width <= 0:
                raise ValueError(f"Supply verified fitted width for {view['name']} ({k})")
            if width <= 2:
                raise ValueError(f"Specify both roles and a compatible starting view for narrow {view['name']}")
        dimensions[ids[k]] = dict(name=view["name"], narrow=False, **dimensions_for_view)
    limits = request.get("research_views", {})
    research = {mid for mid, m in classifiers.items() if mid not in defaults and not m.get("source_only")}
    if not limits.keys() <= research:
        raise ValueError("Only additional research models can request a subset")
    wanted = {mid: {adapter.identity(r) for r in limits.get(mid, request["views"])} for mid in research}
    if any(not choices or not choices <= inputs.keys() for choices in wanted.values()):
        raise ValueError("Unexpected standalone view in research request")
    common = set.intersection(*wanted.values()) if wanted else set()
    if research and not common:
        raise ValueError("The shared inventory requires common research views")
    extras = request.get("augmentation_tests", [])
    requested = dict(full_defaults=[], research_models=[], research_views=sorted(ids[k] for k in common),
                     additional_views={}, other_additions=[])
    cases, keys, checked, used, covered = {}, set(), set(), set(), set()

    def add(spec):
        key = _fit_key(task, spec)
        if key in keys:
            raise ValueError(f"Repeated LSST fit in the independent request for {task} at {key}")
        keys.add(key)
        if stream is not None:
            print(adapter.encoded(dict(task=task, unit=key, spec=spec)), file=stream)
        return key

    for split, prep in product(request["splits"], request["preprocessing"]):
        adapter._split(split)
        possible = set(inventory.expected_pairs(task, classifiers, candidates, split["name"], prep))
        for mid, model in classifiers.items():
            compatible = {k for m, k in possible if mid == m}
            if not compatible:
                continue
            chosen = compatible & wanted.get(mid, inputs.keys())
            if mid in research:
                covered.update(chosen)
            reasons = {}
            for k in inputs.keys() - compatible:
                why = adapter.incompatible(model, candidates[k], split["name"], prep)
                if not why:
                    raise ValueError(f"Check the source restrictions on {model['name']} and {candidates[k]['name']}")
                reasons[ids[k]] = why
            mr = model_requests[mid]
            for seed in mr["seeds"]:
                def single(k):
                    return adapter.specification(task, mr, model, inputs[k], candidates[k], split, prep,
                                                 seed, request["device"], request["fit_limit_seconds"])

                if not model.get("source_only"):
                    case = sweep_inventory.case_id(single(next(iter(compatible))))
                    if case in cases:
                        raise ValueError("Repeated LSST case")
                    cases[case] = dict(incompatible=reasons, additions={})
                    requested["full_defaults" if mid in defaults else "research_models"].append(case)
                    if mid in research and chosen - common:
                        requested["additional_views"][case] = sorted(ids[k] for k in chosen - common)
                for k in chosen:
                    spec = single(k)
                    add(spec)
                    used.add(mid)
                    for number, test in enumerate(extras):
                        if test["base"] != inputs[k] or mid not in test["model_ids"]:
                            continue
                        if len(test["donors"]) != 1 or adapter.identity(test["donors"][0]) not in chosen:
                            raise ValueError("Verify the addition alone with the same model and split")
                        extra = add(_additional(spec, test, candidates))
                        requested["other_additions"].append(extra)
                        checked.add((number, mid))
    if used != classifiers.keys() or checked != {(n, m) for n, t in enumerate(extras) for m in t["model_ids"]}:
        raise ValueError("An LSST model or paired comparison has no matching requested fit")
    # A view may have no compatible research classifier, even though every
    # Full default can use it. Keep its incompatibility reasons in the cases.
    if research:
        requested["research_views"] = sorted(ids[k] for k in common & covered)
        if not requested["research_views"]:
            raise ValueError("No compatible view for the common research request")
    record = dict(views=dimensions, cases=cases, requested=requested,
                  fit_keys_sha256=sweep_inventory.fit_digest(keys))
    return record, keys
