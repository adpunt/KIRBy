"""Enumerate RoBo6 candidates or verify fully specified Papers settings without fitting."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "tests"), str(root / "src")]

from experiments.papers import model_sweep, robo6_models as models
from experiments.papers import robo6_sweep as sweep, robo6_views as views
from experiments.papers.robo6_data import RELEASE_DIGEST


OPEN_VIEWS = {
    "astroconformer_frozen": ["external_source", "weights_sha256"],
    "astroconformer_disjoint": ["encoder_tracks", "network", "encoder_device"],
    "badura": ["batch", "epochs", "learning_rate", "encoder_device"],
}
for _name in ("badura_tokens", "badura_error", "kerr_tokens"):
    OPEN_VIEWS[_name] = list(OPEN_VIEWS["badura"])
for _name in ("astroconformer_disjoint", "astroconformer_frozen"):
    OPEN_VIEWS[_name + "_tokens"] = list(OPEN_VIEWS[_name])


def _inputs():
    """Independently construct the expected direct and transformed inputs."""
    expected = {}
    pending = {}
    for name, definition in views.CATALOG.items():
        variants = views.variants(name)
        if not variants:
            pending[name] = dict(requires=OPEN_VIEWS[name], definition=asdict(definition))
            continue
        methods = [None]
        if definition.steps is not None:
            methods.extend(["quant", "tsfresh_all", "tsf_set", "tsfresh_selected", "catch22",
                            "signatures", "tsfresh_selected_pca42"])
        for settings, prep, method in product(variants, definition.preprocessing, methods):
            request = dict(name=name, preprocessing=prep, settings=settings, transformation=method)
            expected[models.identity(request)] = request
    actual = list(sweep.view_candidates())
    if (len(expected) != len(actual) or set(expected) != {models.identity(x) for x in actual}
            or set(pending) != set(OPEN_VIEWS) & set(views.CATALOG)):
        raise ValueError("RoBo6 proposed and implemented views differ")
    return actual, pending


def _expected_reason(model, view, split):
    """Check the published input shapes and support separately from the adapter."""
    if model["kind"] != view["kind"]:
        return "requires a " + model["kind"]
    if "membership" in view and view["membership"] != split:
        return "encoder training tracks belong to another split"
    if isinstance(split, dict):
        split = split["name"]
    name = model["name"]
    original = model.get("required_view")
    if view["preprocessing"] == "source" and split != "release":
        return "fixed source statistics belong to the release comparison only"
    if model["family"] == "finetune" and view["preprocessing"] != "raw":
        return "MACHO centering requires observed unscaled magnitudes"
    fixed = {"gru_d": ["raw_masked", "magnitude_masked"], "adriano": ["magnitude"],
             "yao_training": ["yao", "yao_benchmark", "folded_observed"],
             "astromer1_finetune_dense": ["magnitude"], "astromer1_finetune_lstm": ["magnitude"],
             "astromer_lstm": ["astromer1_tokens", "astromer2_tokens"],
             "astromer_dense": ["astromer1", "astromer2"],
             "qashoa_vote": ["scattering_6", "scattering_8"]}
    if name in fixed and view["name"] not in fixed[name]:
        return f"{name} requires one of {fixed[name]}"
    if name in ("kerr_cnn", "kerr_lstm") and view["name"] != "minmax":
        return "Kerr requires the minmax magnitude and observation mask"
    if original:
        if split != "release" or view["preprocessing"] != "source" or view["name"] != original:
            return f"source requires {original} with source scaling on the release"
    elif (name in models.SOURCE_VIEWS and model["settings"].get("variant") == "code"
          and view["name"] == models.SOURCE_VIEWS[name] and view["preprocessing"] == "source"):
        return "identical to the source fit at the original width"
    if name == "astroconformer" and view["steps"] % 20:
        return "Astroconformer needs complete patches of 20 steps"
    if name == "trummer_cnn" and "padding" in model["settings"]:
        n = view["steps"] or view["maximum_width"]
        w = model["settings"]["max_width"]
        minimum = 1 + 63 * (1 + w + w**2) if model["settings"]["padding"] == "valid" else 1
        if n is not None and n < minimum:
            return "Trummer requires three complete length-64 convolutions"
        batch = model["settings"]["batch"]
        singleton = batch == 1 or (split == "release" and view["name"] != "astroconformer_disjoint"
                                    and 5676 % batch == 1)
        if singleton and n is not None and n < minimum + w**2:
            return "Trummer BatchNorm would receive one training value per feature"
    if model.get("state") == "last_observed" and view["name"] in ("scattering_6", "scattering_8"):
        return "the scattering paths have no per-step observation mask"
    return None


def _check_generated(task, split, requests, expected, *, registered):
    """Check all eligible proposals once per membership using isolated identity fixtures.

    No scores, source ledgers or settings files are produced. Use a few models at a
    time so the check need not keep the complete ledger in memory.
    """
    member = (dict(name=split) if split == "release"
              else dict(name=split, fold=0, sha256="a" * 64))
    identifiers = list(expected)
    seen = set()
    total = 0
    actual = {}
    for offset in range(0, len(identifiers), 8):
        ids = identifiers[offset:offset + 8]
        indexes = sorted({i for model in ids for i in expected[model]})
        cfg = []
        for key in ids:
            model = models.catalogue()[key]
            device = "cuda" if model["settings"].get("precision") == 16 else "cpu"
            cfg.append(dict(id=key, inputs={}, device=device, seeds=[0]))
        options = dict(models=cfg, views=[requests[i] for i in indexes],
                       splits=[member], fit_limit_seconds=1)
        if registered:
            units = model_sweep.units(task, {model_sweep.STEP: {task: options}}).items()
        else:
            units = ((None, s) for s in sweep.ADAPTERS[task].units(options))
        generated = defaultdict(list)
        lookup = {models.identity(requests[i]): i for i in indexes}
        for uid, spec in units:
            if uid is not None:
                if uid in seen:
                    raise ValueError("Duplicate generated RoBo6 key")
                seen.add(uid)
            cfg = spec["configuration"]
            view = cfg["view"]
            request = sweep.requested_view(view)
            generated[cfg["model_id"]].append(lookup[models.identity(request)])
            if (spec["split"] != split or spec["task"] != task or spec["metric"] != "accuracy"
                    or spec["lower_is_better"] is not False
                    or model_sweep._FRAMEWORK.search(spec["source"])):
                raise ValueError("Invalid generated RoBo6 measurement")
            total += 1
        actual.update(generated)
    if actual != expected:
        raise ValueError(f"Missing, unexpected or repeated RoBo6 pairs for {task} {split}")
    return dict(generated=total, generated_sha256=models.identity(actual))


def proposals(*, registered=False):
    """An index in a fit or exclusion list identifies a complete view request."""
    requests, pending = _inputs()
    information = [sweep.view_info(r) for r in requests]
    proposals = models.catalogue()
    cross = {}
    summary = {}
    for task, kind in sweep.KINDS.items():
        same_kind = [i for i, v in enumerate(information) if v["kind"] == kind]
        by_input = Counter("transformed" if information[i]["transformation"] is not None
                           else "direct" for i in same_kind)
        candidates = {k: m for k, m in proposals.items() if m["kind"] == kind}
        summary[task] = dict(views=dict(by_input), models=len(candidates),
                             pending_models=sum("requires" in m for m in candidates.values()))
        cross[task] = {}
        for split in ("release", "kirby"):
            expected, excluded, needs_inputs = {}, {}, {}
            counts, reason_counts = Counter(), Counter()
            for key, model in candidates.items():
                reasons = defaultdict(list)
                compatible = []
                for i in same_kind:
                    view = information[i]
                    reason = _expected_reason(model, view, split)
                    if "requires" not in model and sweep.incompatible(model, view, split) != reason:
                        raise ValueError(f"Check {model['name']} on {view['view_name']} for {split}")
                    if reason:
                        reasons[reason].append(i)
                        reason_counts[reason] += 1
                    else:
                        compatible.append(i)
                if reasons:
                    excluded[key] = dict(reasons)
                if "requires" in model:
                    needs_inputs[key] = compatible
                elif compatible:
                    expected[key] = compatible
                    for i in compatible:
                        counts["transformed" if information[i]["transformation"] is not None
                               else "direct"] += 1
            checked = _check_generated(task, split, requests, expected, registered=registered)
            n = sum(counts.values())
            if n != checked["generated"] or checked["generated_sha256"] != models.identity(expected):
                raise ValueError("RoBo6 generated list differs from the expected list")
            if n + sum(reason_counts.values()) + sum(map(len, needs_inputs.values())) != (
                    len(candidates) * len(same_kind)):
                raise ValueError("Unaccounted RoBo6 pair")
            summary[task][split] = dict(counts, expected=n, excluded=dict(reason_counts),
                                        pending_pairs=sum(map(len, needs_inputs.values())), **checked)
            cross[task][split] = dict(expected=expected, excluded=excluded,
                                      requires_model_inputs=needs_inputs)
    return dict(status="proposals only", release_sha256=RELEASE_DIGEST, version=sweep.VERSION,
                implementation_sha256=sweep.revision(), checked_registry=registered,
                summary=summary, models=proposals, views=requests, view_info=information,
                requires_view_inputs=pending, index="zero-based into views",
                scope="One supplied seed and device per model, per release or supplied KIRBy fold",
                incompatible_inputs={task: dict(reason=f"{task} requires a {kind}",
                    view_indexes=[i for i, v in enumerate(information) if v["kind"] != kind],
                    model_ids=[k for k, m in proposals.items() if m["kind"] != kind])
                    for task, kind in sweep.KINDS.items()}, combinations=cross)


def _requested_pairs(options, group):
    """Account for every requested seed, split and view even when another pair fits."""
    expected = set()
    excluded = []
    selected = {models.identity(q) for q in options.get("comparisons", [])}
    expected_additions = {models.identity(q) for q in options.get("augmentations", [])}
    requests = [(raw, sweep.view_info(raw)) for raw in options["views"]]
    for request in options["models"]:
        model = models.resolve(request["id"], request["inputs"])
        for (raw, view), member in product(requests, options["splits"]):
            reason = _expected_reason(model, view, member)
            if reason != sweep.incompatible(model, view, member):
                raise ValueError(f"Unexpected compatibility result for {model['name']} and {raw}")
            if reason:
                excluded.append(dict(model=request, view=raw, split=member, reason=reason))
                continue
            for seed in request["seeds"]:
                if selected:
                    descriptor = dict(model={k: v for k, v in request.items() if k != "seeds"},
                                      view=raw, split=member, seed=seed)
                    if models.identity(descriptor) not in selected:
                        continue
                expected.add(models.identity([request["id"], request["inputs"], request["device"],
                                              raw, member, seed]))
    actual = set()
    added = set()
    for spec in group.values():
        cfg = spec["configuration"]
        requested = sweep.requested_view(cfg["view"])
        if "augmentation" in cfg:
            from experiments.papers import robo6_pairs
            added.add(models.identity(robo6_pairs.original_item(spec)))
            continue
        actual.add(models.identity([cfg["model_id"], cfg["inputs"], cfg["device"], requested,
                                    spec["comparison"]["membership"], spec["seed"]]))
    if (actual != expected or added != expected_additions or len(actual) + len(added) != len(group)
            or selected and len(actual) != len(selected)):
        raise ValueError("Missing, unexpected or repeated RoBo6 fits for the supplied settings")
    if added:
        from experiments.papers import sweep_pairs
        sweep_pairs.pairs(group)
    return excluded


def specified(settings, *, registered=False):
    """Calculate exactly the requested keys. No implicit seed, device, split or limit."""
    selected = settings[model_sweep.STEP]
    fits, excluded = {}, {}
    for task in sweep.KINDS:
        if task not in selected:
            continue
        options = {k: v for k, v in selected[task].items() if k != "selection"}
        group = {}
        for spec in sweep.ADAPTERS[task].units(options):
            key = "fit__" + models.identity([model_sweep.SCHEMA, task, sweep.VERSION, spec])
            if key in group:
                raise ValueError(f"Duplicate {task} fit")
            group[key] = spec
        if registered and model_sweep.units(task, settings) != group:
            raise ValueError(f"Registered and expected {task} fits differ")
        excluded[task] = _requested_pairs(options, group)
        fits[task] = group
    if not fits:
        raise ValueError("Supply model_sweep.robo6 or model_sweep.robo6_tabular")
    if model_sweep.SMOKE in settings or settings.get("worker_smoke") or settings.get("paper3_smoke"):
        raise ValueError("Supply original settings, outside an isolated worker check")
    return dict(summary={task: len(group) for task, group in fits.items()}, fits=fits,
                excluded=excluded,
                checked_registry=registered, implementation_sha256=sweep.revision())


def check_plan(root, expected):
    """Compare a supplied list with the keys and specifications behind sweep-report."""
    from experiments.papers import ledger

    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    if (settings.get("worker_smoke") or model_sweep.SMOKE in settings
            or Path(current.state["root"]).resolve() != root.resolve()):
        raise ValueError("Expected the original Papers ledger at its recorded path")
    for task, group in expected["fits"].items():
        name = model_sweep.PREFIX + task
        entry = current.state["rows"].get(name)
        step = current.stage_of(entry, model_sweep.STEP) if entry else None
        if (not step or entry["kind"] != model_sweep.STEP or entry["dataset"] != task
                or step["units"].keys() != group.keys()
                or model_sweep.units(task, settings) != group):
            raise ValueError(f"Planned {task} fits differ from supplied settings")


def isolated_source(root, settings, expected):
    """Create only a new, closed RoBo6 source with its own cache and no pointer."""
    from experiments.papers import ledger, plan

    if (settings.keys() != {model_sweep.STEP}
            or settings[model_sweep.STEP].keys() != expected["fits"].keys()
            or any("selection" in v for v in settings[model_sweep.STEP].values())):
        raise ValueError("Supply only RoBo6 model_sweep requests for the isolated source")
    root = root.resolve()
    if any((p / ledger.SETTINGS_NAME).exists() for p in root.parents):
        raise ValueError("Choose a fresh folder outside existing ledgers")
    st = ledger.default_settings(root / "cache", None)
    st["open"] = {step: False for step in st["open"]}
    st["open"][model_sweep.STEP] = False
    st[model_sweep.STEP] = settings[model_sweep.STEP]
    entries = dict(plan.sweep_rows(st))
    if entries.keys() != {model_sweep.PREFIX + t for t in expected["fits"]}:
        raise ValueError("Unexpected RoBo6 tasks in the isolated plan")
    root.mkdir(parents=True, exist_ok=False)
    ledger.PapersLedger(root).init(entries, st, pointer=False)
    check_plan(root, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, help="Check specific requested model_sweep settings")
    parser.add_argument("--registered", action="store_true", help="Also verify the shared registry")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--isolated-source", type=Path, help="Create a new closed source for sweep-smoke")
    mode.add_argument("--check-run", type=Path, help="Compare with an existing plan without changing it")
    parser.add_argument("--output", type=Path, required=True, help="A new diagnostic JSON file")
    args = parser.parse_args()
    if args.isolated_source or args.check_run:
        if not (args.registered and args.settings):
            parser.error("Supply --registered and --settings to check ledger keys")
        if args.output.resolve().is_relative_to((args.isolated_source or args.check_run).resolve()):
            parser.error("Write the diagnostic output outside the ledger")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.registered:
        for task, adapter in sweep.ADAPTERS.items():
            if model_sweep.ADAPTERS.get(task) is not adapter:
                raise ValueError(f"Coordinator must register the RoBo6 adapter for {task}")
    if args.settings:
        settings = json.loads(args.settings.read_text())
        record = specified(settings, registered=args.registered)
        if args.isolated_source:
            isolated_source(args.isolated_source, settings, record)
        elif args.check_run:
            check_plan(args.check_run, record)
    else:
        record = proposals(registered=args.registered)
    with args.output.open("x") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
    print(json.dumps(dict(output=str(args.output), summary=record["summary"],
                          implementation_sha256=record["implementation_sha256"])))


if __name__ == "__main__":
    main()
