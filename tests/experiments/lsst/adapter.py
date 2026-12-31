"""Enumerate LSST fits without loading curves or starting a search.

The catalogue names each source setting separately. The caller supplies all
model seeds, preprocessing choices, split identities, open inputs and limits.
"""
import hashlib
import json
import math
from pathlib import Path
import re


SCRIPT = Path(__file__).with_name("fit.py").resolve()
VERSION = "lsst-single-view-2"
KINDS = {"lsst": "grid", "lsst_tabular": "vector"}
PREPROCESSING = ("raw_float64", "raw_float32", "train_mean_sd")
SCALER = "_feature_scaler"
VECTOR_PREPROCESSING = PREPROCESSING + tuple(p + SCALER for p in PREPROCESSING)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def catalogue():
    from . import models, views

    def index(module):
        result = {}
        for candidate in module.candidates():
            candidate = json.loads(encoded(candidate))
            key = identity(candidate)
            if (key in result or candidate["kind"] not in KINDS.values()
                    or not candidate["name"] or not candidate["source"]
                    or not isinstance(candidate["settings"], dict)):
                raise ValueError(f"Invalid or duplicate LSST candidate {candidate}")
            result[key] = candidate
        return result
    return index(models), index(views)


def input_restriction(view, split, preprocessing):
    """Restrictions on the input itself also apply to fitted feature counts."""
    from . import views

    if split == "validation" and views.source_view(view)["name"] == "plasticc_context_specz":
        return "Spectroscopic redshift is present in the archive but unverified at prediction time"
    if view["kind"] == "grid" and preprocessing.endswith(SCALER):
        return "KIRBy FeatureScaler requires a vector after extraction"
    if (views.source_view(view).get("original_observations")
            and preprocessing.removesuffix(SCALER) != "raw_float64"):
        return "PLAsTiCC uses original observations, not preprocessed archive flux"
    if split != "archive" and views.has_archive_exposure(view):
        return "checkpoint exposed to UEA training curves, regrouped held-out membership unverified"
    return None


def incompatible(model, view, split, preprocessing):
    from . import views

    if model["kind"] != view["kind"]:
        return ("needs a sequence with positions" if model["kind"] == "grid"
                else "needs one vector per curve")
    issue = input_restriction(view, split, preprocessing)
    if issue:
        return issue
    if split != "archive" and model["family"] == "mantis":
        return "checkpoint exposed to UEA training curves, regrouped held-out membership unverified"
    if model.get("source_only") and (view["name"] != "raw" or split != "archive"
                                     or preprocessing != "raw_float64"):
        return "source comparison requires the original archive flux and file membership"
    if model.get("raw_only") and view["name"] != "raw":
        return "requires the six original channels"
    if model.get("min_features") and model["kind"] == "grid":
        width = views.estimated_width(view)
        if width is not None and width < model["min_features"]:
            return f"requires at least {model['min_features']} features per step"
    if model["name"] == "SVP-T":
        width = views.estimated_width(view)
        if width is None and view["name"] == "shapelet_profiles":
            width = 168  # One rank for each of 14 classes and six bands plus its validity.
        if width is not None and (width <= 1 or 6 * width > model["settings"]["centers"]):
            return "SVP-T divides by width - 1 and needs at least one center at each window length"
    if model["name"] == "HC1":
        name = view["name"]
        # All unscaled u bands have positive MAD. The archive scaler was checked
        # separately. Recheck a regrouped and rescaled fold at fit time.
        shared_mask = name == "excursions" and (split == "archive" or preprocessing != "train_mean_sd")
        if (shared_mask or view.get("original_observations") or name.startswith(("prototype_", "swt_"))
                or name in {"level_excess", "level_excess_local", "variability", "shape", "sfa_positions",
                            "bayesian_blocks", "bayesian_blocks_calibrated", "bazin_grid",
                            "bazin_prefix", "index_gp", "moment_grid", "rocket_grid", "minirocket_grid"}):
            return ("HC1 fits shapelets separately per feature. A fixed position mask or a mask "
                    "constant within each curve gives constant distances rejected by Rotation Forest")
    return None


def _sequence(obj, key):
    values = obj[key]
    if not isinstance(values, list) or not values or len({encoded(x) for x in values}) != len(values):
        raise ValueError(f"Supply distinct LSST {key} as a nonempty list")
    return values


def _resolve(module, index, request, kind, *, model):
    expected = {"id", "inputs", "seeds"} if model else {"id", "inputs", "seed"}
    if not isinstance(request, dict) or request.keys() != expected:
        raise ValueError(f"LSST candidate needs {sorted(expected)}")
    candidate = index.get(request["id"])
    if candidate is None or candidate["kind"] != kind:
        raise ValueError(f"Unknown LSST {kind} candidate {request['id']}")
    inputs = request["inputs"]
    if not isinstance(inputs, dict) or inputs.keys() != set(candidate.get("requires", ())):
        raise ValueError(f"{candidate['name']} requires {candidate.get('requires', [])}")
    if inputs:
        candidate = module.resolve(candidate, inputs)
    if not model and (type(request["seed"]) is not int or not 0 <= request["seed"] < 2 ** 32):
        raise ValueError("Invalid LSST view seed")
    if model:
        for seed in _sequence(request, "seeds"):
            if (type(seed) is not int or not 0 <= seed < 2 ** 32
                    or seed != candidate.get("seed", seed)):
                raise ValueError(f"Invalid seed for {candidate['name']}")
    return candidate


def _split(split):
    if split == {"name": "archive"}:
        return
    if (not isinstance(split, dict) or split.keys() != {"name", "fold", "sha256"}
            or split["name"] not in ("kirby", "validation") or type(split["fold"]) is not int
            or split["fold"] < 0 or not isinstance(split["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", split["sha256"])):
        raise ValueError("Expected archive membership or a numbered KIRBy or validation fold with SHA-256")


def _research_views(options, models):
    """Optional limits apply to additional models only, never to Full defaults.

    Match complete view requests. Two settings or seeds of one view may have
    different eligibility. These limits belong to the plan, never to a fit ID.
    """
    limits = options.get("research_views", {})
    if not isinstance(limits, dict):
        raise ValueError("Expected LSST research_views keyed by model ID")
    requested = {m["id"] for m in options["models"]}
    available = {encoded(v) for v in options["views"]}
    result = {}
    for mid in limits:
        if mid not in requested or mid not in models:
            raise ValueError("A research request names an absent LSST model")
        if models[mid]["family"] in ("kirby", "kirby_series"):
            raise ValueError("Full defaults require every compatible standalone view")
        choices = {encoded(v) for v in _sequence(limits, mid)}
        if not choices <= available:
            raise ValueError("Supply exact LSST research views, including settings and seed")
        result[mid] = choices
    return result


def specification(task, mr, m, vr, v, s, p, seed, device, limit):
    """Format a single resolved comparison, independent of the request list."""
    from .data import DIGEST
    from . import views

    config = dict(model=m, view=v, device=device,
                  model_inputs=mr["inputs"], view_inputs=vr["inputs"],
                  model_id=mr["id"], view_id=vr["id"], view_seed=vr["seed"])
    source = views.source_view(v)
    extra = bool(source.get("original_observations"))
    comparison = dict(input_kind="per_series", additional_observations=extra,
                      input_coordinates=list(views.coordinates(source)),
                      checkpoint_exposure=views.has_archive_exposure(v)
                      or m["family"] == "mantis",
                      tabular_transformation=v["kind"] == "vector",
                      archive_sha256=DIGEST, membership=s,
                      source_only=bool(m.get("source_only")),
                      version=VERSION)
    spec = dict(task=task, model=m["name"], view=v["name"], metric="accuracy",
                lower_is_better=False, seed=seed, configuration=config,
                source="PLAsTiCC on UEA LSST objects" if extra else "UEA LSST",
                comparison=comparison, split=s["name"],
                preprocessing=p, fit_limit_seconds=limit)
    if "fold" in s:
        spec["fold"] = s["fold"]
    return spec


def _standalone(task, options):
    from . import models, views

    required = {"models", "views", "splits", "preprocessing", "device", "fit_limit_seconds"}
    if (not isinstance(options, dict) or set(options) - {"mem", "priority", "research_views"} != required
            or options["device"] not in ("cpu", "cuda")):
        raise ValueError(f"Expected LSST settings {sorted(required)} with device cpu or cuda")
    limit = options["fit_limit_seconds"]
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("Supply a finite positive fit_limit_seconds")
    splits = _sequence(options, "splits")
    for split in splits:
        _split(split)
    if len({(s["name"], s.get("fold")) for s in splits}) != len(splits):
        raise ValueError("Repeated LSST fold")
    preprocessing = _sequence(options, "preprocessing")
    kind = KINDS[task]
    valid = VECTOR_PREPROCESSING if kind == "vector" else PREPROCESSING
    if any(p not in valid for p in preprocessing):
        raise ValueError(f"Unknown LSST {kind} preprocessing")
    mi, vi = catalogue()
    requested = _sequence(options, "models")
    available = _sequence(options, "views")
    resolved = [_resolve(views, vi, r, kind, model=False) for r in available]
    limits = _research_views(options, mi)
    used_views = set()
    for mr in requested:
        m = _resolve(models, mi, mr, kind, model=True)
        requested_views = limits.get(mr["id"])
        used = set()
        for index, (vr, v) in enumerate(zip(available, resolved)):
            if requested_views is not None and encoded(vr) not in requested_views:
                continue
            for s in splits:
                for p in preprocessing:
                    if incompatible(m, v, s["name"], p):
                        continue
                    used.add(encoded(vr))
                    used_views.add(index)
                    for seed in mr["seeds"]:
                        yield specification(task, mr, m, vr, v, s, p, seed, options["device"], limit)
        if not used:
            raise ValueError(f"No compatible input or split for {m['name']}")
        if requested_views is not None and used != requested_views:
            raise ValueError(f"An explicit research view has no compatible split for {m['name']}")
    if len(used_views) != len(available):
        raise ValueError("A requested LSST view has no compatible model")


def _units(task, options):
    """Every requested addition has a separate, unchanged fit of the starting view."""
    if not isinstance(options, dict) or "augmentation_tests" not in options:
        yield from _standalone(task, options)
        return
    from . import augment

    requests = _sequence(options, "augmentation_tests")
    base = {k: v for k, v in options.items() if k != "augmentation_tests"}
    yield from augment.pairs(task, base, requests, _standalone(task, base))


def validate(task, spec):
    """Reconstruct the exact single comparison before accepting a command."""
    c = spec["configuration"]
    opts = dict(models=[dict(id=c["model_id"], inputs=c["model_inputs"], seeds=[spec["seed"]])],
                views=[dict(id=c["view_id"], inputs=c["view_inputs"], seed=c["view_seed"])],
                splits=[spec["comparison"]["membership"]], preprocessing=[spec["preprocessing"]],
                device=c["device"], fit_limit_seconds=spec["fit_limit_seconds"])
    if "augmentation" in c:
        opts["augmentation_tests"] = [dict(base=opts["views"][0], model_ids=[c["model_id"]],
                                           donors=[d["request"] for d in c["augmentation"]["donors"]],
                                           admission=c["augmentation"]["admission"])]
        _, expected = _units(task, opts)
    else:
        expected, = _units(task, opts)
    if encoded(expected) != encoded(spec):
        raise ValueError("Mismatched LSST fit specification")


class Series:
    SCRIPT = SCRIPT
    VERSION = VERSION
    TASK = "lsst"

    @classmethod
    def units(cls, options):
        return _units(cls.TASK, options)

    @classmethod
    def command(cls, py, task, spec, output):
        if task != cls.TASK:
            raise ValueError("Wrong LSST input")
        return [py, "-u", str(cls.SCRIPT), task, encoded(spec), str(output)]


class Tabular(Series):
    TASK = "lsst_tabular"


ADAPTERS = {a.TASK: a for a in (Series, Tabular)}
