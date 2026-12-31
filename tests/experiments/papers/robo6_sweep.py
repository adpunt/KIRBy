"""Two RoBo6 inputs for the Papers ledger. Every request names its settings."""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re

from . import robo6_models as models
from .robo6_models import encoded, identity

SCRIPT = Path(__file__).resolve().with_name("robo6_fit.py")
VERSION = "robo6-standalone-and-additions-2"
KINDS = {"robo6": "sequence", "robo6_tabular": "vector"}
TRANSFORMATIONS = ("quant", "tsfresh_all", "tsf_set", "tsfresh_selected",
                   "catch22", "signatures")
PCA = "tsfresh_selected_pca42"
SHA256 = re.compile("[0-9a-f]{64}")


@lru_cache(maxsize=1)
def revision():
    """Bind the fit to the imported implementation, including local changes."""
    here = SCRIPT.parent
    repo = here.parents[2]
    files = [here / f"robo6_{suffix}.py" for suffix in
             ("data", "sweep", "features", "fit", "models", "networks", "torch",
              "views", "embeddings", "signals", "periodic", "pairs", "transfer")]
    files += [models.SERIES, here.parent / "dataset_policy.py"]
    files += [repo / "src" / "kirby" / f"{name}.py" for name in (
        "find_best_hybrid", "hybrid", "models/dnn", "models/_es_split", "models/ts_defaults",
        "models/ts_fcn", "models/ts_common", "models/ts_kernels", "models/ts_quant",
        "models/ts_series", "models/ts_series_networks",
        "timeseries/transform_per_series", "timeseries/transform_base",
        "timeseries/transform_kernels", "timeseries/preprocess")]
    return identity({str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in files})


def _nonempty(request, key):
    seq = request.get(key)
    if not isinstance(seq, list) or not seq or len({encoded(s) for s in seq}) != len(seq):
        raise ValueError(f"Supply a nonempty list of distinct {key}")
    return seq


def _split(member):
    if member == {"name": "release"}:
        return
    if (not isinstance(member, dict) or member.keys() != {"name", "fold", "sha256"}
            or member["name"] not in ("kirby", "validation") or type(member["fold"]) is not int
            or member["fold"] < 0 or not isinstance(member["sha256"], str)
            or not SHA256.fullmatch(member["sha256"])):
        raise ValueError("Supply release membership or a numbered KIRBy fold with SHA-256")


def view_request(name, preprocessing, settings, transformation, *, membership=None):
    request = dict(name=name, preprocessing=preprocessing, settings=settings,
                   transformation=transformation)
    if membership is not None:
        request["membership"] = membership
    return request


def requested_view(view):
    return view_request(view.get("source_name", view["name"]), view["preprocessing"], view["settings"],
                        view["transformation"], membership=view.get("membership"))


def _maximum_width(method, width):
    """Bound vector width before fitting, independently of training-only selection."""
    if method is None:
        return width
    if method == "tsf_set":
        return 7 * 3 * width
    if method == "catch22":
        return 22 * width
    if method == PCA:
        return 42
    if method == "signatures":
        # transform_kernels.n_signature_features with depth 4 and window depth 3.
        return 15 * sum((width + 1) ** level for level in range(1, 5))
    # QUANT and tsfresh require a probe using the deployed library version.
    return None


def _track_fields(name, settings):
    """Name each dependency beyond the measurements in one part, before conversion."""
    fields = []
    if (settings.get("period") == "supplied" or "period_to_steps" in settings
            or name in {"yao", "yao_benchmark", "folded_observed", "folded_phase",
                        "folded_phase_benchmark", "mean_8_harmonics", "period",
                        "log_period", "magnitude_stats", "period_ratio"}):
        fields.append("period")
    if name in ("part_context", "conditions"):
        fields.extend(["part_index", "part_count"])
    return fields


def track_fields(config):
    """An addition can introduce a need for the complete track on its own."""
    fields = list(config["view"]["track_fields"])
    for donor in config.get("augmentation", {}).get("donors", ()):
        for field in donor["view"].get("track_fields", ()):
            if field not in fields:
                fields.append(field)
    return fields


def view_info(request):
    from . import robo6_views as views

    if (not isinstance(request, dict)
            or request.keys() - {"membership"} != {"name", "preprocessing", "settings", "transformation"}
            or not isinstance(request["name"], str) or request["name"] not in views.CATALOG
            or not isinstance(request["settings"], dict)):
        raise ValueError("Expected a named RoBo6 view and explicit settings")
    name, method = request["name"], request["transformation"]
    if "membership" in request:
        if not name.startswith("astroconformer_disjoint"):
            raise ValueError("Only the disjoint encoder needs fold-specific training tracks")
        _split(request["membership"])
    definition = views.CATALOG[name]
    views.validate_view(name, request["preprocessing"], request["settings"])
    if method is not None and (method not in (*TRANSFORMATIONS, PCA) or definition.steps is None):
        raise ValueError("A sequence transformation requires a single sequence view")
    steps = definition.steps if method is None else None
    # The shared inventory compares view.name with the standalone input name.
    # Keep the original sequence separately for extraction and restart.
    display = name if method is None else f"{name}__{method}"
    return dict(request, name=display, source_name=name, kind="sequence" if steps is not None else "vector",
                track_fields=_track_fields(name, request["settings"]),
                source=definition.source, steps=steps, source_steps=definition.steps,
                width=definition.width if method is None else None,
                maximum_width=_maximum_width(method, definition.width),
                coordinates=definition.coordinates,
                embedding=definition.embedding,
                view_name=display)


def view_candidates():
    """All concrete proposals, including one vector factory per sequence and method."""
    from . import robo6_views as views

    for name, definition in views.CATALOG.items():
        methods = [None] if definition.steps is None else [None, *TRANSFORMATIONS, PCA]
        for settings in views.variants(name):
            for rule in definition.preprocessing:
                for method in methods:
                    yield view_request(name, rule, settings, method)


def incompatible(model, view, split):
    """Return the exact reason that the comparison is undefined, if any."""
    from . import robo6_networks as networks

    if model["kind"] != view["kind"]:
        return "requires a sequence" if model["kind"] == "sequence" else "requires a vector"
    if "membership" in view and view["membership"] != split:
        return "encoder training tracks belong to another split"
    if isinstance(split, dict):
        split = split["name"]
    name, steps, settings = model["name"], view["steps"], model["settings"]
    if view["preprocessing"] == "source" and split != "release":
        return "fixed source statistics belong to the release comparison only"
    if model["family"] == "finetune" and view["preprocessing"] != "raw":
        return "MACHO centering requires observed unscaled magnitudes"
    if model.get("fixed_inputs") and view["name"] not in model["fixed_inputs"]:
        return f"{name} requires one of {model['fixed_inputs']}"
    if model.get("fixed_view") and view["name"] != model["fixed_view"]:
        return "Kerr requires the minmax magnitude and observation mask"
    if model.get("source_only"):
        if (split != "release" or view["preprocessing"] != "source"
                or view["name"] != model["required_view"]):
            return f"source requires {model['required_view']} with source scaling on the release"
    elif (name in models.SOURCE_VIEWS and settings.get("variant") == "code"
          and split == "release" and view["preprocessing"] == "source"
          and view["name"] == models.SOURCE_VIEWS[name]):
        return "identical to the source fit at the original width"
    if model["family"] == "network_source":
        samples = 5676 if split == "release" and view["name"] != "astroconformer_disjoint" else None
        return networks.incompatible(name, steps, view["maximum_width"], settings, samples=samples)
    if model.get("state") == "last_observed" and view["name"].startswith("scattering_"):
        return "the scattering paths have no per-step observation mask"
    if model["family"] == "interval" and steps < settings.get("min interval", 3):
        return "shorter than the minimum interval"
    if model["family"] == "convolution" and steps < 9:
        return "shorter than the nine-step filters"
    return None


def _resolve_model(request, kind):
    if not isinstance(request, dict) or request.keys() != {"id", "inputs", "device", "seeds"}:
        raise ValueError("Specify model id, inputs, device and seeds")
    model = models.resolve(request["id"], request["inputs"])
    if model["kind"] != kind:
        raise ValueError(f"{model['name']} requires a {model['kind']} input")
    device = request["device"]
    neural = (model["family"] in ("network", "network_source", "transfer")
              or model.get("constructor") == "network" or model["name"] in ("dnn", "fcn"))
    if device not in ("cpu", "cuda") or (device == "cuda" and not neural):
        raise ValueError("Supply cpu for a CPU model, cpu or cuda for a network")
    if device != "cuda" and model["settings"].get("precision") == 16:
        raise ValueError("The 16-bit source comparison needs CUDA")
    for seed in _nonempty(request, "seeds"):
        members = model["settings"].get("networks in ensemble", model["settings"].get("members", 1))
        if type(seed) is not int or not 0 <= seed <= 2**32 - members:
            raise ValueError("Expected 32-bit integer seeds for every member")
        if model["name"] in ("MiniRocket", "MultiRocket") and seed >= 2**31:
            raise ValueError("aeon converts this seed to signed int32. Supply 0 through 2147483647")
    return model


def _make_spec(task, request, model, view, member, seed, limit):
    from .robo6_data import RELEASE_DIGEST

    config = dict(model=model, model_id=request["id"], inputs=request["inputs"],
                  device=request["device"], view=view)
    comparison = dict(input_kind="per_series", tabular_transformation=KINDS[task] == "vector",
                      membership=member, release_sha256=RELEASE_DIGEST, version=VERSION,
                      implementation_sha256=revision(), source_only=model.get("source_only", False),
                      fixed_view=model.get("fixed_view"),
                      requires_gpu=(request["device"] == "cuda" or
                                    view["settings"].get("encoder_device") == "cuda"))
    spec = dict(task=task, model=model["name"], view=view["view_name"], seed=seed,
                configuration=config, comparison=comparison, metric="accuracy",
                lower_is_better=False, split=member["name"], source=model["source"],
                preprocessing=view["preprocessing"], fit_limit_seconds=limit)
    if "fold" in member:
        spec["fold"] = member["fold"]
    return spec


def _units(task, options):
    from . import robo6_pairs as pairs

    required = {"models", "views", "splits", "fit_limit_seconds"}
    if (task not in KINDS or not isinstance(options, dict)
            or set(options) - {"priority", "mem", "comparisons", "augmentations"} != required):
        raise ValueError(f"Supply RoBo6 {sorted(required)}")
    limit = options["fit_limit_seconds"]
    if type(limit) not in (float, int) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("Supply positive finite fit_limit_seconds")
    splits = _nonempty(options, "splits")
    for member in splits:
        _split(member)
    if len({(s["name"], s.get("fold")) for s in splits}) != len(splits):
        raise ValueError("Repeated RoBo6 fold")
    kind = KINDS[task]
    views = [view_info(r) for r in _nonempty(options, "views")]
    if any(v["kind"] != kind for v in views):
        raise ValueError(f"{task} requires {kind} views")
    if len(splits) > 1 and any(v["name"].startswith("astroconformer_disjoint") and "membership" not in v
                               for v in views):
        raise ValueError("Specify the membership for each disjoint encoder training list")
    requested = ({encoded(x) for x in _nonempty(options, "comparisons")}
                 if "comparisons" in options else None)
    additions = {}
    if "augmentations" in options:
        for item in _nonempty(options, "augmentations"):
            additions.setdefault(encoded(item["base"]), []).append(item)
    owed = set()
    emitted = set()
    used_views, used_splits = set(), set()
    for mr in _nonempty(options, "models"):
        model = _resolve_model(mr, kind)
        used = False
        reasons = set()
        for i, view in enumerate(views):
            for j, member in enumerate(splits):
                reason = incompatible(model, view, member)
                if reason:
                    reasons.add(reason)
                    continue
                for seed in mr["seeds"]:
                    spec = _make_spec(task, mr, model, view, member, seed, limit)
                    if requested is not None or additions:
                        key = encoded(pairs.from_spec(spec))
                        if requested is not None and key not in requested:
                            continue
                        if requested is not None:
                            requested.remove(key)
                        if additions:
                            emitted.add(key)
                            for item in additions.get(key, ()):
                                if "features" not in item["donor"]:
                                    owed.add(encoded(dict(item["base"], view=item["donor"])))
                    used = True
                    used_views.add(i)
                    used_splits.add(j)
                    yield spec
                    if additions:
                        for item in additions.get(key, ()):
                            yield pairs.augmented(spec, item)
        if not used:
            raise ValueError(f"No compatible view for {model['name']}: {sorted(reasons)}")
    if len(used_views) != len(views) or len(used_splits) != len(splits):
        raise ValueError("A requested RoBo6 view or split has no compatible fit")
    if requested or set(additions) - emitted or owed - emitted:
        raise ValueError("Missing a requested RoBo6 comparison, starting fit or standalone donor")


def validate(task, spec):
    """Reconstruct a single spec in the worker without touching the shared registry."""
    try:
        config = spec["configuration"]
        view = config["view"]
        requested = requested_view(view)
        model = dict(id=config["model_id"], inputs=config["inputs"],
                     device=config["device"], seeds=[spec["seed"]])
        options = dict(models=[model], views=[requested],
                       splits=[spec["comparison"]["membership"]],
                       fit_limit_seconds=spec["fit_limit_seconds"])
        expected, = _units(task, options)
        if "augmentation" in config:
            from . import robo6_pairs as pairs
            expected = pairs.augmented(expected, pairs.original_item(spec))
        if encoded(spec) != encoded(expected):
            raise ValueError("Mismatched RoBo6 specification")
    except (TypeError, KeyError) as exc:
        raise ValueError("Incomplete RoBo6 specification") from exc


def check_requested(task, spec, options):
    """Reject a fit removed during execution, without building the whole plan again."""
    validate(task, spec)
    from . import robo6_pairs as pairs
    config = spec["configuration"]
    view = config["view"]
    request = requested_view(view)
    model = {k: config[k] for k in ("device", "inputs")}
    model["id"] = config["model_id"]
    def matches(item):
        return (encoded({k: v for k, v in item.items() if k != "seeds"}) == encoded(model)
                and encoded(spec["seed"]) in map(encoded, _nonempty(item, "seeds")))
    if (not isinstance(options, dict)
            or set(options) - {"priority", "mem", "selection", "comparisons", "augmentations"}
            != {"models", "views", "splits", "fit_limit_seconds"}
            or ("comparisons" in options and encoded(pairs.from_spec(spec)) not in
                map(encoded, _nonempty(options, "comparisons")))
            or ("augmentation" in config and encoded(pairs.original_item(spec)) not in
                map(encoded, options.get("augmentations", ())))
            or encoded(options["fit_limit_seconds"]) != encoded(spec["fit_limit_seconds"])
            or encoded(request) not in map(encoded, _nonempty(options, "views"))
            or encoded(spec["comparison"]["membership"]) not in map(
                encoded, _nonempty(options, "splits"))
            or sum(matches(item) for item in _nonempty(options, "models")) != 1):
        raise ValueError("RoBo6 fit no longer matches the requested settings")
    if "augmentation" in config:
        item = pairs.original_item(spec)
        if "features" not in item["donor"]:
            other = dict(item["base"], view=item["donor"])
            if (encoded(item["donor"]) not in map(encoded, options["views"])
                    or ("comparisons" in options and encoded(other) not in
                        map(encoded, options["comparisons"]))):
                raise ValueError("RoBo6 standalone donor was removed")


class Series:
    SCRIPT = SCRIPT
    VERSION = VERSION
    TASK = "robo6"

    @classmethod
    def units(cls, options):
        return _units(cls.TASK, options)

    @classmethod
    def command(cls, py, task, spec, output):
        if task != cls.TASK:
            raise ValueError("Wrong RoBo6 task")
        validate(task, spec)
        return [py, "-u", str(cls.SCRIPT), task, encoded(spec), str(output)]


class Tabular(Series):
    TASK = "robo6_tabular"


ADAPTERS = {adapter.TASK: adapter for adapter in (Series, Tabular)}
