"""Two BEANS adapters for isolated review. Registration belongs to the coordinator."""
from functools import lru_cache
import math
from pathlib import Path

from experiments.beans import catalog, data, models
from experiments.beans.catalog import require

SCRIPT = Path(__file__).resolve().parents[1] / "beans" / "fit.py"
VERSION = "beans-single-view-1"


@lru_cache(maxsize=1)
def revision():
    base = SCRIPT.parents[3]
    files = [p for p in SCRIPT.parent.glob("*.py") if not p.name.startswith(("test_", "conftest"))]
    files += [Path(__file__).resolve(), Path(__file__).with_name("c21_hybrid.py"),
              Path(__file__).with_name("crop_models.py")]
    files.extend(SCRIPT.parent.parent / p for p in ("lsst/models.py", "lsst/model_predict.py",
        "lsst/view_aeon.py", "lsst/views.py", "framework/f41_per_series_model_scores.py"))
    files.extend(base / "src" / "kirby" / (p + ".py") for p in (
        "datasets/per_series", "datasets/per_series_beans_bats", "find_best_hybrid", "hybrid",
        "models/dnn", "models/ts_defaults", "models/ts_series", "models/ts_series_networks",
        "models/ts_quant", "models/ts_common", "models/ts_fcn", "timeseries/transform_per_series",
        "timeseries/transform_base", "timeseries/transform_kernels"))
    return data.digest({str(p.relative_to(base)): data.checksum(p) for p in files})


def _request(view, seed):
    return dict(id=data.digest(view["request"]), inputs={}, seed=seed)


def _seed(seed):
    require(type(seed) is int and 0 <= seed < 2**32, "Supply a nonnegative 32-bit seed")
    return seed


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def single(task, fit, member):
    data.validate_partition(member)
    require(set(fit) == {"view", "model", "seed", "view_seed", "preprocessing", "device",
                         "matrix_gib", "fit_limit_seconds", "additions"}, "Specify every BEANS fit setting")
    view = catalog.describe(fit["view"])
    require(view["kind"] == catalog.KINDS[task], "Wrong BEANS task for this input")
    diagnostic = member["name"] == "smoke"
    model, rule = fit["model"], fit["preprocessing"]
    models.validate(model, view, fit["device"], diagnostic)
    if member["name"] == "released_validation":
        inputs = [fit["view"]]
        if "second_view" in model["settings"]:
            inputs.append(model["settings"]["second_view"])
        require(all(v["name"] not in catalog.OOF for v in inputs),
                "Supervised bat features require recording-disjoint validation")
        require(model["settings"].get("scaling") != "training_max" or rule == "finite",
                "Training-only image scaling requires original spectral input")
    elif model["settings"].get("scaling") == "published_batch":
        require(diagnostic, "Batch-dependent scaling belongs to the separate released comparison")
    require(rule in catalog.PREPROCESSING, "Specify BEANS preprocessing")
    if model["family"] == "audio":
        from experiments.beans.networks import FIXED
        if model["name"] in FIXED:
            require(rule == "finite", "Fixed audio classifiers use their own preprocessing")
    if model["family"] == "beans":
        require(rule == "standardize", "The published vector classifiers require training scaling")
    require(_positive(fit["matrix_gib"]) and _positive(fit["fit_limit_seconds"]),
            "Specify a positive fit limit and feature matrix limit")
    request = _request(view, _seed(fit["view_seed"]))
    config = dict(model=model, view=view, view_id=request["id"], view_inputs=request["inputs"],
                  view_seed=request["seed"], device=fit["device"], matrix_gib=fit["matrix_gib"],
                  revision=revision(), inputs_sha256=data.CHECKSUMS, diagnostic=diagnostic)
    spec = dict(model=model["name"], view=view["name"], metric="accuracy", source=data.SOURCE,
                split=member["name"], seed=_seed(fit["seed"]), lower_is_better=False,
                preprocessing=rule, configuration=config, fit_limit_seconds=fit["fit_limit_seconds"],
                comparison=dict(membership=member, target="Emitter", class_order=list(data.LABELS)))
    if "fold" in member:
        spec["fold"] = member["fold"]
    return spec


def paired(spec, item):
    config = spec["configuration"]
    require(isinstance(item, dict) and set(item) == {"view", "view_seed", "budget"},
            "Specify one BEANS addition with its seed and budget")
    donor, base = catalog.describe(item["view"]), config["view"]
    catalog.check_addition(base, donor)
    models.validate(config["model"], base, config["device"], config["diagnostic"], paired=True)
    budget = item["budget"]
    require(catalog.positive(budget), "Positive BEANS augmentation budget required")
    if donor["width"] is not None and budget < donor["width"]:
        require(donor["kind"] == "vector" and donor["width"] > 2,
                "Narrow and per-series additions must be intact")
    extra = dict(admission=dict(method="all", augmentation_budget=budget),
                 donors=[dict(view=donor, request=_request(donor, _seed(item["view_seed"])), shared=[])])
    return dict(spec, configuration=dict(config, augmentation=extra),
                comparison=dict(spec["comparison"], augmentation="kirby_c21_admission_1",
                                unaugmented_sha256=data.digest(spec)))


def check_spec(task, spec):
    """Rebuild a single spec without trusting derived settings or the code revision."""
    c = spec["configuration"]
    member = spec["comparison"]["membership"]
    fit = dict(view=c["view"]["request"], model=c["model"], seed=spec["seed"], view_seed=c["view_seed"],
               preprocessing=spec["preprocessing"], device=c["device"], matrix_gib=c["matrix_gib"],
               fit_limit_seconds=spec["fit_limit_seconds"], additions=[])
    rebuilt = single(task, fit, member)
    if "augmentation" in c:
        donor, = c["augmentation"]["donors"]
        rebuilt = paired(rebuilt, dict(view=donor["view"]["request"], view_seed=donor["request"]["seed"],
                                      budget=c["augmentation"]["admission"]["augmentation_budget"]))
    require(data.encode(spec) == data.encode(rebuilt), "BEANS fit settings or implementation changed")


class Adapter:
    SCRIPT = SCRIPT
    VERSION = VERSION

    def __init__(self, task):
        self.task = task

    def units(self, options):
        require(isinstance(options, dict) and options.keys() == {"partitions", "fits"}
                and all(isinstance(v, list) and v for v in options.values()),
                "Supply BEANS validation partitions and explicit fits")
        for member in options["partitions"]:
            requested = [single(self.task, fit, member) for fit in options["fits"]]
            identities = {data.digest(s) for s in requested}
            require(len(identities) == len(requested), "Duplicate starting fit")
            for base, fit in zip(requested, options["fits"]):
                yield base
                require(isinstance(fit["additions"], list), "Specify a list of separate BEANS additions")
                for item in fit["additions"]:
                    comparison = paired(base, item)
                    donor_fit = dict(fit, view=item["view"], view_seed=item["view_seed"], additions=[])
                    donor_spec = single(self.task, donor_fit, member)
                    require(data.digest(donor_spec) in identities,
                            "Missing standalone fit for this BEANS addition")
                    yield comparison

    def command(self, py, task, spec, output):
        require(task == self.task, "Wrong BEANS task")
        return [py, str(self.SCRIPT), "--task", task, "--spec", data.encode(spec), "--output", str(output)]


ADAPTERS = {task: Adapter(task) for task in catalog.KINDS}
