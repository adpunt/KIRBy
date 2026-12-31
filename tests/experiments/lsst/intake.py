"""Review LSST inputs by physical meaning and classifiers by source before planning fits.

Nothing here chooses which inputs, seeds, folds or settings to run. A family
groups variants for discussion only. Each fit still uses its exact input.
"""
from . import adapter, views


_ARCHIVE = {
    "flux": ("raw",),
    "local level and excess": ("level_excess", "level_excess_local"),
    "variability over the curve": ("variability",),
    "rise, decline and shape": ("shape",),
    "sustained excursions": ("excursions",),
    "change points": ("bayesian_blocks", "bayesian_blocks_calibrated"),
    "trend residuals": ("trend_grid",),
    "transient fits": ("bazin_grid", "bazin_prefix"),
    "Gaussian process in index order": ("index_gp",),
    "local Fourier words": ("sfa_positions",),
    "shapelet distances": ("shapelet_profiles",),
    "stationary wavelets": ("swt_haar_2", "swt_haar_3", "swt_db2_2", "swt_db2_3"),
    "class profiles": tuple(f"prototype_{center}_{distance}" for center in
                            ("median", "medoid1", "medoid2", "medoid3") for distance in ("absdiff", "dtw")),
    "TS2Vec": ("ts2vec_grid",),
    "Mantis": ("mantis_grid", "mantisplus_grid", "mantisv2_grid"),
    "MOMENT": ("moment_grid",),
    "convolution responses": ("rocket_grid", "minirocket_grid"),
}
_VECTOR = {
    "ordered flux": ("raw_vector",),
    "band summaries": ("band_stats",),
    "between-band differences": ("band_colours",),
    "between-band ratios": ("band_ratios",),
    "frequency by position": ("index_periodogram",),
    "astronomy statistics": ("astronomy",),
    "variability statistics": ("variability_summary",),
    "fitted transient parameters": ("bazin_parameters",),
    "quantiles": ("quant",),
    "tsfresh": ("tsfresh_all", "tsfresh_selected", "tsfresh_selected_efficient"),
    "catch22": ("catch22", "catch22_benchmark", "catch24", "catch22_plus"),
    "signatures": ("signatures",),
    "TSF": ("tsf_set", "tsf_intervals_200", "tsf_intervals_500"),
    "CIF": ("cif_intervals_200", "cif_intervals_500"),
    "DrCIF": ("drcif_intervals_200", "drcif_intervals_500"),
    "supervised intervals": ("supervised_intervals", "rstsf_intervals"),
    "convolution summaries": ("rocket", "minirocket", "multirocket", "hydra", "mrhydra"),
    "shapelet summaries": ("rdst", "stc_shapelets"),
    "dictionary counts": ("boss", "cboss", "tde", "weasel", "muse", "weasel_v2"),
    "TS2Vec": ("ts2vec",), "TimesURL": ("timesurl",),
    "Mantis": ("mantis", "mantisv2", "mantisplus", "mantisv2_layer2"),
    "MOMENT": ("moment", "moment_layer10"),
    "Chronos": ("chronos2", "chronos2_layer4"),
    "TiRex": ("tirex",), "NuTime": ("nutime",),
    "TiViT": ("tivit_h",), "TiConvNeXt": ("ticonvnext",),
}
PAIRED = {"excursions", "cadence", "context"}


def describe(view):
    """Keep conversions, method variants, date rules and observation histories visible."""
    source = views.source_view(view)
    cfg = source["settings"]
    if source.get("original_observations"):
        group = cfg["family"]
        if group == "context_specz":
            group = "context"
        data = "original visits"
    else:
        families = _ARCHIVE if source["kind"] == "grid" else _VECTOR
        group, = (label for label, names in families.items() if source["name"] in names)
        data = "archive"
    purpose = "conversion" if "sequence" in view else "standalone candidate"
    paired = "sequence" not in view and (source["name"] in PAIRED or cfg.get("family") in PAIRED)
    return dict(name=view["name"], group=group, proposal=purpose, data=data,
                paired=paired, standalone=True,
                kind=view["kind"], history=cfg.get("history"), dates=cfg.get("epochs") if
                source.get("original_observations") else None,
                width=views.estimated_width(view), requires=view.get("requires", []),
                exposure=views.has_archive_exposure(view), conversion=view.get("transformation"),
                validation_restriction=adapter.input_restriction(view, "validation", "raw_float64"))


def model_source(model):
    """Distinguish the registered defaults, research comparisons and shared variants."""
    if model.get("source_only"):
        return "original benchmark"
    if model["family"] in ("kirby_series", "kirby"):
        return "full default"
    if model["family"] in ("network", "interval", "kirby_dnn"):
        # RISE and the InceptionTime ensemble in the LSST report have no
        # separate implementation among the LSST-specific constructors.
        if model["name"] == "RISE" or (model["name"] == "Inception / InceptionTime"
                                      and model["settings"]["networks in ensemble"] > 1):
            return "research using shared settings"
        return "other shared settings"
    if model["name"] == "dummy":
        return "majority comparison"
    return "research"


def review(task):
    """Return all exact IDs, without multiplying input choices by model choices."""
    models, features = adapter.catalogue()
    kind = adapter.KINDS[task]
    return dict(models={k: dict(name=m["name"], origin=model_source(m), settings=m["settings"],
                                seed=m.get("seed"), source=m["source"]) for k, m in models.items()
                        if m["kind"] == kind},
                inputs={k: describe(v) for k, v in features.items() if v["kind"] == kind})


def full_defaults(task, *, seeds):
    """Return just the Full defaults for the requested interface and seeds."""
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds) or any(
            type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Supply distinct model seeds")
    return [dict(id=k, inputs={}, seeds=list(seeds)) for k, m in adapter.catalogue()[0].items()
            if m["kind"] == adapter.KINDS[task] and model_source(m) == "full default"]


def full_models(task, *, seeds, shared_ids, benchmarks):
    """Prepare classifier requests. No seed, shared setting or benchmark is implicit."""
    if type(benchmarks) is not bool or task != "lsst" and benchmarks:
        raise ValueError("The original LSST benchmarks require sequence input")
    if (not isinstance(shared_ids, list) or len(set(shared_ids)) != len(shared_ids)
            or not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
        raise ValueError("Supply explicit shared model IDs and distinct model seeds")
    candidates = {k: m for k, m in adapter.catalogue()[0].items() if m["kind"] == adapter.KINDS[task]}
    shared = {k for k, m in candidates.items() if model_source(m).endswith("shared settings")}
    if not set(shared_ids) <= shared:
        raise ValueError("Unexpected LSST shared model ID")
    needed = {candidates[k]["name"] for k in shared if model_source(candidates[k]) == "research using shared settings"}
    missing = needed - {candidates[k]["name"] for k in shared_ids
                        if model_source(candidates[k]) == "research using shared settings"}
    if missing:
        raise ValueError("Supply the shared research settings for " + ", ".join(sorted(missing)))
    result = []
    for k, m in candidates.items():
        origin = model_source(m)
        if k in shared and k not in shared_ids:
            continue
        if origin in ("original benchmark", "majority comparison") and not benchmarks:
            continue
        result.append(dict(id=k, inputs={}, seeds=[m["seed"]] if "seed" in m else list(seeds)))
    return result


def prepare(task, *, inputs, splits, preprocessing, device, fit_limit_seconds, seeds,
            shared_ids, benchmarks, augmentation_tests, research_views=None):
    """Produce the proposed model_sweep block and every incompatible combination.

    An input supplied here must have a complete standalone comparison. Any
    additions are specified independently, with their own base and model IDs.
    """
    from . import models as implementations
    from .inventory import require_registration

    require_registration(task)
    requested = full_models(task, seeds=seeds, shared_ids=shared_ids, benchmarks=benchmarks)
    models, catalog = adapter.catalogue()
    kind = adapter.KINDS[task]
    resolved = [adapter._resolve(views, catalog, v, kind, model=False) for v in inputs]
    compatible, excluded = [], []
    for request in requested:
        model = adapter._resolve(implementations, models, request, kind, model=True)
        include = False
        for req, view in zip(inputs, resolved):
            for split in splits:
                for p in preprocessing:
                    reason = adapter.incompatible(model, view, split["name"], p)
                    if reason is None:
                        include = True
                    else:
                        excluded.append(dict(model_id=request["id"], view=req, split=split,
                                             preprocessing=p, reason=reason))
        if include:
            compatible.append(request)
    options = dict(models=compatible, views=inputs, splits=splits, preprocessing=preprocessing,
                   device=device, fit_limit_seconds=fit_limit_seconds)
    if research_views is not None:
        options["research_views"] = research_views
    if not isinstance(augmentation_tests, list):
        raise ValueError("Supply the requested LSST augmentation comparisons")
    if augmentation_tests:
        options["augmentation_tests"] = augmentation_tests
    # Check every planned fit, including failed compatibility checks and
    # unanswered settings, without touching the current ledger.
    for _ in adapter.ADAPTERS[task].units(options):
        pass
    return options, excluded
