"""Exact RoBo6 starting fits and single additions through KIRBy, without a search."""
from .robo6_models import encoded, identity


def request(model, view, split, seed):
    """One explicit comparison. Adding another request cannot change this fit."""
    return dict(model={k: model[k] for k in ("id", "inputs", "device")},
                view=view, split=split, seed=seed)


def from_spec(spec):
    from .robo6_sweep import requested_view
    cfg = spec["configuration"]
    return request(dict(cfg, id=cfg["model_id"]), requested_view(cfg["view"]),
                   spec["comparison"]["membership"], spec["seed"])


def addition(base, donor, budget):
    return dict(base=base, donor=donor, admission=dict(method="all", augmentation_budget=budget))


def _keys(view):
    """Identify shared measurements even under a different display name or scaling."""
    n = view["name"]
    if view["transformation"]:
        # A TSF summary of magnitude has the same features when that
        # trajectory is included in the two-reading input.
        origin = dict(view, name=view["source_name"], transformation=None)
        return {(key, view["transformation"]) for key in _keys(origin)}
    common = {
        "raw": "magnitude phase", "magnitude_masked": "magnitude m",
        "raw_masked": "magnitude phase m p", "observation_pattern": "m padding",
        "observation_pattern_angle": "m padding p", "intervals": "since until",
        "clock_gaps": "magnitude time since until m padding",
        "clock_gaps_scaled": "magnitude time since until m padding scaled",
        "minmax": "magnitude m", "interpolated": "magnitude m",
        "phase_residual": "phase_residual m",
        "angle_rate": "phase rate", "illumination": "phase rate corrected detrended light_ok",
        "glint_shape": "relative_flux change range peak glint area before after ratio asymmetry change_cycle",
        "extrema": "peak minimum prominence duration", "change_range": "change range",
        "rotation": "cycle phase_sin phase_cos fitted error half double harmonic lookup drift local_period",
        "rotation_raw": "cycle phase_sin phase_cos fitted error half double harmonic lookup drift local_period fraction",
        "rotation_fraction": "fraction", "rotation_phase": "phase_sin phase_cos",
        "rotation_fit": "fitted", "rotation_error": "error", "fit_error": "fitted error",
        "period_errors": "half double", "period_errors_three": "half error double",
        "profile_fit": "lookup", "profile_error": "lookup_error",
        "profile_pair": "lookup lookup_error", "drift_period": "drift local_period",
        "sliding_spectrum": "ls", "sliding_coverage": "ls coverage",
        "time_frequency": "ls wavelet wavelet_ok", "wavelet_eight": "wavelet",
        "first_500_masked": "furfaro first_500_phase m p",
        "allworth": "mag8 phase8", "allworth_benchmark": "mag8 phase8",
        "mean_8_masked": "mag8 phase8 m p", "mean_10_masked": "mean_10 mean_10_phase m p",
        "mean_100_masked": "mean_100 mean_100_phase m p",
        "magnitude_stats": "period mean sd min max median iqr",
        "log_period": "period", "part_log_period": "part_period",
        "fourier_summary": "fourier period mean_phase",
        "conditions": "part_context context period mean_phase mean",
        "part_context": "context part_index count_parts", "angle_statistics": "mean_phase angle_sd",
        "folded_observed": "folded_brightness magnitude_fraction",
        "yao": "folded_brightness", "yao_benchmark": "folded_brightness",
        "cesium": "amplitude max_slope", "light_curve": "anderson kurtosis max_slope",
        "feets": "amplitude max_slope anderson kurtosis sd median_deviation"
    }
    if n.startswith("harmonics_") or n == "scaled_harmonics":
        return {"harmonic"}
    if n.startswith(("fourier_", "coefficients_")) and n != "fourier_summary":
        return {"fourier"}
    if n.startswith("wavelet_pc_"):
        return {"wavelet_pc"}
    if n.startswith("morlet_"):
        return {"morlet"}
    if n.startswith(("astromer1_", "astromer2_")) and n.endswith(("_summary", "_concat")):
        return {n.split("_")[0]}
    if n.startswith("astromer") and n.endswith("_pair"):
        return {n[:-5] + "_prediction", n[:-5] + "_error"}
    return set(common.get(n, n).split())


def compatible_inputs(*views):
    """Check inputs before giving a view a separate allocation or adding it intact."""
    if not views:
        raise ValueError("Expected a starting input")
    seen = set()
    base = views[0]
    for view in views:
        if (view["kind"] != base["kind"] or (base["kind"] == "sequence" and
                (view["coordinates"], view["steps"]) != (base["coordinates"], base["steps"]))):
            raise ValueError("Incompatible RoBo6 time coordinates or prediction units")
        keys = _keys(view)
        if seen & keys:
            raise ValueError(f"Shared or repeated RoBo6 input {sorted(map(str, seen & keys))}")
        seen.update(keys)
    for prediction, error in (("fitted", "error"), ("lookup", "lookup_error"),
                              ("astromer1_prediction", "astromer1_error")):
        if {"magnitude", prediction, error} <= seen:
            raise ValueError("Prediction plus signed error already recovers the magnitude")
    return True


def aligned_inputs(*built):
    """Return the checked, named inputs for allocation or a single whole addition."""
    import numpy as np

    compatible_inputs(*(factory.spec["configuration"]["view"] for factory, _, _ in built))
    first = built[0][0]
    initial = first.evidence["definition"]
    train, heldout = {}, {}
    for factory, a, b in built:
        details = factory.evidence
        name = details["view"]
        if (name in train or "augmentation" in details or "error" in details
                or details["train_shape"] != list(a.shape) or details["heldout_shape"] != list(b.shape)
                or details["split"] != first.evidence["split"] or factory.data.digest != first.data.digest
                or not np.array_equal(first.downstream, factory.downstream)
                or not np.array_equal(first.heldout, factory.heldout)
                or details["definition"]["sample_order_sha256"] != initial["sample_order_sha256"]
                or a.ndim == 3 and details["definition"].get("period_sha256") != initial.get("period_sha256")):
            raise ValueError("Mismatched RoBo6 features, sample order or time positions")
        train[name], heldout[name] = a, b
    return train, heldout


def augmented(spec, item):
    from . import robo6_sweep as sweep
    from .robo6_signals import attachment_names

    if (not isinstance(item, dict) or set(item) != {"base", "donor", "admission"}
            or encoded(item["base"]) != encoded(from_spec(spec))):
        raise ValueError("A RoBo6 addition needs its exact starting fit")
    cfg, comparison = spec["configuration"], spec["comparison"]
    model, base = cfg["model"], cfg["view"]
    if comparison["source_only"] or comparison["fixed_view"] or model.get("fixed_inputs"):
        raise ValueError("The requested classifier has a fixed input")
    rule, raw = item["admission"], item["donor"]
    if (not isinstance(rule, dict) or set(rule) != {"method", "augmentation_budget"}
            or rule["method"] != "all" or type(rule["augmentation_budget"]) is not int
            or rule["augmentation_budget"] <= 0):
        raise ValueError("Supply the KIRBy all rule with a positive augmentation budget")
    budget = rule["augmentation_budget"]
    if isinstance(raw, dict) and set(raw) == {"features"}:
        features = sweep._nonempty(raw, "features")
        if {"elapsed", "since_first"} <= set(features):
            raise ValueError("Specify one elapsed-time origin per comparison")
        if any(k not in attachment_names(base) for k in features):
            raise ValueError("Unavailable RoBo6 augmentation features for this starting input")
        donor = dict(name="support", features=features, width=len(features))
    else:
        donor = sweep.view_info(raw)
        compatible_inputs(base, donor)
        if donor["preprocessing"] != base["preprocessing"]:
            raise ValueError("Paired standalone roles need matching preprocessing")
        reason = sweep.incompatible(model, donor, comparison["membership"])
        if reason:
            raise ValueError(reason)
        if donor["settings"].get("encoder_device") == "cuda" and not comparison["requires_gpu"]:
            raise ValueError("A CUDA donor needs matching GPU placement for the starting fit")
        if donor["settings"].get("encoder_tracks") != base["settings"].get("encoder_tracks"):
            raise ValueError("Different downstream training tracks for a disjoint encoder")
    width = donor["width"]
    if width is not None and (budget > width or (base["kind"] == "sequence" and budget != width)):
        raise ValueError("Native trajectories require intact admission. Check the offered width.")
    if base["maximum_width"] is not None:
        combined = dict(base, maximum_width=base["maximum_width"] + budget)
        reason = sweep.incompatible(model, combined, comparison["membership"])
        if reason:
            raise ValueError(reason)
    # Plain RoBo6 requests store the complete view inside configuration.view.
    # The other three inventory identity fields are absent on both sides.
    proposal = dict(view=donor, request=dict(id=None, inputs=None, seed=None))
    extra = dict(admission=rule, donors=[proposal])
    return dict(spec, configuration=dict(cfg, augmentation=extra),
                comparison=dict(comparison, augmentation="kirby_c21_admission_1",
                                unaugmented_sha256=identity(spec)))


def original_item(spec):
    from .robo6_sweep import requested_view
    extra = spec["configuration"]["augmentation"]
    donor, = extra["donors"]
    view = donor["view"]
    offered = dict(features=view["features"]) if "features" in view else requested_view(view)
    return dict(base=from_spec(spec), donor=offered, admission=extra["admission"])


def apply(base, offered, labels, budget, names, extra_names, *, base_indices=None):
    """Admit on training values and apply exactly those positions to each split."""
    import numpy as np
    from kirby.hybrid import _select_augmentation_features, apply_feature_selection

    a, b = base
    c, d = offered
    if (a.shape[:-1] != c.shape[:-1] or b.shape[:-1] != d.shape[:-1]
            or c.shape[-1] != d.shape[-1] or len(extra_names) != c.shape[-1]
            or len(names) != a.shape[-1] or len(labels) != len(a)
            or len(set(names + extra_names)) != len(names) + len(extra_names)
            or not 0 < budget <= c.shape[-1]):
        raise ValueError("Check RoBo6 augmentation names, width and sample order")
    original = np.arange(a.shape[-1]) if base_indices is None else np.asarray(base_indices)
    if (original.ndim != 1 or not len(original) or original.dtype.kind not in "iu"
            or len(np.unique(original)) != len(original) or np.min(original) < 0
            or np.max(original) >= a.shape[-1]):
        raise ValueError("Invalid RoBo6 starting selection")
    chosen, positions, importance = _select_augmentation_features(c, labels, budget, True)
    info = dict(start=dict(selected_indices=original),
                augmentation_info=dict(offer=dict(selected_indices=positions)))
    built = [apply_feature_selection({"start": x}, info, augmentations={"offer": y})
             for x, y in ((a, c), (b, d))]
    for x, y, actual in zip(base, (chosen, d[..., positions]), built):
        if (not np.array_equal(actual[..., :len(original)], x[..., original])
                or not np.array_equal(actual[..., len(original):], y)):
            raise ValueError("KIRBy changed an admitted RoBo6 value")
    return built, positions, importance


def paired(factory, base, train, test, labels):
    """Build one offered input with the exact same samples, then apply KIRBy."""
    import numpy as np
    from . import robo6_features
    from .robo6_signals import attachments

    spec, notes = factory.spec, factory.evidence
    config = spec["configuration"]
    extra = config["augmentation"]
    donor = extra["donors"][0]["view"]
    budget = extra["admission"]["augmentation_budget"]
    used = factory.downstream
    positions = np.flatnonzero(np.isin(train, used))
    if not np.array_equal(train[positions], used):
        raise ValueError("Changed downstream training order")
    if "features" in donor:
        values, more, units = attachments(config["view"], factory.data, factory.support,
                                          donor["features"])
        offered = values[used], values[test]
        evidence = dict(feature_names=more, feature_units=units, features=len(more),
                        definition=dict(sample_order_sha256=notes["definition"]["sample_order_sha256"]))
    else:
        sub = dict(spec, view=donor["view_name"], preprocessing=donor["preprocessing"],
                   configuration=dict({k: v for k, v in config.items() if k != "augmentation"},
                                      view=donor),
                   comparison={k: v for k, v in spec["comparison"].items()
                               if k not in ("augmentation", "unaugmented_sha256")})
        other = robo6_features.FoldView(factory.data, sub)
        offered = other(train, test, labels)
        evidence = other.evidence
        aligned_inputs((factory, *base), (other, *offered))
        more, units = evidence["feature_names"], evidence["feature_units"]
    if evidence["definition"]["sample_order_sha256"] != notes["definition"]["sample_order_sha256"]:
        raise ValueError("Changed sample order for RoBo6 addition")
    names = notes["feature_names"]
    result, selected, importance = apply(base, offered, labels[positions], budget, names, more)
    a, b = result
    notes.update(augmentation=dict(donor=evidence, original_names=names,
                                   original_units=notes["feature_units"],
                                   selected_indices=selected.tolist(), importance=importance.tolist(),
                                   intact=len(selected) == len(more)),
                 feature_names=names + [more[i] for i in selected],
                 feature_units=notes["feature_units"] + [units[i] for i in selected],
                 train_shape=list(a.shape), heldout_shape=list(b.shape),
                 features=a.shape[-1], matrix_bytes=a.nbytes + b.nbytes)
    return a, b
