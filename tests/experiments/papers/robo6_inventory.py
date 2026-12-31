"""Independent RoBo6 widths and compatible starting inputs for the first comparison.

A starting input here demonstrates alignment. The ledger receives the actual
validation-based choice for each model, split, seed and preprocessing separately.
No test measurement or generated list of fits supplies a requirement.
"""
from .robo6_models import identity


# Each entry gives (width, one compatible starting input). Every variant
# inherits both roles, including data-dependent conversions of width 1 or 2.
SEQUENCE = {
    "magnitude": (1, "phase"), "phase": (1, "magnitude"),
    "raw": (2, "glint_shape"), "magnitude_masked": (2, "phase"),
    "observation_pattern": (2, "magnitude"), "intervals": (2, "magnitude"),
    "minmax": (2, "phase"), "interpolated": (2, "phase"),
    "phase_residual": (2, "glint_shape"), "relative_flux": (1, "phase"),
    "change_range": (2, "phase"), "glint_spacing": (2, "magnitude"),
    "angle_rate": (2, "magnitude"), "corrected": (1, "magnitude"),
    "detrended": (1, "phase"), "lighting_residual": (1, "harmonics_6"),
    "angle_curve": (1, "glint_shape"), "rotation_fraction": (1, "magnitude"),
    "rotation_phase": (2, "magnitude"), "cycle": (1, "magnitude"),
    "rotation_fit": (1, "phase"), "rotation_error": (1, "phase"),
    "fit_error": (2, "phase"), "period_errors": (2, "glint_shape"),
    "profile_fit": (1, "phase"), "profile_error": (1, "phase"),
    "profile_pair": (2, "phase"), "drift_period": (2, "magnitude"),
    "two_periods": (2, "glint_shape"), "sliding_dispersion": (2, "magnitude"),
    "wavelet_pc_1": (1, "magnitude"), "wavelet_pc_2": (2, "magnitude"),
    "furfaro": (1, "first_500_phase"), "first_500_phase": (1, "furfaro"),
    "allworth": (2, "mean_8_harmonics"), "allworth_benchmark": (2, "mean_8_harmonics"),
    "mean_10": (1, "mean_10_phase"), "mean_100": (1, "mean_100_phase"),
    "mean_10_phase": (1, "mean_10"), "mean_100_phase": (1, "mean_100"),
    "yao": (1, "folded_phase"), "folded_observed": (2, "folded_phase"),
    "folded_phase": (2, "folded_observed"), "yao_benchmark": (1, "folded_phase_benchmark"),
    "folded_phase_benchmark": (2, "yao_benchmark"),
    "astromer1_prediction": (1, "phase"), "astromer1_error": (1, "phase"),
    "astromer1_pair": (2, "phase"), "badura_error": (1, "phase"),
}
VECTOR = {
    "period": (1, "scattering_mean_6"), "log_period": (1, "scattering_mean_6"),
    "amplitude": (1, "fold_vector_200"), "mean_elapsed": (1, "fourier_6"),
    "mean_phase": (1, "magnitude_stats"), "angle_statistics": (2, "magnitude_stats"),
    "part_period": (1, "scattering_mean_6"), "part_log_period": (1, "scattering_mean_6"),
    "lomb_scargle": (2, "magnitude_stats"), "phase_dispersion": (2, "magnitude_stats"),
    "part_dispersion": (2, "magnitude_stats"), "period_bic": (1, "scattering_mean_6"),
    "period_ratio": (1, "scattering_mean_6"), "feets_stetson_k_ac": (1, "fourier_6"),
    "cesium": (2, "fourier_6"), "lc_eta": (1, "scattering_mean_6"),
    "lc_periodogram": (2, "scattering_mean_6"),
}
NARROW = {"robo6": SEQUENCE, "robo6_tabular": VECTOR}


def starting_example(task, view, actual_width):
    if view["transformation"] is not None:
        if task != "robo6_tabular" or type(actual_width) is not int or actual_width < 1:
            raise ValueError("Supply the measured width of the fitted conversion")
        if actual_width > 2:
            return None
        if view["preprocessing"] != "raw":
            # This example needs external weights and the same scaling.
            # A disjoint supervised encoder also needs identical classifier tracks.
            return "astroconformer_frozen"
        return "astromer1" if view["name"].startswith("astromer2") else "astromer2"
    name = view["name"]
    if name not in NARROW[task]:
        if actual_width < 3:
            raise ValueError("Missing an independently listed narrow view")
        return None
    width, start = NARROW[task][name]
    if actual_width != width:
        raise ValueError("Declared and measured width differ")
    if name == "raw" and view["preprocessing"] != "raw":
        return "scaled_harmonics"
    if name == "interpolated" and view["preprocessing"] != "raw":
        return "phase"
    return start


def case(model_request, member, seed, prep):
    """Derive the case identity from the separate request, without planned units."""
    from .robo6_models import resolve
    m = model_request
    model = resolve(m["id"], m["inputs"])
    cfg = dict(model=model, model_id=m["id"], device=m["device"], inputs=m["inputs"])
    return identity([model["name"], cfg, member["name"], member.get("fold"), member, seed,
                     prep, "accuracy", False])


def input_id(request):
    from .robo6_sweep import view_info
    info = view_info(request)
    return identity([info["view_name"], info, None, None, None])


def declaration(task, requests, cases, keys, requested):
    """Build the ledger record from reviewed widths, exclusions, pairs and independent keys."""
    from .sweep_inventory import fit_digest
    views = {}
    for raw, width in requests:
        key = input_id(raw)
        if key in views:
            raise ValueError("Duplicate RoBo6 view request")
        if type(width) is not int or width < 1:
            raise ValueError("Supply a verified, positive RoBo6 width")
        name = raw["name"]
        if raw["transformation"]:
            name += "__" + raw["transformation"]
        views[key] = dict(name=name, width=width,
                          narrow=starting_example(task, raw, width) is not None)
    return dict(views=views, cases=cases, requested=requested, fit_keys_sha256=fit_digest(keys))


def split_fits(fits):
    groups = {}
    for key, spec in fits.items():
        fold = identity(spec["comparison"]["membership"])
        groups.setdefault(fold, {})[key] = spec
    return groups


def feature_order(views, key, spec, data):
    """Return the ordered features of each input in one checked fit, including additions."""
    from . import robo6_sweep as adapter, sweep_inventory, sweep_pairs

    fold = identity(spec["comparison"]["membership"])
    order = {}

    def check(view, names, units):
        item = views[view]
        if (len(names) != item["width"] or len(units) != len(names)
                or len(set(names)) != len(names)):
            raise ValueError(f"Check fitted width for {item['name']} in {fold}")
        order[view] = identity([names, units])

    view = sweep_inventory.view_id(spec)
    if (identity(data["split"]) != fold or data["view"] != spec["view"]
            or data["features"] != len(data["feature_names"])
            or ("augmentation" in data) != sweep_pairs.augmented(spec)):
        raise ValueError(f"Changed RoBo6 feature membership or role for {key}")
    if "augmentation" not in data:
        check(view, data["feature_names"], data["feature_units"])
        return order
    added = data["augmentation"]
    check(view, added["original_names"], added["original_units"])
    offer, = spec["configuration"]["augmentation"]["donors"]
    donor = added["donor"]
    if "features" in offer["view"]:
        if donor["feature_names"] != ["support." + n for n in offer["view"]["features"]]:
            raise ValueError(f"Changed RoBo6 support measurements for {key}")
    else:
        source = input_id(adapter.requested_view(offer["view"]))
        check(source, donor["feature_names"], donor["feature_units"])
    indices = added["selected_indices"]
    for field in ("names", "units"):
        combined = added["original_" + field] + [donor["feature_" + field][i] for i in indices]
        if combined != data["feature_" + field]:
            raise ValueError(f"Changed RoBo6 combined feature order for {key}")
    return order


def verify_fold_inputs(task, records, fits, read_features):
    """Check each independent declaration against verified feature evidence.

    Key records by identity(membership). A conversion can have different
    training rank or selected features in each fold. The fit reader validates
    each attempt first. This check compares across fits, without using scores.
    """
    from . import sweep_inventory

    groups = split_fits(fits)
    if not groups or groups.keys() != records.keys():
        raise ValueError("Missing or unexpected RoBo6 fold declaration")
    verified = {}
    for fold, plan in groups.items():
        record = records[fold]
        coverage = {}
        counts = sweep_inventory.verify_task(task, record, plan, coverage=coverage)
        deferred, _, waiting = coverage.get(task, ([], [], False))
        if deferred or waiting:
            raise ValueError("Unresolved RoBo6 fold comparisons")
        order = {}
        for key, spec in plan.items():
            if spec["comparison"].get("source_only"):
                continue
            for view, digest in feature_order(record["views"], key, spec, read_features(key)).items():
                if order.setdefault(view, digest) != digest:
                    name = record["views"][view]["name"]
                    raise ValueError(f"Changed feature order or units for {name} in {fold}")
        verified[fold] = dict(standalone=counts[0], whole_additions=counts[1], order=order)
    return verified
