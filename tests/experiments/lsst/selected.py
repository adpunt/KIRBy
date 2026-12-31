"""Materialise specified LSST views in one fold and apply a fixed list of features.

This diagnostic never computes an importance score or allocates a budget.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import adapter, fold, views


@dataclass
class Inputs:
    train_ids: tuple
    heldout_ids: tuple
    coordinates: tuple
    train: dict
    heldout: dict
    names: dict
    evidence: dict


def factories(data, specs):
    """Use the worker definitions, refusing ambiguous feature names or time coordinates."""
    if not specs:
        raise ValueError("Supply LSST comparison specifications")
    first = specs[0]
    membership = first["comparison"]["membership"]
    coordinates = views.coordinates(first["configuration"]["view"])
    builders = {}
    histories = set()
    variants = Counter(s["view"] for s in specs)
    for spec in specs:
        adapter.validate(spec["task"], spec)
        if "augmentation" in spec["configuration"]:
            raise ValueError("Use a complete LSST view for a fixed selection")
        if spec["comparison"]["archive_sha256"] != data["digest"]:
            raise ValueError("LSST archive identity changed")
        if spec["task"] != first["task"] or spec["comparison"]["membership"] != membership:
            raise ValueError("Different LSST task or fold")
        if views.coordinates(spec["configuration"]["view"]) != coordinates:
            raise ValueError("Incompatible LSST time coordinates or observation histories")
        source = views.source_view(spec["configuration"]["view"])
        if source.get("original_observations"):
            if "history" in source["settings"]:
                histories.add(source["settings"]["history"])
        else:
            histories.add("boundary")
        if len(histories) > 1:
            raise ValueError("Different PLAsTiCC observation histories on the same curve")
        name = spec["view"]
        if variants[name] > 1:
            c = spec["configuration"]
            # A second setting of the same calculation can use the same
            # feature names. Its identity never depends on the classifier.
            name += "@" + adapter.identity(dict(id=c["view_id"], inputs=c["view_inputs"], seed=c["view_seed"]))
        if name in builders:
            raise ValueError(f"Ambiguous settings for the same view {name}")
        if spec["comparison"]["source_only"]:
            raise ValueError("Source-only classifier cannot verify arbitrary selected features")
        builders[name] = fold.FoldView(data, spec)
    return builders


def materialise(data, specs, train_idx, heldout_idx):
    """The two ordered lists can be strict subsets for a bounded diagnostic."""
    builders = factories(data, specs)
    tr, te = (np.asarray(idx) for idx in (train_idx, heldout_idx))
    membership = specs[0]["comparison"]["membership"]
    allowed = fold.indices(data, membership)
    if any(idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
           or not np.isin(idx, side).all() for idx, side in zip((tr, te), allowed)):
        raise ValueError("Diagnostic sample outside the specified LSST fold")
    ids = [tuple(data["ids"][i].tolist()) for i in (tr, te)]
    if len(set(ids[0] + ids[1])) != len(tr) + len(te):
        raise ValueError("Duplicate LSST sample IDs")
    first = specs[0]["configuration"]["view"]
    coordinates = views.coordinates(first)
    train, test, names, evidence = {}, {}, {}, {}
    epoch_digest = None
    for name, builder in builders.items():
        train[name], test[name] = builder(tr, te, data["y"][tr])
        details = builder.evidence
        evidence[name] = details
        original = details["requested_view"]
        names[name] = tuple(name + "__" + field.removeprefix(original + "__") for field in details["feature_names"])
        if coordinates[0] == "shared_mjd":
            digest = details["view"]["epoch_sha256"]
            if epoch_digest is not None and digest != epoch_digest:
                raise ValueError("The selected views disagree on observation dates")
            epoch_digest = digest
    return Inputs(*ids, coordinates, train, test, names, evidence)


def _calculation(view):
    """One dictionary key for settings of a calculation, preserving feature IDs."""
    from .intake import _ARCHIVE

    source = views.source_view(view)
    name = source["name"]
    if source.get("original_observations"):
        name = source["settings"]["family"]
        if name == "context_specz":
            name = "context"
        name = "plasticc_" + name
    elif source["kind"] == "grid":
        for variants in _ARCHIVE.values():
            if name in variants and name not in ("rocket_grid", "minirocket_grid"):
                name = variants[0]
                break
        if name.startswith("swt_"):
            name = "swt"
        if name.startswith("prototype_"):
            name = "prototype"
    else:
        if name in ("catch22_benchmark", "catch22_plus", "catch24"):
            name = "catch22"
        for prefix in ("tsf_intervals", "cif_intervals", "drcif_intervals", "moment", "chronos2",
                       "tsfresh", "mantisv2"):
            if name.startswith(prefix + "_"):
                name = prefix
    # Every conversion keeps its full name in the ordered feature list.
    return name


def _measurement(view, field, seed):
    """Share only measurements with the same definition. Verify both arrays below."""
    name = view["name"]
    if "sequence" in view:
        transform = view["transformation"]
        if transform in ("tsf_set", "tsfresh_all", "tsfresh_selected"):
            original = view["sequence"]
            source, sep, statistic = field.removeprefix(original["name"] + "__").partition("__")
            if sep:
                calculation = "tsfresh" if transform.startswith("tsfresh_") else transform
                return (calculation, _measurement(original, source, seed), statistic)
        return name, field
    if name in ("multirocket", "hydra", "mrhydra"):
        # The joint extraction calls each component with the same random seed.
        return "convolution", seed, field
    if name in ("catch22_benchmark", "catch24"):
        # Both have outlier_norm=False and replace_nans=True. KIRBy's
        # Catch22 has its own preprocessing, so keep that calculation separate.
        return "benchmark_catch22", field
    if name in ("tsfresh_all", "tsfresh_selected", "tsfresh_selected_efficient"):
        return "tsfresh", field
    if "_intervals_" in name:
        return name.rsplit("_", 1)[0], seed, field
    if view.get("original_observations"):
        if view["kind"] == "grid" and (field in ("mjd", "epoch_valid")
                                       or field.endswith(("_visits", "_observed"))):
            return "dated", field
        if name in ("plasticc_context", "plasticc_context_specz"):
            return "context", field
        if view["settings"]["family"] == "avocado" and field in ("host_photoz", "host_photoz_error"):
            return "context", "hostgal_photoz" if field == "host_photoz" else "hostgal_photoz_err"
    if name in ("bazin_grid", "trend_grid") and field.endswith((".flat_resid", ".lin_resid")):
        return "trend", field
    if name in ("shape", "level_excess", "variability") and field.endswith((".tv_valid", ".scale_valid")):
        return "scale", field.split(".")[0]
    if name in ("level_excess", "level_excess_local"):
        return "local", field
    if name.startswith("swt_"):
        if field.startswith("edge_"):
            return "wavelet_edge", field
        if field.startswith("support_"):
            return view["settings"]["wavelet"], field
    return name, seed, field


def allocation_inputs(data, specs, train_idx, heldout_idx):
    """Build the actual feature dictionaries without ranking or searching.

    Prefer individual components over their joint vector. Otherwise the first
    requested origin owns an exact repeat. Retain aliases for traceability.
    """
    from scipy import sparse

    inputs = materialise(data, specs, train_idx, heldout_idx)
    owners, groups, aliases = {}, {}, {}
    for spec, name in sorted(zip(specs, inputs.names), key=lambda pair: pair[0]["view"] == "mrhydra"):
        config = spec["configuration"]
        view = config["view"]
        group = _calculation(view)
        seed = config["view_seed"]
        variant = (seed, adapter.identity(config["view_inputs"])) if config["view_inputs"] else seed
        keep = []
        for j, feature in enumerate(inputs.names[name]):
            key = _measurement(view, feature.removeprefix(name + "__"), variant)
            if key in owners:
                other, i = owners[key]
                for values in (inputs.train, inputs.heldout):
                    if not np.array_equal(values[name][..., j], values[other][..., i]):
                        raise ValueError(f"Conflicting shared LSST measurement {feature}")
                aliases[feature] = inputs.names[other][i]
            else:
                keep.append(j)
                owners[key] = name, j
        if keep:
            groups.setdefault(group, []).append((name, keep))

    def combine(values, members):
        blocks = [values[name][..., indices] for name, indices in members]
        if len(blocks) == 1:
            return blocks[0]
        if any(sparse.issparse(b) for b in blocks):
            return sparse.hstack(blocks, format="csr")
        return np.concatenate(blocks, axis=-1)

    train, heldout, features, evidence = {}, {}, {}, {}
    for group, members in groups.items():
        train[group], heldout[group] = (combine(x, members) for x in (inputs.train, inputs.heldout))
        features[group] = tuple(inputs.names[k][i] for k, indices in members for i in indices)
        owned = set(features[group])
        evidence[group] = dict(sources={k: inputs.evidence[k] for k, _ in members},
                               aliases={k: v for k, v in aliases.items() if v in owned})
    return Inputs(inputs.train_ids, inputs.heldout_ids, inputs.coordinates, train, heldout, features, evidence)


def select(inputs, requested, *, donors=()):
    """Select entire trajectories. Preserve the requested order across and within views."""
    from kirby.hybrid import apply_feature_selection
    from scipy.sparse import issparse

    if not requested or len(requested) != len(set(requested)):
        raise ValueError("Supply distinct LSST feature names")
    lookup = {feature: (view, i) for view, names in inputs.names.items()
              for i, feature in enumerate(names)}
    if len(lookup) != sum(map(len, inputs.names.values())):
        raise ValueError("Ambiguous LSST feature name")
    aliases = {k: v for entry in inputs.evidence.values() for k, v in entry.get("aliases", {}).items()}
    requested = [aliases.get(name, name) for name in requested]
    if len(set(requested)) != len(requested):
        raise ValueError("Each shared LSST measurement may be selected only once")
    by_view = {}
    order = {}
    for position, name in enumerate(requested):
        if name not in lookup:
            raise ValueError(f"Unknown LSST feature {name}")
        view, index = lookup[name]
        by_view.setdefault(view, {"selected_indices": []})["selected_indices"].append(index)
        order.setdefault(view, []).append(position)
    if len(donors) != len(set(donors)) or not set(donors) < by_view.keys():
        raise ValueError("Each donor must contribute a requested feature alongside a base view")
    base = [k for k in by_view if k not in donors]
    indices = np.argsort([j for name in [*base, *donors] for j in order[name]])

    def take(values):
        # Materialise only the selected sparse features before passing them
        # through the same clipping and ordering as a dense vector.
        source, selection = {}, {}
        for view, entry in by_view.items():
            matrix = values[view]
            if issparse(matrix):
                matrix = matrix[:, entry["selected_indices"]].toarray()
                entry = {"selected_indices": list(range(matrix.shape[1]))}
            source[view], selection[view] = matrix, entry
        augmented = None
        if donors:
            # Changing the role must never clip or reorder selected trajectories.
            base_order = np.argsort([j for view in selection for j in order[view]])
            comparison = apply_feature_selection(source, selection)[..., base_order]
            selection["augmentation_info"] = {k: selection.pop(k) for k in donors}
            augmented = {k: source.pop(k) for k in donors}
        received = apply_feature_selection(source, selection, augmentations=augmented)[..., indices]
        if donors and not np.array_equal(received, comparison):
            raise ValueError("LSST donor role changed selected values. Check grid clipping and feature order")
        return received

    return take(inputs.train), take(inputs.heldout)
