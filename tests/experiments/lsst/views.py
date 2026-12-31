"""LSST per-series views. A transform receives just the training labels.

The caller identifies raw flux or training-fold scaling separately. No view
infers timestamps, wavelengths or padding from the flux values.
"""
import itertools
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

import numpy as np

from . import fitted_grid, learned_grid, manual_grid, observations
from . import view_aeon, view_embeddings, view_words, visit_embeddings


_BENCHMARK = "tests/experiments/benchmarks/b12_lsst_views.py"
_STATS = ("max", "min", "mean", "median", "std", "q10", "q25", "q75", "q90")
_CENTRAL = (20, 35, 50, 65, 80)
_CHANNELS = tuple(f"channel{i}" for i in range(6))
_MODULES = {"manual_grid": manual_grid, "fitted_grid": fitted_grid,
            "learned_grid": learned_grid, "visit_embedding": visit_embeddings,
            "original_observations": observations}


def source_view(view):
    return view.get("sequence", view)


def has_archive_exposure(view):
    source = source_view(view)
    return bool(source.get("archive_only") or (
        source.get("encoder") and source["settings"].get("family") in ("mantis", "moment", "nutime")))


def coordinates(view):
    """Separate passband indices, actual dates, event histories and static vectors."""
    if view["kind"] == "vector":
        return ("vector",)
    if view.get("original_observations"):
        cfg = view["settings"]
        return (view["clock"], cfg["history"], cfg["epochs"])
    return ("passband_index", 0, 36)


def _module(view):
    return next((module for key, module in _MODULES.items() if view.get(key)), None)


def _converted(grid, transform):
    result = dict(name=grid["name"] + "__" + transform["name"], kind="vector",
                  source=transform["source"], settings=transform["settings"],
                  sequence=grid, transformation=transform["name"], aeon=True)
    if grid.get("requires"):
        result["requires"] = list(grid["requires"])
    return result


def candidates():
    """Source and proposed variants. Production choices are external."""
    def view(name, settings, source=_BENCHMARK, kind="vector"):
        return dict(name=name, kind=kind, settings=settings, source=source)

    summaries = dict(statistics=list(_STATS), ddof=0, quantiles="linear")
    initial = [
        view("raw", dict(steps=36, channels=6), "kirby.datasets.per_series.load_lsst", "grid"),
        view("raw_vector", dict(order="channel_then_step")),
        view("band_stats", summaries),
        view("band_colours", dict(**summaries, pairs="i<j", epsilon=1e-12)),
        view("band_ratios", dict(**summaries, numerator="i<j", undefined_indicator=True),
             "PAPER2_DATASETS/lsst.md#views-specific-to-lsst"),
        view("index_periodogram", dict(centred=True, power=True, bins=[1, 18])),
        view("astronomy", dict(amplitude="half_range", deviation="median_absolute",
                               skewness="adjusted_Fisher_Pearson", eta="successive_indices",
                               central_percent=list(_CENTRAL), denominator=[5, 95],
                               undefined_indicator=True),
             "PAPER2_DATASETS/lsst_views.md#astronomy"),
        *view_aeon.candidates(), *view_words.candidates(), *view_embeddings.candidates(),
    ]
    from kirby.timeseries.transform_per_series import PER_SERIES_TRANSFORMATIONS

    initial.extend(v for module in _MODULES.values() for v in module.candidates())
    transforms = {t["name"]: t for t in initial if t["name"] in PER_SERIES_TRANSFORMATIONS}
    return initial + [_converted(grid, transforms[kind]) for grid in initial
                      if grid["kind"] == "grid" and grid["name"] != "raw"
                      for kind in PER_SERIES_TRANSFORMATIONS]


def estimated_width(view):
    """Feature count per curve or per grid position for the registered LSST settings.

    Return None when fitting, sample-dependent selection or an unverified local
    package determines the exact count. Repeated intervals may be discarded.
    """
    name, cfg = view["name"], view["settings"]
    if "sequence" in view:
        width = estimated_width(view["sequence"])
        if width is None:
            return None
        kind = view["transformation"]
        if kind == "signatures":
            windows = 2 ** (cfg["window_depth"] + 1) - 1
            return windows * sum((width + 1) ** d for d in range(1, cfg["depth"] + 1))
        count = estimated_width(dict(name=kind, settings=cfg))
        return None if count is None else width * (count // 6)
    module = _module(view)
    if module:
        return module.estimated_width(view)
    if view.get("encoder"):
        if cfg["channels"] == "joint":
            return cfg["output_dims"]
        width = {"mantis": 256, "mantisv2": 256, "mantisplus": 256, "moment": 1024,
                 "chronos2": 768, "tirex": 512, "nutime": 128, "tivit_h": 1280,
                 "ticonvnext": 1536}[cfg["family"]]
        return 6 * width * (2 if cfg["reduction"] == "combined" else 1)
    if name == "tsfresh_all":
        try:
            if version("tsfresh") == "0.21.2" and find_spec("matrixprofile") is None:
                return 6 * 783
        except PackageNotFoundError:
            pass
        return None
    if name == "signatures":
        windows = 2 ** (cfg["window_depth"] + 1) - 1
        return windows * sum(7 ** depth for depth in range(1, cfg["depth"] + 1))
    if name == "rocket":
        return 2 * cfg["n_kernels"]
    if name == "minirocket":
        return 84 * max(1, cfg["n_kernels"] // 84)
    if name == "multirocket":
        return 2 * 84 * (cfg["n_kernels"] // 84) * cfg["n_features_per_kernel"]
    if name == "hydra":
        return 3 * 2 * cfg["n_groups"] * cfg["n_kernels"]
    if name == "mrhydra":
        return sum(estimated_width(dict(name=k, settings=v)) for k, v in cfg.items())
    return {"raw": 6, "raw_vector": 216, "band_stats": 54, "band_colours": 270,
            "band_ratios": 270, "astronomy": 96, "index_periodogram": 108, "quant": 2610,
            "tsf_set": 126, "catch22": 132, "catch22_benchmark": 132, "catch24": 144,
            "catch22_plus": 228}.get(name)


def resolve(candidate, inputs):
    """Bind just the missing settings without changing the catalogue."""
    if candidate.get("requires") and set(inputs) != set(candidate["requires"]):
        raise ValueError(f"Expected {candidate['requires']}")
    if "sequence" in candidate:
        result = {k: v for k, v in candidate.items() if k != "requires"}
        return dict(result, sequence=resolve(candidate["sequence"], inputs))
    module = _module(candidate)
    if module and candidate.get("requires"):
        return module.resolve(candidate, inputs)
    if (candidate["name"] != "catch22_plus" or candidate.get("requires") != ["patch_lengths"]
            or set(inputs) != {"patch_lengths"}):
        raise ValueError("Unknown LSST view inputs")
    lengths = inputs["patch_lengths"]
    if (not isinstance(lengths, list) or len(lengths) != 8
            or not all(type(x) is int and x > 0 for x in lengths) or sum(lengths) != 36):
        raise ValueError("Supply eight positive integer patch lengths covering 36 steps")
    resolved = {k: v for k, v in candidate.items() if k != "requires"}
    resolved["settings"] = dict(candidate["settings"], patch_lengths=list(lengths))
    return resolved


def _summaries(x):
    return np.stack((x.max(-1), x.min(-1), x.mean(-1), np.median(x, -1),
                     x.std(-1), *np.quantile(x, [.1, .25, .75, .9], axis=-1)), axis=-1)


def _divide(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den != 0)


def _astronomy(x):
    n = x.shape[-1]
    diff = x - x.mean(-1, keepdims=True)
    ss = np.sum(diff ** 2, axis=-1)
    # Guard exact constants even when floating-point means differ by one bit.
    span = np.ptp(x, axis=-1)
    ss[span == 0] = 0
    sd = np.sqrt(ss / (n - 1))
    skew = _divide(n * np.sum(diff ** 3, axis=-1), (n - 1) * (n - 2) * sd ** 3)
    eta = _divide(np.sum(np.diff(x, axis=-1) ** 2, axis=-1), ss)
    mad = np.median(abs(x - np.median(x, axis=-1, keepdims=True)), axis=-1)
    lo, hi = np.percentile(x, [5, 95], axis=-1)
    stats = dict(amplitude=span / 2, median_absolute_deviation=mad, skewness=skew, eta=eta)
    for p in _CENTRAL:
        a, b = np.percentile(x, [50 - p / 2, 50 + p / 2], axis=-1)
        stats[f"mid{p}"] = _divide(b - a, hi - lo)
    for stat in list(stats)[2:]:
        stats[f"{stat}_undefined"] = ~np.isfinite(stats[stat])
    names = [f"{channel}_{stat}" for channel in _CHANNELS for stat in stats]
    return np.stack(list(stats.values()), axis=-1).reshape(len(x), -1), names


def _fixed(name, x):
    if name == "raw_vector":
        return x.reshape(len(x), -1), [f"{c}_step{j}" for c in _CHANNELS for j in range(36)]
    if name == "index_periodogram":
        power = abs(np.fft.rfft(x - x.mean(-1, keepdims=True), axis=-1)) ** 2
        return power[..., 1:].reshape(len(x), -1), [
            f"{c}_power_{j}_over_36_cycles_per_index" for c in _CHANNELS for j in range(1, 19)]
    if name == "astronomy":
        return _astronomy(x)
    summaries = _summaries(x)
    if name == "band_stats":
        return summaries.reshape(len(x), -1), [f"{c}_{s}" for c in _CHANNELS for s in _STATS]
    values, names = [], []
    for i, j in itertools.combinations(range(6), 2):
        a, b = summaries[:, i], summaries[:, j]
        if name == "band_colours":
            values.extend((a - b, (a - b) / (abs(a) + abs(b) + 1e-12)))
            measures = ("diff", "normdiff")
        elif name == "band_ratios":
            values.extend((_divide(a, b), b == 0))
            measures = ("ratio", "ratio_undefined")
        else:
            raise ValueError(f"Unknown LSST view {name!r}")
        names.extend(f"channel{i}_channel{j}_{s}_{m}" for m in measures for s in _STATS)
    return np.concatenate(values, axis=1), names


def _missing(features, names):
    counts = (~np.isfinite(features)).sum(axis=tuple(range(features.ndim - 1)))
    return {names[j]: int(counts[j]) for j in np.flatnonzero(counts)}


def _impute(train, test, names, replace_zero=False):
    """Apply benchmark medians fitted exclusively on the training split."""
    missing = {"train": _missing(train, names), "heldout": _missing(test, names)}
    changed = set(missing["train"]) | set(missing["heldout"])
    if changed:
        train, test = train.copy(), test.copy()
        for j, name in enumerate(names):
            if name in changed:
                observed = train[:, j][np.isfinite(train[:, j])]
                value = 0 if replace_zero or not observed.size else np.median(observed)
                for x in (train, test):
                    x[~np.isfinite(x[:, j]), j] = value
    return train, test, missing


def _versions(candidate):
    packages = ["numpy"]
    if (candidate.get("aeon") or candidate.get("sparse") or candidate.get("fitted_grid")
            or candidate.get("learned_grid") or candidate.get("manual_grid")):
        packages.extend(["aeon", "scipy", "scikit-learn", "numba", "torch"])
    if candidate.get("manual_grid") or candidate.get("fitted_grid"):
        packages.extend(["PyWavelets", "astropy"])
    if candidate["name"] == "catch22_plus":
        packages.append("pycatch22")
    if candidate.get("transformation", candidate["name"]).startswith("tsfresh"):
        packages.extend(["pandas", "tsfresh"])
    if candidate.get("encoder") or candidate.get("learned_grid") or candidate.get("visit_embedding"):
        packages.extend(["torch", "scikit-learn", "huggingface-hub", "transformers", "einops",
                         "timm", "torchvision", "mantis-tsfm", "chronos-forecasting", "momentfm",
                         "tirex-ts", "open-clip-torch"])
    installed = {}
    for package in packages:
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            continue
    return installed


def _from_grid(candidate, x, y, z, seed, device, ids):
    """Run a single transformation on one complete sequence fitted in this fold."""
    grid = candidate["sequence"]
    train, test, features, source = transform(grid, x, y, z, seed, device, ids=ids)
    a, b = (np.ascontiguousarray(v.transpose(0, 2, 1), dtype=np.float64) for v in (train, test))
    name, cfg = candidate["transformation"], candidate["settings"]
    if name.startswith("tsfresh"):
        train, test, labels, info = view_aeon._tsfresh(name, a, y, b, cfg)

        def feature(label):
            dim, statistic = label.split("__", 1)
            return features[int(dim.removeprefix("dim_"))] + "__" + statistic

        labels = [feature(label) for label in labels]
        info["undefined"] = {
            part: {candidate["name"] + "__" + feature(k.removeprefix(name + "__")): count
                   for k, count in counts.items()} for part, counts in info["undefined"].items()}
    else:
        train, test, labels, info = view_aeon._kirby(name, a, b, cfg, features)
    info.update(source_view=grid["name"], source_features=features, sequence=source,
                transformation=name)
    return train, test, labels, info


def transform(candidate, X_train, y_train, X_test, seed, device, *, ids=None):
    """Build one complete view, preserving sample order in each split."""
    if candidate.get("requires"):
        raise ValueError(f"Missing LSST view inputs {candidate['requires']}")
    name = candidate["name"]
    x, z, y = map(np.asarray, (X_train, X_test, y_train))
    if any(a.ndim != 3 or a.shape[1:] != (36, 6) or not len(a)
           or not np.issubdtype(a.dtype, np.floating) or not np.isfinite(a).all()
           for a in (x, z)):
        raise ValueError("LSST expects finite flux, 36 steps and 6 channels per sample")
    if y.shape != (len(x),):
        raise ValueError("LSST needs one training label per training sample")
    info = {}
    if "sequence" in candidate:
        train, test, names, info = _from_grid(candidate, x, y, z, seed, device, ids)
    elif candidate.get("original_observations"):
        if ids is None or tuple(map(len, ids)) != (len(x), len(z)):
            raise ValueError("PLAsTiCC requires ordered training and held-out IDs")
        if candidate.get("visit_embedding"):
            train, test, names, info = visit_embeddings.transform(candidate, *ids, seed, device)
        else:
            train, test, names, info = observations.transform(candidate, *ids)
    elif _module(candidate):
        train, test, names, info = _module(candidate).transform(candidate, x, y, z, seed, device)
    elif name == "raw":
        train, test, names = x, z, list(_CHANNELS)
    elif candidate.get("encoder"):
        train, test, names, info = view_embeddings.encode(candidate, x, z, seed, device)
    else:
        a, b = (np.ascontiguousarray(v.transpose(0, 2, 1), dtype=np.float64) for v in (x, z))
        if candidate.get("sparse"):
            train, test, names = view_words.histograms(candidate, a, y, b, seed)
        elif candidate.get("aeon"):
            train, test, names, info = view_aeon.extract(candidate, a, y, b, seed)
        else:
            train, names = _fixed(name, a)
            test, _ = _fixed(name, b)
    shape = (36, len(names)) if candidate["kind"] == "grid" else (len(names),)
    if (not names or len(names) != len(set(names))
            or train.shape != (len(x), *shape) or test.shape != (len(z), *shape)):
        raise ValueError(f"{name} returned {train.shape}, {test.shape} and {len(names)} feature names")
    names = [f"{name}__{feature}" for feature in names]
    if _module(candidate) or candidate.get("sparse") or candidate.get("encoder") or name == "raw":
        for values in (train, test):
            if not np.isfinite(values.data if candidate.get("sparse") else values).all():
                raise ValueError(f"Nonfinite values in {name}")
    elif "undefined" not in info:
        train, test, info["undefined"] = _impute(
            train, test, names, candidate["settings"].get("replace_nans", False))
    info.setdefault("source_view", "raw")
    info.setdefault("padding", "none")
    source = source_view(candidate)
    if not source.get("original_observations"):
        info.setdefault("channels", list(_CHANNELS))
        info.update(input_steps=36, index_origin=0, bounds=[0, 36], archive_positions=36)
    elif "sequence" in candidate:
        info.update(input_steps=36, index_origin=0, bounds=[0, 36])
    info.update(features=len(names), coordinates=list(coordinates(candidate)),
                packages={**_versions(candidate), **info.get("packages", {})})
    return train, test, names, info
