"""Names, units, time positions and requirements for BEANS inputs.

Construct only the requested views. Different clocks never join by array index.
"""
import math
from . import data

KINDS = {"beans_bats": "sequence", "beans_bats_tabular": "vector"}
TRANSFORMS = ("quant", "tsf_set", "catch22", "tsfresh_all", "tsfresh_selected", "signatures")
TIMING = ("onset_ms", "progress", "previous_gap_ms", "rms_db", "slope_db_ms",
          "voiced", "syllable_number", "boundary_ms", "detector_agreement")
SHAPE = ("centre_khz", "q25_khz", "q50_khz", "q75_khz", "entropy", "flatness",
         "slope_db_khz", "spread_khz", "rolloff85_khz")
CHANGE = ("centre_khz", "spread_khz", "flatness", "entropy", "positive_flux", "rolloff85_khz")
PITCH = ("log2_pitch_khz", "saliency", "voiced_probability", "octave", "semitone_change",
         "hnr_db", "subharmonic_ratio", "candidate_agreement", "h1_h2_db",
         *(f"h{i}_db" for i in range(1, 9)), "harmonic_residual", *(f"d4c_{i}" for i in range(5)))
ACOUSTICS = ("duration_s", "mean_pitch_hz", "jitter", "mean_rms_db", "mean_centre_khz",
             "mean_flatness", "mean_saliency", "sd_pitch_hz", "sd_rms_db", "q25_rms_db",
             "q75_rms_db", "syllables_s", "mean_gap_ms")
MASKS = ("padding", "silence", "unvoiced", "pitch_missing", "click", "no_coverage")
SPECTRAL = {"shape6": SHAPE[:6], "shape7": SHAPE[:7], "shape9": SHAPE, "change": CHANGE,
            "peak": ("peak_khz",), "modulation": ("am_hz", "am_depth", "positive_flux"),
            "modulation_log": ("am_hz", "am_depth", "log_energy_flux")}
SIMPLE = {"wave": ("amplitude",), "envelope": ("hilbert",), "rms": ("rms_db",),
          "rms_slope": ("rms_db", "slope_db_ms"), "duration_count": ("duration_s", "syllables"),
          "biosound": ("biosound_f0", "biosound_f1", "biosound_saliency"),
          **{f"timing{n}": TIMING[:n] for n in (5, 7, 9)},
          **{f"pitch{n}": PITCH[:n] for n in (1, 7, 18, 23)}, **SPECTRAL}
NATIVE = ("energy", "pcen", "energy_pcen")
MEL = ("mfcc", "mfcc60", "mel", "mel60")
VOICED = ("prat1", "prat10")
VECTOR = ("duration_count", "mfcc_stats", "mfcc60_stats", "mel60_stats", "mel_stats",
          "pitch_contour", "peak_contour", "acoustics", "wavelet", "scattering")
OOF = ("gmm_scores", "logistic_scores", "expert_scores", "gate_weights")
SEGMENTED = {*VOICED, "duration_count", "pitch_contour", "peak_contour", "acoustics", "biosound",
             "masks", *(f"timing{n}" for n in (5, 7, 9)), *(f"pitch{n}" for n in (1, 7, 18, 23))}
PITCHED = {"pitch1", "pitch7", "pitch18", "pitch23", "pitch_contour", "acoustics"}
PREPROCESSING = ("finite", "standardize")


def names_for(name, s):
    if name in SIMPLE:
        return SIMPLE[name]
    if name in MEL:
        return tuple(f"{name}_{i}" for i in range(20 if name.startswith("mfcc") else 128))
    if name.endswith("_stats") and name in VECTOR:
        return tuple(f"{feature}_{op}" for op in ("mean", "sd", "min", "max")
                     for feature in names_for(name[:-6], {}))
    if name in VOICED:
        return tuple(f"{name}_{i}" for i in range(64))
    if name in NATIVE:
        return tuple(f"{variant}_{i}" for variant in name.split("_") for i in range(16))
    if name in ("lpc", "cepstrum"):
        fields = ("frequency_khz", "width_khz") if name == "lpc" else ("coefficient",)
        return tuple(f"{name}_{i}_{key}" for i in range(s["count"]) for key in fields)
    if name in ("pitch_contour", "peak_contour"):
        return tuple(f"{name}_{v}" for v in ("first_hz", "last_hz", "min_hz", "max_hz", "slope_hz_s"))
    if name == "acoustics":
        return ACOUSTICS[:6] + tuple(s["extra"])
    if name == "masks":
        return tuple(s["indicators"])
    if name in ("wavelet", "scattering"):
        return tuple(f"{name}_{v}" for v in s["paths"])
    if name in OOF:
        if name == "gate_weights":
            return tuple(f"gate_{j}" for j in range(16))
        return tuple(f"{name}_{j}_{bat}" for j in range(16 if name == "expert_scores" else 1)
                     for bat in data.LABELS)
    from .encoders import feature_names
    return feature_names(name, s)


def positive(n):
    return type(n) is int and n > 0


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _choices(items, allowed):
    return (isinstance(items, list) and set(items) <= set(allowed)
            and len(items) == len(set(items)))


def _validate(name, s):
    if name in OOF:
        from .supervised import validate
        return validate(name, s)
    if name not in set(SIMPLE) | set(MEL + NATIVE + VOICED + VECTOR) | {"masks", "lpc", "cepstrum"}:
        from .encoders import validate
        return validate(name, s)
    keys = set()
    if "offset" in s:
        keys.add("offset")
        require(s["offset"] == 1250 and name in {*SPECTRAL, *NATIVE, "rms", "rms_slope", "lpc",
                "cepstrum", "timing5", "timing7", "timing9"},
                "A 5 ms offset requires a native measurement with known support")
    if name in SEGMENTED or s.get("background"):
        keys.add("segmentation")
        require(s.get("segmentation") in ("archive", "audio3", "audio6", "audio9"),
                "Specify FileInfo or an audio threshold")
    if "background" in s:
        keys.add("background")
        acoustic = {*MEL, *NATIVE, *SPECTRAL, "wave", "envelope", "rms", "rms_slope",
                    "lpc", "cepstrum", "wavelet", "scattering", *(n+"_stats" for n in MEL)}
        require(s["background"] is True and name in acoustic,
                "Background needs an acoustic calculation")
    if "mask_clicks" in s:
        keys.add("mask_clicks")
        require(s["mask_clicks"] is True and name not in VECTOR, "Mask clicks on trajectories")
    if name in PITCHED or name == "masks" and "pitch_missing" in s["indicators"]:
        keys.update(("smoothing", "candidates"))
        require(type(s.get("smoothing")) in (int, float) and math.isfinite(s["smoothing"])
                and s["smoothing"] >= 0, "Specify a nonnegative pitch transition cost")
        require(s.get("candidates") and _choices(s["candidates"], ("pyin", "cepstrum", "acf", "crepe")),
                "Specify pitch candidates")
        if "crepe" in s["candidates"]:
            keys.add("crepe_sha256")
            from .pitch import BEST_WEIGHTS
            require(s["crepe_sha256"] == BEST_WEIGHTS, "Pin the bioacoustic CREPE weights")
    if name == "masks":
        keys.add("indicators")
        require(s["indicators"] and _choices(s["indicators"], MASKS), "Specify distinct masks")
    if name in ("lpc", "cepstrum"):
        keys.add("count")
        require(positive(s["count"]) and s["count"] <= (12 if name == "lpc" else 2048),
                "Check the number of peaks or cepstral coefficients")
    if name == "acoustics":
        keys.add("extra")
        require(_choices(s["extra"], ACOUSTICS[6:]), "Check additional acoustic summaries")
    if name in ("wavelet", "scattering"):
        keys.add("paths")
        require(s.get("paths") and all(type(k) is int and k >= 0 for k in s["paths"])
                and len(s["paths"]) == len(set(s["paths"])), "Specify distinct wavelet paths")
        if name == "wavelet":
            keys.update(("wavelet", "level", "summary"))
            require(positive(s["level"]) and max(s["paths"]) <= s["level"] and s["wavelet"]
                    and s["summary"] in ("mean_abs", "log_power"), "Invalid wavelet settings")
        else:
            keys.update(("J", "Q", "order"))
            require(positive(s["J"]) and positive(s["Q"]) and s["order"] in (1, 2),
                    "Specify scattering scales, filters and order")
    if name in ("pcen", "energy_pcen"):
        keys.update(("gain", "bias", "power", "smoothing", "eps"))
        require(all(type(s[k]) in (float, int) and math.isfinite(s[k]) and s[k] > 0
                    for k in ("gain", "bias", "power", "smoothing", "eps"))
                and s["smoothing"] <= 1, "Invalid PCEN settings")
    require(keys == s.keys(), f"Check {name} settings. Expected {sorted(keys)}")


def request(name, extent, settings, transform=None):
    return dict(name=name, extent=extent, settings=settings, transform=transform)


def title_for(req):
    """Make alternative measurements distinguishable in the ledger's fit list."""
    name, s = req["name"], req["settings"]
    parts = [name]
    if "encoder" in s:
        parts.append(s["encoder"])
        if "checkpoint" in s:
            import re
            checkpoint = re.sub("[^a-zA-Z0-9_-]+", "_", s["checkpoint"]).strip("_")
            if checkpoint and checkpoint != s["encoder"]:
                parts.append(checkpoint)
            parts.extend((s["extraction"], s["mode"], str(s["rate"]), s["alignment"],
                          "L" + "-".join(map(str, s["layers"])), f"F{s['regions']}"))
            if "audio_variant" in s:
                parts.append(s["audio_variant"]["name"])
            if "crop" in s:
                parts.append(s["crop"])
    elif name in ("lpc", "cepstrum"):
        parts.append(str(s["count"]))
    elif name == "masks":
        parts.extend(s["indicators"])
    elif name in OOF:
        parts.append(title_for(s["input"]))
    elif name in ("wavelet", "scattering"):
        parts.append("paths" + "-".join(map(str, s["paths"])))
    if s.get("segmentation", "archive") != "archive":
        parts.append(s["segmentation"])
    if s.get("background"):
        parts.append("background")
    if s.get("mask_clicks"):
        parts.append("masked")
    if s.get("offset"):
        parts.append("offset5")
    if req["extent"] == "full":
        parts.append("full")
    if "checkpoint" in s or "candidates" in s or name in (*OOF, "wavelet", "scattering", "acoustics", "pcen", "energy_pcen"):
        parts.append(data.digest(s)[:12])
    title = "_".join(parts)
    return title + ("__" + req["transform"] if req["transform"] else "")


def vector_width(method, trajectories):
    """Report widths fixed by KIRBy before reading the training data."""
    if method == "tsf_set":
        return 3 * (1 + 2 + 4) * trajectories
    if method == "catch22":
        return 22 * trajectories
    if method == "signatures":
        from kirby.timeseries.transform_kernels import n_signature_features
        return n_signature_features(trajectories)
    require(method in ("quant", "tsfresh_all", "tsfresh_selected"), "Unknown BEANS conversion")
    return None


def describe(req):
    require(isinstance(req, dict) and req.keys() == {"name", "extent", "settings", "transform"},
            "Specify BEANS view, length, settings and optional conversion")
    name, s, method, extent = (req[k] for k in ("name", "settings", "transform", "extent"))
    require(isinstance(name, str) and isinstance(s, dict) and extent in ("5s", "full"),
            "Supply five seconds or the full call")
    _validate(name, s)
    require("crop" not in s or extent == "5s", "Use a five-second window for a Perch crop")
    kind = "vector" if name in VECTOR else "sequence"
    clock = "native" if name in ("wave", "envelope") else "1ms" if name == "prat1" else "10ms"
    if s.get("offset") == 1250:
        clock = "10ms_offset5"
    if "encoder" in s:
        from .encoders import dimensions
        width = math.prod(dimensions(name, s))
    else:
        width = len(names_for(name, s))
    if name in OOF:
        parent = describe(s["input"])
        require(parent["extent"] == extent, "Scores and source must cover the same sound")
        kind, clock = parent["kind"], parent["clock"]
    elif "encoder" in s:
        from .encoders import geometry
        kind, clock = geometry(name, s)
    if method is not None:
        require(kind == "sequence" and method in TRANSFORMS, "Convert a single sequence view")
        kind, clock = "vector", None
    return dict(name=title_for(req), request=req, extent=extent, kind=kind,
                clock=clock if kind == "sequence" else None,
                width=width if method is None else vector_width(method, width), input_width=width)


def check_addition(a, b):
    require(a["kind"] == b["kind"] and a["extent"] == b["extent"] and a["clock"] == b["clock"],
            "Mismatched time positions, extent or input kind")
    x, y = a["request"], b["request"]
    require(x != y, "No BEANS self-addition")
    if not x["transform"] and not y["transform"]:
        fields = [set(names_for(v["name"], v["settings"])) for v in (x, y)]
        require(not fields[0] & fields[1], "Overlapping BEANS measurements")
