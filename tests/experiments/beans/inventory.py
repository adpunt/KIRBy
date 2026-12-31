"""Independent widths and intended additions for BEANS. No ranking or search."""
import numpy as np

from . import catalog, data

# Independent of adapter outputs. Use the corresponding extent and clock at each fit.
BASES = {
    "wave": ("envelope",), "envelope": ("wave",),
    "rms": ("mfcc", "energy"), "rms_slope": ("mfcc", "energy"),
    "pitch1": ("mfcc", "energy"), "peak": ("mfcc", "energy"),
    "lpc": ("mfcc", "energy"), "cepstrum": ("mfcc", "energy"),
    "duration_count": ("mfcc_stats", "embedding"),
    "wavelet": ("mfcc_stats", "embedding"), "scattering": ("mfcc_stats", "embedding"),
    "masks": ("mfcc", "energy"),
}
WIDTHS = {"wave": 1, "envelope": 1, "rms": 1, "rms_slope": 2, "pitch1": 1, "peak": 1,
          "duration_count": 2, "mfcc": 20, "mfcc60": 20, "mel": 128, "mel60": 128,
          "prat1": 64, "prat10": 64, "timing5": 5, "timing7": 7, "timing9": 9,
          "pitch7": 7, "pitch18": 18, "pitch23": 23, "biosound": 3, "shape6": 6,
          "shape7": 7, "shape9": 9, "change": 6, "modulation": 3, "modulation_log": 3,
          "energy": 16, "pcen": 16, "energy_pcen": 32, "gmm_scores": 10, "logistic_scores": 10,
          "expert_scores": 160, "gate_weights": 16, "band_scores": 32, "band_trajectories": 32,
          "mfcc_stats": 80, "mfcc60_stats": 80, "mel60_stats": 512, "mel_stats": 512,
          "pitch_contour": 5, "peak_contour": 5}
WIDER = {"timing5": ("mfcc", "frames"), "pitch7": ("mfcc", "frames"),
         "energy": ("frames", "frontend"), "pcen": ("frames", "frontend"),
         "gmm_scores": ("mfcc", "energy"), "logistic_scores": ("mfcc", "energy")}


def roles(request, width):
    """Use each measured, fold-specific width including fitted or converted inputs."""
    name, s = request["name"], request["settings"]
    if not catalog.positive(width):
        raise ValueError("Provide a measured positive BEANS width for the independent inventory")
    if request["transform"] is not None:
        return ("mfcc_stats", "embedding") if width <= 2 else ()
    expected = WIDTHS.get(name)
    if name == "lpc":
        expected = 2*s["count"]
    if name == "cepstrum":
        expected = s["count"]
    if name in ("wavelet", "scattering"):
        expected = len(s["paths"])
    if name == "masks":
        expected = len(s["indicators"])
    if name == "acoustics":
        expected = 6+len(s["extra"])
    if expected is not None and width != expected:
        raise ValueError("BEANS measured width differs from independent requirements")
    if width <= 2:
        if name in BASES:
            # The native energy bands support a shifted grid. The released
            # MFCC grid is anchored at zero and must not be paired by index.
            if s.get("offset") == 1250:
                return ("energy",)
            return BASES[name]
        raise ValueError(f"Specify a separate pair for narrow input {name}")
    if name in ("gmm_scores", "logistic_scores"):
        parent = catalog.describe(s["input"])
        if parent["clock"] != "10ms":
            return (s["input"]["name"],)
    if s.get("offset") == 1250:
        return ()  # Wider optional comparisons require independently aligned times.
    return WIDER.get(name, ())


def check_fixed_waveform(task, spec):
    """Verify the sole fixed, single-trajectory input for an incompatibility claim."""
    from experiments.papers.beans_sweep import check_spec
    from . import models, networks

    cfg = spec["configuration"]
    model, view = cfg["model"], cfg["view"]
    if (task != "beans_bats" or "augmentation" in cfg or view["width"] != 1
            or view["request"]["name"] != "wave" or model["name"] not in networks.WAVE):
        raise ValueError("BEANS exception requires a standalone fixed waveform classifier")
    check_spec(task, spec)
    # The requested model must accept the original sound and reject any
    # added channel, regardless of how many trajectories the other input has.
    models.validate(model, view, cfg["device"], cfg["diagnostic"])
    try:
        models.validate(model, view, cfg["device"], cfg["diagnostic"], paired=True)
    except ValueError as error:
        if str(error) == "Fixed feature geometry cannot receive an arbitrary addition":
            return
        raise
    raise ValueError("This BEANS classifier can accept a second trajectory")


def allocation_inputs(items):
    """Check the actual arrays passed to KIRBy, before any quota is assigned."""
    if not items:
        raise ValueError("No BEANS inputs")
    first, sample = items[0]
    names, values, families = set(), {}, set()
    for view, batch in items:
        req = view["request"]
        batch.check()
        if (view["kind"] != first["kind"] or view["extent"] != first["extent"]
                or view["clock"] != first["clock"] or not np.array_equal(batch.ids, sample.ids)
                or not np.array_equal(batch.positions, sample.positions)):
            raise ValueError("BEANS calls or time positions differ")
        key = view["name"]
        # Preserve different encoders. Two settings of the same extraction
        # cannot acquire separate quotas by changing their display names.
        family = (req["name"], req["transform"], req["settings"].get("encoder"))
        if family in families or key in values or names.intersection(batch.names):
            raise ValueError("An alternative or shared measurement would receive two allocations")
        if view["width"] is not None and batch.x.shape[-1] != view["width"]:
            raise ValueError("Unexpected allocated width")
        names.update(batch.names)
        families.add(family)
        values[key] = batch.x
    return values


def check_reports(task, planned, lines):
    """Confirm exact coverage before looking at scores."""
    import json
    got = [json.loads(line) for line in lines if line.strip()]
    if (len(got) != len(planned) or {item["unit"] for item in got} != set(planned)
            or any(item["task"] != task or data.encode(item["spec"]) != data.encode(planned[item["unit"]])
                   for item in got)):
        raise ValueError("BEANS sweep-report differs from the requested plan")
    return got
