"""Frozen BEANS inputs. Preserve layer, interval, time and channel order."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from . import audio, data, views
from .catalog import positive, require

AVES_WEIGHTS = "7a7dfaff2ea0b617cae1d82d7831e766be2a9ac00e37962a26f0a1b285be2530"
AVES_CONFIG = "5c6ad4a9469bfa0f4ca705eed0cb814241048546833cbd291a32a6082ed96dc9"
BIRDAVES_WEIGHTS = "3427869cb939e48fa3052db0f2e611705b83f42e8f9feab65280d9d3f195d72a"
VGG_WEIGHTS = "10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b"
# Per frequency position, not per concatenated layer.
WIDTHS = {
    **{k: 768 for k in ("aves_bio", "birdaves", "hubert", "wavlm", "beats", "beats_bio",
        "beats_all", "beats_nlm", "beats_ft", "eat", "eat_ft", "eat_bio", "eat_all", "sl_eat_bio", "sl_eat_all",
        "audiomae", "audiomae_ft", "vit_ins")},
    **{k: 1024 for k in ("hubert_large", "wavlm_large", "xeus", "birdmae_large", "birdnet", "convnext_bs")},
    **{k: 1280 for k in ("birdmae_huge", "perch", "surfperch", "effnet_as", "effnet_bio", "effnet_all")},
    "perch2": 1536, "metaperch": None, "biobaseline": None, "animal2vec_xc": None,
    "protoclr": 384, "biolingual": 512, "clap_laion": 512, "vggish": 128}
FRONT = {"vggish": 64, "beats": 128, "eat": 128, "birdmae_large": 128, "birdmae_huge": 128,
         "convnext_bs": 128, "perch2": 128, "birdnet": 192,
         **{k: 128 for k in ("beats_ft", "beats_bio", "beats_all", "beats_nlm", "eat_ft",
                             "eat_bio", "eat_all", "sl_eat_bio", "sl_eat_all")}}
VECTOR = {"embedding", "summary", "band_embeddings", "band_scores"}
SEQUENCE = {"frames", "band_frames", "frontend", "band_trajectories"}
NATIVE = {"band_scores", "band_trajectories"}
BAND = {"band_embeddings", "band_frames"}
LOCAL = {"aves_bio": AVES_WEIGHTS, "birdaves": BIRDAVES_WEIGHTS, "vggish": VGG_WEIGHTS}


def dimensions(name, s):
    if name in NATIVE:
        return 1, 16, 2
    if name == "frontend":
        return 1, 1, FRONT[s["encoder"]]
    if s["extraction"] == "blocks":
        return 1, 1, s["channels"]
    return (len(s["layers"]), 16 if name in BAND else s["regions"] if name == "frames" else 1, s["channels"])


def feature_names(name, s):
    if name in NATIVE:
        return tuple(f"{s['encoder']}_{name}_{i}_{k}" for i in range(16) for k in ("entropy", "flux"))
    if s["extraction"] == "blocks":
        from .esp import block_sizes
        widths, _ = block_sizes(s["layers"])
        return tuple(f"{s['encoder']}_{s['mode']}_projection_{i}_{j}"
                     for i, width in zip(s["layers"], widths) for j in range(width))
    layers, regions, width = dimensions(name, s)
    return tuple(f"{s['encoder']}_{name}_{s['mode']}_L{layer}_F{f}_{c}"
                 for layer in s["layers"] for f in range(regions) for c in range(width))


def geometry(name, s):
    if name in VECTOR:
        return "vector", None
    if name in NATIVE or s["alignment"] == "10ms":
        return "sequence", "10ms"
    source = s["backend"] if s["backend"] in ("bird", "foundation") else "uniform"
    return "sequence", data.digest([source, *(s[k] for k in ("mode", "rate", "hop", "support", "steps"))])


def validate(name, s):
    require(name in VECTOR | SEQUENCE, f"Unknown BEANS input {name}")
    if name in NATIVE:
        require(s == {"encoder": "native"} or (name == "band_scores" and s == {"encoder": "multiband"}),
                "Choose native measurements or the multiband source scores")
        return
    expected = {"encoder", "mode", "rate", "alignment", "hop", "support", "steps", "layers",
                "channels", "regions", "backend", "checkpoint", "sha256", "extraction"}
    if s.get("backend") == "cache":
        expected.add("manifest")
    if "crop" in s:
        expected.add("crop")
        require(name == "embedding" and s["encoder"] == "perch2" and s["backend"] == "onnx"
                and s["mode"] == "ordinary" and s["crop"] in ("peak", "random")
                and "audio_variant" not in s, "Select a single explicit Perch call crop")
    if "audio_variant" in s:
        expected.add("audio_variant")
        variant = s["audio_variant"]
        require(set(variant) == {"name", "value"} and variant["name"] in ("pitch_shift", "time_stretch")
                and name in VECTOR and np.isfinite(variant["value"])
                and (variant["name"] != "time_stretch" or variant["value"] > 0),
                "Pitch shift and stretch must retain explicit settings")
    require(s.keys() == expected, f"Specify the complete encoder and extraction settings for {name}")
    enc = s["encoder"]
    require(enc in WIDTHS and s["mode"] in ("ordinary", "slow", *audio.BANDS), "Check BEANS encoder or treatment")
    require((name in BAND) == (s["mode"] in audio.BANDS), "Use 16 ordered intervals for multiband inputs")
    require(all(positive(s[k]) for k in ("channels", "regions", "rate", "steps"))
            and all((type(s[k]) in (float, int) and math.isfinite(s[k]) and s[k] > 0)
                    for k in ("hop", "support"))
            and s["layers"] and all(type(v) is int and v >= 0 for v in s["layers"])
            and len(s["layers"]) == len(set(s["layers"])), "Check layer and frame dimensions")
    require(s["alignment"] in ("source", "10ms") and (name not in VECTOR or s["alignment"] == "source"),
            "Unsupported time alignment")
    if s["alignment"] == "10ms":
        advance = s["hop"] * (1 if s["mode"] == "slow" else data.RATE / s["rate"])
        require(advance <= data.RATE / 100, "Coarser encoder frames need their own clock or cross-attention")
    if s["extraction"] == "blocks":
        require(s["backend"] == "esp" and enc.startswith("effnet") and name == "frames",
                "Only EfficientNet exposes these projections")
    require(s["extraction"] in ("hidden", "attention", "projection", "summary", "filterbank", "spatial",
                                 "blocks", "fc2"),
            "Need local features or a call summary, never classifier outputs")
    require(bool(s["checkpoint"]) and re.fullmatch("[0-9a-f]{64}", s["sha256"]),
            "Pin the exact encoder checkpoint")
    if name == "frontend":
        require(enc in FRONT and s["channels"] == FRONT[enc] and s["layers"] == [0]
                and s["regions"] == 1 and s["extraction"] == "filterbank", "Check encoder input geometry")
    else:
        width = WIDTHS[enc]
        if enc in ("biolingual", "clap_laion") and name == "frames":
            width = 768 if s["backend"] == "huggingface" else None
        if enc == "convnext_bs" and s["backend"] == "cache" and s["channels"] == 768:
            width = 768  # Paper width. The released Base weights return 1,024.
        if enc.startswith("effnet") and name == "frames":
            width = None
        require(width is None or width == s["channels"], "Unexpected encoder channel count")
    if enc == "perch2" and name == "frames":
        require(s["regions"] in (3, 4), "Specify paper or exported Perch geometry")
    if enc.startswith(("beats", "eat")) and name == "frames":
        require(s["regions"] == 8 and s["hop"] == 2560 and s["support"] == 2800,
                "Check the eight regions and 160 ms patch advance")
    if enc == "protoclr":
        require(s["rate"] in (16000, 32000), "Retain both documented ProtoCLR rates")
    if s["backend"] == "xeus":
        from .xeus import check
        check(name, s)
    elif s["backend"] == "foundation":
        from .foundation import check
        check(name, s)
    elif s["backend"] == "tensorflow":
        from .perch import check
        check(name, s)
    elif s["backend"] == "bird":
        from .bird import check
        check(name, s)
    elif s["backend"] == "esp":
        from .esp import check
        check(name, s)
    elif s["backend"] == "huggingface":
        from .exports import check_hf
        check_hf(name, s)
    elif s["backend"] == "onnx":
        from .onnx_audio import check
        check(name, s)
    elif s["backend"] == "cache":
        require(re.fullmatch("[0-9a-f]{64}", s["manifest"]), "Pin the input manifest")
    else:
        require(s["backend"] == "local" and s["rate"] == 16000, "Use an aligned encoder export")
        if name == "frontend":
            require(enc in ("vggish", "beats", "eat") and s["hop"] == 160 and s["support"] == 400,
                    "This encoder needs its own input export")
        else:
            require(enc in LOCAL and s["sha256"] == LOCAL[enc] and s["regions"] == 1
                    and (s["extraction"] == "hidden" or s["extraction"] == "fc2" and enc != "vggish")
                    and name != "summary", "Check local checkpoint")
            if enc in ("aves_bio", "birdaves"):
                require(1 <= min(s["layers"]) and max(s["layers"]) <= 12 and s["hop"] == 320
                        and s["support"] == 400, "Check AVES layer or timing")
            else:
                require(s["layers"] == [1] and s["hop"] == 15360 and s["support"] == 15600,
                        "VGGish has 96 frames per example")


def _file(name, expected):
    path = Path(os.environ["KIRBY_BEANS_MODELS"]) / name
    require(data.checksum(path) == expected, f"Unexpected weights or configuration in {name}")
    return path


@lru_cache(maxsize=1)
def local_model(name):
    import torch
    import torchaudio

    if name in ("aves_bio", "birdaves"):
        prefix = "aves" if name == "aves_bio" else "birdaves"
        config = json.loads(_file(prefix+".json", AVES_CONFIG).read_text())
        net = torchaudio.models.wav2vec2_model(**config, aux_num_out=None)
        path = _file(prefix+".pt", LOCAL[name])
    elif name == "vggish":
        from .networks import vggish
        net = vggish()
        path = _file("vggish.pt", VGG_WEIGHTS)
    else:
        raise ValueError("Use verified frozen features for this encoder")
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False)


def _local(x, name, s):
    import torch

    enc = s["encoder"]
    if s["backend"] == "xeus":
        from .xeus import extract
        return extract(x, s)
    if s["backend"] == "foundation":
        from .foundation import extract
        return extract(x, name, s)
    if s["backend"] == "tensorflow":
        from .perch import extract
        return extract(x, s["encoder"])
    if s["backend"] == "bird":
        from .bird import extract
        return extract(x, name, s)
    if s["backend"] == "esp":
        from .esp import extract
        return extract(x, name, s)
    if s["backend"] == "huggingface":
        from .exports import extract_hf
        return extract_hf(x, s)
    if s["backend"] == "onnx":
        from .onnx_audio import run
        return run(x, name, s)
    if name == "frontend":
        features, hop, support = audio.frontend(x, enc)
        return features
    model = local_model(enc)
    with torch.inference_mode():
        if enc == "vggish":
            feats = audio.frontend(x, enc)[0]
            return model(torch.from_numpy(feats.reshape(-1, 1, 96, 64))).numpy()
        outputs, handles = {}, []
        try:
            if s["extraction"] == "fc2":
                for k in s["layers"]:
                    projection = model.encoder.transformer.layers[k-1].feed_forward.output_dense
                    def capture(module, inputs, result, k=k):
                        outputs[k] = result[0].detach().clone()
                    handles.append(projection.register_forward_hook(capture))
            layers, _ = model.extract_features(torch.from_numpy(x[None]), num_layers=max(s["layers"]))
        finally:
            for handle in handles:
                handle.remove()
        values = [outputs[k] if handles else layers[k-1][0] for k in s["layers"]]
        return torch.cat(values, dim=1).numpy()


def frame_spans(count, settings):
    if settings["backend"] == "foundation":
        from .foundation import spans
        return spans(count, settings)
    if settings["backend"] == "bird":
        from .bird import spans
        return spans(count, settings)
    return audio.support(count, settings["hop"], settings["support"], settings["rate"], settings["mode"])


def _covered(s, spans, n, samples):
    keep = spans[:, 0] < n
    if (s["backend"] in ("esp", "local") and s["encoder"] in
            ("eat", "eat_ft", "eat_all", "eat_bio", "sl_eat_all", "sl_eat_bio")
            and s["extraction"] != "summary"):
        # EAT pads the filterbank after calculation. A partially covered
        # 25 ms frame normally has no measured value. A nonempty final
        # window shorter than one frame is padded before measurement.
        start = np.arange(len(spans))*s["hop"]
        keep &= (start+400 <= samples) | ((start % (1024*160) == 0) & (start < samples))
    return keep


def frozen(wave, req):
    name, s, extent = req["name"], req["settings"], req["extent"]
    rate = s["rate"]
    n = min(len(wave), 5*data.RATE) if extent == "5s" else len(wave)
    if s["encoder"] == "vggish" and s["mode"] == "ordinary":
        inputs = [audio.beans_resample(wave, rate)]
    else:
        inputs = audio.treatment(wave[:n], s["mode"], rate)
    parts, lengths = [], []
    for x in inputs:
        if s["encoder"] == "vggish" and extent == "5s" and s["mode"] == "ordinary":
            x = np.pad(x[:5*rate], (0, max(0, 5*rate-len(x))))
        if "audio_variant" in s:
            import librosa
            v = s["audio_variant"]
            x = (librosa.effects.pitch_shift(x, sr=rate, n_steps=v["value"]) if v["name"] == "pitch_shift"
                 else librosa.effects.time_stretch(x, rate=v["value"]))
        if s["encoder"] == "vggish" and extent == "full":
            # 96 positions with a 160-sample hop and 400-sample window.
            # Include the last partial example without changing the BEANS 5 s input.
            examples = max(1, math.ceil((len(x)-240)/15360))
            x = np.pad(x, (0, 15360*examples+240-len(x)))
        lengths.append(len(x))
        parts.append(_local(x, name, s))
    require(len(set(lengths)) == 1, "BEANS translated intervals have different durations")
    # Layer then interval then channel. Never merge time and frequency before the head.
    count = dimensions(name, s)[0]
    z = np.stack([p.reshape(len(p), count, -1) for p in parts], axis=2)
    x = z.reshape(len(z), -1)
    if len(x) > s["steps"]:
        raise ValueError("The declared BEANS encoder length would discard frames")
    spans = frame_spans(len(x), s)
    if name in VECTOR:
        variant = s.get("audio_variant", {})
        adjusted = n / variant["value"] if variant.get("name") == "time_stretch" else n
        covered = _covered(s, spans, adjusted, lengths[0])
        require(covered.any(), "No valid BEANS audio for this embedding")
        return x[covered].mean(0), None, None
    return x, spans, _covered(s, spans, n, lengths[0])


def _manifest(req):
    settings = dict(req["settings"])
    digest = settings.pop("manifest")
    path = Path(os.environ["KIRBY_BEANS_FEATURES"]) / digest / "manifest.json"
    require(data.checksum(path) == digest, "BEANS encoder manifest changed")
    meta = json.loads(path.read_text())
    require(meta["request"] == dict(req, settings=settings) and meta["label_input"] is False
            and meta["calls_sha256"] == data.CHECKSUMS["calls.csv"]
            and meta["order"] == "time,layer,region,channel"
            and meta["exposure"] in ("disjoint", "unknown", "overlap"),
            "BEANS encoder source, layout or label exposure differs")
    return path.parent, meta


def _cached(folder, meta, file, name, s):
    path = folder / (file + ".npz")
    require(data.checksum(path) == meta["files"][file], "BEANS learned feature checksum changed")
    with np.load(path, allow_pickle=False) as arrays:
        require(arrays["id"].item() == file, "BEANS encoder call ID mismatch")
        x = arrays["features"]
        if name in VECTOR:
            require(x.shape == dimensions(name, s), "Wrong BEANS whole-call geometry")
            return x.ravel(), None, None
        spans, valid = arrays["spans"], arrays["valid"]
        require(x.shape == (len(spans), *dimensions(name, s)) and spans.shape == (len(x), 2)
                and len(x) <= s["steps"] and valid.shape == (len(x),) and valid.dtype == bool,
                "Wrong BEANS spatial geometry, times or coverage")
        return x.reshape(len(x), -1), spans, valid


def crop_start(wave, mode, seed):
    """The KIRBy window comparison is independent of how the encoder was trained."""
    maximum = max(0, len(wave)-5*data.RATE)
    if maximum == 0:
        return 0
    if mode == "peak":
        return int(np.clip(np.abs(wave).argmax() - 5*data.RATE//2, 0, maximum))
    if mode != "random" or seed is None:
        raise ValueError("Check BEANS crop or view seed")
    # A stable per-waveform seed keeps offsets independent of sample order.
    rng = np.random.default_rng([seed, int(views.fingerprint(wave)[:16], 16)])
    return int(rng.integers(0, maximum+1))


def read(calls, view, order, limit, seed=None):
    req = view["request"]
    name, s, extent = req["name"], req["settings"], req["extent"]
    names = feature_names(name, s)
    vector = name in VECTOR
    if vector:
        positions = None
    elif view["clock"] == "10ms":
        positions = views.steps("10ms", extent)[1]
    else:
        span = frame_spans(s["steps"], s)
        positions = span.mean(1)
    shape = (len(order),) + (() if vector else (len(positions),)) + (len(names),)
    if math.prod(shape)*4 > limit*2**30:
        raise MemoryError(f"Encoder matrix {shape} exceeds {limit} GiB")
    x = np.zeros(shape, np.float32)
    keep = None if vector else np.zeros(shape[:2], bool)
    cached = s.get("backend") == "cache"
    details = dict(clock=view["clock"], extent=extent, encoder=s["encoder"], dimensions=list(dimensions(name, s)))
    if s.get("backend") and name != "frontend":
        details["exposure"] = "unknown"
    if cached:
        folder, manifest = _manifest(req)
        details["exposure"] = manifest["exposure"]
    if (s.get("backend") in ("onnx", "foundation") or s.get("backend") == "esp" and s["encoder"].startswith("effnet")
            or s.get("backend") == "huggingface" and s["extraction"] == "spatial"):
        details["time_interpretation"] = "nominal bins within a padded encoder window"
    if name not in NATIVE:
        details.update(checkpoint=s["checkpoint"], sha256=s["sha256"],
                       support_samples=s["support"]*(1 if s["mode"] == "slow" else data.RATE/s["rate"]))
    if s.get("extraction") == "blocks":
        from .esp import block_sizes
        details["projection_widths"] = block_sizes(s["layers"])[0]
        details["projection_hops_samples"] = [
            block_sizes([i])[1]*(1 if s["mode"] == "slow" else data.RATE/s["rate"]) for i in s["layers"]]
    uncovered = []
    for j, i in enumerate(order):
        clip = data.clip(calls, i)
        n = min(clip.end-clip.start, 5*data.RATE) if extent == "5s" else clip.end-clip.start
        if name in NATIVE:
            if s["encoder"] == "multiband":
                x[j] = audio.source_scores(calls.wave(i)[:n]).ravel()
                continue
            centres = views.steps("10ms", extent)[1]
            observed = centres < n
            z = audio.frequency_inputs(calls.wave(i)[:n], centres[observed])
            if vector:
                x[j] = z.mean(0)
            else:
                x[j, observed] = z
                keep[j] = observed
            continue
        if cached:
            values, spans, valid = _cached(folder, manifest, calls.ids[i], name, s)
        else:
            wave = calls.wave(i)
            if "crop" in s:
                offset = crop_start(wave, s["crop"], seed)
                details.setdefault("start_samples", []).append(offset)
                wave = wave[offset:offset+5*data.RATE]
            values, spans, valid = frozen(wave, req)
        require(np.isfinite(values).all(), "Nonfinite BEANS encoder values")
        if vector:
            x[j] = values
            continue
        expected = frame_spans(len(values), s)
        require(np.allclose(spans, expected, rtol=0, atol=.5) and not np.any(valid & (spans[:, 0] >= n)),
                "BEANS encoder timestamps or coverage disagree with the waveform")
        uncovered.append(float(max(0, n-spans[valid, 1].max())) if valid.any() else n)
        if s["alignment"] == "10ms":
            x[j], keep[j] = audio.align(values, spans, positions, 2500, n, valid)
        else:
            x[j, :len(values)] = values
            keep[j, :len(values)] = valid
    details["uncovered_tail_samples"] = uncovered
    return views.Batch(calls.ids[order], x, names, positions, keep, details)
