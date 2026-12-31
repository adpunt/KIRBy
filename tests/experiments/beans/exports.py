"""Label-free checkpoint and feature interfaces. No remote code or batch launch."""
from functools import lru_cache
import os
from pathlib import Path
import uuid

import numpy as np

from . import audio, data
from .catalog import require

SPEECH = ("hubert", "hubert_large", "wavlm", "wavlm_large", "birdaves")
CLAP = ("clap_laion", "biolingual")


def tree_digest(path):
    return data.digest({str(p.relative_to(path)): data.checksum(p)
                        for p in sorted(path.rglob("*")) if p.is_file() and not p.name.startswith("._")})


def check_hf(name, s):
    if s["encoder"] in SPEECH:
        require(name in ("frames", "embedding") and s["extraction"] == "hidden"
                and s["regions"] == 1 and s["rate"] == 16000 and min(s["layers"]) >= 1
                and (s["hop"], s["support"]) == (320, 400), "Check speech layer and stride")
    else:
        require(s["encoder"] in CLAP and s["rate"] == 48000 and s["layers"] == [0]
                and s["support"] == s["hop"], "Check CLAP sample rate and geometry")
        if name == "frames":
            require(s["extraction"] == "spatial" and s["regions"] == 2 and s["channels"] == 768
                    and s["hop"] == 15000, "Check the two frequency regions per CLAP time bin")
        else:
            require(name == "embedding" and s["regions"] == 1 and s["extraction"] == "projection",
                    "CLAP requires one projected audio vector per window")


@lru_cache(maxsize=1)
def huggingface(encoder, expected):
    from transformers import AutoFeatureExtractor, AutoModel, ClapAudioModelWithProjection

    path = Path(os.environ["KIRBY_BEANS_MODELS"]) / encoder
    require(path.is_dir() and tree_digest(path) == expected, "Local Hugging Face weights or processor changed")
    proc = AutoFeatureExtractor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    cls = ClapAudioModelWithProjection if encoder in CLAP else AutoModel
    parameters = dict(local_files_only=True, output_loading_info=True)
    if (path / "model.safetensors").is_file():
        parameters["use_safetensors"] = True
    else:
        # Original public releases in the older PyTorch format. A complete
        # directory digest is mandatory, even for an audio-only extraction.
        import torch
        parameters["state_dict"] = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    net, info = cls.from_pretrained(path, **parameters)
    require(not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"],
            f"Missing or incompatible {encoder} weights: {info['missing_keys'][:4]}")
    net.eval().requires_grad_(False)
    if encoder in SPEECH:
        stride, support = 1, 1
        for jump, kernel in zip(net.config.conv_stride, net.config.conv_kernel):
            support += (kernel-1)*stride
            stride *= jump
        require((stride, support) == (320, 400), "Speech checkpoint has a different clock")
    return proc, net


def clap_windows(processor, samples, rate):
    """Keep short calls independent of their neighbours and cover the final window."""
    step = processor.nb_max_samples
    chunks, counts = [], []
    for wave in samples:
        blocks = [wave[i:i+step] for i in range(0, len(wave), step)]
        require(len(blocks) > 0, "Empty CLAP input")
        chunks.extend(blocks)
        counts.append(len(blocks))
    # No block exceeds the model's window. A fused processor otherwise marks
    # one random short call as long, depending on the prediction batch.
    features = processor(chunks, sampling_rate=rate, return_tensors="pt")["input_features"]
    import torch
    return features, torch.zeros((len(chunks), 1), dtype=torch.bool), counts


def extract_hf(x, s):
    import torch
    encoder = s["encoder"]
    proc, net = huggingface(encoder, s["sha256"])
    with torch.inference_mode():
        if encoder in CLAP:
            spatial_output = s["extraction"] == "spatial"
            step = int(s["hop"])*(32 if spatial_output else 1)
            require(step == proc.nb_max_samples, "Use the CLAP processor's input window")
            if spatial_output:
                # Repeating the end would give real positions the wrong time.
                x = np.pad(x, (0, (-len(x)) % step))
            values, longer, _ = clap_windows(proc, [x], s["rate"])
            out = net(input_features=values, is_longer=longer)
            if spatial_output:
                local = out.last_hidden_state
                require(tuple(local.shape[1:]) == (768, 2, 32), "Check this CLAP layer before assigning times")
                return local.permute(0, 3, 2, 1).reshape(-1, 1536).numpy()
            return out.audio_embeds.numpy()
        z = proc(x, sampling_rate=s["rate"], return_tensors="pt")
        layers = net(**z, output_hidden_states=True).hidden_states
        require(max(s["layers"]) < len(layers), "Missing requested encoder layer")
        return torch.cat([layers[i][0] for i in s["layers"]], -1).numpy()


def spatial(tokens, regions, channels, *, order, prefix):
    """Convert a declared checkpoint token order without guessing from the total size."""
    require(tokens.ndim == 2 and tokens.shape[-1] == channels and 0 <= prefix < len(tokens)
            and (len(tokens)-prefix) % regions == 0, "Check layer, prefix and frequency-region count")
    z = tokens[prefix:]
    if order == "time_frequency":
        return z.reshape(-1, regions, channels)
    if order == "frequency_time":
        return z.reshape(regions, -1, channels).transpose(1, 0, 2)
    raise ValueError("Declare the checkpoint token order")


def layer_extract(model, x, settings, *, order, prefix, layers_first=False):
    """AVEX protocol. A returned mean or a classifier output cannot stand in for local features."""
    import torch
    with torch.inference_mode():
        out = model.eval().extract_embeddings(torch.as_tensor(x)[None], aggregation="none")
    if isinstance(out, torch.Tensor) and out.ndim >= 3:
        # AVEX unwraps a single requested intermediate layer.
        out = [out]
    require(isinstance(out, (tuple, list)), "Require local AVEX hook outputs")
    panels = []
    for idx in settings["layers"]:
        require(0 <= idx < len(out), "Unavailable AVEX hook")
        value = out[idx].detach().cpu().numpy()
        if layers_first:
            value = value.swapaxes(0, 1)
        require(value.shape[0] == 1, "Pass exactly one waveform")
        if order in ("time_frequency", "frequency_time"):
            z = spatial(value[0], settings["regions"], settings["channels"], order=order, prefix=prefix)
        elif order == "channel_frequency_time":
            require(value.ndim == 4 and prefix == 0, "A convolutional map has no prefix")
            z = value[0].transpose(2, 1, 0)
        elif order == "channel_time_frequency":
            require(value.ndim == 4 and prefix == 0, "A convolutional map has no prefix")
            z = value[0].transpose(1, 2, 0)
        elif order == "time_channel_frequency":
            require(value.ndim == 3 and value.shape[2] == settings["channels"]*settings["regions"]
                    and prefix == 0, "Check the flattened channel and frequency dimensions")
            z = value[0].reshape(len(value[0]), settings["channels"], settings["regions"]).transpose(0, 2, 1)
        else:
            raise ValueError("Declare the AVEX time and frequency dimensions")
        require(z.ndim == 3 and z.shape[1:] == (settings["regions"], settings["channels"]),
                "Wrong AVEX output geometry")
        panels.append(z)
    require(len({v.shape for v in panels}) == 1, "Align different layer clocks before combining them")
    return np.stack(panels, axis=1)


def write_cache(root, calls, indices, request, extractor, exposure):
    """Save supplied frozen outputs by ID with their order and timestamps.

    extractor(wave, request) receives no labels or recording metadata. Return
    (features, spans, valid), with spans and valid set to None for a vector.
    """
    from .catalog import describe
    from .encoders import dimensions

    require(exposure in ("disjoint", "unknown", "overlap"), "Declare pretraining exposure")
    settings = request["settings"]
    require(settings["backend"] == "cache" and "manifest" not in settings
            and request["transform"] is None, "Supply cache settings before the manifest digest")
    candidate = dict(request, settings=dict(settings, manifest="0"*64))
    view = describe(candidate)
    require("encoder" in settings and view["width"] > 0, "Expected one frozen BEANS input")
    folder = Path(root) / ("incomplete-" + uuid.uuid4().hex)
    folder.mkdir(parents=True)
    files = {}
    for i in indices:
        name = calls.ids[i]
        require(name not in files and Path(name).name == name, "Duplicate or unsafe BEANS ID")
        wave = calls.wave(i)
        if request["extent"] == "5s":
            wave = wave[:5*data.RATE]
        values, spans, valid = extractor(wave, request)
        dims = dimensions(request["name"], settings)
        values = np.asarray(values, dtype=np.float32)
        require(np.isfinite(values).all(), "Cannot publish nonfinite learned features")
        if view["kind"] == "vector":
            require(values.shape == dims and spans is None and valid is None, "Wrong vector geometry")
            extra = {}
        else:
            require(values.shape == (len(spans), *dims) and 0 < len(spans) <= settings["steps"]
                    and valid.shape == (len(values),) and valid.dtype == bool,
                    "Wrong sequence geometry")
            expected = audio.support(len(values), settings["hop"], settings["support"],
                                     settings["rate"], settings["mode"])
            require(spans.shape == expected.shape and np.allclose(spans, expected, rtol=0, atol=.5)
                    and not np.any(valid & (spans[:, 0] >= len(wave))), "Invalid original audio positions")
            extra = dict(spans=spans, valid=valid)
        path = folder / (name + ".npz")
        np.savez(path, id=name, features=values, **extra)
        files[name] = data.checksum(path)
    require(bool(files), "Cannot publish an empty BEANS cache")
    manifest = dict(request=request, files=files, calls_sha256=data.CHECKSUMS["calls.csv"],
                    exposure=exposure, label_input=False, order="time,layer,region,channel")
    (folder / "manifest.json").write_text(data.encode(manifest))
    token = data.digest(manifest)
    folder.rename(folder.parent / token)
    return dict(request, settings=dict(settings, manifest=token))
