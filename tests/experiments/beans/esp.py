"""Pinned AVEX encoders. Use feature layers only, without the species output."""
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

from . import audio, data
from .catalog import require

WEIGHTS = {
    "beats": "d43cbfad4d7b56381c061d7a24774f908d4d94c72961f6eb1d9090ff18cd8d34",
    "beats_ft": "e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c",
    "eat_ft": "5fa59385650eeb7b6c74414461306e055d943523cd7206c181e2d329969fff1b",
    "beats_nlm": "ce2c16141465e11852105eaee4a32bbb4663cfe8cf7a49ddc874ea5c267f78a2",
    "beats_all": "25dc242853822de6e35228b22c285886162b5f787d162280e0277c010a510e91",
    "beats_bio": "1881788eb6d059d7b005e1c68235906fcb12bf3a6cde824cec7cbdc34dcb9fc3",
    "eat_bio": "3790288876133d2479844c4b3fa453bd4cd7bd0902cba670e86a1f779d2a563f",
    "eat_all": "635e7baad8ad5319cbd8de86e1a31e197e81cec4670b8465f6d1781cd374832c",
    "sl_eat_bio": "d787a181898e4ca68e0d0fa78dc2de83b27c2bd1648bce476534fc8c5ac2c7d7",
    "sl_eat_all": "af10ff12eb15b0e1343348d787b4ccb97bd3e4fe11147140c68ba646d64130cc",
    "effnet_as": "58455bac5346a8c8d705b20210edfd14a5f6151fed9dd61320bda2e31030119c",
    "effnet_bio": "e34db5a8951f28f4d90cb06b396f4a4e716dd79e48a54e672017d832804868d7",
    "effnet_all": "a9ab2bf0896493a4bf325dbd739a7fbd58971513ac171bded880a81f7982bdc1",
    "eat": "8623072d09aac4f3ad1168b4fed3a24e4f68fe1da25b9fe733375efb237e5f48",
}
BEATS = {"beats", "beats_ft", "beats_nlm", "beats_bio", "beats_all"}
EAT = {"eat", "eat_ft", "eat_bio", "eat_all", "sl_eat_bio", "sl_eat_all"}
EFFNET = {"effnet_as", "effnet_bio", "effnet_all"}
# Channel width and cumulative stride of torchvision EfficientNet-B0 feature blocks.
CONV = ((32, 2), (16, 2), (24, 4), (40, 8), (80, 16),
        (112, 16), (192, 32), (320, 32), (1280, 32))
# AVEX final projection convolutions, excluding the input and output stems.
# The first MBConv has no expansion convolution. Each later block ends in block.3.0.
PROJECTIONS = tuple((level, block) for level, count in enumerate((2, 2, 3, 3, 4, 1), 2)
                    for block in range(count))


def block_sizes(layers):
    require(min(layers) >= 1 and max(layers) <= len(PROJECTIONS), "Unknown EfficientNet projection")
    shapes = [CONV[PROJECTIONS[i-1][0]] for i in layers]
    return [channels*(128//stride) for channels, stride in shapes], min(t for _, t in shapes)*160
BEATS_SPEC = {
    "beats_nlm": ("naturelm_audio_v1_beats", "a63fb7115742db202ab05a166a8d1fb6fba745cf20d2b4607a2441b415dbb977"),
    "beats_bio": ("sl_beats_bio", "d805f1f45c060e0dce985896155bfaf33effe0fd5aa6f1c2da959ab44f8b7640"),
    "beats_all": ("sl_beats_all", "47df5479cbca563d7adda4cb3a274adf117be54c41c168c806526fc13749d253"),
}
BEATS_SOURCE = {
    "modules.py": "406be12219eaad1e368672ec51ef80f3aad92f90f5b08efa7b2ac98a949a5ed9",
    "backbone.py": "3b2137a09b36cb87098bc69ae6ae81c3a19bedebc74938c5b8e3094313830909",
    "beats.py": "98ca766bc632be11078a0e0860730c6c160f5d15435f15bc2c76e0048e8f6836",
}
EAT_SOURCE = {
    "model_core.py": "f0157ab1d7f59e07db6da9d7845099dac7b818e1ea69322936da83364d8a2768",
    "eat_model.py": "9a836c65a7e02e7b3df80cca93324ff96d50b3c380a777c393803671e17faf37",
    "config.json": "2e7d67b4c77586cd495c9691152e49280c6be720a0e04da2c66822b1e94503ff",
}


def check(name, s):
    enc, layers = s["encoder"], s["layers"]
    require(enc in WEIGHTS and s["sha256"] == WEIGHTS[enc] and s["rate"] == 16000,
            "Check AVEX audio rate and checkpoint")
    local = name == "frames"
    require(name in ("embedding", "frames", "band_frames", "band_embeddings", "frontend", "summary"),
            "Unknown AVEX extraction")
    if name == "frontend":
        require(enc in BEATS | EAT and (s["hop"], s["support"]) == (160, 400),
                "Use the encoder's 25 ms filterbank")
        return
    if enc in EFFNET:
        if s["extraction"] == "blocks":
            widths, stride = block_sizes(layers)
            require(local and s["channels"] == sum(widths) and s["regions"] == 1
                    and s["hop"] == s["support"] == stride and s["alignment"] == "source",
                    "Check EfficientNet block widths and frame times")
            return
        require(len(layers) == 1 and 0 <= layers[0] < len(CONV), "Specify one EfficientNet block")
        channels, stride = CONV[layers[0]]
        require(s["channels"] == channels and (local or channels == 1280)
                and s["regions"] == (128//stride if local else 1) and s["extraction"] == "hidden"
                and name != "summary" and s["hop"] == s["support"] == stride*160,
                "Use the block's original time and frequency dimensions")
        return
    if name == "summary":
        require(enc in EAT and s["layers"] == [12] and s["regions"] == 1 and s["extraction"] == "summary"
                and s["hop"] == s["support"] == 163840, "Use the EAT summary token per window")
        return
    require(min(layers) >= 1 and max(layers) <= 12 and s["hop"] == 2560 and s["support"] == 2800
            and s["regions"] == (8 if local else 1) and (s["extraction"] == "hidden"
                or s["extraction"] == "attention" and enc in EAT
                or s["extraction"] == "fc2" and enc in BEATS), "Check AVEX layers, patches and times")


@lru_cache(maxsize=4)
def _source(folder, package, hashes):
    """Load only the inspected source files. Neither a remote loader nor an installer is called."""
    for file, expected in hashes:
        require(data.checksum(folder / file) == expected, "BEANS encoder source changed")
    root = ModuleType(package)
    root.__path__ = []
    sys.modules[package] = root
    for file, _ in hashes:
        if not file.endswith(".py"):
            continue
        key = package + "." + Path(file).stem
        spec = importlib.util.spec_from_file_location(key, folder / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
        setattr(root, Path(file).stem, module)
    return root


def _beats(enc, state):
    import yaml

    root = Path(os.environ["KIRBY_BEANS_AVEX"])
    if enc in ("beats", "beats_ft"):
        settings, state = dict(state["cfg"]), state["model"]
        # The unsupervised release omits this option. Both the declared
        # setting and the weights of the output layer must identify the same variant.
        require(bool(settings.get("finetuned_model", False)) == (enc == "beats_ft")
                and ("predictor.weight" in state) == (enc == "beats_ft"),
                "Check pretrained versus supervised BEATs")
    else:
        nick, digest = BEATS_SPEC[enc]
        path = root / "api/configs/official_models" / ("esp_aves2_" + nick + ".yml")
        require(data.checksum(path) == digest, "Check the original AVEX model settings")
        settings = yaml.safe_load(path.read_text())["model_spec"]["init_config"]
    code = _source(root / "models/beats", "_beans_beats", tuple(BEATS_SOURCE.items())).beats
    # The supervised releases store a distinct classifier outside the backbone.
    state = {k.removeprefix("backbone."): v for k, v in state.items() if not k.startswith("classifier.")}
    settings["finetuned_model"] = "predictor.weight" in state
    model = code.BEATs(code.BEATsConfig(**settings))
    # These two buffers are computed by the processor from the verified configuration.
    result = model.load_state_dict(state, strict=False)
    require(set(result.missing_keys) <= {"fbank.window", "fbank.mel_fb"} and not result.unexpected_keys,
            f"Unexpected AVEX BEATs weights {result}")
    return model


@lru_cache(maxsize=1)
def encoder(enc):
    from safetensors.torch import load_file
    from .encoders import _file

    if enc in ("beats", "beats_ft"):
        import torch
        path = _file("beats_pre.pt" if enc == "beats" else "beats_ft.pt", WEIGHTS[enc])
        state = torch.load(path, map_location="cpu", weights_only=True)
    else:
        path = _file(enc + ".safetensors", WEIGHTS[enc])
        state = load_file(str(path), device="cpu")
    if enc in BEATS:
        model = _beats(enc, state)
    elif enc in EAT:
        folder = path.parent / "refs" / "eat"
        code = _source(folder, "_beans_eat", tuple(EAT_SOURCE.items()))
        config_path = folder / "config.json"
        if enc == "eat_ft":
            config_path = folder.parent / "eat_ft_config.json"
            require(data.checksum(config_path) == "1ef430641081c2dc8bb558aece34f278083b69b3701ac4dde36765f539781be9",
                    "Verify the EAT fine-tuned configuration")
        config = SimpleNamespace(**json.loads(config_path.read_text()))
        model = code.eat_model.EAT(config)
        model.load_state_dict({k.removeprefix("backbone.").removeprefix("model."): v
                               for k, v in state.items() if not k.startswith("classifier.")}, strict=True)
    else:
        from torchvision.models import efficientnet_b0
        model = efficientnet_b0(weights=None).features
        model.load_state_dict({k.removeprefix("model.features."): v for k, v in state.items()
                               if k.startswith("model.features.")}, strict=True)
    return model.eval().requires_grad_(False)


def _projected(z, model, layers):
    """Interpolate each layer on its own call before padding the batch.

    Linear interpolation preserves constants and commutes with the affine map
    fitted by the probe. Never learn a projection during feature extraction.
    """
    import torch
    from torch.nn import functional as F
    widths, _ = block_sizes(layers)
    outputs, handles = {}, []
    try:
        for i in layers:
            level, block = PROJECTIONS[i-1]
            def save(module, inputs, output, i=i):
                outputs[i] = output.detach().clone().flatten(1, 2)
            handles.append(model[level][block].block[3][0].register_forward_hook(save))
        model(z)
    finally:
        for handle in handles:
            handle.remove()
    require([outputs[i].shape[1] for i in layers] == widths, "Unexpected EfficientNet output shape")
    times = max(a.shape[-1] for a in outputs.values())
    aligned = [F.interpolate(outputs[i], size=times, mode="linear", align_corners=False) for i in layers]
    return torch.cat(aligned, dim=1)[0].T


def _conv(x, model, block, local, projections=None):
    import torch
    import torchaudio
    waveform = torch.from_numpy(x)[None]
    power = torch.stft(waveform, 800, hop_length=160, win_length=800, window=torch.hann_window(800),
                       center=True, return_complex=True).abs().square()
    mel = torchaudio.transforms.MelScale(n_mels=128, sample_rate=16000, n_stft=401)(power)
    z = (mel+1e-6).log()
    z = (z-z.amin())/(z.amax()-z.amin()+1e-8)
    z = z[:, None].repeat(1, 3, 1, 1)
    if projections is not None:
        return _projected(z, model, projections)
    for layer in model[:block+1]:
        z = layer(z)
    # AVEX spectrograms have frequency before time, even on an unequal grid.
    frames = z[0].permute(2, 1, 0)
    return frames.flatten(1) if local else frames.mean(1)


def extract(x, name, s):
    import torch
    enc, layers = s["encoder"], s["layers"]
    is_eat = enc in EAT
    with torch.inference_mode():
        if enc in EFFNET:
            projections = layers if s["extraction"] == "blocks" else None
            return _conv(x, encoder(enc), layers[0], name == "frames", projections).numpy()
        if is_eat:
            norm = (-4.268, 4.569) if enc in ("eat", "eat_ft") else (-5.553, 4.606)
            mel = audio.frontend(x, "eat", eat_norm=norm)[0]
            if name == "frontend":
                return mel
            chunks = torch.from_numpy(mel).reshape(-1, 1, 1024, 128)
        else:
            if name == "frontend":
                return encoder(enc).preprocess(torch.from_numpy(x[None]))[0].numpy()
            # A 10 s block holds 62 complete patches. Share the 240 boundary samples.
            stride = 62*2560
            chunks = []
            for start in range(0, len(x), stride):
                part = x[start:start+stride+240]
                n = (min(stride, len(x)-start) + 2559)//2560
                chunks.append(torch.from_numpy(np.pad(part[:n*2560+240],
                              (0, max(0, n*2560+240-len(part))))))
        model = encoder(enc)
        result = []
        for block in chunks:
            captured, handles = {}, []
            try:
                for i in layers:
                    stage = model.blocks[i-1] if is_eat else model.encoder.layers[i-1]
                    if s["extraction"] == "attention":
                        stage = stage.attn
                    elif s["extraction"] == "fc2":
                        stage = stage.fc2

                    def capture(_, inputs, outputs, i=i):
                        z = outputs[0] if isinstance(outputs, tuple) else outputs
                        captured[i] = z.detach().clone()

                    handles.append(stage.register_forward_hook(capture))
                if is_eat:
                    model.extract_features(block[None])
                else:
                    model(block[None], disable_layerdrop=True)
            finally:
                for handle in handles:
                    handle.remove()
            parts = []
            for i in layers:
                z = captured[i][0] if is_eat else captured[i][:, 0]
                if name == "summary":
                    parts.append(z[:1])
                    continue
                z = z[int(is_eat):].reshape(-1, 8, 768)
                parts.append(z.flatten(1) if name == "frames" else z.mean(1))
            result.append(torch.cat(parts, dim=1))
        return torch.cat(result).numpy()
