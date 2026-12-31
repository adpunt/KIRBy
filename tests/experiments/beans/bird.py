"""BirdMAE and ProtoCLR with the released audio processors and local checkpoints."""
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from . import data
from .catalog import require
from .esp import _source

WEIGHTS = {
    "birdmae_large": "2c4952e0ea1e9341c4edddc59d5155fcc75de64edce597ca1e509c8c318fc25d",
    "birdmae_huge": "b6cfd0fc7d54e1e972911033a03af62ceef7b666a78273d18ff793fd33295c7f",
    "protoclr": "b7eaf62e2f66084f50cbb9677420a3a93b81334fadddeb4eb9790e734f4a514f"
}
DEPTH = {"birdmae_large": 24, "birdmae_huge": 32}
BIRD = {
    "config.json": "c392132794f80990cb2fb8e0e296e2ef3af0e6f1a59f7190b5cb47fe6814ab22",
    "configuration_bird_mae.py": "c3b1b46289a1467843ade4b74237ed50995b745ffea080815350b7d5fbbbecb7",
    "feature_extractor.py": "eb2a87b71be47766466adc4087782484620a146258825e087d9eba02f67cbf06",
    "modeling_bird_mae.py": "f9e474de4a79da5ca47f1954010528155520a7b05afd0116974b722e9879921f",
    "preprocessor_config.json": "07e9042b539bdd3e824a811bdb1eb1f2299d0cdf9adb1e0efe9f417595f5fcfe"
}
PROTO = {
    "cvt.py": "5d0d9b0c78a1d0df391a59a58bb585d713c504e595d4b7452456da9703bed910",
    "melspectrogram.py": "9b9d07bbd3f740fa1eacf4ded571386ffed6b2c873621398fdd9188bbaa2baf5",
    "config.json": "0a44ba1c9232b6d5fb29c31c16193afa9161714c863ca330750947b0670f21fa"
}
HUGE_CONFIG = "9dab797003df44392e186c67a3c9c56fbd19fef7f09cc316d2c9f1c63110d490"


def check(name, s):
    enc = s["encoder"]
    require(enc in WEIGHTS and s["sha256"] == WEIGHTS[enc] and s["mode"] in ("ordinary", "slow"),
            "Check the BirdMAE or ProtoCLR checkpoint and audio treatment")
    require(s["alignment"] == "source", "Keep the processor's own sample times")
    if enc == "protoclr":
        require(s["rate"] == 16000 and s["layers"] == [3], "This released ProtoCLR processor needs 16 kHz")
        if name == "frames":
            require(s["extraction"] == "hidden" and s["regions"] == 8 and s["hop"] == s["support"] == 5120,
                    "Use the last convolutional feature map")
        else:
            require(name == "embedding" and s["extraction"] == "summary" and s["regions"] == 1
                    and s["hop"] == s["support"] == 96000, "Use the six-second ProtoCLR call output")
        return
    require(s["rate"] == 32000, "BirdMAE takes 32 kHz sound")
    if name == "frontend":
        require(s["hop"] == 320 and s["support"] == 800, "Use the measured BirdMAE filterbank frames")
    elif name == "summary":
        require(s["layers"] == [DEPTH[enc]] and s["extraction"] == "summary" and s["regions"] == 1
                and s["hop"] == s["support"] == 160000, "Use the released BirdMAE call summary")
    else:
        require(name in ("frames", "embedding") and s["extraction"] == "hidden"
                and 1 <= min(s["layers"]) <= max(s["layers"]) <= DEPTH[enc]
                and s["regions"] == (8 if name == "frames" else 1)
                and (s["hop"], s["support"]) == (5120, 5600),
                "Check the number and timing of BirdMAE patches")


def spans(size, s):
    """Each successive window starts after 5 s or 6 s, excluding processor padding."""
    window = 96000 if s["encoder"] == "protoclr" else 160000
    count = {320: 498, 5120: (19 if window == 96000 else 32)}.get(s["hop"], 1)
    chunk, index = np.divmod(np.arange(size), count)
    origin = chunk*window + index*s["hop"]
    scale = 1 if s["mode"] == "slow" else data.RATE/s["rate"]
    return np.column_stack((origin, origin+s["support"]))*scale


@lru_cache(maxsize=1)
def load(enc):
    import torch
    from .encoders import _file

    folder = Path(os.environ["KIRBY_BEANS_MODELS"]) / "refs" / enc
    cfg = folder / "config.json"
    if enc == "protoclr":
        source = _source(folder, "_beans_proto", tuple(PROTO.items()))
        mel = source.melspectrogram.MelSpectrogramProcessor()
        model = source.cvt.ConvolutionalVisionTransformer(spec=json.loads(cfg.read_text())["MODEL"]["SPEC"])
        weights = torch.load(_file("protoclr.pth", WEIGHTS[enc]), map_location="cpu", weights_only=True)
    else:
        from safetensors.torch import load_file
        files = dict(BIRD)
        if enc == "birdmae_huge":
            files["config.json"] = HUGE_CONFIG
        source = _source(folder, "_beans_" + enc, tuple(files.items()))
        config = source.configuration_bird_mae.BirdMAEConfig(**json.loads(cfg.read_text()))
        settings = json.loads((folder / "preprocessor_config.json").read_text())
        mel = source.feature_extractor.BirdMAEFeatureExtractor(**settings)
        model = source.modeling_bird_mae.BirdMAEModel(config)
        weights = load_file(str(_file(enc + ".safetensors", WEIGHTS[enc])))
    model.load_state_dict(weights, strict=True)
    return mel, model.eval().requires_grad_(False)


def _proto(wave, proc, net, name):
    import torch

    sound = torch.nn.functional.pad(wave, (0, 96000-len(wave)))
    x = proc.process(sound)[None, None]
    if not torch.isfinite(x).all():
        raise ValueError("The source ProtoCLR scaling is undefined on constant sound")
    if name == "embedding":
        return net(x).reshape(1, 384)
    for i in range(net.num_stages):
        x, _ = getattr(net, "stage" + str(i))(x)
    require(x.shape == (1, 384, 8, 19), "Check the ProtoCLR feature map")
    return x[0].permute(2, 1, 0).reshape(19, -1)


def extract(x, name, s):
    import torch
    enc = s["encoder"]
    proc, net = load(enc)
    window = 96000 if enc == "protoclr" else 160000
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), window):
            wave = torch.from_numpy(x[start:start+window])
            if enc == "protoclr":
                z = _proto(wave, proc, net, name)
            else:
                fbank = proc(wave)
                require(fbank.shape == (1, 1, 512, 128), "Check BirdMAE filterbanks")
                if name == "frontend":
                    # Drop the 14 constant frequency vectors appended by the processor.
                    z = fbank[0, 0, :498]
                else:
                    out = net(fbank, output_hidden_states=True, return_dict=True)
                    if name == "summary":
                        z = out.last_hidden_state
                    else:
                        # The first token is the learned summary position. The
                        # encoder flattens a (time, frequency) array in that order.
                        frames = [out.hidden_states[i][0, 1:].reshape(32, 8, s["channels"])
                                  for i in s["layers"]]
                        z = torch.stack(frames, dim=1)
                        if name == "embedding":
                            z = z.mean(dim=2)
                        z = z.reshape(32, -1)
            outputs.append(z)
    return torch.cat(outputs).numpy()
