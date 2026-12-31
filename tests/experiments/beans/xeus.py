"""Original XEUS encoder, without the training loss, labels, masking or dropout."""
from functools import lru_cache
import os
from pathlib import Path

from . import data
from .catalog import require

WEIGHTS = "4fd02581b4dd06736d1a6aa29e20c442afe3d9b299c88359f63320292a5c5cff"
CONFIG = "382ab33c232e14ccf3eabdd0129db239ae0420fc2d8546098a4260820255062e"
# wanchichen/espnet at 5b52d57b4f872ff7babded35316a79642e9e6c12 (the authors' ssl branch).
SOURCES = {
    "frontend/cnn.py": "0bee40cdc3739b8514ce650948368b9e918df9230a847d55f32e349dbbb04f52",
    "preencoder/linear.py": "d6def427dfb124e012c6b076478bfea882063441de4930ba2a05db4827dbf655",
    "encoder/e_branchformer_encoder.py": "12edbaa4b3258fb91510931c954aa0fd8c52461a983fc89390e617f4119ee470",
}


def check(name, s):
    require(name in ("frames", "embedding") and s["encoder"] == "xeus" and s["sha256"] == WEIGHTS
            and s["rate"] == 16000 and (s["regions"], s["hop"], s["support"]) == (1, 320, 400)
            and s["extraction"] == "hidden" and 1 <= min(s["layers"]) <= max(s["layers"]) <= 19,
            "Use one or more of the 19 XEUS layers at the released frame rate")


@lru_cache(maxsize=1)
def load():
    # The authors' CNN and E-Branchformer call torch.utils.checkpoint
    # without importing the submodule. Load it even in an inference-only process.
    import torch.utils.checkpoint
    import yaml
    from .encoders import _file

    root = Path(os.environ["KIRBY_BEANS_MODELS"]) / "refs/espnet/espnet2/asr"
    for file, digest in SOURCES.items():
        require(data.checksum(root / file) == digest, "Check the original XEUS source files")
    from espnet2.asr.frontend import cnn
    from espnet2.asr.preencoder import linear
    from espnet2.asr.encoder import e_branchformer_encoder as branch
    require(all(Path(m.__file__).resolve() == (root / key).resolve()
                for m, key in zip((cnn, linear, branch), SOURCES)),
            "Use the pinned XEUS branch in PYTHONPATH")
    spec = yaml.safe_load(_file("refs/xeusconfig", CONFIG).read_text())
    # The new release includes an unused false option and spells the single
    # positional convolution 'convs.0' where the authors' branch uses 'conv'.
    frontend = spec["frontend_conf"]
    require(frontend.pop("normalize_output") is False and spec["normalize"] is None
            and spec["specaug"] is None, "Unknown XEUS preprocessing")
    inputs = cnn.CNNFrontend(**frontend)
    projection = linear.LinearProjection(input_size=inputs.output_size(), **spec["preencoder_conf"])
    body = branch.EBranchformerEncoder(input_size=projection.output_size(), **spec["encoder_conf"])
    net = torch.nn.ModuleDict(dict(frontend=inputs, preencoder=projection, encoder=body))
    state = torch.load(str(_file("xeus.pth", WEIGHTS)), weights_only=True, map_location="cpu", mmap=True)
    # The release stores its training step alongside the network. The
    # original unmasked encode path never reads this integer.
    step = state.pop("global_step")
    require(step.dtype == torch.int64 and step.shape == (1,) and not step.requires_grad
            and step.item() == 10, "Unexpected XEUS training metadata")
    kept = {k.replace("encoder.embed.0.convs.0.", "encoder.embed.0.conv."): v for k, v in state.items()
            if not k.startswith(("losses.", "masker.", "util_modules."))}
    net.load_state_dict(kept, strict=True)
    return net.eval().requires_grad_(False)


def extract(x, s):
    import torch
    net = load()
    with torch.inference_mode():
        feats, n = net.frontend(torch.from_numpy(x[None]), torch.tensor([len(x)]))
        feats, n = net.preencoder(feats, n)
        # Match SSLTask.encode(use_mask=False, use_final_output=False).
        (_, layers), n, _ = net.encoder(feats, n, masks=None, return_all_hs=True)
        require(len(layers) == 19 and int(n.item()) == 1+(len(x)-400)//320,
                "Unexpected XEUS time or layer count")
        return torch.cat([layers[k-1][0] for k in s["layers"]], dim=-1).numpy()
