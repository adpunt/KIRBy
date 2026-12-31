"""External frozen encoders. Use only local source and verified model files."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .view_embeddings import _verify


def _tirex(cfg, root, device):
    import torch
    from tirex import TiRexZero

    net = TiRexZero.from_pretrained(str(root / cfg["filename"]), backend="torch",
                                    device=device, compile=False).eval()
    if len(net.blocks) < cfg["layer"]:
        raise ValueError("TiRex checkpoint has too few blocks")

    def apply(x):
        tokens, _ = net.tokenizer.context_input_transform(x[:, 0])
        mask = ~torch.isnan(tokens)
        h = net.input_patch_embedding(torch.cat((torch.nan_to_num(tokens), mask.float()), dim=2))
        for block in net.blocks[:cfg["layer"]]:
            h = block(h)
        return h.mean(dim=1)

    return apply


def _nutime(cfg, root, device):
    import torch

    digest = hashlib.sha256()
    for path in sorted((root / "src" / "models").rglob("*.py")):
        if not path.name.startswith("._"):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    if digest.hexdigest() != "c7588c9a30cde30e467f939a1b9797093bc0cfd76fbcd452a232b3602ba35a4d":
        raise ValueError("Unexpected NuTime source")
    config = root / "configs" / "demo_ft_epilepsy.json"
    _verify(config, "cf2abc08d2026d17b54ad0c9ecdb855cd3c7b57931303ba3c67ca8ad3000277f")
    args = SimpleNamespace(**json.loads(config.read_text()))
    args.num_channels, args.model_series_size = 1, cfg["input_length"]
    args.wne_use_in = args.wne_use_instance_stats = False
    sys.path.insert(0, str(root))
    try:
        from src.models.encoders.WindowNormEncoder import WindowNormEncoder
        from src.models.networks import WinT
    finally:
        sys.path.pop(0)
    for cls in (WindowNormEncoder, WinT):
        if root not in Path(sys.modules[cls.__module__].__file__).resolve().parents:
            raise ImportError("Different NuTime source already imported")
    encoder = WindowNormEncoder(args)
    model = WinT(args, encoder.window_num, args.window_emb_dim, args.window_emb_dim,
                 args.out_dim, depth=args.transformer_depth, heads=args.transformer_heads,
                 head_dim=args.transformer_head_dim, mlp_dim=args.transformer_mlp_dim,
                 pool_mode=args.pool_mode, pe_mode=args.pe_mode,
                 max_num_tokens=args.transformer_max_tokens)
    model.fc = torch.nn.Identity()
    net = torch.nn.Sequential(encoder, model)
    weights = torch.load(root / cfg["filename"], map_location="cpu", weights_only=True)["state_dict"]
    net.load_state_dict({k.removeprefix("backbone."): v for k, v in weights.items()
                         if k.startswith("backbone.") and not k.startswith("backbone.1.fc.")},
                        strict=True)
    # A NuTime Transformer block comprises attention, scale, drop path,
    # feed-forward, scale and drop path.
    model.transformer.layers = model.transformer.layers[:6 * cfg["layer"]]
    return net.to(device).eval()


def _vision(cfg, root, device):
    source = Path(os.environ["KIRBY_TIVIT_ROOT"]) / "src" / "tivit.py"
    _verify(source, "85b57cc21dbf593ace2b899bbae836feca8fb013cf02df0554ae90492ef4ad89")
    spec = importlib.util.spec_from_file_location("lsst_tivit", source)
    tivit = importlib.util.module_from_spec(spec)
    # TiViT uses PyTorch. Keep the Transformers processor import independent
    # of optional TensorFlow and protobuf installations.
    prior = os.environ.get("USE_TF")
    try:
        os.environ["USE_TF"] = "0"
        spec.loader.exec_module(tivit)
    finally:
        if prior is None:
            del os.environ["USE_TF"]
        else:
            os.environ["USE_TF"] = prior
    if cfg["family"] == "tivit_h":
        from transformers import CLIPProcessor, CLIPVisionModel

        processor = CLIPProcessor.from_pretrained(str(root), local_files_only=True)
        vision = CLIPVisionModel.from_pretrained(str(root), local_files_only=True).vision_model
        net = tivit.TiViT_HF(processor, vision, cfg["layer"], "mean",
                             cfg["patch_size"], cfg["stride"]).to(device).eval()
        return lambda x: net(x.transpose(1, 2))

    import timm
    import torch

    # Candidate interpretation of the paper's layer 15. Count ConvNeXt
    # residual blocks, leaving the input stem and all downsampling intact.
    model = timm.create_model("convnext_xxlarge", pretrained=False, num_classes=0)
    state = torch.load(root / cfg["filename"], map_location="cpu", weights_only=True)
    for name in ("stem", "stages"):
        prefix = f"visual.trunk.{name}."
        part = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
        getattr(model, name).load_state_dict(part, strict=True)
    model.to(device).eval()
    mean = torch.tensor(cfg["image_mean"], device=device).view(1, 3, 1, 1)
    sd = torch.tensor(cfg["image_sd"], device=device).view(1, 3, 1, 1)

    def apply(x):
        image = tivit.BaseTiViT.ts2image_transformation(
            None, x.transpose(1, 2), cfg["patch_size"], cfg["stride"], cfg["image_size"])
        features = model.stem((image - mean) / sd)
        index = 0
        for part in model.stages:
            features = part.downsample(features)
            for block in part.blocks:
                features = block(features)
                index += 1
                if index == cfg["layer"]:
                    return features.mean(dim=(2, 3))
        raise ValueError("TiConvNext checkpoint has too few residual blocks")

    return apply


def extractor(cfg, root, device):
    build = {"tirex": _tirex, "nutime": _nutime, "tivit_h": _vision, "ticonvnext": _vision}
    return build[cfg["family"]](cfg, root, device)
