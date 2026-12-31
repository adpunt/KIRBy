"""Per-fold joint encoders and frozen univariate encoders for LSST."""
import hashlib
import os
from pathlib import Path

import numpy as np


_MULTIVERSE = "adc21c11e42c32ab981f7edb2b0d45e1a38f812a"
_SCRIPT = "tests/experiments/benchmarks/b12_lsst_views.py"
_PAPER = "https://arxiv.org/pdf/2602.17868#page=10"
_CHECKPOINTS = {
    "mantis": ("paris-noah/Mantis-8M", "bc7d5ab40c02133386a28e2c127f35c17c86901d",
               "d5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8"),
    "mantisv2": ("paris-noah/MantisV2", "8f6ca35cb54ab14b120618943c6fca5ddf5a76a6",
                 "49d46d9a49cccdc87c46f4e0088fa52c0a6ef7eb4c13de5cc9815426b7b17ab1"),
    "mantisplus": ("paris-noah/MantisPlus", "c379ffe7c68dd1eb35afbc9b2c8e112425b01db4",
                   "4106cf64e46a42ddb61c87669dd7b3fdbde1a9876bb11e6919cfc1f5e5861f18"),
    "moment": ("AutonLab/MOMENT-1-large", "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc",
               "a56928052ac6f5d09b97c3834bea6ce3aef9f02b513b5fac98954e7377801572"),
    "chronos2": ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c",
                 "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"),
    "tirex": ("NX-AI/TiRex", "43ebaaff068c1390785c387b3e5178df3f4c92ca",
              "b8c3f5a036c63272ce4b91c00187e26922a394cb6cb49d4e16db070ad0422314"),
    "nutime": ("chenguolin/NuTime", "9acdd3d0e82df0914217ef752fa3b95ec82cd960",
               "65543d55c6a9d30837b46b3809b7358a6ecb3e9702f4eaf01bfd68a96707f7a2"),
    "tivit_h": ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
                "036e6e2bd49697511f4f8b8cb5ee465f93025f7a69a145eadeb9a881ace9b18d"),
    "ticonvnext": ("laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg",
                   "51633fd7e056b2fbac1f83e5579a916baa88b90f",
                   "83580b28798d7a6219443ad953ef3817bc6d5c92a812ad4e7e7d27ae1ab83e4e"),
}


def candidates():
    def trained(name, kind, batch_size, lr, **values):
        settings = dict(multiverse=_MULTIVERSE, input_length=36, channels="joint", mask="observed",
                        output_dims=320, hidden_dims=64, depth=10, max_train_length=3000,
                        temporal_unit=0, batch_size=batch_size, lr=lr,
                        encoding_window="full_series" if kind == "vector" else None, **values)
        source = f"https://github.com/aeon-toolkit/multiverse/tree/{_MULTIVERSE}/multiverse/classification"
        return dict(name=name, kind=kind, settings=settings, source=source, encoder=True)

    def frozen(name, length, interpolation, layer, reduction, source=_SCRIPT,
               mask="observed", filename="model.safetensors", **options):
        family = name.split("_layer")[0]
        repo, revision, digest = _CHECKPOINTS[family]
        settings = dict(family=family, repo=repo, revision=revision, sha256=digest,
                        filename=filename, channels="independent", interpolation=interpolation,
                        input_length=length, mask=mask, layer=layer, reduction=reduction, **options)
        return dict(name=name, kind="vector", settings=settings, source=source, encoder=True)

    iterations = dict(iterations="200_if_n_le_100_else_600")
    vision = dict(source=_PAPER, patch_size=6, stride=.1,
                  tivit_revision="c74a76ffc4197c6d2d5d766c8c90d438efb88cfd")
    return [
        trained("ts2vec", "vector", 16, .001, **iterations),
        trained("ts2vec_grid", "grid", 16, .001, **iterations),
        trained("timesurl", "vector", 8, .0001, iterations="200_if_input_size_le_100000_else_600",
                sgd=False, temperature=1., lmd=.01, segment_num=3, mask_ratio_per_seg=.05,
                standardise=True),
        frozen("mantis", 512, "linear_endpoints", -1, "cls_token"),
        frozen("mantisv2", 512, "linear_endpoints", -1, "cls_token"),
        frozen("mantisplus", 512, "linear_centres", 1, "combined", _PAPER),
        frozen("mantisv2_layer2", 512, "linear_centres", 2, "combined", _PAPER),
        frozen("moment", 512, "linear_endpoints", -1, "patch_mean"),
        frozen("moment_layer10", 512, "linear_endpoints", 10, "patch_mean", _PAPER),
        frozen("chronos2", 36, "none", -1, "all_token_mean", mask="left_to_patch"),
        frozen("chronos2_layer4", 36, "none", 4, "all_token_mean", _PAPER, mask="left_to_patch"),
        frozen("tirex", 36, "none", 5, "patch_mean", _PAPER,
               mask="left_to_patch", filename="model.ckpt"),
        frozen("nutime", 512, "linear_centres", 5, "cls_token", _PAPER,
               filename="ckpt/checkpoint_bias9.pth"),
        frozen("tivit_h", 36, "none", 14, "mean_l2", image_size=224, **vision),
        frozen("ticonvnext", 36, "none", 15, "residual_block_spatial_mean_l2",
               filename="open_clip_pytorch_model.bin", image_size=256,
               image_mean=[.48145466, .4578275, .40821073],
               image_sd=[.26862954, .26130258, .27577711], **vision),
    ]


def _joint(candidate, x, z, seed, device):
    import random
    import torch
    from .model_predict import _multiverse

    _multiverse()
    cfg = candidate["settings"]
    seed = int(np.random.RandomState(seed).randint(np.iinfo(np.int32).max))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    kwargs = {k: cfg[k] for k in ("output_dims", "hidden_dims", "depth", "batch_size",
                                  "lr", "max_train_length", "temporal_unit")}
    x, z = x.astype(np.float32), z.astype(np.float32)
    if candidate["name"] == "timesurl":
        from multiverse.classification._timesurl import TimesURLClassifier
        from multiverse.classification._timesurl_original.timesurl import TimesURL
        from sklearn.preprocessing import StandardScaler
        from types import SimpleNamespace

        wrapper = TimesURLClassifier()
        wrapper.n_channels_ = 6
        wrapper.scaler_ = StandardScaler().fit(x.reshape(-1, 6))
        a, b = [wrapper._make_timesurl_data(v.transpose(0, 2, 1)) for v in (x, z)]
        args = SimpleNamespace(**{k: cfg[k] for k in ("batch_size", "lmd", "segment_num",
                                                     "mask_ratio_per_seg")}, verbose=False)
        model = TimesURL(input_dims=6, device=device, sgd=cfg["sgd"], args=args, **kwargs)
        model.fit(a, n_iters=None, n_epochs=None, verbose=False,
                  is_scheduler=cfg["sgd"], temp=cfg["temperature"])
    else:
        from multiverse.classification._ts2vec_original.ts2vec import TS2Vec

        a, b = x, z
        model = TS2Vec(input_dims=x.shape[-1], device=device, **kwargs)
        model.fit(a, n_iters=200 if len(a) <= 100 else 600, verbose=False)

    def embed(data):
        out = model.encode(data, encoding_window=cfg["encoding_window"])
        return out if candidate["kind"] == "grid" else out.reshape(len(out), -1)

    labels = [f"joint_{i}" for i in range(cfg["output_dims"])]
    return embed(a), embed(b), labels, dict(iterations=int(model.n_iters), training_seed=seed)


def _verify(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            actual.update(chunk)
    if actual.hexdigest() != digest:
        raise ValueError(f"LSST view digest mismatch in {path}")


def _source(cfg):
    if cfg["family"] == "nutime":
        root = Path(os.environ["KIRBY_NUTIME_ROOT"]).resolve()
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(cfg["repo"], revision=cfg["revision"], local_files_only=True))
    _verify(root / cfg["filename"], cfg["sha256"])
    return root


def _resize(x, cfg):
    """Return univariate series, in sample order then channel order."""
    values = x.transpose(0, 2, 1).reshape(-1, 36)
    if cfg["interpolation"] == "linear_endpoints":
        t, u = np.arange(36), np.linspace(0, 35, cfg["input_length"])
        values = np.stack([np.interp(u, t, a) for a in values])
    if cfg["interpolation"] == "linear_centres":
        import torch
        values = torch.nn.functional.interpolate(
            torch.tensor(values[:, None], dtype=torch.float32), size=cfg["input_length"],
            mode="linear", align_corners=False).numpy()[:, 0]
    # A single curve can otherwise retain the transposed channel strides
    # while multiple curves force a copy. Reductions must see the same layout.
    return np.ascontiguousarray(values[:, None], dtype=np.float32)


def _frozen(cfg, root, device):
    import torch

    family, layer = cfg["family"], cfg["layer"]
    if family.startswith("mantis"):
        from mantis.architecture import MantisV1, MantisV2
        from mantis.trainer import MantisTrainer

        if family == "mantis":
            from .model_predict import load_mantis_v1
            net = load_mantis_v1(dict(cfg, checkpoint=cfg["repo"]), device)
        else:
            cls = MantisV2 if family == "mantisv2" else MantisV1
            net = cls(device=device, return_transf_layer=layer, output_token=cfg["reduction"])
            net = net.from_pretrained(str(root), strict=True)
        net.to(device).eval()
        if net.return_transf_layer != layer or net.output_token != cfg["reduction"]:
            raise ValueError("Unexpected Mantis layer or output token")
        trainer = MantisTrainer(device=device, network=net)
        return lambda a: trainer.transform(a, to_numpy=False)
    if family == "moment":
        from momentfm import MOMENTPipeline
        model = MOMENTPipeline.from_pretrained(str(root), model_kwargs={"task_name": "embedding"})
        model.init()
        if layer != -1:
            model.encoder.block = model.encoder.block[:layer]
        model.to(device).eval()
        return lambda a: model(x_enc=a).embeddings
    if family == "chronos2":
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained(str(root), device_map=device, torch_dtype=torch.float32)
        if layer != -1:
            pipe.model.encoder.block = pipe.model.encoder.block[:layer]
        pipe.model.eval()

        def embed(a):
            if hasattr(pipe, "embed"):
                tokens = torch.stack([t[0] for t in pipe.embed(a.cpu())[0]])
            else:
                # chronos-forecasting 2.0.0 has no pipeline.embed(). Its
                # encoder returns the same layout before forecasting.
                captured = []
                hook = pipe.model.encoder.register_forward_hook(
                    lambda module, inputs, out: captured.append(out[0]))
                try:
                    pipe.model(context=a[:, 0], num_output_patches=1)
                finally:
                    hook.remove()
                tokens, = captured
            if tokens.shape[1:] != (5, 768):
                raise ValueError("Expected three Chronos patches, REG and one masked output patch")
            return tokens.mean(dim=1)

        return embed
    from .view_other_encoders import extractor
    return extractor(cfg, root, device)


def encode(candidate, x, z, seed, device):
    cfg = candidate["settings"]
    if cfg["channels"] == "joint":
        return _joint(candidate, x, z, seed, device)
    import torch

    model = _frozen(cfg, _source(cfg), device)

    def embed(data):
        values = _resize(data, cfg)
        outputs = []
        # Give TiRex's bfloat16 recurrence a fixed layout, six univariate
        # sequences from one curve, regardless of the number of other curves.
        batch = 6 if cfg["family"] == "tirex" else 32
        with torch.no_grad():
            for j in range(0, len(values), batch):
                a = torch.tensor(values[j:j+batch], device=device)
                out = model(a)
                if out.ndim != 2 or len(out) != len(a):
                    raise ValueError(f"Unexpected {cfg['family']} embedding shape {out.shape}")
                outputs.append(out.detach().cpu().float().numpy())
        matrix = np.vstack(outputs).reshape(len(data), -1)
        if cfg["reduction"].endswith("_l2"):
            norm = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix /= np.where(norm == 0, 1., norm)
        return matrix

    train, test = embed(x), embed(z)
    labels = [f"channel{c}_{j}" for c in range(6) for j in range(train.shape[1] // 6)]
    return train, test, labels, dict(checkpoint_sha256=cfg["sha256"], revision=cfg["revision"])
