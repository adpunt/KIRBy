"""Abbasi and Saeedi Table II. Use training validation to choose one epoch."""
import ast
from bisect import bisect_left
from copy import deepcopy
from functools import reduce
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

REVISION = "161f8c96afa0d58a925e4276de369cf6b7a90170"
SHA = {
    "TimeSeriesClass": "3c62f6bbd710a795d919a13c6dc7a15af585e7a3872212a13fe6d740d913761b",
    "TSCBERT": "aadcf0e3fdec2c3ae8c9209c96ae966978ba47ccfa1c233278c0c1ffcacee3bd",
    "mymodel": "a4793d3be1d2a7a2d3a8668b3746db09c638274ac89ec24a95f96620ea8717ae",
    "inception": "cbcd2114b330442fa3a4d978d19493952c31939260a125d114f8ddc1a7fa25bc",
    "ueatrain": "aa969ce9c65469af498389edbdd57a77c0d5c5e0f4aa32884528097c6ebb96ef",
}


def candidates():
    source = f"https://github.com/mehryar72/TimeSeriesClassification-TPS/tree/{REVISION}"
    for name, width, plain, gta, tps, embedding in (
            ("FCN", 128, 1, 301, 400, 3), ("ResNet", 128, 2, 122, 400, 4),
            ("Inception32", 32, 1400, 1402, 1408, 2), ("Inception64", 64, 1400, 1402, 1408, 2)):
        for kind, mode, pe in (("baseline", plain, 0), ("GTA", gta, 0),
                               ("TPS", tps, 0), ("TPS fixed PE", tps, 1), ("TPS learned PE", tps, 2)):
            settings = dict(mode=mode, hidden_size=width, adaD=embedding if mode == 400 else 2,
                            adaH=0, n_layers=1, pos_enc=pe, ffh=4 if mode == tps else 16,
                            pow=2, LrEnb=1, LrMo=2, optimizer="Adam", epochs=400,
                            batch_size=64, lr=.0001, patience=20, cooldown=20,
                            factor=.1, min_lr=.000001, selection="latest maximum validation accuracy",
                            train_fraction=.8, mask="source low-change ends", source_files=SHA.copy())
            yield dict(name=f"{name} {kind}", kind="grid", family="historical", source=source,
                       settings=settings, gta_tps=True)


def _definitions():
    """Only load pinned definitions needed by the Table II architectures.

    The training script runs on import and imports an unrelated video loader.
    The release also imports BERT and DeBERTa from missing packages. These
    models use the release's own TSCBERT and BERTEmbedding2 definitions.
    """
    from scipy.ndimage import uniform_filter1d
    import torch

    env = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, np=np, math=math,
               uniform_filter1d=uniform_filter1d, reduce=reduce, bisect_left=bisect_left,
               Records=dict(FC_gama1=None, FC_gama2=None, Attn=None, Attn0=None))
    required = {
        "inception": {"correct_sizes", "pass_through", "Inception", "InceptionBlock"},
        "TimeSeriesClass": {"BasicBlock1D", "ResBlock1D", "Classifier_FCN", "Classifier_RESNET",
                            "FTABlock", "FTABlockB", "Se1Block_drop", "Se1Block_dropB",
                            "Classifier_FCN_FTA_B", "Classifier_RESNET_FTA1_B"},
        "TSCBERT": None,
        "mymodel": {"MYCNNTSC"},
        "ueatrain": {"find_low_change_sec"},
    }
    for name, include in required.items():
        path = Path(os.environ["KIRBY_LSST_GTA"]) / (name + ".py")
        code = path.read_bytes()
        if hashlib.sha256(code).hexdigest() != SHA[name]:
            raise ValueError(f"GTA/TPS {path} differs from {REVISION}")
        # A parameter initialized on CUDA in the release travels to the
        # requested device with the rest of the model instead.
        if name == "TSCBERT":
            code = code.replace(b".float().to(device='cuda')", b".float()")
        module = ast.parse(code, str(path))
        module.body = [node for node in module.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                       and (include is None or node.name in include)]
        exec(compile(module, str(path), "exec"), env)
    return env["MYCNNTSC"], env["find_low_change_sec"]()


def predict(settings, a, y, b, seed, device):
    import torch
    from torch.utils.data import DataLoader, TensorDataset, random_split

    start = perf_counter()
    construct, detector = _definitions()

    def inputs(x):
        # The authors' attention mask is a model heuristic on each curve.
        # Keep the original flux, including zeros, untouched.
        mask = np.stack([detector.detect(v) for v in x])
        return (torch.as_tensor(x, dtype=torch.float32),
                torch.as_tensor(mask, dtype=torch.float32).unsqueeze(-1).expand(*x.shape))

    labels, target = np.unique(y, return_inverse=True)
    data = TensorDataset(*inputs(a), torch.as_tensor(target, dtype=torch.long))
    n = int(len(y) * settings["train_fraction"])
    if not 0 < n < len(y):
        raise ValueError("GTA/TPS needs nonempty training and validation sets")
    torch.manual_seed(seed)
    tr, va = random_split(data, [n, len(y)-n])
    train = DataLoader(tr, batch_size=settings["batch_size"], shuffle=True)
    validation = DataLoader(va, batch_size=settings["batch_size"])
    keys = ("mode", "hidden_size", "adaD", "adaH", "n_layers", "pos_enc", "ffh", "pow", "LrEnb", "LrMo")
    model = construct(input_shape=a.shape[-1], lenght=36, n_cl=len(labels), device=device,
                      **{k: settings[k] for k in keys}).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", **{k: settings[k] for k in ("factor", "patience", "cooldown", "min_lr")})

    def logits(x, mask):
        out, _ = model(x.to(device), mask.to(device))
        if out.shape != (len(x), len(labels)) or not torch.isfinite(out).all():
            raise FloatingPointError("Invalid GTA/TPS logits")
        return out

    best = -1
    for epoch in range(settings["epochs"]):
        model.train()
        for x, mask, t in train:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(logits(x, mask), t.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        correct, total = 0, 0.
        with torch.no_grad():
            for x, mask, t in validation:
                out = logits(x, mask).cpu()
                correct += int((out.argmax(1) == t).sum())
                total += float(torch.nn.functional.cross_entropy(out, t, reduction="sum"))
        scheduler.step(total / len(va))
        if correct >= best:
            best, selected, weights = correct, epoch + 1, deepcopy(model.state_dict())
    model.load_state_dict(weights, strict=True)
    fitted = perf_counter()
    heldout = DataLoader(TensorDataset(*inputs(b)), batch_size=settings["batch_size"])
    with torch.no_grad():
        codes = torch.cat([logits(x, mask).argmax(1).cpu() for x, mask in heldout]).numpy()
    return labels[codes], dict(fit_seconds=fitted-start, predict_seconds=perf_counter()-fitted,
                               epoch=selected, validation_correct=best, validation_idx=va.indices,
                               class_order=labels.tolist())
