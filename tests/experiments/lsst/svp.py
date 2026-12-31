"""SVP-T with training-only clustering and a fixed last epoch.

The released example uses the test set for validation. Only its model and
optimizer are loaded here. No validation or checkpoint choice uses test data.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

REVISION = "e7fe5abf14cc026e1241b8cbc215bd001f26c76d"
SHA = {
    "model": "104adec3d8ecd4ed28489eba91a692320b91529e18f1df5484025c0a31414817",
    "enhance_attention": "eca6dd8c84983a0d93f556302db635806c76ce70486dd12b12754e6ae37c5c8f",
    "optimizers": "66e4ba687618bc5245f56d0b7d8a2781363c12626e21de3cd88618fd51b60077",
    "local_features": "472edcfd42121d2c0e28e3a0c7deb732a0785e8679c38c04958d89280e4112fe",
}


def candidate():
    return dict(
        name="SVP-T", kind="grid", family="historical", seed=42,
        source=f"https://github.com/rdzuo/svp-transformer/tree/{REVISION}/src",
        settings=dict(windows=[3, 7, 10], centers=900, n_init=10, epochs=50,
                      batch_size=16, test_batch_size=1, task="classification",
                      attention_module="MTSC", lr=.001, l2_reg=0, optimizer="RAdam",
                      d_model=16, dim_feedforward=64, num_heads=8, num_layers=1, dropout=.1,
                      pos_encoding="pv_1", activation="gelu", freeze=False,
                      normalization_layer="BatchNorm", max_norm=4., selection="last",
                      alpha=1.5, beta_initial=0., source_files=SHA.copy()))


def _source(name):
    path = Path(os.environ["KIRBY_LSST_SVP"]) / "src" / (name + ".py")
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() != SHA[name]:
        raise ValueError(f"SVP-T {path} differs from {REVISION}")
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


def _model(config, X, classes):
    original = sys.modules.get("enhance_attention")
    try:
        sys.modules["enhance_attention"] = _source("enhance_attention")
        return _source("model").model_factory(config, X, classes)
    finally:
        if original is None:
            sys.modules.pop("enhance_attention", None)
        else:
            sys.modules["enhance_attention"] = original


def counts(width, centers):
    # The release divides the variable index by width - 1.
    if width < 2 or centers < width * 6:
        raise ValueError("SVP-T needs multiple channels and a cluster at every window length")
    return [centers * i // (6 * width) for i in (3, 2, 1)]


def _extract(x, centers, windows):
    """Find the nearest window per training center, breaking ties by first start."""
    import torch

    n, length, width = x.shape
    if len(centers) != width * len(windows) or length != 36 or width < 2:
        raise ValueError("SVP-T center count or geometry mismatch")
    features, positions = [], []
    for k, group in enumerate(centers):
        channel, j = divmod(k, len(windows))
        size = windows[j]
        choices = x[:, :, channel].unfold(1, size, 1)
        # Bound temporary distances independently of the archive size.
        selected = []
        for batch in choices.split(32):
            scores = 0
            for i in range(size):
                scores = scores + (batch[:, :, None, i] - group[:, i]).square()
            selected.append(scores.sqrt().argmin(1))
        start = torch.cat(selected)
        nearest = choices[torch.arange(n)[:, None], start]
        features.append(torch.nn.functional.pad(nearest, (0, max(windows) - size)))
        positions.append(torch.stack([start / length, (start + size - 1) / length,
                                      torch.full_like(start, channel, dtype=torch.float32) / (width-1)], -1))
    return torch.cat(features, 1), torch.cat(positions, 1)


def predict(config, train, y, test, seed, device):
    import torch
    from sklearn.cluster import KMeans

    width = train.shape[-1]
    sizes = counts(width, config["centers"])
    windows = config["windows"]
    start = perf_counter()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    a = torch.as_tensor(train, dtype=torch.float32)
    centers = []
    for d in range(width):
        for n, size in zip(sizes, windows):
            groups = KMeans(n_clusters=n, n_init=config["n_init"], random_state=rng)
            groups.fit(a[:, :, d].unfold(1, size, 1).reshape(-1, size).numpy().astype(np.float64))
            centers.append(torch.from_numpy(groups.cluster_centers_))
    features, position = _extract(a, centers, windows)
    labels, target = np.unique(y, return_inverse=True)
    model = _model(config, features, len(labels)).to(device)
    # The original attention stores h as an ordinary tensor.
    for layer in model.modules():
        if hasattr(layer, "h") and isinstance(layer.h, torch.Tensor):
            layer.h = layer.h.to(device)
    optim = _source("optimizers").get_optimizer(config["optimizer"])(
        model.parameters(), lr=config["lr"], weight_decay=config["l2_reg"])
    data = torch.utils.data.TensorDataset(features, position, torch.as_tensor(target, dtype=torch.long))
    batches = torch.utils.data.DataLoader(data, batch_size=config["batch_size"], shuffle=True)
    model.train()
    for _ in range(config["epochs"]):
        for x, p, t in batches:
            optim.zero_grad()
            out = model(x.to(device), p.to(device))
            loss = torch.nn.functional.cross_entropy(out, t.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SVP-T training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_norm"], error_if_nonfinite=True)
            optim.step()
    fitted = perf_counter()
    model.eval()
    x, p = _extract(torch.as_tensor(test, dtype=torch.float32), centers, windows)
    bs = config["test_batch_size"]
    with torch.no_grad():
        out = torch.cat([model(s.to(device), pos.to(device)).cpu()
                         for s, pos in zip(x.split(bs), p.split(bs))])
    if out.shape != (len(test), len(labels)) or not torch.isfinite(out).all():
        raise ValueError("Invalid SVP-T logits")
    return labels[out.argmax(1).numpy()], dict(
        fit_seconds=fitted-start, predict_seconds=perf_counter()-fitted,
        train_shape=list(features.shape), centers_per_channel=sizes, classes=labels.tolist())
