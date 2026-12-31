"""LSST comparisons from TS2Vec Table 10 and ShapeNet Table 1.

Only the network and loss modules of the original projects are imported.
Their dataset loaders and evaluation scripts are deliberately kept separate
from the Paper 2 split. See PAPER2_DATASETS/lsst_models.md for the changes.
"""
from copy import deepcopy
from functools import lru_cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


_TL = "4aff59229113368ace606ad76e149a7916daa6f9"
_TST = "823935f1657d04503cd412e1f30d58a20f37e0f5"
_TC = "15bdfd6eced6aeb6c638839828effe1b4b2ea391"
_TNC = "6ede058e6b4092a3daea7ef99d0107fb69b6ee6e"
_HASHES = {
    "TL/networks/causal_cnn.py": "ce13abe81e4335be07171c5e522e7cd3ee84cab28d595764a3307488d7fc812a",
    "TL/losses/triplet_loss.py": "2332d7395dc3de0aa4ad491fe3d9f283eb377a0f7f8a65a414fafac985f7aed7",
    "TC/models/model.py": "ec2dcfd7c29b5f1b486aae0596cb6111b6660681f4d19e4ec0ef7c8062811c25",
    "TC/models/TC.py": "4239170f663a0537a2c1df9d8c84176eb0cb0e46eaeeab31321f0ea96d582b6e",
    "TC/models/attention.py": "17e27e014a0a0e40a13d49699ea86a941b43f225f89ec451253ca910ed414fdd",
    "TC/models/loss.py": "354008528fabf15466e2e46c0473c422096b572a9fc0b986280509270f8b2e06",
    "TST/src/models/ts_transformer.py": "4de2990e94673d48e92a27ebf653623e6be8e96a77198f94cc8082e0ce0322b4",
    "TST/src/datasets/dataset.py": "87c348bab3d94f102dc296169339eb49095087e5e557ec4379ed94cc31dac11e",
}


@lru_cache(maxsize=len(_HASHES))
def _reference(root, path):
    file = Path(root) / path
    if hashlib.sha256(file.read_bytes()).hexdigest() != _HASHES[path]:
        raise ValueError(f"Expected the LSST reference revision of {path}")
    spec = spec_from_file_location("_lsst_ref." + file.stem, file)
    module = module_from_spec(spec)
    if path == "TC/models/TC.py":
        # The temporal contrast module imports .attention. Keep the
        # reference import local to avoid shadowing KIRBy's modules.
        key = "_lsst_ref.attention"
        original = sys.modules.get(key)
        sys.modules[key] = _reference(root, "TC/models/attention.py")
        try:
            spec.loader.exec_module(module)
        finally:
            if original is None:
                sys.modules.pop(key)
            else:
                sys.modules[key] = original
    else:
        spec.loader.exec_module(module)
    return module


def _code(path):
    root = os.environ.get("KIRBY_LSST_REFERENCE_ROOT")
    if not root:
        raise ValueError("Set KIRBY_LSST_REFERENCE_ROOT for the LSST reference scripts")
    return _reference(root, path)


def candidates():
    from . import models

    def grid(name, source, **settings):
        return dict(name=name, family="reference", kind="grid", source=source, settings=settings)

    convolution = dict(channels=40, kernel_size=3, depth=10, reduced_size=160,
                       batch_size=10, learning_rate=0.001, output_dims=320, encoder_revision=_TL)
    # Same final classifier as the TS2Vec single-view comparison.
    svm = dict(probe="ts2vec_svm", parameters=models._VECTOR["ts2vec_svm"][1])
    source = "arXiv:2106.10466 Table 10, Appendix C.3"
    return [
        grid("T-Loss", source, **convolution, **svm, updates=1500, compared_length=None,
             negative_examples=10, negative_penalty=1),
        grid("TST unsupervised", source, **svm, revision=_TST, output_dims=320,
             subsample_factor=1, batch_size=64, epochs=400, learning_rate=0.001,
             n_heads=8, num_layers=3, dim_feedforward=256, dropout=0.1, gradient_clip_norm=4,
             activation="gelu", pos_encoding="fixed", norm="BatchNorm",
             mask_ratio=0.15, mean_mask_length=3, mask_mode="separate", distribution="geometric"),
        grid("TS-TCC", source, **svm, revision=_TC, output_dims=320, batch_size=8, epochs=40,
             learning_rate=0.0003, weight_decay=0.0003, betas=[0.9, 0.99], kernel_size=8,
             stride=1, dropout=0.35, hidden_dim=100, timesteps=6, temperature=0.2,
             context_weight=0.7, jitter_scale_ratio=1.1, jitter_ratio=0.8, max_segments=8),
        # The published waveform windows do not fit a 36-step curve.
        # Retain all even widths for which randint(2w,36-2w) is defined.
        *[grid("TNC", source + " (whole-curve adaptation)", **svm, revision=_TNC,
               encoder_revision=models.MULTIVERSE, window=width, output_dims=320, hidden_dims=64,
               depth=10, batch_size=5, epochs=151, learning_rate=1e-5, weight_decay=1e-4,
               augmentation=7, neighbours=10, false_negative_weight=0.05, validation_fraction=0.2)
          for width in (2, 4, 6, 8)],
        *[grid("ShapeNet", "Li et al. AAAI 2021 (training-only adaptation)", **convolution,
               epochs=400, window_fractions=[0.6, 0.4, 0.2], cluster_count=200, shapelets=k,
               utility_weight=0.5, margin=0.2, intra_weight=1.0, sample_cap=50,
               probe="linear SVC", C=1.0) for k in (3, 50)],
    ]


def _cnn(settings, channels, device):
    return _code("TL/networks/causal_cnn.py").CausalCNNEncoder(
        channels, settings["channels"], settings["depth"], settings["reduced_size"],
        settings["output_dims"], settings["kernel_size"]).double().to(device)


def _update(loss, optimizer, clip=None):
    import torch

    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite LSST encoder loss")
    optimizer.zero_grad()
    loss.backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], clip)
    optimizer.step()


def _triplet_fit(train, settings, device):
    import torch

    network = _cnn(settings, train.shape[1], device)
    loss = _code("TL/losses/triplet_loss.py").TripletLoss(
        settings["compared_length"], settings["negative_examples"], settings["negative_penalty"])
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"])
    tensor = torch.as_tensor(train, device=device, dtype=torch.float64)
    updates = 0
    while updates < settings["updates"]:
        for batch in torch.utils.data.DataLoader(tensor, batch_size=settings["batch_size"], shuffle=True):
            _update(loss(batch, network, tensor), optimizer)
            updates += 1
            if updates == settings["updates"]:
                break
    return network.eval(), dict(updates=updates)


def _tst_fit(train, settings, device):
    import torch

    options = {k: settings[k] for k in ("n_heads", "num_layers", "dim_feedforward",
                                       "dropout", "pos_encoding", "activation", "norm")}
    network = _code("TST/src/models/ts_transformer.py").TSTransformerEncoder(
        train.shape[1], train.shape[2], settings["output_dims"], **options).to(device)
    noise_mask = _code("TST/src/datasets/dataset.py").noise_mask
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"])
    x = torch.as_tensor(train.transpose(0, 2, 1), dtype=torch.float32)
    batches = torch.utils.data.DataLoader(x, batch_size=settings["batch_size"], shuffle=True)

    def encode(batch):
        keep = torch.ones(batch.shape[:2], dtype=torch.bool, device=device)
        return network(batch, keep)

    for _ in range(settings["epochs"]):
        for batch in batches:
            observed = np.stack([noise_mask(curve.numpy(), settings["mask_ratio"],
                                            settings["mean_mask_length"], settings["mask_mode"],
                                            settings["distribution"]) for curve in batch])
            missing = torch.as_tensor(~observed, device=device)
            if missing.any():
                batch = batch.to(device)
                estimate = encode(batch.masked_fill(missing, 0))
                loss = (batch[missing] - estimate[missing]).square().mean()
                _update(loss, optimizer, settings["gradient_clip_norm"])
    network.eval()
    network.output_layer = torch.nn.Identity()
    return lambda batch: encode(batch.transpose(1, 2)).amax(dim=1), dict(epochs_run=settings["epochs"])


def _augment(x, settings):
    """TS-TCC HAR perturbations, using one permutation across all channels."""
    factors = np.random.normal(2, settings["jitter_scale_ratio"], (len(x), 1, x.shape[2]))
    weak = x * factors
    strong = np.empty_like(x)
    for i, count in enumerate(np.random.randint(1, settings["max_segments"], len(x))):
        cuts = np.sort(np.random.choice(x.shape[2] - 2, count - 1, replace=False))
        parts = np.split(np.arange(x.shape[2]), cuts)
        ordering = np.concatenate([parts[j] for j in np.random.permutation(count)])
        strong[i] = x[i][:, ordering]
    strong += np.random.normal(0, settings["jitter_ratio"], x.shape)
    return weak, strong


def _tcc_fit(train, settings, device):
    import torch
    from types import SimpleNamespace

    # Three length-8 convolutions and padded max reductions map 36 to 7.
    config = SimpleNamespace(input_channels=train.shape[1], kernel_size=settings["kernel_size"],
                             stride=settings["stride"], features_len=7, dropout=settings["dropout"],
                             final_out_channels=settings["output_dims"], num_classes=14,
                             TC=SimpleNamespace(hidden_dim=settings["hidden_dim"],
                                                timesteps=settings["timesteps"]))
    network = _code("TC/models/model.py").base_Model(config).to(device)
    temporal = _code("TC/models/TC.py").TC(config, device).to(device)
    context = _code("TC/models/loss.py").NTXentLoss(
        device, settings["batch_size"], settings["temperature"], True)
    optimizer = torch.optim.Adam([*network.parameters(), *temporal.parameters()],
                                 lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
                                 betas=tuple(settings["betas"]))
    arrays = [torch.as_tensor(a, dtype=torch.float32) for a in _augment(train, settings)]
    batches = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*arrays),
                                          batch_size=settings["batch_size"], drop_last=True, shuffle=True)
    if not len(batches):
        raise ValueError("TS-TCC needs a complete training batch")
    for _ in range(settings["epochs"]):
        for pair in batches:
            a, b = [torch.nn.functional.normalize(network(x.to(device))[1], dim=1) for x in pair]
            first, left = temporal(a, b)
            second, right = temporal(b, a)
            _update(first + second + settings["context_weight"] * context(left, right), optimizer)
    network.eval()
    return lambda batch: network(batch)[1].amax(dim=2), dict(epochs_run=settings["epochs"])


def _tnc_examples(x, width, count):
    """One centre, nearby windows and distant windows, all from one curve."""
    from statsmodels.tsa.stattools import adfuller

    length, half = x.shape[1], width // 2
    centre = np.random.randint(2 * width, length - 2 * width)
    for multiplier in (1, 2, 3):
        radius = width * multiplier
        segment = x[:, max(0, centre - radius):centre + radius]
        try:
            p = np.array([adfuller(channel)[1] for channel in segment])
            probability = np.nan_to_num(p, nan=0.01).mean()
        except (ValueError, np.linalg.LinAlgError):
            probability = 0.6  # source definition for a failed stationarity test
        if probability >= 0.01:
            break
    close = np.clip((centre + np.random.normal(size=count) * radius).astype(int),
                    half + 1, length - half)
    if centre > length // 2:
        far = np.random.randint(half, max(centre - 5 * radius + 1, half + 1), count)
    else:
        far = np.random.randint(min(centre + 5 * radius, length - width - 1), length - half, count)
    centres = np.stack([np.full(count, centre), close, far])
    return x.T[centres[:, :, None] + np.arange(-half, half)]


def _tnc_fit(train, settings, device):
    import torch
    from torch import nn
    from .model_predict import _multiverse

    _multiverse()
    from multiverse.classification._ts2vec_original.models.encoder import TSEncoder

    width = settings["output_dims"]
    network = TSEncoder(train.shape[1], width, settings["hidden_dims"], settings["depth"]).to(device)
    judge = nn.Sequential(nn.Linear(2 * width, 4 * width), nn.ReLU(), nn.Dropout(0.5),
                          nn.Linear(4 * width, 1)).to(device)
    for layer in (judge[0], judge[-1]):
        nn.init.xavier_uniform_(layer.weight)
    optimizer = torch.optim.Adam([*network.parameters(), *judge.parameters()],
                                 lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    order = np.random.permutation(len(train))
    cut = int(len(train) * (1 - settings["validation_fraction"]))
    loss = nn.BCEWithLogitsLoss()

    def run(ids, training):
        network.train(training)
        judge.train(training)
        values = []
        ids = np.random.permutation(np.tile(ids, settings["augmentation"]))
        for start in range(0, len(ids), settings["batch_size"]):
            arrays = [_tnc_examples(train[i], settings["window"], settings["neighbours"])
                      for i in ids[start:start + settings["batch_size"]]]
            examples = torch.as_tensor(np.concatenate(arrays, axis=1), dtype=torch.float32, device=device)
            # The source encoder masks missing values in place. Give each
            # forward pass independent storage until all three backpropagate.
            anchor, near, far = (network(batch.clone()).amax(dim=1) for batch in examples)
            a = judge(torch.cat([anchor, near], dim=1))
            b = judge(torch.cat([anchor, far], dim=1))
            penalty = loss(a, torch.ones_like(a)) + loss(b, torch.full_like(b, settings["false_negative_weight"]))
            if training:
                _update(penalty / 2, optimizer)
            values.append(penalty.detach().item() / 2)
        return np.mean(values)

    best = np.inf
    for epoch in range(settings["epochs"]):
        run(order[:cut], True)
        with torch.no_grad():
            validation = run(order[cut:], False)
        if not np.isfinite(validation):
            raise FloatingPointError("Nonfinite LSST TNC validation loss")
        if validation < best:
            best = validation
            best_epoch, weights = epoch + 1, deepcopy(network.state_dict())
    network.load_state_dict(weights)
    network.eval()
    return lambda batch: network(batch.transpose(1, 2)).amax(dim=1), dict(
        epochs_run=settings["epochs"], best_epoch=best_epoch)


def _windows(x, width):
    # Flatten starts, then curves, then channels. Position modulo the
    # channel count identifies the correct channel of a recovered shapelet.
    windows = np.lib.stride_tricks.sliding_window_view(x, width, axis=2)
    return windows.transpose(2, 0, 1, 3).reshape(-1, width)


def _positions(x, width, indices):
    """Reverse _windows' ordering without flattening a full view."""
    return np.unravel_index(indices, (x.shape[2] - width + 1, x.shape[0], x.shape[1]))


def _shapelet_loss(windows, encoder, settings, device):
    """Cluster triplets as in the authors' code, scored using Eqs. 2–7."""
    import torch
    from sklearn.cluster import KMeans

    grouping = KMeans(n_clusters=2, n_init=10).fit(windows)
    penalties = []
    for cluster, centre in enumerate(grouping.cluster_centers_):
        within = windows[grouping.labels_ == cluster]
        outside = windows[grouping.labels_ != cluster]
        if len(within) < 2 or not len(outside):
            continue
        n_pos = min(len(within) // 5 + 1, settings["sample_cap"])
        n_neg = min(len(outside) // 5 + 1, settings["sample_cap"])
        nearest = np.argsort(np.linalg.norm(within - centre, axis=1))[:n_pos + 1]
        other = np.random.choice(len(outside), n_neg, replace=False)
        examples = np.concatenate([within[nearest], outside[other]])[:, None, :]
        z = encoder(torch.as_tensor(examples, device=device, dtype=torch.float64))
        a, p, n = z[0], z[1:n_pos + 1], z[n_pos + 1:]
        numerator = (a - p).square().sum(dim=1).mean() + settings["margin"]
        denominator = (a - n).square().sum(dim=1).mean()
        intra = sum(torch.cdist(group, group).square().max() for group in (p, n))
        penalties.append((numerator / denominator).log() + settings["intra_weight"] * intra)
    if not penalties:
        raise ValueError("ShapeNet needs two nonempty clusters of training windows")
    return sum(penalties)


def _shapelet_fit(train, settings, device):
    import torch
    from scipy.spatial.distance import cdist
    from sklearn.cluster import KMeans

    network = _cnn(settings, 1, device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"])
    widths = [int(f * train.shape[2]) for f in settings["window_fractions"]]
    for _ in range(settings["epochs"]):
        order = np.random.permutation(len(train))
        for start in range(0, len(train), settings["batch_size"]):
            batch = train[order[start:start + settings["batch_size"]]]
            penalty = sum(_shapelet_loss(_windows(batch, width), network, settings, device)
                          for width in widths)
            _update(penalty, optimizer)

    network.eval()
    # At 320 features there are over 54 million training windows.
    # Read only the current input batch into the encoder.
    counts = [train.shape[0] * train.shape[1] * (train.shape[2] - width + 1) for width in widths]
    ends = np.cumsum(counts)
    z = np.empty((int(ends[-1]), settings["output_dims"]))
    offset = 0
    with torch.no_grad():
        for width, count in zip(widths, counts):
            windows = np.lib.stride_tricks.sliding_window_view(train, width, axis=2)
            for start in range(0, count, 50):
                ids = np.arange(start, min(start + 50, count))
                step, sample, feature = _positions(train, width, ids)
                segment = torch.as_tensor(windows[sample, feature, step, None, :], device=device)
                z[offset:offset + len(segment)] = network(segment).cpu().numpy()
                offset += len(segment)
    grouping = KMeans(n_clusters=settings["cluster_count"], n_init=10, copy_x=False).fit(z)
    selected = []
    for i, centre in enumerate(grouping.cluster_centers_):
        members = np.flatnonzero(grouping.labels_ == i)
        if len(members):
            closest = (np.inf, None)
            for start in range(0, len(members), 4096):
                ids = members[start:start + 4096]
                distances = np.linalg.norm(z[ids] - centre, axis=1)
                j = np.argmin(distances)
                if distances[j] < closest[0]:
                    closest = distances[j], ids[j]
            selected.append((closest[1], len(members)))
    if len(selected) < settings["shapelets"]:
        raise ValueError("Too few distinct LSST training clusters to select the requested shapelets")
    positions, sizes = np.asarray(selected).T
    weight = settings["utility_weight"]
    utility = weight * sizes + (1 - weight) * cdist(z[positions], z[positions]).sum(axis=1)
    templates = []
    for j in np.argsort(-utility)[:settings["shapelets"]]:
        index = positions[j]
        k = np.searchsorted(ends, index, side="right")
        local = index - (ends[k - 1] if k else 0)
        step, sample, feature = _positions(train, widths[k], local)
        templates.append((feature, train[sample, feature, step:step + widths[k]].copy()))

    def distances(x):
        values = []
        for channel, template in templates:
            window = np.lib.stride_tricks.sliding_window_view(x[:, channel, :], len(template), axis=1)
            values.append(np.linalg.norm(window - template, axis=2).min(axis=1))
        return np.stack(values, axis=1)

    return distances, dict(epochs_run=settings["epochs"], shapelets=len(templates))


def predict(candidate, train, y, test, seed, device):
    import torch
    from sklearn.svm import SVC
    from . import models
    from .model_predict import _svm_selection

    name, settings = candidate["name"], candidate["settings"]
    start = perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if name == "ShapeNet":
        features, info = _shapelet_fit(train, settings, device)
        classifier = SVC(kernel="linear", C=settings["C"], random_state=seed)
    else:
        fit = {"T-Loss": _triplet_fit, "TS-TCC": _tcc_fit, "TST unsupervised": _tst_fit, "TNC": _tnc_fit}
        encode, info = fit[name](train, settings, device)

        def features(x):
            dtype = torch.float64 if name == "T-Loss" else torch.float32
            tensor = torch.as_tensor(x, dtype=dtype, device=device)
            with torch.no_grad():
                result = torch.cat([encode(batch) for batch in tensor.split(settings["batch_size"])])
            if result.shape != (len(x), settings["output_dims"]):
                raise ValueError("LSST encoder returned an unexpected feature count")
            return result.cpu().numpy()

        classifier = models._vectors().make_model("svm")
        classifier.set_params(n_jobs=1, estimator__random_state=seed, error_score="raise")
    classifier.fit(features(train), y)
    fitted = perf_counter()
    predicted = classifier.predict(features(test))
    info.update(fit_seconds=fitted - start, predict_seconds=perf_counter() - fitted,
                class_order=classifier.classes_.tolist(), classifier=settings["probe"])
    if settings["probe"] == "ts2vec_svm":
        info["inner_selection"] = _svm_selection(classifier)
    return predicted, info
