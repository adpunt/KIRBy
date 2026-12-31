"""TapNet and MLSTM-FCN adaptations for one LSST training fold."""
import math
from time import perf_counter

import numpy as np


def candidates():
    def grid(name, source, **settings):
        return dict(name=name, kind="grid", family="legacy_network", source=source, settings=settings)

    tapnet = dict(epochs=3000, optimizer="Adam", weight_decay=0.001, threshold=1e-9,
                  filters=[256, 256, 128], kernels=[8, 5, 3], dilation=1, dropout=0.0,
                  lstm=128, projection=[500, 300], attention=128, groups=3, scale=1.5,
                  minimum_channels=1, batch_size="all training curves")
    yield grid("TapNet", "Zhang et al. AAAI 2020 Tables 5-7 and Ruiz et al. 2021 Table 3",
               **tapnet, learning_rate=1e-5, logits="negative squared distance",
               final_batch_norm_relu=True, stop_on_increase=False)
    yield grid("TapNet", "yutian-wang/tapnet@e4619451b9cf9d3c74aa8320cb591a9da6f02f7d (adapted)",
               **tapnet, learning_rate=0.001, logits="Gaussian similarity",
               final_batch_norm_relu=False, stop_on_increase=True)
    for width in (8, 64, 128):
        for schedule in ("periodic", "training plateau"):
            yield grid("MLSTM-FCN", "arXiv:1801.04503 Section 4, titu1994/MLSTM-FCN (adapted)",
                       lstm=width, dropout=0.8, dimension_shuffle=True, filters=[128, 256, 128],
                       kernels=[8, 5, 3], reduction=16, batch_size=128, epochs=250,
                       optimizer="Adam", learning_rate=0.001, minimum_learning_rate=0.0001,
                       decay="1/cuberoot(2)", interval=100, schedule=schedule,
                       selection="lowest training loss", class_weight="balanced")


def _tapnet(settings, train, y, test, seed, device):
    import torch
    from torch import nn

    start = perf_counter()
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    order, codes = np.unique(y, return_inverse=True)
    labels = torch.as_tensor(codes, dtype=torch.long, device=device)
    channels = train.shape[1]
    subset = max(settings["minimum_channels"], math.floor(channels / settings["scale"]))
    groups = [rng.permutation(channels)[:subset].tolist() for _ in range(settings["groups"])]

    class TapNet(nn.Module):
        def __init__(self):
            super().__init__()
            a, b, c = settings["filters"]
            first, second, third = settings["kernels"]
            recurrent, attention = settings["lstm"], settings["attention"]
            intermediate, output = settings["projection"]
            self.lstm = nn.LSTM(train.shape[2], recurrent, batch_first=True)
            self.starts = nn.ModuleList([
                nn.Conv1d(subset, a, first, dilation=settings["dilation"]) for _ in groups])
            self.shared = nn.Sequential(
                nn.BatchNorm1d(a), nn.LeakyReLU(), nn.Conv1d(a, b, second),
                nn.BatchNorm1d(b), nn.LeakyReLU(), nn.Conv1d(b, c, third),
                nn.BatchNorm1d(c), nn.LeakyReLU())
            self.project = nn.Sequential(
                nn.Linear(c * len(groups) + recurrent, intermediate), nn.BatchNorm1d(intermediate),
                nn.LeakyReLU(), nn.Linear(intermediate, output))
            if settings["final_batch_norm_relu"]:
                self.project.extend([nn.BatchNorm1d(output), nn.LeakyReLU()])
            self.attention = nn.ModuleList([
                nn.Sequential(nn.Linear(output, attention), nn.Tanh(), nn.Linear(attention, 1))
                for _ in order])

        def forward(self, x):
            parts = [self.shared(conv(x[:, group])).mean(dim=2)
                     for conv, group in zip(self.starts, groups)]
            parts.append(self.lstm(x)[0].mean(dim=1))
            return self.project(torch.cat(parts, dim=1))

        def prototypes(self, vectors):
            weighted = []
            for i, attention in enumerate(self.attention):
                members = vectors[labels == i]
                weights = attention(members).softmax(dim=0)
                weighted.append((members * weights).sum(dim=0))
            return torch.stack(weighted)

    network = TapNet().to(device)
    x = torch.as_tensor(train, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    previous = math.inf
    updates = 0
    for _ in range(settings["epochs"]):
        vectors = network(x)
        centres = network.prototypes(vectors)
        logits = -(vectors[:, None, :] - centres[None, :, :]).square().sum(dim=2)
        if settings["logits"] == "Gaussian similarity":
            logits = (0.5 * logits).exp()
        loss = nn.functional.cross_entropy(logits, labels)
        current = loss.item()
        if not math.isfinite(current):
            raise FloatingPointError("Nonfinite LSST TapNet training loss")
        if (abs(previous - current) < settings["threshold"]
                or (settings["stop_on_increase"] and current > previous)):
            break
        previous = current
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        updates += 1
    network.eval()
    with torch.no_grad():
        centres = network.prototypes(network(x))
        fitted = perf_counter()
        z = network(torch.as_tensor(test, dtype=torch.float32, device=device))
        distances = (z[:, None, :] - centres[None, :, :]).square().sum(dim=2)
        if not torch.isfinite(distances).all():
            raise FloatingPointError("Nonfinite LSST TapNet distances")
        predicted = order[distances.argmin(dim=1).cpu().numpy()]
    return predicted, dict(fit_seconds=fitted - start, predict_seconds=perf_counter() - fitted,
                           class_order=order.tolist(), epochs_run=updates, channel_groups=groups)


def _mlstm_fcn(settings, train, y, test, seed):
    import tensorflow as tf
    from .model_predict import _classes

    keras = tf.keras
    layers = keras.layers
    start = perf_counter()
    keras.utils.set_random_seed(seed)
    order, labels, counts = np.unique(y, return_inverse=True, return_counts=True)
    inputs = layers.Input(shape=train.shape[1:])
    x = layers.Permute((2, 1))(inputs)
    for i, (width, kernel) in enumerate(zip(settings["filters"], settings["kernels"])):
        x = layers.Conv1D(width, kernel, padding="same", kernel_initializer="he_uniform")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        if i < 2:
            weights = layers.GlobalAveragePooling1D(keepdims=True)(x)
            weights = layers.Dense(width // settings["reduction"], activation="relu",
                                   kernel_initializer="he_normal", use_bias=False)(weights)
            weights = layers.Dense(width, activation="sigmoid", kernel_initializer="he_normal",
                                   use_bias=False)(weights)
            x = layers.Multiply()([x, weights])
    sequence = layers.LSTM(settings["lstm"])(inputs)
    sequence = layers.Dropout(settings["dropout"])(sequence)
    both = layers.Concatenate()([sequence, layers.GlobalAveragePooling1D()(x)])
    model = keras.Model(inputs, layers.Dense(len(order), activation="softmax")(both))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=settings["learning_rate"]),
                  loss="sparse_categorical_crossentropy")
    weights = {i: len(y) / (len(order) * count) for i, count in enumerate(counts)}
    factor = 2 ** (-1 / 3)
    minimum = settings["minimum_learning_rate"]
    if settings["schedule"] == "periodic":
        schedule = keras.callbacks.LearningRateScheduler(
            lambda epoch: max(minimum, settings["learning_rate"] * factor ** (epoch // settings["interval"])))
    else:
        schedule = keras.callbacks.ReduceLROnPlateau(
            monitor="loss", factor=factor, patience=settings["interval"], min_lr=minimum)
    # Keep the best training weights without writing checkpoints. The
    # callback's patience exceeds the run so every epoch is evaluated.
    best = keras.callbacks.EarlyStopping(monitor="loss", patience=settings["epochs"] + 1,
                                         restore_best_weights=True)
    history = model.fit(train, labels, epochs=settings["epochs"], batch_size=settings["batch_size"],
                        verbose=0, class_weight=weights, callbacks=[schedule, best])
    if not np.isfinite(history.history["loss"]).all():
        raise FloatingPointError("Nonfinite LSST MLSTM-FCN training loss")
    fitted = perf_counter()
    probs = model.predict(test, batch_size=settings["batch_size"], verbose=0)
    return _classes(probs, order, len(test)), dict(
        fit_seconds=fitted - start, predict_seconds=perf_counter() - fitted, class_order=order.tolist(),
        epochs_run=settings["epochs"], best_epoch=int(np.argmin(history.history["loss"])) + 1)


def predict(candidate, train, y, test, seed, device):
    if candidate["name"] == "TapNet":
        return _tapnet(candidate["settings"], train, y, test, seed, device)
    from .model_predict import _tensorflow

    with _tensorflow(device):
        return _mlstm_fcn(candidate["settings"], train, y, test, seed)
