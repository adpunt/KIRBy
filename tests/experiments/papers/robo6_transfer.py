"""Six-type transfers with explicit inputs. Fit and aggregate by part."""
import math
import time

import numpy as np


class BalancedForest:
    """Bootstrap the same number from each class independently for each tree."""
    def __init__(self, random_state, n_estimators, max_features):
        self.seed, self.count, self.width = random_state, n_estimators, max_features

    def fit(self, x, y):
        from sklearn.tree import DecisionTreeClassifier
        self.classes_, counts = np.unique(y, return_counts=True)
        classes = [np.flatnonzero(y == c) for c in self.classes_]
        rng = np.random.RandomState(self.seed)
        self.trees_ = []
        for _ in range(self.count):
            idx = np.concatenate([rng.choice(v, counts.min(), replace=True) for v in classes])
            tree = DecisionTreeClassifier(max_features=self.width, random_state=rng.randint(2**31-1))
            self.trees_.append(tree.fit(x[idx], y[idx]))
        return self

    def predict_proba(self, x):
        return np.mean([tree.predict_proba(x) for tree in self.trees_], axis=0)


def candidates(make):
    from .robo6_networks import network_settings
    train = ["learning_rate", "epochs", "batch"]
    yield make("yao_training", "transfer", "sequence",
               "Yao and Zhao training shifts and noise, RoBo6 adaptation",
               dict(network=network_settings("yao")),
               fixed_inputs=["yao", "yao_benchmark", "folded_observed"],
               requires=["copies", "shift_bins", "noise_sd"])
    yield make("gru_d", "transfer", "sequence", "Che et al. GRU-D adapted", {},
               fixed_inputs=["raw_masked", "magnitude_masked"], requires=["units", *train])
    yield make("adriano", "transfer", "sequence", "Adriano et al. Table B3 adapted",
               dict(learning_rate=.008, epochs=1000, batch=128, patience=50,
                    lstm_units=16, filters=[8, 64, 256], kernels=[3, 8, 3],
                    dropout=[.216, .264], momentum=.697, steps=200, hz=5),
               fixed_inputs=["magnitude"], requires=["validation_fraction"])
    yield make("astromer_lstm", "transfer", "sequence", "Astromer frozen sequence adapted",
               dict(steps=200), fixed_inputs=["astromer1_tokens", "astromer2_tokens"],
               requires=["units", "dropout", *train])
    yield make("astromer_dense", "transfer", "vector", "Astromer frozen mean adapted",
               {}, fixed_inputs=["astromer1", "astromer2"], requires=["units", "dropout", *train])
    from .robo6_embeddings import _WEIGHTS
    for head in ("lstm", "dense"):
        yield make("astromer1_finetune_" + head, "finetune", "sequence",
                   "Astromer 1 MACHO end-to-end adaptation",
                   dict(weights_sha256=_WEIGHTS["astromer1"][1], head=head),
                   fixed_inputs=["magnitude"],
                   requires=["units", "dropout", "stride", "timing", *train])
    yield make("qashoa_vote", "vote", "sequence", "Qashoa and Lee quadratic SVM window vote",
               dict(kernel="poly", degree=2, decision_function_shape="ovo"),
               fixed_inputs=["scattering_6", "scattering_8"], requires=["C", "gamma", "coef0"])


def resolve(model, inputs):
    for key, value in inputs.items():
        if key == "shift_bins":
            ok = type(value) is int and 0 <= value < 200
        elif key == "noise_sd":
            ok = type(value) in (float, int) and math.isfinite(value) and value >= 0
        elif key == "stride":
            ok = type(value) is int and value in (100, 200)
        elif key == "timing":
            ok = value in ("days", "median_day")
        elif key in ("units", "epochs", "batch", "copies"):
            ok = type(value) is int and value > 0
        else:
            ok = type(value) in (float, int) and math.isfinite(value)
            if key == "validation_fraction":
                ok = ok and 0 < value < 1
            elif key == "dropout":
                ok = ok and 0 <= value < 1
            elif key == "coef0":
                ok = ok and value >= 0
            else:
                ok = ok and value > 0
        if not ok:
            raise ValueError(f"Invalid {model['name']} setting {key}")
    if model["name"] == "yao_training" and inputs["shift_bins"] == inputs["noise_sd"] == 0:
        raise ValueError("Specify a training shift or positive noise for the Yao alternative")
    return dict(model, settings=dict(model["settings"], **inputs))


def shifted_profiles(x, y, present, settings, seed):
    """Add training copies. Shift all folded features together and perturb observed brightness only."""
    if (x.ndim != 3 or x.shape[1] != 200 or x.shape[2] not in (1, 2)
            or present is None or present.shape != x.shape[:2] or present.dtype.kind != "b"):
        raise ValueError("Expected 200 folded brightness bins and a matching observation mask")
    rng = np.random.default_rng(seed)
    result = [x]
    for _ in range(settings["copies"]):
        copy = x.copy()
        if settings["noise_sd"]:
            noise = rng.normal(0., settings["noise_sd"], size=present.shape)
            copy[..., 0] += np.where(present, noise, 0.)
        if settings["shift_bins"]:
            amount = rng.integers(1, settings["shift_bins"] + 1, size=len(copy))
            offsets = (np.arange(200)[None, :] - amount[:, None]) % 200
            copy = copy[np.arange(len(copy))[:, None], offsets]
        result.append(copy)
    return np.concatenate(result), np.tile(y, len(result))


def vote(settings, a, y, b, seed):
    from sklearn.svm import SVC

    start = time.perf_counter()
    model = SVC(**settings, random_state=seed)
    model.fit(a.reshape(-1, a.shape[-1]), np.repeat(y, a.shape[1]))
    stop = time.perf_counter()
    pred = model.predict(b.reshape(-1, b.shape[-1])).reshape(b.shape[:2])
    counts = np.stack([np.bincount(p, minlength=6) for p in pred])
    # No arbitrary tie breaking by class code.
    if np.any((counts == counts.max(1, keepdims=True)).sum(1) != 1):
        raise ValueError("Tied window votes need an explicit rule")
    return counts.argmax(1), dict(fit_seconds=stop-start, predict_seconds=time.perf_counter()-stop,
                                  votes=counts.tolist())


def irregular(x):
    """Keep the original time of observed events and the last input of each channel."""
    c = x.shape[-1] // 2
    present = x[:, c:]
    if c not in (1, 2) or x.shape[-1] != 2*c or not np.isin(present, (0, 1)).all():
        raise ValueError("GRU-D expects readings followed by separate observation indicators")
    idx = np.flatnonzero(present.any(1))
    if not len(idx):
        raise ValueError("GRU-D requires at least one event")
    t = idx[:, None]
    observed = present[idx].astype(bool)
    # Previous times, strictly before the current event. An unseen feature
    # starts at the time of the first event with its training mean.
    current = np.where(observed, t, -1)
    last = np.maximum.accumulate(np.vstack((np.full((1, c), -1), current[:-1])), axis=0)
    dt = (t - np.where(last == -1, idx[0], last)) / 10
    return np.column_stack((x[idx], dt)).astype("f")


def _windows(x, name, mask):
    if name == "astromer_dense":
        return [x]
    if name == "gru_d":
        return [irregular(x)]
    if name == "adriano":
        if x.shape[1] != 1 or mask is None or len(x) % 400:
            raise ValueError("Adriano requires complete 40-second windows of 10 Hz magnitudes")
        # Empty pairs remain at zero. A partial last observed window is retained.
        count = mask.reshape(-1, 200, 2).sum(2)
        mean = x[:, 0].reshape(-1, 200, 2).sum(2) / np.maximum(count, 1)
        return [part[:, None].astype("f") for part in mean[count.any(1)]]
    if x.shape[1] != 256 or mask is None:
        raise ValueError("Astromer LSTM needs the 256 observed features in time order")
    z = x[mask]
    return [z[i:i+200] for i in range(0, len(z), 200)]


def _network(name, s, means):
    import torch
    from torch import nn

    class Irregular(nn.Module):
        def __init__(self):
            super().__init__()
            c = len(means)
            self.register_buffer("means", torch.as_tensor(means, dtype=torch.float32))
            self.decay = nn.Parameter(torch.ones(c))
            self.bias = nn.Parameter(torch.zeros(c))
            self.hidden = nn.Linear(c, s["units"])
            self.gru = nn.GRUCell(2*c, s["units"])
            self.head = nn.Linear(s["units"], 6)

        def forward(self, x, lengths):
            value, seen, delta = x.chunk(3, -1)
            dx = torch.exp(-torch.relu(delta*self.decay + self.bias))
            dh = torch.exp(-torch.relu(self.hidden(delta)))
            last = self.means.expand(len(x), -1)
            h = x.new_zeros(len(x), s["units"])
            for i in range(x.shape[1]):
                m = seen[:, i].bool()
                imputed = dx[:, i]*last + (1-dx[:, i])*self.means
                filled = torch.where(m, value[:, i], imputed)
                last = torch.where(m, value[:, i], last)
                updated = self.gru(torch.cat((filled, seen[:, i]), 1), h*dh[:, i])
                h = torch.where((lengths > i)[:, None], updated, h)
            return self.head(h)

    class Sequence(nn.Module):
        def __init__(self):
            super().__init__()
            if name == "adriano":
                self.rnn = nn.LSTM(1, s["lstm_units"], num_layers=2,
                                   dropout=s["dropout"][0], batch_first=True)
                layers = []
                channels = 1
                for output, kernel in zip(s["filters"], s["kernels"]):
                    layers.extend([nn.Conv1d(channels, output, kernel, padding="same"),
                                   nn.BatchNorm1d(output, momentum=1-s["momentum"]), nn.ReLU(),
                                   nn.Dropout(s["dropout"][1])])
                    channels = output
                self.convolution = nn.Sequential(*layers)
                self.output = nn.Linear(channels + s["lstm_units"], 6)
            elif name == "astromer_lstm":
                self.normalise = nn.LayerNorm(256)
                self.rnn = nn.LSTM(256, s["units"], num_layers=2, dropout=s["dropout"], batch_first=True)
                self.output = nn.Sequential(nn.LayerNorm(s["units"]), nn.Linear(s["units"], 6))
            else:
                self.output = nn.Sequential(nn.Linear(256, s["units"]), nn.ReLU(),
                                            nn.Dropout(s["dropout"]), nn.Linear(s["units"], 6))

        def forward(self, x, lengths):
            if name == "astromer_dense":
                return self.output(x)
            if name == "adriano":
                z = self.convolution(x.transpose(1, 2)).mean(-1)
                _, (h, _) = self.rnn(x)
                return self.output(torch.cat((h[-1], z), 1))
            packed = nn.utils.rnn.pack_padded_sequence(self.normalise(x), lengths.cpu(),
                                                       batch_first=True, enforce_sorted=False)
            _, (h, _) = self.rnn(packed)
            return self.output(h[-1])

    return Irregular() if name == "gru_d" else Sequence()


def train(model, a, y, b, masks, groups, seed, device):
    import torch
    from torch.nn import functional as F
    from torch.nn.utils.rnn import pad_sequence
    from sklearn.model_selection import GroupShuffleSplit

    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    s, name = model["settings"], model["name"]
    if name == "yao_training":
        from .robo6_networks import fit_predict
        x, target = shifted_profiles(a, y, masks[0], s, seed)
        elapsed = time.perf_counter() - start
        logits, info = fit_predict("yao", x, target, b, settings=s["network"],
                                   seed=seed, device=device)
        info.update(training_originals=len(a), training_copies=len(x)-len(a),
                    profile_seconds=elapsed, fit_seconds=info["fit_seconds"] + elapsed)
        return logits, info
    used = np.arange(len(a))
    info = {}
    means = None
    if name == "gru_d":
        v, mask = np.split(a, 2, axis=-1)
        if not mask.any((0, 1)).all():
            raise ValueError("A GRU-D channel has no training observations")
        means = (v*mask).sum((0, 1), dtype=float) / mask.sum((0, 1))
        info["training_means"] = means.tolist()
    if "validation_fraction" in s:
        split = GroupShuffleSplit(n_splits=1, test_size=s["validation_fraction"], random_state=seed)
        used, valid = next(split.split(a, y, groups))
        info["validation_indices_in_training"] = valid.tolist()

    def samples(x, obs):
        result = [_windows(v, name, None if obs is None else obs[i]) for i, v in enumerate(x)]
        if not all(result):
            raise ValueError("No eligible observation window for a RoBo6 part")
        return result

    train_parts = samples(a, masks[0])
    net = _network(name, s, means).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=s["learning_rate"])
    target = torch.as_tensor(y, device=device)

    def forward(parts, idx):
        windows = [torch.as_tensor(w, dtype=torch.float32) for i in idx for w in parts[i]]
        lengths = torch.tensor([len(w) for w in windows], device=device)
        batch = (torch.stack(windows) if name == "astromer_dense" else
                 pad_sequence(windows, batch_first=True)).to(device)
        logits = net(batch, lengths)
        return torch.stack([part.mean(0) for part in logits.split([len(parts[i]) for i in idx])])

    def batches(ids):
        for j in range(0, len(ids), s["batch"]):
            yield ids[j:j+s["batch"]]

    best, stale = math.inf, 0
    for epoch in range(s["epochs"]):
        net.train()
        for ids in batches(rng.permutation(used)):
            optimizer.zero_grad()
            loss = F.cross_entropy(forward(train_parts, ids), target[ids])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite transfer training loss")
            loss.backward()
            optimizer.step()
        if "validation_fraction" in s:
            net.eval()
            with torch.no_grad():
                output = torch.cat([forward(train_parts, ids) for ids in batches(valid)])
                value = float(F.cross_entropy(output, target[valid]))
            if value < best:
                best, stale = value, 0
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                stale += 1
            if stale >= s["patience"]:
                break
    if "validation_fraction" in s:
        if not math.isfinite(best):
            raise ValueError("No finite validation loss")
        net.load_state_dict(state)
    net.eval()
    middle = time.perf_counter()
    test = samples(b, masks[1])
    with torch.no_grad():
        logits = torch.cat([forward(test, ids) for ids in batches(np.arange(len(b)))]).cpu().numpy()
    info.update(fit_seconds=middle-start, predict_seconds=time.perf_counter()-middle,
                epochs=epoch+1, train_windows=list(map(len, train_parts)), test_windows=list(map(len, test)))
    if logits.shape != (len(b), 6) or not np.isfinite(logits).all():
        raise ValueError("Invalid six-class transfer logits")
    return logits, info


def finetune(s, train, labels, test, seed):
    """Fine-tune the verified Astromer 1 encoder. One loss per complete part."""
    from hashlib import sha256
    import tensorflow as tf
    from .robo6_embeddings import _weights, _astromer1, observed_windows

    start = time.perf_counter()
    details = {}
    tf.keras.utils.set_random_seed(seed)
    net = _astromer1(_weights("astromer1", s), details, trainable=True)
    def state():
        digest = sha256()
        for value in net.trainable_variables:
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()
    details["encoder_before"] = state()
    layers = tf.keras.layers
    if s["head"] == "lstm":
        head = tf.keras.Sequential([layers.LayerNormalization(),
                                    layers.LSTM(s["units"], return_sequences=True, dropout=s["dropout"]),
                                    layers.LayerNormalization(),
                                    layers.LSTM(s["units"], dropout=s["dropout"]),
                                    layers.LayerNormalization(), layers.Dense(6)])
    else:
        head = tf.keras.Sequential([layers.Dense(s["units"], activation="relu"),
                                    layers.Dropout(s["dropout"]), layers.Dense(6)])
    opt = tf.keras.optimizers.Adam(learning_rate=s["learning_rate"])
    rng = np.random.default_rng(seed)

    def forward(part, training):
        mag = part[:, 0]
        indices, times, valid = observed_windows(mag, s["stride"], s["timing"])
        raw = mag[indices, None]*valid
        x = (raw-raw.sum(1, keepdims=True)/valid.sum(1, keepdims=True))*valid
        token = net(dict(input=tf.convert_to_tensor(x, tf.float32),
                         times=tf.convert_to_tensor(times), mask_in=tf.convert_to_tensor(1-valid)),
                    training=training)
        if s["head"] == "lstm":
            scores = head(token, mask=tf.convert_to_tensor(valid[..., 0] > 0), training=training)
        else:
            feature = tf.reduce_sum(token*valid, 1) / tf.reduce_sum(valid, 1)
            scores = head(feature, training=training)
        return tf.reduce_mean(scores, 0)

    for _ in range(s["epochs"]):
        order = rng.permutation(len(labels))
        for offset in range(0, len(order), s["batch"]):
            idx = order[offset:offset+s["batch"]]
            with tf.GradientTape() as tape:
                logits = tf.stack([forward(train[j], True) for j in idx])
                loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=tf.constant(labels[idx]), logits=logits))
            params = net.trainable_variables + head.trainable_variables
            gradients = tape.gradient(loss, params)
            if any(g is None for g in gradients) or not np.isfinite(float(loss)):
                raise ValueError("Invalid Astromer fine-tuning gradients or loss")
            opt.apply_gradients(zip(gradients, params))
    details["encoder_after"] = state()
    middle = time.perf_counter()
    pred = np.stack([forward(part, False).numpy() for part in test])
    if pred.shape != (len(test), 6) or not np.isfinite(pred).all():
        raise ValueError("Invalid Astromer class logits")
    details.update(fit_seconds=middle-start, predict_seconds=time.perf_counter()-middle)
    return pred, details
