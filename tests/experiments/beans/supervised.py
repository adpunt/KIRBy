"""Training-only voice models and supervised feature generation."""
import time

import numpy as np
from scipy.special import logsumexp

from . import catalog, data, views
from .catalog import positive, require


def validate_gmm(settings):
    require(set(settings) == {"components", "relevance", "reg_covar", "max_iter"}
            and positive(settings["components"]) and positive(settings["max_iter"])
            and all(type(settings[k]) in (float, int) and np.isfinite(settings[k]) and settings[k] > 0
                    for k in ("relevance", "reg_covar")), "Specify the UBM and MAP adaptation settings")


def validate(name, s):
    require(set(s) == {"input", "folds", "settings"} and positive(s["folds"]) and s["folds"] >= 2,
            "Specify the input and grouped training folds for bat scores")
    req = s["input"]
    require(req["name"] not in catalog.OOF and req["transform"] is None, "No recursive bat scores")
    source = catalog.describe(req)
    require(not req["settings"].get("mask_clicks")
            and "click" not in req["settings"].get("indicators", ()),
            "Re-estimate click thresholds inside each training fold before using masked bat scores")
    settings = s["settings"]
    if name == "gmm_scores":
        require(req["name"] in catalog.VOICED, "The UBM uses voiced MFCCs")
        validate_gmm(settings)
    elif name == "logistic_scores":
        require(source["kind"] == "sequence" and set(settings) == {"C", "max_iter"}
                and settings["C"] > 0 and positive(settings["max_iter"]), "Check logistic frame settings")
    else:
        require(req["name"] in ("band_embeddings", "band_frames")
                and len(req["settings"]["layers"]) == 1 and source["width"] % 16 == 0
                and set(settings) == {"epochs", "lr", "batch", "temperature", "optimizer"}
                and settings["temperature"] > 0 and settings["optimizer"] in ("adam", "adamw")
                and all(positive(settings[k]) for k in ("epochs", "batch"))
                and settings["lr"] > 0, "Experts require ordered 16-band embeddings and training settings")


class VoiceModel:
    """Diagonal universal mixture. Adapt means by posterior occupancy per emitter."""

    def __init__(self, settings, seed):
        self.settings = settings
        self.seed = seed

    def fit(self, x, y):
        from sklearn.mixture import GaussianMixture

        settings = self.settings
        self.background = GaussianMixture(n_components=settings["components"],
            random_state=self.seed, covariance_type="diag", reg_covar=settings["reg_covar"],
            max_iter=settings["max_iter"]).fit(x)
        self.means = []
        for label in range(10):
            frames = x[y == label]
            require(len(frames), f"No voiced training frames for emitter {data.LABELS[label]}")
            weights = self.background.predict_proba(frames)
            relevance = settings["relevance"]
            self.means.append((weights.T @ frames + relevance*self.background.means_)
                              / (weights.sum(0)[:, None] + relevance))
        return self

    def likelihood(self, values):
        from sklearn.mixture._gaussian_mixture import _estimate_log_gaussian_prob
        base = self.background
        scores = []
        for start in range(0, len(values), 4096):
            x = values[start:start+4096]
            shared = base.score_samples(x)
            parts = []
            for means in self.means:
                log = _estimate_log_gaussian_prob(x, means, base.precisions_cholesky_, "diag")
                parts.append(logsumexp(log + np.log(base.weights_), axis=1) - shared)
            scores.append(np.column_stack(parts))
        return np.concatenate(scores)


def _observations(batch, which):
    if batch.valid is None:
        return batch.x[which], np.arange(len(which))
    sample, frame = np.nonzero(batch.valid[which])
    return batch.x[which[sample], frame], sample


def classify_gmm(batch, y, settings, seed):
    start = time.monotonic()
    train, index = _observations(batch, np.arange(len(y)))
    clf = VoiceModel(settings, seed).fit(train, y[index])
    fitted = time.monotonic()
    n = len(batch.x)-len(y)
    x, owner = _observations(batch, np.arange(len(y), len(batch.x)))
    require(len(np.unique(owner)) == n, "GMM-UBM cannot classify a call with no voiced frames")
    output = np.zeros((n, 10))
    np.add.at(output, owner, clf.likelihood(x))
    return output.argmax(axis=1), dict(estimator="GMM-UBM", class_order=list(range(10)),
        fit_seconds=fitted-start, predict_seconds=time.monotonic()-fitted)


def _estimate(name, settings, seed, a, labels, b):
    if name == "gmm_scores":
        return VoiceModel(settings, seed).fit(a, labels).likelihood(b)
    if name == "logistic_scores":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **settings))
        clf.fit(a, labels)
        require(np.array_equal(clf.classes_, np.arange(10)), "Wrong emitter order")
        return clf.predict_proba(b)
    from .networks import expert_features
    return expert_features(a, labels, b, name, settings, seed)


def cross_fit(input_batch, y, groups, s, name, seed):
    """Regenerate preprocessing in each training subset, never fit on predicted groups."""
    from sklearn.model_selection import StratifiedGroupKFold

    n = len(y)
    split = StratifiedGroupKFold(s["folds"], shuffle=True, random_state=seed)
    labels = catalog.names_for(name, s)
    result = np.zeros((*input_batch.x.shape[:-1], len(labels)), dtype=np.float32)
    predicted = np.zeros(len(result), int)
    folds = []
    for left, right in [*split.split(np.zeros(n), y, groups[:n]),
                        (np.arange(n), np.arange(n, len(result)))]:
        require(np.array_equal(np.unique(y[left]), np.arange(10)), "Inner partition lacks a bat")
        require(not np.intersect1d(groups[left], groups[right]).size,
                "Recording overlap makes bat-score predictions ineligible")
        order = np.r_[left, right]
        batch = views.Batch(input_batch.ids[order], input_batch.x[order], input_batch.names,
                            input_batch.positions,
                            None if input_batch.valid is None else input_batch.valid[order], {})
        prepared = views.prepare(batch, len(left), "finite")
        train, owners = _observations(prepared, np.arange(len(left)))
        test, _ = _observations(prepared, np.arange(len(left), len(order)))
        values = _estimate(name, s["settings"], seed, train, y[left][owners], test)
        require(values.shape == (len(test), len(labels)) and np.isfinite(values).all(),
                "Invalid frame scores")
        if batch.valid is None:
            result[right] = values
        else:
            a, b = np.nonzero(batch.valid[len(left):])
            result[right[a], b] = values
        predicted[right] += 1
        folds.append(dict(fit_ids=input_batch.ids[left].tolist(), predict_ids=input_batch.ids[right].tolist()))
    require(np.all(predicted == 1), "A call did not receive exactly one out-of-fold prediction")
    return views.Batch(input_batch.ids, result, labels, input_batch.positions, input_batch.valid,
                       dict(supervised_folds=folds, source_width=input_batch.x.shape[-1])).check()


def scores(calls, view, order, n, groups, seed, limit):
    s = view["request"]["settings"]
    source = catalog.describe(s["input"])
    batch = views.raw(calls, source, order, n, groups, seed, limit)
    return cross_fit(batch, calls.labels[order[:n]], groups[order], s, view["request"]["name"], seed)
