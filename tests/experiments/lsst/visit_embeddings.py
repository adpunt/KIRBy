"""Training-only TS2Vec on measurements aligned to dates shared by the bands."""
import numpy as np

from . import observations, view_embeddings


def candidates():
    """Separate this 38-feature proposal from TS2Vec on the archive's six channels."""
    network, = (v for v in view_embeddings.candidates() if v["name"] == "ts2vec_grid")
    for base in observations.candidates():
        if base["settings"]["family"] != "measurements":
            continue
        settings = dict(base["settings"], family="ts2vec_visits", channels=network["settings"]["output_dims"] + 2,
                        encoder=network, measurement=base, time_feature="days_from_first_epoch",
                        standardise="observed_training_values_population_sd",
                        undefined="zero_after_scaling_with_indicators",
                        empty_object="exclude_from_training_and_zero_output")
        yield dict(base, name=base["name"].replace("_measurements_", "_ts2vec_visits_"),
                   settings=settings, visit_embedding=True)


def estimated_width(view):
    return view["settings"]["channels"]


def _prepare(train, test, names):
    """Fit offsets and scales only where a training measurement is defined."""
    if not (names[:2] == ["mjd", "epoch_valid"] and len(names) == 38):
        raise ValueError("Expected the PLAsTiCC measurement sequence")
    a, b = train.copy(), test.copy()
    statistics = {}
    for x in (a, b):
        x[..., 0] -= x[:, :1, 0]
    for i, name in enumerate(names):
        if name == "epoch_valid" or name.endswith("_observed"):
            continue
        indicator = 1 if name == "mjd" or name.endswith(("_visits", "_detections")) else names.index(
            name.split("_")[0] + "_observed")
        present = a[..., indicator].astype(bool)
        known = a[..., i][present]
        offset = float(known.mean()) if known.size else 0.
        sd = float(known.std()) if known.size else 0.
        statistics[name] = dict(n=int(known.size), mean=offset, sd=sd)
        for x in (a, b):
            valid = x[..., indicator].astype(bool)
            x[..., i] = np.where(valid, (x[..., i] - offset) / (sd or 1.), 0.)
    return a, b, statistics


def transform(view, train_ids, heldout_ids, seed, device):
    if view not in candidates():
        raise ValueError("PLAsTiCC TS2Vec settings changed")
    cfg = view["settings"]
    tr, te, variables, info = observations.transform(cfg["measurement"], train_ids, heldout_ids)
    a, b, summary = _prepare(tr, te, variables)
    valid = a[:, :, 1].astype(bool).any(axis=1)
    if not valid.any():
        raise ValueError("TS2Vec needs at least one training object with observation dates")
    states, other, labels, fit = view_embeddings.encode(cfg["encoder"], a[valid], b, seed, device)
    if states.shape != (valid.sum(), 36, len(labels)) or other.shape != (len(te), 36, len(labels)):
        raise ValueError("TS2Vec changed the order or width of the shared dates")
    output = np.zeros((len(tr), 36, len(labels)), dtype=states.dtype)
    output[valid] = states
    matrices = []
    for values, hidden in ((tr, output), (te, other)):
        masked = np.where(values[:, :, 1:2].astype(bool), hidden, 0.)
        matrices.append(np.concatenate([values[..., :2], masked], axis=2))
    info.update(input_variables=variables, training_scaling=summary, fitting_samples=int(valid.sum()),
                training=fit, features=len(labels) + 2)
    info["input_undefined"] = info.pop("undefined")
    info["undefined"] = {k: {name: n for name, n in counts.items() if name == "epoch_valid"}
                         for k, counts in info["input_undefined"].items()}
    return *matrices, variables[:2] + labels, info
