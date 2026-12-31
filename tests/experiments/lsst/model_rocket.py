"""Source comparisons that refit MiniRocket by class or by channel subset."""
from itertools import combinations
from time import perf_counter

import numpy as np


def candidates():
    for mode in ("all", "MSTS", "wrapper", "class-wise"):
        settings = dict(mode=mode, sktime="0.38.5", num_kernels=10000, max_dilations_per_kernel=32,
                        ridge_logspace=[-3, 3, 10], with_mean=False)
        item = dict(name="MiniRocket " + mode, family="rocket", kind="grid", settings=settings)
        if mode == "class-wise":
            yield dict(item, source="arXiv:2609.07493 Table 1 (adapted)",
                       settings=dict(settings, fusion="maximum sigmoid", seed_order="consecutive by class"))
        else:
            if mode != "all":
                item["min_features"] = 2
                settings.update(folds=10, stratified=True, shuffle=True, initial_size=2)
            yield dict(item, source="arXiv:2112.03705 Table 3 (adapted)", seed=1995)


def _estimator(settings, seed):
    import sktime
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if sktime.__version__ != settings["sktime"]:
        raise RuntimeError(f"LSST MiniRocket needs sktime {settings['sktime']}")
    return make_pipeline(MiniRocketMultivariate(
        num_kernels=settings["num_kernels"], max_dilations_per_kernel=settings["max_dilations_per_kernel"],
        n_jobs=1, random_state=seed), StandardScaler(with_mean=settings["with_mean"]),
        RidgeClassifierCV(alphas=np.logspace(*settings["ridge_logspace"])))


def _select(train, y, settings, seed):
    """Algorithms 1 and 2 use a common set of inner folds, without test inputs."""
    from sklearn.metrics import adjusted_mutual_info_score
    from sklearn.model_selection import StratifiedKFold

    width = train.shape[1]
    if width < settings["initial_size"]:
        raise ValueError("The MiniRocket forward selection needs at least two features")
    inner = list(StratifiedKFold(settings["folds"], shuffle=settings["shuffle"],
                               random_state=seed).split(train, y))

    def out_of_fold(subset):
        x = train[:, subset, :]
        predictions = np.empty_like(y)
        for lhs, rhs in inner:
            estimator = _estimator(settings, seed)
            estimator.fit(x[lhs], y[lhs])
            predictions[rhs] = estimator.predict(x[rhs])
        return predictions

    if settings["mode"] == "MSTS":
        predictions = [out_of_fold([j]) for j in range(width)]
        target = [adjusted_mutual_info_score(y, p) for p in predictions]
        redundancy = {(j, k): adjusted_mutual_info_score(predictions[j], predictions[k])
                      for j, k in combinations(range(width), 2)}

        def score(subset):
            denominator = len(subset) + 2 * sum(redundancy[pair] for pair in combinations(subset, 2))
            if denominator <= 0:
                raise ValueError("MSTS is undefined for a nonpositive adjusted correlation sum")
            return sum(target[j] for j in subset) / np.sqrt(denominator)
    else:
        def score(subset):
            return np.mean(out_of_fold(subset) == y)

    best, value = (), -np.inf
    options = combinations(range(width), settings["initial_size"])
    while len(best) < width:
        choice, quality = max(((subset, score(subset)) for subset in options), key=lambda it: it[1])
        if quality <= value:
            break
        best, value = choice, quality
        options = (tuple(sorted((*best, j))) for j in range(width) if j not in best)
    return list(best), float(value)


def predict(candidate, train, y, test, seed):
    settings = candidate["settings"]
    start = perf_counter()
    classes = np.unique(y)
    info = dict(class_order=classes.tolist())
    if settings["mode"] == "class-wise":
        from scipy.special import expit

        classifiers = [_estimator(settings, (seed + i) % (2 ** 32)).fit(train, y == label)
                       for i, label in enumerate(classes)]
        fitted = perf_counter()
        values = np.stack([clf.decision_function(test) for clf in classifiers], axis=1)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite MiniRocket class scores")
        predicted = classes[expit(values).argmax(axis=1)]
    else:
        selected = list(range(train.shape[1]))
        if settings["mode"] != "all":
            selected, info["training_score"] = _select(train, y, settings, seed)
        info["selected_features"] = selected
        classifier = _estimator(settings, seed).fit(train[:, selected, :], y)
        fitted = perf_counter()
        predicted = classifier.predict(test[:, selected, :])
    info.update(fit_seconds=fitted - start, predict_seconds=perf_counter() - fitted)
    return predicted, info
