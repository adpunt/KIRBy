"""Validate the predictions used for AUROC in the Papers experiments."""
import numpy as np


class AUROCError(ValueError):
    """A failed ranking cannot be replaced with class labels or accuracy."""


FIELD = 'auroc_predictions'
VERSION = 'binary_probabilities_v1'


def identity(metric):
    """Distinguish results computed with validated probabilities from earlier files."""
    return {FIELD: VERSION} if metric == 'auc' else {}


def search_key(namespace, metric):
    """Separate Papers AUROC scores, including the SQL records read before pruning."""
    return f'{namespace}__auc1' if namespace and metric == 'auc' else namespace


def checked_auc(score):
    """A missing or undefined AUROC cannot be used to allocate a feature budget."""
    if (isinstance(score, (bool, np.bool_))
            or not isinstance(score, (int, float, np.integer, np.floating))
            or not 0 <= score <= 1):
        raise AUROCError(f'Expected a finite AUROC between 0 and 1, received {score!r}')
    return float(score)


def baseline_complete(saved, folds, width):
    """Require the same fold scores, feature count and stored mean on both reads."""
    if not isinstance(saved, dict) or saved.get('dimension') != width:
        return False
    scores = saved.get('fold_scores')
    if not isinstance(scores, (list, tuple)) or len(scores) != folds or not scores:
        return False
    try:
        values = [checked_auc(v) for v in scores]
        return checked_auc(saved.get('score')) == round(float(np.mean(values)), 4)
    except AUROCError:
        return False


def allocation_complete(saved, views, *, partial=False, expected_metrics=None):
    """Only reuse scores for the identical set of views from a successful fit."""
    if not isinstance(saved, dict):
        return False
    defaults = saved.get('default_scores')
    metrics = saved.get('metric_scores')
    if not isinstance(defaults, dict) or not isinstance(metrics, dict):
        return False
    if expected_metrics is not None and metrics.keys() != set(expected_metrics):
        return False
    if 'auc' not in metrics or any(not isinstance(values, dict) or values.keys() != defaults.keys()
                                    for values in metrics.values()):
        return False
    scores = metrics['auc']
    if not (scores.keys() <= set(views) if partial else scores.keys() == set(views)):
        return False
    try:
        for score in scores.values():
            checked_auc(score)
    except AUROCError:
        return False
    return True


def _predict(model, method, X):
    try:
        scores = np.asarray(getattr(model, method)(X))
    except Exception as exc:
        raise AUROCError(f'{type(model).__name__}.{method} failed for AUROC. {exc}') from exc
    if scores.dtype.kind not in 'fiu' or not np.isfinite(scores).all():
        raise AUROCError(f'{type(model).__name__}.{method} returned invalid scores for AUROC')
    return scores


def binary_probabilities(model, X, *, classes=None):
    """Return both probabilities in the requested class order for every sample."""
    probabilities = _predict(model, 'predict_proba', X)
    if (probabilities.shape != (X.shape[0], 2) or np.any(probabilities < 0)
            or np.any(probabilities > 1) or not np.allclose(probabilities.sum(axis=1), 1)):
        raise AUROCError(f'{type(model).__name__} must return two probabilities per sample for AUROC')
    seen = getattr(model, 'kirby_classes_', None)
    if seen is None:
        seen = getattr(model, 'classes_', None)
    if classes is None and seen is None:
        return probabilities
    try:
        seen = np.asarray(classes if seen is None else seen)
        order = np.sort(seen) if classes is None else np.asarray(classes)
        if (seen.shape != (2,) or order.shape != (2,) or seen[0] == seen[1]
                or not np.array_equal(np.sort(order), np.sort(seen))):
            raise ValueError('expected two matching classes')
    except (ValueError, TypeError, IndexError) as exc:
        raise AUROCError(f'{type(model).__name__} has inconsistent classes for AUROC. {exc}') from exc
    return probabilities if seen[0] == order[0] else probabilities[:, ::-1]


def binary_scores(model, X, *, allow_margin=False):
    """Internal evaluators without probability support may supply a binary decision score."""
    if allow_margin and not hasattr(model, 'predict_proba'):
        scores = _predict(model, 'decision_function', X)
        if scores.shape != (X.shape[0],):
            raise AUROCError(f'{type(model).__name__} must return one decision score per sample for AUROC')
        classes = getattr(model, 'classes_', None)
        if classes is not None:
            classes = np.asarray(classes)
            if classes.shape != (2,) or classes[0] == classes[1]:
                raise AUROCError(f'{type(model).__name__} has inconsistent classes for AUROC')
            if classes[1] < classes[0]:
                return -scores
        return scores
    return binary_probabilities(model, X)[:, 1]
