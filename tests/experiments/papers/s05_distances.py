"""Additional Paper 3 kNN distances for the features chosen on this fold."""
import numpy as np


# F18 uses the dot products in simeval for Tanimoto and Dice. Its Soergel
# distance equals min/max Tanimoto on counts and ordinary Tanimoto on bits.
FORMULAS = {
    'tanimoto': 'simeval.dist_tanimoto (dot product)',
    'dice': 'simeval.dist_dice (dot product)',
    'soergel': 'simeval.dist_soergel (absolute differences over maxima)',
}
EXTRA = {'binary': ('tanimoto', 'dice'), 'count': tuple(FORMULAS), 'continuous': ()}


def feature_kind(training):
    """Examine every raw training value before scaling or importance weighting."""
    x = np.asarray(training)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError('S05 needs finite training features')
    if np.all((x == 0) | (x == 1)):
        return 'binary'
    if np.all(x >= 0) and np.all(x == np.floor(x)):
        return 'count'
    return 'continuous'


def definitions(kind):
    return {name: FORMULAS[name] for name in EXTRA[kind]}


def distance(query, training, metric):
    """Compare separate rows, including identical pairs. knn_lists excludes self by index."""
    from experiments.similarity_metrics import simeval

    distances = simeval.COUNT_COEFFS[metric](query, training)
    if not np.isfinite(distances).all():
        raise ValueError(f'Nonfinite {metric} distances')
    # Floating point products for identical weighted rows can round above 1.
    return np.clip(distances, 0., 1., out=distances)
