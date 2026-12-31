"""Check a single raw LSST view against the UEA archive split."""


def validate(spec):
    """Reject settings this fit cannot honour before planning any work."""
    required = dict(model='random_forest', view='raw', split='archive',
                    preprocessing='identity')
    for name, expected in required.items():
        if spec.get(name) != expected:
            raise ValueError(f'LSST requires {name}={expected!r}')
    if spec.get('metric', 'accuracy') != 'accuracy' or spec.get('lower_is_better', False) is not False:
        raise ValueError('LSST maximises accuracy')
    if 'fold' in spec:
        raise ValueError('The LSST archive uses a single fixed training and test split')
    settings = spec.get('configuration')
    if not isinstance(settings, dict) or settings.keys() != {'n_estimators', 'random_state'}:
        raise ValueError('Supply n_estimators and random_state for the LSST random forest')
    trees, seed = settings['n_estimators'], settings['random_state']
    if type(trees) is not int or trees <= 0:
        raise ValueError('Expected a positive integer for n_estimators')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Expected a 32-bit unsigned integer for random_state')


def archive():
    """Recover archive membership after checking KIRBy sample and feature order."""
    import numpy as np
    from kirby.datasets import per_series

    data = per_series.load_lsst()
    view, labels = data['reps']['raw'], data['labels']
    with np.load(per_series._root() / 'lsst' / 'lsst.npz', allow_pickle=False) as source:
        train = source['is_train']
        flux = source['X'].astype(np.float32).transpose(0, 2, 1)
        classes, codes = np.unique(source['y'].astype(int), return_inverse=True)
    if train.dtype != np.bool_ or not np.array_equal(train, np.arange(4925) < 2459):
        raise ValueError('Expected the original 2,459 LSST training and 2,466 test samples')
    if (view.shape != (4925, 36, 6) or not np.isfinite(view).all()
            or not np.array_equal(view, flux)):
        raise ValueError('LSST raw flux differs from the archive in shape, order or values')
    if (len(classes) != 14 or data['class_names'] != classes.astype(str).tolist()
            or not np.array_equal(labels, codes) or len(np.unique(labels[train])) != 14):
        raise ValueError('LSST labels or training classes differ from the archive')
    return view, labels, train


def fit(spec):
    """Use time-major flattening and score only the archive test samples."""
    validate(spec)
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    view, labels, train = archive()
    features = view.reshape(len(labels), -1)
    model = RandomForestClassifier(n_jobs=1, **spec['configuration'])
    model.fit(features[train], labels[train])
    predicted = model.predict(features[~train])
    if predicted.shape != labels[~train].shape or not np.isin(predicted, model.classes_).all():
        raise ValueError('Expected one valid class per LSST test sample')
    return float(np.mean(predicted == labels[~train]))
