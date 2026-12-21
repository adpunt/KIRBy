"""Check every setting of the chosen detector and cleanup in the hybrid comparison."""


_DETECTOR = 'outlier_detection_methods'
_CLEANUP = 'label_handling_methods'
_FOLDS = 'recovery_inner_folds'
_KEY = ('outlier_detection_method', 'label_handling_method', 'label_handling_setting',
        'neighbour_setting')
_ARMS = {'damaged', 'cleaned', 'cliff_put_back'}


def _selection(stored):
    if not isinstance(stored, dict):
        raise ValueError('Expected recovery settings')
    for name in (_DETECTOR, _CLEANUP):
        value = stored.get(name)
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Expected one name for {name}')
    if type(stored.get(_FOLDS)) is not int or stored[_FOLDS] < 2:
        raise ValueError(f'{_FOLDS} must be an integer of at least 2 for GroupKFold')

    from experiments.cliffs import cliff_aware_cleanup as cleanup, settings

    detector, = settings.methods_for(_DETECTOR, cleanup.known_detectors(False), stored)
    method, = settings.methods_for(_CLEANUP, cleanup.known_cleanups(False), stored)
    n44 = cleanup.n44
    flag = detector in cleanup.FLAG_DETECTORS
    spec = n44.CLEANUPS[method]
    # The comparison passes a candidate distance matrix and no measurement counts.
    if method == 'prox_smooth':
        raise ValueError('prox_smooth requires forest proximity outside the candidate hybrids')
    if method == 'invvar_weight':
        raise ValueError('invvar_weight requires measurement counts unavailable in this comparison')
    if spec['reads'] != 'none' and (not n44._pairs_with(method, detector, flag)
                                   or (flag and spec['neighbours'])):
        raise ValueError(f'The comparison cannot pair {detector} with {method}')
    return detector, method


def validate_settings(stored):
    """Reject an unset choice or a pair that cleaned_sets cannot produce."""
    _selection(stored)


def expected_keys(stored, coefficient, model, *, models=None):
    """Return the four labels written by cliff_aware_cleanup.cleaned_sets.

    The comparison supplies every neighbour count and scheme for one candidate
    coefficient. The two-learner detector also records the other factory's name.
    """
    detector, method = _selection(stored)
    from experiments.cliffs import cliff_aware_cleanup as cleanup

    if not isinstance(coefficient, str) or not coefficient:
        raise ValueError('Missing recovery coefficient')
    n44, n07 = cleanup.n44, cleanup.n07
    spec = n44.CLEANUPS[method]
    labels = [label for label, _ in n44.cleanup_settings(method)]
    names = [detector]
    if spec['reads'] == 'none':
        names = ['none']
    elif detector == n44.TWO_LEARNER_DETECTOR:
        other = next((m for m in models or () if m != model), None)
        if not other or model not in models:
            raise ValueError(f'{detector} needs the ordered downstream models for {model}')
        names = [f'{detector}@other={other}|share_kept={float(share):g}'
                 for share in n44.n32.ITLM_ALPHAS]
        if spec['reads'] == 'flag' and spec['axis'] == 'flag_share':
            labels = ['flags=detector']

    if spec['neighbours']:
        keys = {(name, method, f'k={k}|scheme={scheme}|{label}', coefficient)
                for name in names for k in n07.sweep_ks()
                for scheme in n44.ss.SWEPT_NEIGHBOUR_SCHEMES for label in labels}
    else:
        # The detector alone does not read the neighbour weighting scheme.
        neighbours = [n07.NO_NEIGHBOURS]
        if spec['reads'] != 'none' and detector in n44.NEIGHBOUR_DETECTORS:
            neighbours = [f'{coefficient}|k={k}' for k in n07.sweep_ks()]
        keys = {(name, method, label, nb) for name in names for nb in neighbours for label in labels}
    if not keys:
        raise ValueError(f'No recovery settings for {detector} and {method}')
    return keys


def check_scores(score, stored, models):
    """Check one injected row before reuse and after writing the complete comparison."""
    from experiments.cliffs.hybrid_metric_scores import recovery_percent
    from experiments.dataset_policy import DATASET_REGISTRY_DATA
    from experiments.papers.paper3_results import _recovery

    validate_settings(stored)
    expected = {k: stored[k] for k in (_DETECTOR, _CLEANUP, _FOLDS)}
    try:
        if (not models or len(set(models)) != len(models)
                or not isinstance(score.get('recovery_percent'), list)):
            raise ValueError('Missing recovery scores or invalid models')
        metric = DATASET_REGISTRY_DATA[score['dataset']].metric
        if score.get('label_metric', metric) != metric:
            raise ValueError(f'Expected recovery metric {metric}')
        by_model = {model: expected_keys(stored, score['coefficient'], model, models=models)
                    for model in models}
        entries = score['recovery_percent']
        if len(entries) != stored[_FOLDS] * sum(map(len, by_model.values())):
            raise ValueError('Incomplete or repeated recovery measurements')
        # Uniqueness and the exact count make per-entry membership sufficient.
        _recovery(score, expected, models)
        baselines = {}
        for entry in entries:
            model, fold = entry['model'], entry['inner_fold']
            key = tuple(entry[k] for k in _KEY)
            if type(fold) is not int or key not in by_model[model]:
                raise ValueError(f'Unexpected recovery setting for {model} inner fold {fold} | {key}')
            scores, percentages = entry['scores'], entry['recovery_percent']
            if (entry['metric'] != metric or set(scores) != _ARMS or set(percentages) != _ARMS
                    or (metric == 'rmse' and min(entry['clean'], *scores.values()) < 0)):
                raise ValueError(f'Invalid recovery scores for {metric}')
            base = entry['clean'], scores['damaged']
            if baselines.setdefault((model, fold), base) != base:
                raise ValueError(f'Inconsistent clean or damaged score for {model} inner fold {fold}')
            for arm, value in scores.items():
                if percentages[arm] != recovery_percent(*base, value):
                    raise ValueError(f'Wrong recovery percentage for {model} inner fold {fold} | {arm}')
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Invalid recovery measurement | {exc}') from exc
