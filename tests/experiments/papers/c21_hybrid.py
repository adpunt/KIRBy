"""Offer features to one C21 hybrid without selecting the starting features again."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

from experiments.papers import augmentation


def _checksum(value):
    from experiments._shared import convert_numpy

    return sha256(json.dumps(convert_numpy(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _widths(views):
    return {name: int(matrix.shape[1]) for name, matrix in views.items()}


def _starting_features(info, views, train, test, before, heldout):
    from kirby.hybrid import apply_feature_selection

    parts = {name: block for name, block in info.items()
             if isinstance(block, dict) and 'selected_indices' in block}
    if not parts or info.get('augmentation_info') or not set(parts) <= set(views):
        raise ValueError('C21 needs the original hybrid and its selected features')
    selected = []
    for name, block in parts.items():
        indices = np.asarray(block['selected_indices'])
        if indices.size:
            if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or np.min(indices) < 0
                    or np.max(indices) >= views[name].shape[1] or np.unique(indices).size != indices.size):
                raise ValueError(f'Check the original C21 features from {name}')
            selected.append([name, indices.tolist()])
    for indices, actual in ((train, before), (test, heldout)):
        rebuilt = apply_feature_selection({name: views[name][indices] for name in parts},
                                          parts, base_only=True)
        if not np.array_equal(rebuilt, actual):
            raise ValueError('C21 starting features differ from the unaugmented hybrid')
    return selected


def top_features(donors, limits, train, labels, groups, classification):
    """Restrict the offer from each other view before the 'all' rule is applied."""
    from kirby.hybrid import internal_holdout_split, _select_augmentation_features

    fit, _ = internal_holdout_split(len(train), labels, groups)
    result = dict(donors)
    for name, limit in limits.items():
        arr = donors[name]
        if arr.shape[1] > limit:
            _, indices, _ = _select_augmentation_features(
                arr[train[fit]], labels[fit], limit, classification)
            result[name] = arr[:, indices]
    return result


def _other_features(views, selected, train, labels, spec, classification, *, resume=None):
    """Exclude original features before ranking the eligible features within each donor."""
    from kirby.hybrid import _select_augmentation_features

    # The checkpoint already checks the complete views, groups, folds, models
    # and settings. The fit split and original features can vary within a run.
    if resume is not None:
        import sklearn
        from experiments.papers.search_inputs import digest

        request = _checksum(['c21_rf_ranking_v1', sklearn.__version__, np.__version__,
                             digest(train), digest(labels), selected, classification,
                             spec['top_n'], spec['hybrid_donors']])
    others = {}
    for name, available in augmentation.remaining_features(_widths(views), selected,
                                                           spec['hybrid_donors']).items():
        indices = None
        if resume is not None:
            key = dict(ranking=name, request=request)
            indices = resume.restore(**key)
        fresh = indices is None
        if fresh:
            positions = np.asarray(available, dtype=int)
            _, choice, _ = _select_augmentation_features(
                views[name][np.ix_(train, positions)], labels, spec['top_n'], classification)
            indices = positions[choice].tolist()
        if (not isinstance(indices, list) or len(indices) != min(len(available), spec['top_n'])
                or any(type(i) is not int for i in indices)
                or len(set(indices)) != len(indices) or not set(indices).issubset(available)):
            raise ValueError(f'Check the C21 feature ranking for {name}')
        if fresh and resume is not None:
            resume.save(indices, **key)
        others[name] = indices
    return others


def _admit(method, spec, bp, starting, donors, labels, groups, fit, valid, factory, metric):
    """Use KIRBy's admission rule on the same internal split as the original hybrid."""
    from kirby import hybrid

    classification = bp.task_type == 'classification'
    if method == 'all':
        chosen = {}
        for name, values in donors.items():
            _, which, _ = hybrid._select_augmentation_features(
                values[fit], labels[fit], spec['augmentation_budget'], classification)
            chosen[name] = dict(selected_indices=which, n_features=len(which))
        return chosen, []
    options = dict(
        X_base_train=starting[fit], X_base_val=starting[valid],
        augmentations_train={k: v[fit] for k, v in donors.items()},
        augmentations_val={k: v[valid] for k, v in donors.items()},
        y_train=labels[fit], y_val=labels[valid], model=factory(), metric_fn=metric,
        lower_is_better=bp.lower_is_better, candidate_ranking=spec['candidate_ranking'],
        max_candidates=spec['max_candidates'], is_clf=classification,
        margin=float(bp.augmentation_margin or 0.), fraction=bp.augmentation_fraction,
        groups_train=None if groups is None else groups[fit],
        groups_val=None if groups is None else groups[valid])
    if method == 'capped':
        # Retained positions refer to the ordered starting features across all views.
        width = starting.shape[1]
        positions = {'original': dict(selected_indices=np.arange(width), n_features=width)}
        result = hybrid.augment_capped(base_feature_info=positions, total_budget=bp.budget, **options)
        removed = np.setdiff1d(np.arange(width), positions['original']['selected_indices']).tolist()
        if len(removed) != result['phase_b_replaced']:
            raise ValueError('Inconsistent C21 hybrid replacements')
    elif method == 'uncapped':
        result = hybrid.augment_uncapped(**options)
        removed = []
    else:
        raise ValueError(f'Unknown C21 admission method {method}')
    return result['augmentation_info'], removed


def _score(before, heldout, labels, y_test, factory, metric, seeds, fit_seeds):
    from kirby.scaling import FeatureScaler

    scaler = FeatureScaler()
    score, _ = fit_seeds(scaler.fit_transform(before), labels, scaler.transform(heldout),
                         y_test, factory, metric, seeds)
    if not np.isfinite(score):
        raise ValueError('C21 needs a finite prediction score')
    return float(score)


def _with_donors(chosen, removed, donors, before, heldout, base_score, score):
    from experiments._shared import decoy_counts
    from kirby.hybrid import apply_augmentation_selection

    selected = {k: np.asarray(block['selected_indices']).tolist() for k, block in chosen.items()}
    added = sum(len(v) for v in selected.values())
    if not added:
        if removed:
            raise ValueError('C21 removed starting features without adding a donor feature')
        value = base_score
    else:
        extra = apply_augmentation_selection(donors, chosen)
        if extra.shape != (len(before) + len(heldout), added):
            raise ValueError('C21 donor features do not match the recorded selection')
        base = np.delete(before, removed, axis=1)
        other = np.delete(heldout, removed, axis=1)
        value = score(np.hstack((base, extra[:len(before)])),
                      np.hstack((other, extra[len(before):])))
    return dict(heldout_score=value, added_indices=selected, added_order=list(selected),
                removed_positions=removed,
                width_built=before.shape[1] - len(removed) + added, n_added=added,
                decoys=decoy_counts(chosen), kept_augmentations=sorted(selected))


def _saved_scores(directory, task, data, config, spec, views, donors, folds, winners,
                  factories, metric, lower, recipes):
    """A restart may reuse scores only with matching folds, features and comparisons."""
    if directory is None:
        return None
    from experiments._checkpoint import Checkpoint, experiment_sidecar, run_identity
    from experiments.papers.search_inputs import digest
    from kirby.find_best_hybrid import _model_fingerprint

    models = [(name, _model_fingerprint(factory())) for name, factory in factories.items()]
    if any(code == 'unfingerprintable' for _, code in models):
        raise ValueError(f'Cannot verify C21 model settings for {task}')
    # Shared arrays need only one read even if several folds use them.
    seen = {}

    def arrays(values):
        result = []
        for key, matrix in values.items():
            if id(matrix) not in seen:
                seen[id(matrix)] = digest(matrix)
            result.append((key, seen[id(matrix)]))
        return result

    inputs = run_identity(
        'c21', task, config=config, version=augmentation.HYBRID_VERSION, settings=spec,
        labels=digest(data['labels']),
        groups=None if data.get('groups') is None else digest(data['groups']),
        folds=[(digest(tr), digest(va)) for tr, va in folds], models=models,
        views=[arrays(values) for values in views], donors=arrays(donors),
        metric=metric, lower=lower, task_type=data['task_type'], recipes=recipes,
        sources=None if winners is None else [
            [(name, entry['source_sha256'], entry['blueprint'].to_dict(), entry['score_mean'])
             for name, entry in fold.items()] for fold in winners])
    path = experiment_sidecar(directory, 'c21_single_rep_augmentation', task)
    return Checkpoint(path, inputs)


class FixedHybrid:
    """Reuse the original features for all donor comparisons, one outer fold at a time."""

    def __init__(self, directory, task, data, config, spec, views, donors, folds, winners,
                 factories, metric, lower, recipes, *, plant, fit_seeds):
        self.spec = spec
        self.engineered = donors
        self.plant = plant
        self.fit_seeds = fit_seeds
        self.scores = _saved_scores(directory, task, data, config, spec, views, donors,
                                    folds, winners, factories, metric, lower, recipes)
        self.results = defaultdict(list)

    def restore(self, **key):
        if self.scores is not None and self.scores.done(**key):
            entry = self.scores.get(**key)
            if entry['checksum'] != _checksum([key, entry['result']]):
                raise ValueError('A saved C21 comparison changed')
            return entry['result']

    def save(self, result, **key):
        if self.scores is not None:
            record = {'result': result, 'checksum': _checksum([key, result])}
            if not self.scores.put(record, **key):
                raise ValueError('Cannot save the C21 comparison for a restart')
        return result

    def compare(self, record, views, train, test, features, info, bp, model, factory, metric,
                labels, y_test, groups):
        from experiments._shared import ECHO_DONOR, NOISE_DONOR
        from kirby.hybrid import internal_holdout_split

        before, heldout = features
        spec = self.spec
        selected = _starting_features(info, views, train, test, before, heldout)
        fold = record['fold']
        fit, valid = internal_holdout_split(len(train), labels, groups)
        others = _other_features(views, selected, train[fit], labels[fit], spec,
                                 bp.task_type == 'classification',
                                 resume=self if self.scores is not None else None)
        record.update(starting_features=selected, view_widths=_widths(views), budget=int(bp.budget),
                      offered_from_views=others)
        from experiments.papers.search_inputs import digest
        from experiments._shared import convert_numpy
        record['feature_digest'] = [digest(before), digest(heldout)]
        identity = augmentation.original_id(model, convert_numpy(record))
        key = dict(original=identity)

        def score(x, x_test):
            return _score(x, x_test, labels, y_test, factory, metric,
                          spec['n_seeds'], self.fit_seeds)

        initial = self.restore(**key)
        if initial is None:
            initial = self.save(score(before, heldout), **key)
        record.update(original_id=identity, heldout_score=initial, width_built=int(before.shape[1]))
        order = np.concatenate((train, test))
        extra = {name: views[name][np.ix_(order, ix)] for name, ix in others.items()}
        engineered = {name: x[order] for name, x in self.engineered.items()}
        if set(views).intersection(engineered) or {NOISE_DONOR, ECHO_DONOR} & (views.keys() | engineered.keys()):
            raise ValueError('C21 needs distinct names for the views and donors')
        for source, family in augmentation.hybrid_sources(spec).items():
            offered = {}
            if source != augmentation.TOP_FEATURES:
                offered.update(engineered)
            if source != augmentation.ENGINEERED:
                offered.update(extra)
            # Only a genuine offer can be compared with accepting zero features.
            missing = source != augmentation.ENGINEERED and not extra
            donors = None
            if not missing:
                donors = self.plant(offered, np.vstack((before, heldout)),
                                    np.random.RandomState(2000 + fold), None,
                                    train_idx=np.arange(len(train)))
                if not {NOISE_DONOR, ECHO_DONOR} <= set(donors):
                    raise ValueError(f'Missing C21 hybrid decoy in fold {fold}')
            for method in spec['methods']:
                ref = dict(record)
                for name in ('starting_features', 'view_widths', 'offered_from_views'):
                    ref.pop(name)
                if missing:
                    ref.update(unavailable=augmentation.NO_OTHER, heldout_score=None,
                               width_built=None, donor_widths={})
                else:
                    ref.update(donor_widths=_widths(donors))
                    token = dict(original=identity, source=family, method=method)
                    result = self.restore(**token)
                    if result is None:
                        chosen, removed = _admit(method, spec, bp, before, donors, labels,
                                                groups, fit, valid, factory, metric)
                        result = _with_donors(chosen, removed, donors, before, heldout, initial, score)
                        self.save(result, **token)
                    ref.update(result)
                    ref['offer_digest'] = augmentation.offer_id(family, method, ref)
                self.results[(family, method)].append(ref)
        return initial

    def comparisons(self, original):
        """Return the same model, fold order and budget, keeping undefined folds explicit."""
        from experiments._shared import NOISE_DONOR, ECHO_DONOR

        for (family, method), folds in self.results.items():
            scores = [record['heldout_score'] for record in folds]
            widths = [record['width_built'] for record in folds]
            name = family + '__' + method
            ok = all(s is not None for s in scores)
            donors = set().union(*(record['donor_widths'] for record in folds))
            item = dict(
                original, condition_family=name, condition=original['condition'].replace('H0_hybrid', name),
                augmentation_strategy=method, per_fold=folds,
                aug_status='ok' if ok else 'unavailable', decoys_planted=bool(donors),
                aug_pool_reps=sorted(donors - {NOISE_DONOR, ECHO_DONOR}),
                hybrid_scores=scores, width_built_per_fold=widths,
                hybrid_mean=float(np.mean(scores)) if ok else None,
                hybrid_std=float(np.std(scores)) if ok and len(scores) > 1 else None,
                mean_dim=float(np.mean(widths)) if ok else None,
                candidate_ranking=self.spec.get('candidate_ranking'),
                aug_max_candidates=self.spec.get('max_candidates'),
                kept_augmentations=sorted(set().union(*(r.get('added_indices', {}) for r in folds))),
                decoy_noise_per_fold=[r.get('decoys', {}).get('noise') for r in folds],
                decoy_echo_per_fold=[r.get('decoys', {}).get('echo') for r in folds])
            yield item
        self.results.clear()
