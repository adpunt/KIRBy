"""Recover C17 estimates, feature rankings and the fits at each budget."""
from hashlib import sha256
import json
import math

import numpy as np

from experiments._checkpoint import Checkpoint, experiment_sidecar, run_identity
from experiments.papers import feature_selection_results as checks
from experiments.papers.search_inputs import digest


# Storage frequency only. Estimates are calculated in their original order.
ESTIMATES_PER_WRITE = 128


def _checksum(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class SelectionCheckpoint:
    def __init__(self, data, config, directory, task, *, folds, factories, grid, metric, lower,
                 budgets, widths, limits, version, seed, fold_views=None):
        from experiments.papers import paper2_views, training_views
        from kirby import _ranking
        from kirby.find_best_hybrid import _model_fingerprint

        name = 'c17_information_theoretic_decomposition'
        self.expected = dict(models=list(factories), widths=widths, metric=metric,
                             lower=bool(lower), mrmr_max_budget=limits[0],
                             mrmr_max_samples=limits[2], ranking_budgets=budgets)
        models = [(model, _model_fingerprint(factory())) for model, factory in factories.items()]
        if any(value == 'unfingerprintable' for _, value in models):
            raise ValueError(f'Cannot verify c17 model settings for {task}')
        identity = run_identity(
            name, task, data, config, version=version, storage=1, seed=seed,
            budgets=budgets, limits=limits, grid=grid, task_type=data['task_type'],
            metric=metric, lower=bool(lower), **_ranking.identity(metric),
            labels=digest(data['labels']),
            groups=digest(data['groups']) if data['groups'] is not None else None,
            folds=[(digest(tr), digest(va)) for tr, va in folds],
            models=models,
            views=[(key, digest(view)) for key, view in data['reps'].items()
                   if not fold_views or key not in training_views.RULES],
            augmentations=[(key, digest(view)) for key, view in (data.get('augmentations') or {}).items()])
        if fold_views:
            identity['training_views'] = [paper2_views.details(views) for views in fold_views]
        self.source = _checksum(identity)
        self.file = Checkpoint(experiment_sidecar(directory, name, task), identity)

    def read(self, **key):
        if self.file.done(**key):
            try:
                saved = self.file.get(**key)
                value = saved['value']
                if saved['checksum'] == _checksum([self.source, key, value]):
                    return value
            except (KeyError, TypeError, ValueError, IndexError, OverflowError):
                pass
            print(f'  c17 incomplete saved work. Recomputing {key}', flush=True)
        return None

    def save(self, value, **key):
        stored = dict(value=value, checksum=_checksum([self.source, key, value]))
        if not self.file.put(stored, **key):
            raise OSError(f'Cannot save c17 {key} to {self.file.path}')

    def estimates(self, fold, feature_ids, candidates, reference, calculate):
        """Use the same candidates, order and reference feature after a restart."""
        for first in range(0, len(candidates), ESTIMATES_PER_WRITE):
            indices = candidates[first:first + ESTIMATES_PER_WRITE]
            key = dict(kind='mi', fold=fold, reference=reference,
                       candidates=digest(np.asarray(feature_ids[indices], dtype=np.int64)))
            values = self.read(**key)
            if not (isinstance(values, list) and len(values) == len(indices)
                    and all(type(x) is float and math.isfinite(x) and x >= 0 for x in values)):
                values = [float(calculate(i)) for i in indices]
                if not all(math.isfinite(x) and x >= 0 for x in values):
                    raise ValueError(f'Invalid c17 mutual information on fold {fold}')
                self.save(values, **key)
            yield from zip(indices, values)

    def save_budget(self, fold, budget):
        """Store one budget only. Validate every model and method first."""
        from experiments._shared import convert_numpy

        b = str(budget)
        record = dict(fold, models={
            name: dict(model, budgets={b: model['budgets'][b]})
            for name, model in fold['models'].items()})
        record['methods_unavailable'] = {k: v for k, v in fold['methods_unavailable'].items() if k == b}
        record = convert_numpy(record)
        checks.validate_fold(record, fold['fold'], budgets=[budget], **self.expected)
        self.save(record, kind='fits', fold=fold['fold'], budget=budget)

    def recover_budget(self, fold, budget, results):
        index = fold['fold']
        saved = self.read(kind='fits', fold=index, budget=budget)
        if saved is None:
            return False
        try:
            if any(saved.get(key) != fold.get(key)
                   for key in ('training_views', 'training_view_widths', 'training_view_sources')):
                return False
            if any(saved[key] != fold[key] for key in (
                    'n_train', 'n_val', 'cache_namespace', 'mrmr_ranking', 'mrmr_n_samples')):
                return False
            scores = checks.validate_fold(saved, index, budgets=[budget], **self.expected)[budget]
            for model, block in fold['models'].items():
                if block['base'] is not None and block['base'] != saved['models'][model]['base']:
                    return False
        except (KeyError, ValueError, TypeError, IndexError):
            return False
        fold['methods_unavailable'].update(saved['methods_unavailable'])
        for name, record in saved['models'].items():
            block = fold['models'][name]
            block['base'] = record['base']
            if 'base_shortfall' in record:
                block['base_shortfall'] = record['base_shortfall']
            block['budgets'].update(record['budgets'])
            for method, score in scores[name].items():
                results[budget][name][method].append(score)
        print(f'  c17 fold {index} resumed all models at {budget} features', flush=True)
        return True
