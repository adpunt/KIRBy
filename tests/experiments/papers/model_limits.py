"""Model size checks for fits on the training rows of a Papers fold."""
import math
import os


def training_size(dataset_name, folds, total):
    """Return the largest requested training set for hERG IC50 in Papers.

    A factory shared across folds must cover the largest fit. Repeated IC50
    measurements stay in their original folds. Other runs keep the size
    supplied by the caller.
    """
    if dataset_name != 'herg_ic50' or not os.environ.get('KIRBY_PAPERS_RUN'):
        return total
    counts = [len(train) for train, _ in folds] if folds is not None else []
    if not counts or min(counts) == 0:
        raise ValueError('hERG IC50 needs training rows in every requested fold')
    return max(counts)


def s08_fold_complete(record, models, general_budgets, distance_budgets):
    """Each decided model needs its top prediction at every budget.

    A second distinct hybrid need not exist. The distance search uses kNN only.
    """
    try:
        for model in models:
            for budget in general_budgets:
                predictions = record['prediction'][model][str(budget)]['hybrids']
                if [p['rank'] for p in predictions] not in ([1], [1, 2]):
                    return False
                for prediction in predictions:
                    score = prediction.get('held_out_score')
                    if prediction.get('failed') or isinstance(score, bool) or not math.isfinite(score):
                        return False
        return all(record['distance_family'][str(b)]['neighbour'] for b in distance_budgets)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return False


_CLIFF_SCORES = ('cliff_aware_cleanup', 'error_by_cliff_status')


def _cliff_models(key, records, models):
    from experiments.noise.noise_identity import unavailable_input

    error_scores = key == 'error_by_cliff_status'
    for record in records:
        fits = set(record['fits' if error_scores else 'model_inputs_fitted'])
        failures = record['fits_that_failed']
        for model in models:
            for space in ('base_1', 'hybrid', 'hybrid__general2'):
                name = f'{model}|{space}'
                if name not in fits:
                    if space == 'hybrid__general2' and unavailable_input(space, failures.get(name)):
                        continue
                    raise ValueError(f"{key} fold {record['fold']} lacks {name}")
                if name in failures:
                    raise ValueError(f"{key} fold {record['fold']} failed to fit {name}")


def _similarity_models(scores, key, records, models):
    if key == 's08':
        from experiments._shared import DISTANCE_BUDGETS, FULL_BUDGETS
        budgets = sorted(set(FULL_BUDGETS).union(DISTANCE_BUDGETS))
        if (scores['general_budgets'] != budgets or scores['distance_budgets'] != budgets
                or not all(s08_fold_complete(r, models, budgets, budgets) for r in records)):
            raise ValueError('Incomplete s08 prediction or distance comparison')
    if key == 's10' and (scores['qrasar_models_missing'] or sorted(scores['qrasar_models']) != models):
        raise ValueError('Incomplete s10 q-RASAR models')
    if key in ('s05', 's10'):
        for record in records:
            for model in models:
                selected = (record['models'].get(model) or {}).get('hybrids', [])
                if not selected:
                    raise ValueError(f"{key} fold {record['fold']} lacks a hybrid for {model}")
                for rank in range(1, min(len(selected), 2) + 1):
                    fit = record['arms'].get(f'general_{model}_{rank}')
                    if not fit or fit.get('failed') or fit.get('error'):
                        raise ValueError(f"{key} fold {record['fold']} lacks hybrid {rank} for {model}")


def validate_model_sizes(data, dataset, key, folds):
    """Never reuse an IC50 comparison made with the full measurement count.

    The ledger and the individual experiment's resume check call the same
    function. Neither needs to reload measurements or recreate any folds.
    """
    if dataset != 'herg_ic50' or key not in ('s03', 's05', 's08', 's10', *_CLIFF_SCORES):
        return
    from experiments.decided_grid import decided_models
    from kirby.find_best_hybrid import DEFAULT_MODELS

    models = sorted(m for m in decided_models(dataset, 'general') if m != 'knn')
    try:
        if key in _CLIFF_SCORES:
            scores = data['meta']
            records = scores['per_fold']
            size_key = 'model_training_size'
        elif key in ('s03', 's08'):
            scores = data
            records = scores['folds']
            size_key = 'n_train_rows' if key == 's03' else 'n_train'
        else:
            scores = data['results'] if key == 's10' else data
            records = list(scores['per_fold'].values())
            size_key = 'n_train'
        sizes = [r[size_key] for r in records]
        if (not sizes or any(type(n) is not int or n <= 0 for n in sizes)
                or type(data.get('model_training_size')) is not int
                or max(sizes) != data['model_training_size']
                or sorted(set(r['fold'] for r in records)) != list(folds)
                or sorted(scores['models']) != models):
            raise ValueError(f'Incomplete {key} training sample counts or models for {dataset}')
        for model in models:
            limit = DEFAULT_MODELS[model].get('_max_samples')
            if limit is not None and max(sizes) > limit:
                raise ValueError(f'{key} {model} exceeds {limit} training samples')
        if key in _CLIFF_SCORES:
            _cliff_models(key, records, models)
        else:
            _similarity_models(scores, key, records, models)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f'Incomplete {key} model records for {dataset} ({exc})') from exc
