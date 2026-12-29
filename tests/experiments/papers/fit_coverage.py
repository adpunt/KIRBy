"""Check hERG IC50 fits before reusing a Paper 2 fold or its final scores."""
import math
import os


def checkpoint_fields(dataset, models, factories, training_size):
    """Identify the available models independently of the requested models."""
    if dataset != 'herg_ic50' or not os.environ.get('KIRBY_PAPERS_RUN'):
        return {}
    if not models or set(factories) != set(models):
        raise ValueError(f'{dataset} needs {models} at {training_size} training samples, '
                         f'got {list(factories)}')
    return dict(model_training_size=training_size, fitted_models=list(factories))


def saved_fold(checkpoint, key, index, n_train, fields, budgets=None):
    if not checkpoint.done(fold=index):
        return None
    if not fields:
        return checkpoint.get(fold=index)
    try:
        record = checkpoint.get(fold=index)
        validate_fold(key, record, fields['fitted_models'], budgets)
        if record['fold'] != index or record['n_train'] != n_train:
            raise ValueError('different fold or training sample count')
        return record
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        print(f'  {key} fold {index}: repeating incomplete fits ({exc})')
        return None


def _finite(score):
    return type(score) in (int, float) and math.isfinite(score)


def _scored(items):
    return bool(items) and all(not row.get('error') and _finite(row.get('heldout_score'))
                               for row in items)


def _c02(record, models):
    selected = record['standard_selection']
    pca = record['pca']
    if set(selected) != models:
        return False
    for model, block in selected.items():
        if not _scored(block['base']) or not _scored(block['hybrids']):
            return False
        budget = block['hybrids'][0]['budget']
        if budget not in pca and str(budget) not in pca:
            return False
    if 'c33_training_scores' in record:
        from experiments._shared import FULL_BUDGETS
        expected = {b: models for b in FULL_BUDGETS}
        for name, block in selected.items():
            winner = block['hybrids'][0]['budget']
            if winner not in FULL_BUDGETS:
                expected.setdefault(winner, set()).add(name)
        return (sorted(map(int, pca)) == sorted(expected)
                and all(set(scores) == expected[int(b)] and _scored(scores.values())
                        for b, scores in pca.items()))
    return all(set(rows) == models and _scored(rows.values()) for rows in pca.values())


def _measured(rows):
    # c09 can read the train and validation comparison from c06. In that case
    # these rows contain the chosen views and feature measurements only.
    return bool(rows) and all(
        not row.get('error') and not row.get('fit_error') and row['n_features'] > 0
        and _finite(row['training_rows_score'])
        and (('train_score' not in row and 'val_score' not in row)
             or (_finite(row['train_score']) and _finite(row['val_score'])))
        for row in rows)


def _c09(record, models):
    return (set(record['base']) == models and all(_measured(rows) for rows in record['base'].values())
            and bool(record['by_budget']) and all(
                set(b['models']) == models and all(_measured(group['hybrids'])
                                                   for group in b['models'].values())
                for b in record['by_budget']))


def _c18(record, models):
    if set(record['models']) != models:
        return False
    budgets = None
    for block in record['models'].values():
        if not _scored(block['base']) or not block['per_budget']:
            return False
        found = set(map(str, block['per_budget']))
        if budgets is not None and budgets != found:
            return False
        budgets = found
        for budget in block['per_budget'].values():
            arms = budget['arms']
            if budget.get('error') or not arms or any(a.get('error') for a in arms.values()):
                return False
            if 'natural' in arms:
                if not _scored([a for k, a in arms.items() if k.startswith('natural')]):
                    return False
            # A budget without a hybrid still has the hand-built comparisons.
            # The uniform arm matched to that hybrid cannot have a score.
            elif not (budget.get('hybrid_shortfall') and budget.get('importance_method_source') == 'fallback'
                      and any(_finite(a.get('heldout_score')) for a in arms.values())):
                return False
    return True


def _c22(record, models):
    if set(record['models']) != models:
        return False
    for block in record['models'].values():
        if not _scored(block['base']) or not _scored(block['hybrids']):
            return False
        for hybrid in block['hybrids']:
            drops = hybrid.get('perm_drop_by_rep')
            # Shares can be undefined when no shuffling drop is positive.
            if hybrid.get('perm_error') or not drops or not all(map(_finite, drops.values())):
                return False
    return True


def validate_fold(key, fold, models, budgets=None):
    """Require both models on each fold, allowing a single distinct hybrid."""
    checks = {'c02': _c02, 'c09': _c09, 'c18': _c18, 'c22': _c22}
    try:
        if (not models or type(fold['fold']) is not int or fold['fold'] < 0
                or type(fold['n_train']) is not int or fold['n_train'] < 1
                or any(fold.get(k) for k in ('error', 'error_search', 'search_failed',
                                            'search_failed_models', 'search_failures'))
                or not checks[key](fold, set(models))):
            raise ValueError(f"Incomplete {key} fold {fold['fold']} for {models}")
        if budgets is not None:
            if key == 'c02':
                found = [int(b) for b in fold['pca']]
                if 'c33_training_scores' in fold:
                    found = [b for b in found if b in budgets]
            elif key == 'c09':
                found = [b['budget'] for b in fold['by_budget']]
            elif key == 'c18':
                # _c18 already compared each model's full list with the first.
                found = [int(b) for b in fold['models'][models[0]]['per_budget']]
            else:
                raise ValueError(f'Unexpected budget list for {key}')
            if not budgets or sorted(found) != sorted(budgets):
                raise ValueError(f"Incomplete {key} budgets for fold {fold['fold']}")
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete {key} fold for {models} ({exc})') from exc


def _c08(fits, model, fold, data):
    """Each model keeps its own features. A smaller budget may be unavailable."""
    from experiments.complexity.c08_calibration import PAPER2_CONDITIONS, _underfit_for
    from experiments.papers import paper2_views

    width = sum(paper2_views.widths(fold, data['_rep_dims']['per_rep']).values())
    if not fits['base'] or not fits['hybrids']:
        return False
    for field, conditions in (('base', ('single',)),
                              ('hybrids', PAPER2_CONDITIONS)):
        for row in fits[field]:
            if set(row['conditions']) != set(conditions):
                return False
            for condition in conditions:
                fit = row['conditions'][condition]
                if condition == 'underfit' and fit.get('skipped_reason'):
                    budget, reason = _underfit_for(row['budget'], width, data['budget_list'])
                    if budget is not None or fit != dict(heldout=None, skipped_reason=reason):
                        return False
                    continue
                if (fit.get('error') or fit.get('skipped_reason')
                        or not _finite((fit.get('heldout') or {}).get('val_score'))):
                    return False
                if field == 'hybrids' and fit.get('fitted_model') != model:
                    return False
    return True


def _c17(fits, model, budgets):
    """c17 always writes two entries, even when only one hybrid is distinct."""
    if not budgets or set(fits['budgets']) != set(map(str, budgets)):
        return False
    for b in budgets:
        result = fits['budgets'][str(b)]
        pair = result['hybrids']
        if (result.get('search_failed') or [h.get('arm') for h in pair] != ['hybrid', 'hybrid__general2']
                or not _scored(pair[:1])):
            return False
        shortfall = (f'the per-fold search gave {model} 1 hybrid(s) with distinct '
                     f'features at budget {b}')
        if pair[1] != {'arm': 'hybrid__general2', 'error': shortfall} and not _scored(pair[1:]):
            return False
    return True


def _c19(fits):
    # hERG IC50 is regression. Both the SVM and DNN accept sample weights.
    from experiments.papers.training_weights_results import undefined_pruning

    conditions = ('unweighted', 'feature_weighted', 'sample_weighted', 'combined', 'importance_pruned')
    slots = fits['slots']
    if not {'base1', 'hybrid'}.issubset(slots):
        return False
    for slot in slots.values():
        if slot.get('error'):
            return False
        for name in conditions:
            fit = slot['conditions'][name]
            if undefined_pruning(name, fit):
                continue
            if (fit.get('error') or fit.get('sample_weight_rejected') or fit.get('not_run')
                    or not _finite(fit.get('heldout'))):
                return False
    return True


def validate_summary(data, key):
    """Check saved hERG IC50 fits, including runs made before the size correction."""
    if key not in ('c01', 'c02', 'c08', 'c09', 'c17', 'c18', 'c19', 'c22'):
        return
    from experiments.decided_grid import decided_models
    from kirby.find_best_hybrid import DEFAULT_MODELS

    models = [m for m in decided_models('herg_ic50', 'general') if m != 'knn']
    if (not models or data.get('error') or data.get('skipped') or data.get('result_status') == 'skipped'
            or data.get('has_computed_results') is False):
        raise ValueError(f'Missing {key} scores for hERG IC50')
    limits = [DEFAULT_MODELS[m].get('_max_samples') for m in models]

    def check_sizes(records):
        sizes = [r['n_train'] for r in records]
        if (not sizes or any(type(n) is not int or n < 1 for n in sizes)
                or any(max(sizes) > limit for limit in limits if limit is not None)):
            raise ValueError(f'Invalid {key} training sample counts for hERG IC50')
        return max(sizes)

    if key == 'c01':
        from experiments.complexity.complexity_helpers import DATASET_REPS

        # Only the worker registers herg_ic50. It copies the Ki view names
        # while fitting the models on the IC50 labels.
        views = DATASET_REPS['herg_ki']['general']
        info = data['_meta']
        if (sorted(info['models_fitted']) != sorted(models) or info.get('models_skipped')
                or info.get('representations_missing') or not info['representations']
                or sorted(info['representations']) != sorted(views)):
            raise ValueError('Incomplete c01 models for hERG IC50')
        for name in info['representations']:
            for model in models:
                scores = data[name]['baselines'][model]['per_fold']
                check_sizes(scores)
                if not all(_finite(f.get('held_out_score')) for f in scores):
                    raise ValueError(f'Incomplete c01 held-out scores for {model}, {name}')
        return
    records = data['per_fold']
    size = check_sizes(records)
    if (sorted(data['models']) != sorted(models) or data.get('models_dropped')
            or data.get('models_without_factory') or data.get('models_skipped_size_guard')):
        raise ValueError(f'Incomplete {key} models for hERG IC50')
    if key in ('c02', 'c09', 'c18', 'c22'):
        if (sorted(data.get('fitted_models', [])) != sorted(models)
                or type(data.get('model_training_size')) is not int or data['model_training_size'] != size):
            raise ValueError(f'Incomplete {key} training counts or models for hERG IC50')
        budgets = None if key == 'c22' else data['budgets']
        for record in records:
            validate_fold(key, record, models, budgets)
        return
    for record in records:
        if (set(record['models']) != set(models) or record.get('model_errors')
                or record.get('error') or record.get('search_failures')):
            raise ValueError(f'Incomplete {key} fits for hERG IC50')
        for model, fits in record['models'].items():
            if (not fits or (key == 'c08' and not _c08(fits, model, record, data))
                    or (key == 'c17' and not _c17(fits, model, data['budgets']))
                    or (key == 'c19' and not _c19(fits))):
                raise ValueError(f'Incomplete {key} fit for {model}')
