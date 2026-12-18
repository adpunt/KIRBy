"""Coverage of the c06 model settings on each requested outer fold."""
import math


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_variant(record, model, budgets, lower):
    """A genuinely undefined score requires evidence of the attempted budget."""
    try:
        values = record['per_budget']
        unavailable = record.get('unscored_budgets', {})
        if (record['model_key'] != model or not _finite(record['capacity_index'])
                or not record['model_class'] or record.get('error_kind') or record.get('search_failures')
                or any(str(int(b)) != b for b in unavailable)
                or sorted([v['budget'] for v in values] + [int(b) for b in unavailable]) != budgets
                or any(type(n) is not int or n <= 0 for n in unavailable.values())):
            raise ValueError(f'c06 missing or failed search for {model}')
        if not values:
            if (not record.get('error') or record['optimal_budget'] is not None
                    or record['n_configurations_finite'] != 0
                    or record['n_configurations'] != sum(unavailable.values())):
                raise ValueError(f'c06 no evidence for missing scores for {model}')
            return
        if record.get('error') or any(
                v.get('error') or not _finite(v['held_out_score']) or not _finite(v['train_score'])
                or type(v['n_features']) is not int or v['n_features'] <= 0 for v in values):
            raise ValueError(f'c06 incomplete held-out fit for {model}')
        selected = record['optimal_budget']
        best = (min if lower else max)(v['train_score'] for v in values)
        if (selected['chosen_on'] != 'train_score' or selected['train_score'] != best
                or not any(all(v[k] == selected[k] for k in (
                    'budget', 'train_score', 'held_out_score', 'n_features')) for v in values)):
            raise ValueError(f'c06 invalid selected budget for {model}')
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError(f'c06 incomplete comparison for {model} ({exc})') from exc


def validate_fold(record, grid, lower, capacities):
    from experiments.complexity import c06_within_family_gradient as c06

    try:
        if (record['selection_scope'] != 'fold_train_rows'
                or set(record['families']) != set(grid['families'])):
            raise ValueError('c06 missing model family')
        for family, names in grid['families'].items():
            variants = record['families'][family]['variants']
            if set(variants) != set(names):
                raise ValueError(f'c06 missing {family} setting')
            for name, result in variants.items():
                validate_variant(result, f'{family}:{name}', grid['budgets'], lower)
                if result['capacity_index'] != capacities[family][name]:
                    raise ValueError(f'c06 wrong capacity index for {family}:{name}')
            corr = record['families'][family]['capacity_budget_correlation']
            expected = c06._capacity_rho({name: variants[name] for name in names})
            if (any(corr[k] != expected[k] for k in ('status', 'n_distinct_budgets', 'n_variants'))
                    or (expected['status'] == 'measured' and corr['rho'] != expected['rho'])
                    or (expected['status'] != 'measured' and not math.isnan(corr['rho']))):
                raise ValueError(f'c06 different capacity correlation for {family}')
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError(f'c06 incomplete fold ({exc})') from exc


def validate(data, dataset, folds):
    from experiments import _shared
    from experiments.complexity import c06_within_family_gradient as c06
    from experiments.decided_grid import decided_models
    from experiments.papers.plan import dataset_info
    from kirby.registry import require

    task_type = dataset_info(dataset)[1]
    info = require(dataset)
    models = list(decided_models(dataset, 'general'))
    try:
        records = data['per_fold']
        grid = data['grid']
        if (data['experiment_identity'] != c06._result_identity(task_type)
                or data['task_type'] != task_type or data['metric_name'] != info.metric
                or data['selection_scope'] != 'fold_train_rows'
                or data['lower_is_better'] is not info.lower_is_better
                or data['decided_models'] != models
                or not data.get('reduced_search_id')
                or grid.get('reduced_search_id') != data['reduced_search_id']
                or grid['budgets'] != sorted(_shared.FULL_BUDGETS)
                or data['n_outer_folds_run'] != len(folds)
                or [f['fold'] for f in records] != folds
                or any(type(f[k]) is not int or f[k] <= 0 for f in records for k in ('n_train', 'n_val'))
                or len({f['n_train'] + f['n_val'] for f in records}) != 1):
            raise ValueError(f'c06 missing or different folds, models or search for {dataset}')
        size = max(f['n_train'] + (0 if dataset == 'herg_ic50' else f['n_val']) for f in records)
        families, _, without = c06._family_plan(
            _shared.get_model_family_variants(task_type), models, task_type, size, dataset)
        requested = {family: [name for name, _, _ in variants] for family, variants in families.items()}
        if (not requested or data['families_run'] != sorted(requested)
                or grid['families'] != requested or set(data['families']) != set(requested)
                or data['decided_models_without_family'] != without):
            raise ValueError(f'c06 wrong capacity settings for {dataset}')
        capacities = c06._capacity_indices(families)
        for record in records:
            validate_fold(record, grid, info.lower_is_better, capacities)
        expected = c06._summarise_families(grid['internal_evaluators'], records, data['n_outer_folds'])
        # JSON converts the numeric budget keys to strings. Undefined
        # correlations remain NaN and need a separate comparison.
        def comparable(summary):
            import json
            return json.dumps(_shared.convert_numpy(summary), sort_keys=True)
        if comparable(data['families']) != comparable(expected):
            raise ValueError(f'c06 summary differs from the requested folds for {dataset}')
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError(f'c06 incomplete comparison for {dataset} ({exc})') from exc
