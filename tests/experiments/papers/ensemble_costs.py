"""Compare each C11 hybrid with the ensemble selected on the same training samples."""
from collections import Counter
import math

from experiments.papers import paper2_views, selected_features


SCOPE = 'inner_fold_scores_in_final_general_search_results'


def score_counts(searches, models):
    """Count the inner scores used in selection. Earlier pruning fits cost time separately."""
    counts = Counter()
    if set(searches) != set(selected_features.conditions()):
        raise ValueError('Incomplete C11 searches')
    for method, search in searches.items():
        current = Counter()
        if search is None:
            raise ValueError(f'Missing C11 {method} search')
        for result in search.all_results:
            scores = result.get('fold_scores')
            if scores is None or not len(scores) or any(not math.isfinite(x) for x in scores):
                raise ValueError(f'Incomplete C11 scores for {method}')
            current[result['model']] += len(scores)
        if set(current) != set(models):
            raise ValueError(f'Unexpected C11 models for {method}')
        counts.update(current)
    return dict(counts)


def selected(hybrid, info, entry, donors):
    """Use the features actually built, including those added by augmentation."""
    from experiments._shared import hybrid_feature_signature

    signature = hybrid_feature_signature(info)
    if entry.get('feature_signature') is not None and signature != entry['feature_signature']:
        raise ValueError('C11 hybrid features changed after selection')
    counts = {name: len(indices) for name, indices in signature}
    hybrid['features_by_rep'] = counts
    selected_features.add_widths(hybrid, hybrid['aug_condition'], donors)
    hybrid['added_features'] = sum(n for name, n in counts.items()
                                   if name.startswith(selected_features.PREFIX))
    return sorted({name.removeprefix(selected_features.PREFIX) for name, n in counts.items() if n})


def _ensemble(group, widths, models, fixed):
    if not group or len(set(group)) != len(group):
        raise ValueError('Missing or repeated C11 ensemble members')
    views = set()
    for item in group:
        model, name = item.split(':', 1)
        if model not in models or (fixed != 'optimal' and model != fixed) or name not in widths or name in views:
            raise ValueError(f'Check C11 ensemble member {item}')
        views.add(name)
    return sorted(views)


def _cost(views, widths, stored, measurements):
    sizes = [m['model_bytes'] for m in measurements]
    if any(size is not None and (type(size) is not int or size < 0) for size in sizes):
        raise ValueError('Invalid C11 model size')
    times = {}
    for field in ('fit_s', 'predict_s'):
        seconds = [m[field] for m in measurements]
        if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in seconds):
            raise ValueError('Invalid C11 timing')
        times[field] = math.fsum(seconds)
    # The C11 storage comparison uses four bytes for each retained feature.
    return dict(views=views, n_featurisers=len(views), featuriser_dim=sum(widths[v] for v in views),
                n_models_deployed=len(measurements), model_input_dim=stored,
                storage_bytes_per_sample=4 * stored, model_bytes=sum(sizes) if all(sizes) else None,
                **times)


def paired(data):
    """One comparison per model and fold. A union of views cannot describe a single prediction."""
    try:
        models = data['models']
        records = {(item['model'], item['method']): item for item in data['results']}
        widths = data['rep_dims']
        single = data['single_reps']
        if (not widths or any(type(n) is not int or n < 1 for n in widths.values())
                or not single or set(single) != set(widths) or len(single) != len(widths)):
            raise ValueError('Check C11 single views')
        if (data['search_fit_scope'] != SCOPE or len(data['n_inner_folds']) != len(data['per_fold'])
                or len(data['search_fits_per_fold']) != len(data['per_fold'])
                or sum(data['search_fits_per_fold']) != data['search_cost_model_fits']):
            raise ValueError('Inconsistent C11 selection costs')
        result = {model: [] for model in models}
        for i, fold in enumerate(data['per_fold']):
            actual = paper2_views.widths(fold, widths)
            n_inner = data['n_inner_folds'][i]
            fits = fold['final_score_fits_by_model']
            if (fold['fold'] != i or set(fits) != set(models) or type(n_inner) is not int or n_inner < 2
                    or any(type(n) is not int or n < 1 for n in fits.values())
                    or sum(fits.values()) != data['search_fits_per_fold'][i]):
                raise ValueError(f'Inconsistent C11 selection costs on fold {i}')
            _ensemble(records['optimal', 'ensemble_s2_auto']['members_per_fold'][i], actual, models, 'optimal')
            for model in models:
                where = f'C11 fold {i} {model}'
                h = fold['models'][model]['hybrids'][0]
                cond, built = h['aug_condition'], h['n_features']
                known = selected_features.check_counts(h, actual, cond, h['budget'], built, where=where)
                prefix = selected_features.PREFIX
                counts = h['features_by_rep']
                added = sum(n for name, n in counts.items() if name.startswith(prefix))
                record = records[model, 'hybrid_top1']
                choice = record['recipes_per_fold'][i]
                if (added != h['added_features'] or added != record['added_features_per_fold'][i]
                        or built != record['width_built_per_fold'][i] or choice.get('error') or h.get('error')
                        or any(h[k] != choice[k] for k in ('label', 'budget', 'aug_condition', 'n_features'))):
                    raise ValueError(f'{where} | different hybrid at prediction')
                used = sorted({name.removeprefix(prefix) for name, n in counts.items() if n})
                available = {name.removeprefix(prefix): n for name, n in known.items()}
                ensemble = records[model, 'ensemble_s1_auto']
                group = ensemble['members_per_fold'][i]
                members = _ensemble(group, actual, models, model)
                measured = [fold['single_view_costs'][member] for member in group]
                if not 0 <= h['build_s'] <= h['fit_s']:
                    raise ValueError(f'{where} | inconsistent timing')
                stored = sum(actual[name] for name in members)
                saved = len(members) - 1
                result[model].append(dict(
                    fold=i, hybrid=dict(_cost(used, available, built, [h]), build_s=h['build_s']),
                    ensemble=_cost(members, actual, stored, measured),
                    ensemble_selection_fits=n_inner * len(single), final_score_fits=fits[model],
                    model_fits_saved_per_retrain=saved,
                    retrains_for_final_score_fits=fits[model] / saved if saved else None,
                    storage_reduction=stored / built))
        return result
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete C11 deployment comparison ({exc})') from exc


def _ratios(costs):
    return {model: dict(scope=SCOPE, retrains_per_fold=[r['retrains_for_final_score_fits'] for r in folds])
            for model, folds in costs.items()}


def validate(data):
    costs = paired(data)
    if data.get('costs_per_fold') != costs or data.get('break_even') != _ratios(costs):
        raise ValueError('Different C11 costs on the saved outer folds')
    for item in data['results']:
        category = {'hybrid_top1': 'hybrid', 'ensemble_s1_auto': 'ensemble'}.get(item['method'])
        if category:
            expected = [f[category]['storage_bytes_per_sample'] for f in costs[item['model']]]
            if item.get('storage_bytes_per_sample_by_fold') != expected:
                raise ValueError('Different C11 storage on the saved outer folds')


def record(data):
    """Keep one cost per fitted hybrid and ensemble. Preserve the timing measurements."""
    data['selection_rule'] = 'Select views and hybrids on each outer fold’s training samples'
    data['search_fit_scope'] = SCOPE
    costs = data['costs_per_fold'] = paired(data)
    for item in data['results']:
        # Earlier summaries used the last hybrid width and the union of ensemble members.
        if 'width_built_per_fold' in item or 'members_per_fold' in item:
            if 'members_per_fold' in item:
                widths = []
                for fold, members in zip(data['per_fold'], item['members_per_fold']):
                    actual = paper2_views.widths(fold, data['rep_dims'])
                    widths.append(sum(actual[name.split(':', 1)[1]] for name in members) if members else None)
            else:
                widths = item['width_built_per_fold']
            item['storage_bytes_per_sample_by_fold'] = [None if n is None else 4 * n for n in widths]
            # Preserve the earlier summaries only where their scope is explicit.
            item.pop('total_dim', None)
            cost = item.pop('cost', {})
            for key in ('storage_bytes_per_sample', 'model_input_dim', 'selection_fits'):
                cost.pop(key, None)
            item['cost_across_folds'] = cost
    data['break_even'] = _ratios(costs)
    for model, folds in costs.items():
        for entry in folds:
            h, e = entry['hybrid'], entry['ensemble']
            print(f"C11 | {model} fold {entry['fold']} | hybrid {h['storage_bytes_per_sample']} bytes "
                  f"per sample from {h['n_featurisers']} views | ensemble {e['storage_bytes_per_sample']} "
                  f"bytes per sample from {e['n_featurisers']} views | "
                  f"{entry['final_score_fits']} inner scores in the final search results")
    return data
