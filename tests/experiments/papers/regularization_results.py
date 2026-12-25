"""Paper 2 C16 compares model settings using the same selected features."""
import math

from experiments.papers import paper2_views, selected_features

IDENTITY = 'c16_fixed_training_features_v1'
FAMILY_MODEL = {'RF': 'rf', 'SVM': 'svm', 'LightGBM': 'lightgbm',
                'XGBoost': 'xgboost', 'DNN': 'dnn', 'GP': 'gp'}
# The two sweeps already used by C16. Other settings come from RUN_SETTINGS.
FIXED = {'rf': (3, 5, 10, None), 'svm': (0.01, 0.1, 1.0, 10.0, 100.0)}


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def values(model, sweeps):
    if model in FIXED:
        return FIXED[model]
    settings = sweeps.get(model) if isinstance(sweeps, dict) else None
    if not isinstance(settings, list) or not settings:
        raise ValueError(f'waiting for paper2.c16_sweeps.{model}')
    for i, value in enumerate(settings):
        if (value in settings[:i]
                or (model == 'dnn' and not (_finite(value) and 0 <= value <= 1))
                or (model == 'gp' and value != 'fitted' and not (_finite(value) and value > 0))
                or (model == 'lightgbm' and type(value) is not int)
                or (model == 'xgboost' and not (type(value) is int and value >= 0))):
            raise ValueError(f'Check paper2.c16_sweeps.{model} at {value!r}')
    return settings


def record_selection(entry, chosen, info, donors, built):
    """Compare the actual feature numbers with those selected using training samples."""
    from experiments._shared import hybrid_feature_signature

    signature = hybrid_feature_signature(info)
    if (not signature or chosen.get('signature_error')
            or signature != chosen.get('feature_signature')
            or sum(len(indices) for _, indices in signature) != built):
        raise ValueError('C16 did not reproduce the selected hybrid features')
    entry.update(feature_signature=signature, n_features=int(built),
                 features_by_rep={name: len(indices) for name, indices in signature})
    selected_features.add_widths(entry, entry['aug_condition'], donors)


def _check_selection(entry, widths, budget):
    if (entry.get('budget') != budget or not _finite(entry.get('training_rows_score'))
            or not entry.get('feature_signature')):
        raise ValueError(f'Incomplete c16 selection at {budget} features')
    counts = entry['features_by_rep']
    available = selected_features.check_counts(
        entry, widths, entry['aug_condition'], budget, entry['n_features'], where='c16')
    signature = entry['feature_signature']
    if [name for name, _ in signature] != sorted(counts):
        raise ValueError('Different c16 selected views')
    for name, indices in signature:
        if (len(indices) != counts[name] or list(indices) != sorted(set(indices))
                or any(type(i) is not int or not 0 <= i < available[name] for i in indices)):
            raise ValueError(f'Different c16 selected features for {name}')
    return tuple((name, tuple(indices)) for name, indices in signature)


def check_fold(fold, index, widths, budgets, families, sweeps):
    """Require the same training selection and complete scores on resume and in the audit."""
    available = sum(widths.values())
    excluded = paper2_views.c16_exclusions(budgets, available)
    if (fold.get('fold') != index or fold.get('errors')
            or fold.get('excluded_budgets', {}) != excluded
            or any(cells.get(b) for b in excluded for cells in fold.get('cells', {}).values())):
        raise ValueError('Different c16 fold or all-features exclusion')
    for family, model in families.items():
        expected = set(map(str, values(model, sweeps)))

        def check_sweep(scores, width):
            if set(scores) != expected:
                raise ValueError(f'Incomplete c16 sweep for {model}')
            for result in scores.values():
                if (result.get('error') or not _finite(result.get('val'))
                        or not _finite(result.get('train')) or type(result.get('width')) is not int
                        or result.get('width') != width):
                    raise ValueError(f'Check c16 scores and feature counts for {model}')

        bases = fold.get('base_cells', {}).get(family) or {}
        names = []
        for i in range(1, min(2, len(widths)) + 1):
            base = bases.get(f'base{i}', {})
            name = base.get('rep')
            if name not in widths or name in names or base.get('error'):
                raise ValueError(f'Missing c16 single views for {model}')
            names.append(name)
            check_sweep(base.get('settings') or {}, widths[name])
        for budget in budgets:
            if budget >= available:
                continue
            sel = fold.get('selection', {}).get(str(budget), {}).get(model) or {}
            hybrids = sel.get('hybrids') or []
            if (not 1 <= len(hybrids) <= 2 or sel.get('base') != names
                    or sel.get('recipe_budget_relaxed')):
                raise ValueError(f'Incomplete c16 selection for {model} at {budget} features')
            seen = set()
            for i, key in enumerate((family, family + '__hybrid2')):
                scores = fold.get('cells', {}).get(key, {}).get(str(budget), {})
                if i == len(hybrids):
                    if scores:
                        raise ValueError(f'Missing c16 selection for {key}')
                    continue
                signature = _check_selection(hybrids[i], widths, budget)
                if signature in seen:
                    raise ValueError(f'Repeated c16 features for {model} at {budget} features')
                seen.add(signature)
                check_sweep(scores, hybrids[i]['n_features'])
