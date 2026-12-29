"""Verify the saved c33 comparisons before a Papers worker accepts or reuses them."""
import math

from experiments.papers import paper2_views


def _require(ok, context):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c33 {context}')


def _score(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count(value):
    return type(value) is int and value > 0


def _scores(record, field, n, context):
    scores = record[field]
    _require(isinstance(scores, list) and len(scores) == n and all(map(_score, scores)),
             f'{context} {field}')
    return scores


def scoring_times(ranked, reference):
    """Sum the recorded inner validation times once per ranked setting, including reused scores."""
    groups = {}
    for entry in ranked:
        setting = tuple(sorted((k, v) for k, v in entry['identity'].items() if k != 'budget'))
        fits = groups.setdefault(entry['budget'], {})
        if setting in fits:
            raise ValueError('Duplicate ranked setting in C33')
        seconds = entry.get('time_seconds')
        fits[setting] = seconds if _score(seconds) and seconds > 0 else None

    # Missing timings on either side exclude that pair from both sums.
    previous = groups.get(reference, {})
    totals = {}
    for budget, fits in groups.items():
        measured = [t for t in fits.values() if t is not None]
        common = fits.keys() & previous.keys()
        paired = [k for k in common if fits[k] is not None and previous[k] is not None]
        totals[str(budget)] = dict(
            scored=len(fits), timed=len(measured),
            measured_seconds=math.fsum(measured) if measured else None,
            reference_budget=reference, pairs=len(common), timed_pairs=len(paired),
            reference_seconds=math.fsum(previous[k] for k in paired) if paired else None,
            paired_seconds=math.fsum(fits[k] for k in paired) if paired else None)
    return totals


def print_scoring_times(data):
    """Compare the same model and settings on the same folds using recorded times."""
    print('C33 inner validation seconds including reused scores. Shared work and final fits excluded.')
    for model in data['models']:
        records = [fold['models'].get(model, {}).get('scoring_times') for fold in data['per_fold']]
        if not records or not all(r and all(str(b) in r for b in data['budgets']) for r in records):
            print(f'C33 | {model} | budget times unavailable')
            continue
        for budget in data['budgets']:
            costs = [record[str(budget)] for record in records]
            n = sum(t['timed_pairs'] for t in costs)
            pairs = sum(t['pairs'] for t in costs)
            reference = costs[0]['reference_budget']

            def seconds(field):
                values = [t[field] for t in costs if t[field] is not None]
                return f'{math.fsum(values):.3f}' if values else 'unmeasured'

            timed = sum(t['timed'] for t in costs)
            scored = sum(t['scored'] for t in costs)
            print(f'C33 | {model} | {budget} requested | {timed}/{scored} timed | '
                  f"{seconds('measured_seconds')} s | {n}/{pairs} pairs timed | "
                  f"{reference} to {budget} | {seconds('reference_seconds')} to {seconds('paired_seconds')} s")


def _check_times(selected, budgets, reference, context):
    records = selected['scoring_times']
    _require(set(records) == set(map(str, budgets)), context)
    base = records[str(reference)]
    _require(sum(t['scored'] for t in records.values()) == selected['n_ranked_hybrids'], context)
    for budget in budgets:
        item = records[str(budget)]
        scored, timed = item['scored'], item['timed']
        pairs, both = item['pairs'], item['timed_pairs']
        _require(_count(scored) and all(type(n) is int for n in (timed, pairs, both))
                 and 0 <= timed <= scored and 0 <= both <= min(timed, base['timed'])
                 and both <= pairs <= min(scored, base['scored'])
                 and item['reference_budget'] == reference, context)
        for n, key in ((timed, 'measured_seconds'), (both, 'reference_seconds'), (both, 'paired_seconds')):
            value = item[key]
            _require((_score(value) and value > 0) if n else value is None, context)
        # A matching setting can lack a paired time only when one of its two times is missing.
        _require(pairs - both <= scored - timed + base['scored'] - base['timed'], context)
        for key, report in (('paired_seconds', item), ('reference_seconds', base)):
            if both == report['timed']:
                _require(item[key] == report['measured_seconds'], context)
            elif both:
                _require(item[key] <= report['measured_seconds'], context)
        if budget == reference:
            _require(scored == pairs and timed == both
                     and item['measured_seconds'] == item['reference_seconds'] == item['paired_seconds'],
                     context)


def _selection(c33, data, folds, models, budgets):
    """Only the standard selection pads unrequested folds to the layout size."""
    records = data['per_fold']
    reps = data['pool']['reps']
    missing = []
    # Earlier results have no timings. Partial reports cannot supply a comparison.
    has_times = any('scoring_times' in item for record in records for item in record['models'].values())
    _require([record['fold'] for record in records] == folds, 'selection folds')
    for i, record in enumerate(records):
        context = f'fold {folds[i]}'
        available = sum(paper2_views.widths(record, data['pool']['width_per_rep']).values())
        _require(record['search_failed'] is None and set(record['models']) == set(models)
                 and record['selection_scope'] == 'fold_train_rows'
                 and record['metric'] == data['metric_name']
                 and record['lower_is_better'] is data['lower_is_better']
                 and record['aug_condition'] == 'none'
                 and record['n_train'] == data['outer_train_rows'][i]
                 and _count(record['n_test'])
                 and record['n_train'] + record['n_test'] == data['n_molecules'], context)
        for model in models:
            selected = record['models'][model]
            base, hybrids = selected['base'], selected['hybrids']
            where = f'{context} {model} selection'
            _require(len(base) == min(len(reps), c33.STANDARD_N_BASE)
                     and len({r['rep'] for r in base}) == len(base)
                     and all(r['rep'] in reps for r in base)
                     and 1 <= len(hybrids) <= c33.STANDARD_N_HYBRIDS, where)
            if has_times:
                _require('scoring_times' in selected, f'{where} times')
                _check_times(selected, budgets, max(c33.FULL_BUDGETS), f'{where} times')
            for label, rows in (('base', base), ('hybrid', hybrids)):
                for rank, row in enumerate(rows, 1):
                    _require(row['slot'] == f'{label}{rank}' and not row.get('error')
                             and _score(row['training_rows_score']) and _score(row['heldout']),
                             f'{where} {label}{rank}')
            _require(all(r['budget'] in budgets and _count(r['n_features_built'])
                         and r['n_features_built'] <= available
                         and r['aug_condition'] == 'none' for r in hybrids), where)

            # The search may return only one distinct set of features. Count
            # every ranked candidate in that case, including skipped duplicates.
            skipped = selected['hybrids_skipped_identical_features']
            ranked = selected['n_ranked_hybrids']
            labels = [r['label'] for r in hybrids + skipped]
            _require(_count(ranked) and len(labels) <= ranked
                     and all(labels) and len(set(labels)) == len(labels)
                     and all(s['same_features_as'] == hybrids[0]['label']
                             and _score(s['score_mean']) for s in skipped), where)
            reasons = selected['shortfall']
            if len(hybrids) < c33.STANDARD_N_HYBRIDS:
                reason = (f"{len(hybrids)} distinct hybrid(s) in this fold's search for "
                          f'{model}, {c33.STANDARD_N_HYBRIDS} asked')
                _require(len(labels) == ranked and ranked >= len(budgets)
                         and selected.get('ranked_budgets') == sorted(budgets)
                         and reasons[-1] == reason, where)
                reasons = reasons[:-1]
            _require(len(reasons) == int(len(base) < c33.STANDARD_N_BASE), where)
            missing.extend(f'outer fold {folds[i]} {model}: {s}' for s in selected['shortfall'])
    _require(data['missing'] == missing, 'reported shortfalls')
    _require(data['standard_selection_by_model'] == c33._slot_summary(
        records, models, data['lower_is_better'], data['n_outer_folds']), 'selection summary')


def _curve(c33, data, model, folds, budgets):
    import numpy as np

    lower = data['lower_is_better']
    best = min if lower else max
    n = len(folds)
    result = data['by_model'][model]
    base = _scores(result, 'best_single_fold_scores', n, model)
    hybrid = _scores(result, 'hybrid_fold_scores', n, model)
    delta, paired, _ = c33._paired_delta(hybrid, base, lower)
    _require(result['n_paired_folds'] == n and result['per_fold_delta'] == paired
             and result['delta_mean_of_folds'] == delta
             and result['hybrid_mean'] == np.mean(hybrid)
             and result['best_single_mean'] == np.mean(base)
             and len(result['best_single_reps_per_fold']) == n
             and all(rep in data['pool']['reps'] for rep in result['best_single_reps_per_fold']),
             f'{model} nested scores')

    rows = data['by_model_budget'][model]
    available = [sum(paper2_views.widths(record, data['pool']['width_per_rep']).values())
                 for record in data['per_fold']]
    _require(set(rows) == set(map(str, budgets)), f'{model} budgets')
    random = {}
    picks = data['picks_per_fold'][model]
    _require([p['fold'] for p in picks] == folds, f'{model} selected folds')
    for budget in budgets:
        context = f'{model} budget {budget}'
        row = rows[str(budget)]
        inner = _scores(row, 'search_scores', n, context)
        training = row['selected_training_scores']
        _require(isinstance(training, list) and len(training) == n and all(
            _score(value) if pick['picked_budget'] == budget else value is None
            for pick, value in zip(picks, training)), f'{context} selected budget training scores')
        scores = _scores(row, 'fold_scores', n, context)
        widths = row['n_features_per_fold']
        _require(len(widths) == n and all(_count(w) and w <= maximum
                                          for w, maximum in zip(widths, available)), f'{context} widths')
        delta, paired, _ = c33._paired_delta(scores, base, lower)
        bias = float(np.mean(scores)) - float(np.mean(inner))
        _require(row['search_mean'] == np.mean(inner)
                 and row['reselected_mean'] == np.mean(scores)
                 and row['reselected_std'] == (float(np.std(scores)) if n > 1 else None)
                 and row['n_features_mean'] == np.mean(widths)
                 and row['bias'] == (bias if lower else -bias)
                 and row['n_paired_folds'] == n and row['per_fold_delta'] == paired
                 and row['delta_vs_best_single'] == delta, f'{context} scores')
        partner = row['random_same_width']
        rs = _scores(partner, 'fold_scores', n, f'{context} random')
        _require(partner['errors'] is None and partner['width_per_fold'] == widths
                 and partner['mean'] == np.mean(rs)
                 and partner['std'] == (float(np.std(rs)) if n > 1 else None),
                 f'{context} random comparison')
        for fold, width, score in zip(folds, widths, rs):
            _require(random.setdefault((fold, width), score) == score,
                     f'{context} random comparison on fold {fold}')

    for i, pick in enumerate(picks):
        context = f"{model} fold {folds[i]} selected budget"
        key = str(pick['picked_budget'])
        _require(key in rows, context)
        row = rows[key]
        # Any exact tie can win. Do not rank budgets by the held-out score.
        _require(pick['train_rows'] == data['outer_train_rows'][i]
                 and pick['width_built'] == row['n_features_per_fold'][i]
                 and all(_score(pick[k]) for k in ('search_score', 'training_score', 'heldout', 'random_heldout'))
                 and pick['training_score'] == row['selected_training_scores'][i]
                 and pick['search_score'] == row['search_scores'][i]
                 and pick['search_score'] == best(r['search_scores'][i] for r in rows.values())
                 and pick['heldout'] == row['fold_scores'][i]
                 and pick['random_heldout'] == row['random_same_width']['fold_scores'][i], context)
        # The first hybrid and the budget comparison can resolve exact ties
        # differently. Both must have the best inner validation score.
        first = data['per_fold'][i]['models'][model]['hybrids'][0]
        _require(_count(first['budget']) and first['training_rows_score'] ==
                 rows[str(first['budget'])]['search_scores'][i] == pick['search_score'],
                 f'{model} fold {folds[i]} first hybrid')
    summary = data['summary'][model]
    selected = [p['picked_budget'] for p in picks]
    modal = c33._modal(selected)
    _require(summary['picked_budget_per_fold'] == selected
             and summary['picked_budget_modal'] == modal
             and summary['process_reselected_mean'] == result['hybrid_mean']
             and summary['reselected_at_picked_budget'] == rows[str(modal)]['reselected_mean']
             and summary['reselected_best_mean'] == best(r['reselected_mean'] for r in rows.values())
             and summary['reselected_best_mean'] ==
             rows[str(summary['reselected_best_budget'])]['reselected_mean'], f'{model} summary')


def validate(data, dataset, folds):
    """Check every requested model, budget and fold without reading search caches."""
    from experiments import dataset_policy  # noqa: F401  populate the registry
    from experiments.complexity import c33_budget_overfitting as c33
    from experiments.decided_grid import decided_models
    from kirby.registry import require

    info = require(dataset)
    models = [m for m in decided_models(dataset, 'general') if m != 'knn']
    try:
        _require(folds and data['dataset'] == dataset and data['result_identity'] == c33.PAPERS_RESULT_IDENTITY
                 and data['selection_scope'] == 'fold_train_rows'
                 and data['lower_is_better'] is info.lower_is_better
                 and data['metric_name'] == info.metric
                 and models and data['models'] == models and data['n_outer_folds_run'] == len(folds)
                 and _count(data['n_outer_folds']) and max(folds) < data['n_outer_folds']
                 and len(data['outer_train_rows']) == len(folds)
                 and all(map(_count, data['outer_train_rows']))
                 and min(data['outer_train_rows']) == data['min_train_rows'], f'{dataset} folds')
        grid = data['search_grid']
        _require(grid['tier'] == 'general' and grid['aug_condition'] == 'none'
                 and grid['pruning'] is None, f'{dataset} search settings')
        pool = data['pool']
        _require(pool['reps'] and sorted(pool['width_per_rep']) == pool['reps']
                 and all(map(_count, pool['width_per_rep'].values()))
                 and sum(pool['width_per_rep'].values()) == pool['total_width'], 'feature pool')
        decided = sorted(c33.FULL_BUDGETS)
        _require(data['decided_budgets'] == decided, 'original budget list')
        fixed = set(decided).union(c33.C33_SHIPPED_EXTRA_BUDGETS)
        ratios = c33.C33_SHIPPED_INTERPOLATION_RATIOS
        extra = c33.interpolation_budgets(data['min_train_rows'], pool['total_width'], fixed, ratios)
        budgets = sorted(fixed.union(extra))
        policy = data['budget_policy_cut']
        _require(data['interpolation_ratios'] == list(ratios)
                 and data['interpolation_budgets_added'] == extra
                 and data['budgets_outside_decided'] == sorted(set(budgets).difference(decided))
                 and data['budgets'] == policy['requested'] == policy['surviving'] == budgets
                 and policy['dropped'] == policy['dropped_above_train_rows'] == [], 'budget list')
        _selection(c33, data, folds, models, budgets)
        from experiments.papers import budget_training
        if budget_training.FIELD in data:
            budget_training.validate(data, dataset, folds)
        for field in ('by_model', 'by_model_budget', 'picks_per_fold', 'summary'):
            _require(set(data[field]) == set(models), f'{field} models')
        for model in models:
            _curve(c33, data, model, folds, budgets)
        # Earlier results can still describe the comparison. Only a complete
        # record of the exact first hybrid can support a later rebuild.
        records = data['per_fold']
        if any('training_inputs_sha256' in r or 'rebuild' in r['models'][m]['hybrids'][0]
               for r in records for m in models):
            from experiments.papers import budget_blueprints

            for record in records:
                for model in models:
                    first = record['models'][model]['hybrids'][0]
                    budget_blueprints.check(record, model, first, pool['reps'])
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Incomplete c33 result for {dataset}. {exc}') from exc
