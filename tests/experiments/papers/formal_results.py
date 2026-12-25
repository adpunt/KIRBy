"""Verify c09's measurements and the curves made from them for Paper 2."""
from contextlib import redirect_stdout
import json
import math

from experiments.papers import selected_features


def _require(ok, where):
    if not ok:
        raise ValueError(f'Incomplete or inconsistent c09 {where}')


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _positive(n):
    return type(n) is int and n > 0


def _measurements(rows, widths, lower, where, budget=None):
    """9b and 9c measure each selection. 9d fits a model on the same selection."""
    kind = 'base' if budget is None else 'hybrid'
    for i, row in enumerate(rows, 1):
        slot = f'{kind}{i}'
        context = f'{where} {slot}'
        _require(row.get('slot') == slot and _positive(row.get('n_features'))
                 and not any(row.get(k) for k in (
                     'error', 'fit_error', 'information_errors', 'effective_rank_error'))
                 and all(_finite(row.get(k)) for k in (
                     'training_rows_score', 'mi_xy', 'mi_xx_full', 'effective_rank',
                     'train_score', 'val_score', 'gap', 'bias_proxy')), context)
        train, held = row['train_score'], row['val_score']
        _require(row['gap'] == (held - train if lower else train - held)
                 and row['bias_proxy'] == (train if lower else 1 - train),
                 f'{context} training and held-out scores')
        if budget is None:
            _require(widths[row['rep']] == row['n_features'], f'{context} view width')
        else:
            _require(row['budget'] == budget and row['label'], f'{context} budget')
            selected_features.check_counts(row, widths, row['aug_condition'], budget,
                                           row['n_features'], where=f'c09 {context}')


def validate_fold(record, ds, models, budgets, metric, lower, widths, index, n_train, n_val):
    """Apply the same checks to a saved fold, a fresh fold and a final file."""
    from experiments._shared import STANDARD_N_BASE, STANDARD_N_HYBRIDS

    where = f'{ds} fold {index}'
    try:
        _require(type(record['fold']) is int and record['fold'] == index
                 and _positive(record['n_train']) and record['n_train'] == n_train
                 and _positive(record['n_val']) and record['n_val'] == n_val
                 and record['selection_scope'] == 'fold_train_rows'
                 and record['metric'] == metric and record['lower_is_better'] is lower
                 and not record.get('error') and not record.get('error_search')
                 and record['search_failures'] == [] and set(record['base']) == set(models)
                 and [b['budget'] for b in record['by_budget']] == budgets, where)
        short = []
        for model, rows in record['base'].items():
            _require(0 < len(rows) <= STANDARD_N_BASE
                     and len({r['rep'] for r in rows}) == len(rows), f'{where} {model} views')
            if len(rows) < STANDARD_N_BASE:
                reason = record['shortfall'][len(short)]['reason']
                _require(reason and len(widths) == len(rows), f'{where} {model} missing view')
                short.append(dict(dataset=ds, model=model, fold=index, budget=None,
                                  n_base=len(rows), reason=reason))
            _measurements(rows, widths, lower, f'{where} {model}')
        for block in record['by_budget']:
            b = block['budget']
            context = f'{where} budget {b}'
            width = min(b, sum(widths.values()), n_train - 1)
            _require(_positive(b) and set(block['models']) == set(models)
                     and _positive(block['pca_random_width']) and block['pca_random_width'] == width
                     and not block.get('pca_error') and not block.get('random_error')
                     and _finite(block['pca_rank_centred']) and _finite(block['random_rank']),
                     f'{context} models or PCA and random views')
            for model, group in block['models'].items():
                rows = group['hybrids']
                _require(0 < len(rows) <= STANDARD_N_HYBRIDS
                         and len({r['label'] for r in rows}) == len(rows),
                         f'{context} {model} hybrids')
                if len(rows) < STANDARD_N_HYBRIDS:
                    short.append(dict(dataset=ds, model=model, fold=index, budget=b,
                                      n_hybrids=len(rows)))
                _measurements(rows, widths, lower, f'{context} {model}', b)
        _require(record['shortfall'] == short, f'{where} selection shortfalls')
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete c09 {where} ({exc})') from exc


def check_grid(source, ds, count, fingerprint, *, report=None, settings=None):
    """Check the c02 grid before fitting or reusing c09."""
    from experiments import _shared
    from experiments.complexity import c09_formal_analysis as c09
    from experiments.papers import paper2

    _require(isinstance(source, dict), f'{ds} c02 source file')
    # The worker has the search request in its environment. A later audit
    # must use the run settings just used to check C09 itself.
    paper2.validate(source, ds, 'c02', dict(settings or {}, n_outer_folds=count))
    _require(fingerprint and not _shared.fingerprint_mismatch(
        source.get('input_fingerprint'), fingerprint), f'{ds} c02 inputs')
    if report is not None:
        _require(source.get('reduced_search_id') == report.get('reduced_search_id'),
                 f'{ds} c02 reduced search')
        with redirect_stdout(None):
            expected = c09._run_anova_decomposition(source, metric_name=report['metric_name'])
        # Identical scores have no defined intraclass correlation. Compare
        # the JSON records so two matching NaNs still represent the same case.
        _require(json.dumps(report['anova'], sort_keys=True)
                 == json.dumps(_shared.convert_numpy(expected), sort_keys=True),
                 f'{ds} changed c02 variance shares')


def validate(data, ds, count, complexity_dir=None, *, settings=None):
    """Read the worker's full budget list independently of the login shell."""
    from experiments.papers import paper2_views
    from experiments import _shared, dataset_policy  # noqa: F401  register tasks
    from experiments.complexity import c09_formal_analysis as c09
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_models
    from kirby.registry import require

    info = require(ds)
    models = [m for m in decided_models(ds, 'general') if m != 'knn']
    budgets = sorted(_shared.FULL_BUDGETS)
    try:
        records = data['per_fold']
        _require(_positive(count) and len(records) == count and data['result_format'] == c09.RESULT_FORMAT
                 and not data.get('error') and not data.get('skipped')
                 and data.get('result_status', 'ok') == 'ok' and data.get('has_computed_results', True) is True
                 and data['selection_scope'] == 'fold_train_rows' and data['metric_name'] == info.metric
                 and data['lower_is_better'] is info.lower_is_better
                 and data['n_outer_folds_asked'] == data['n_outer_folds'] == data['n_outer_folds_scored'] == count
                 and models and data['models'] == models and data['models_dropped'] == []
                 and data['budgets'] == budgets and data['search_failures'] == [],
                 f'folds, models or budgets for {ds}')
        dimensions = data['_rep_dims']
        widths = dimensions['per_rep']
        views = DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general']
        _require(views and sorted(set(views)) == data['full_concatenation'] == sorted(widths)
                 and all(map(_positive, widths.values())) and dimensions['n_reps'] == len(widths)
                 and dimensions['total_dim'] == sum(widths.values()), f'{ds} view widths')
        for i, record in enumerate(records):
            validate_fold(record, ds, models, budgets, info.metric, info.lower_is_better,
                          paper2_views.widths(record, widths), i, record['n_train'], record['n_val'])
        _require(len({f['n_train'] + f['n_val'] for f in records}) == 1
                 and data['shortfall'] == [s for f in records for s in f['shortfall']],
                 f'{ds} sample counts or selection shortfalls')

        # c06 reports inner-fold means. Those cannot supply 9d's training scores.
        upstream = data['upstream']
        _require(upstream['c02']['found'] is True and upstream['c06']['found'] is True
                 and not upstream.get('anova_withheld_reason')
                 and data['bias_variance_c06_unusable_reason'], f'{ds} upstream comparisons')
        anova = data['anova']
        _require(not anova.get('error') and anova['n_models'] == len(models)
                 and anova['n_budgets'] == len(budgets)
                 and anova['n_observations'] >= len(models) * len(budgets)
                 and all(_finite(anova[k]) for k in ('grand_mean_score', 'ss_total', 'ss_residual'))
                 and all(_finite(anova['eta2'][k]) for k in ('model', 'budget', 'interaction', 'residual')),
                 f'{ds} c02 variance shares')
        if complexity_dir is not None:
            source = _shared.load_experiment_results(complexity_dir, 'c02_complexity_matching_grid', ds)
            check_grid(source, ds, count, data.get('input_fingerprint'), report=data, settings=settings)

        # Rebuild only the summaries. The writer also prints each point when
        # an experiment runs, which would flood every read-only ledger check.
        with redirect_stdout(None):
            expected = dict(
                information=c09._summarise_information(records, budgets, count, models),
                effective_rank=c09._summarise_effective_rank(records, budgets, count, models),
                bias_variance=c09._summarise_bias_variance(
                    records, budgets, count, info.metric, info.lower_is_better))
        for name, summary in expected.items():
            _require(data[name] == _shared.convert_numpy(summary), f'{ds} {name} summary')
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError(f'Incomplete c09 result for {ds} ({exc})') from exc
