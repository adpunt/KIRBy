"""Read the n46 source scores once, without importing the fitting code."""
from itertools import product
import math

from experiments.noise.noise_identity import model_inputs, unavailable_input


# The writer uses n39 and noise_helpers. The tests check these file conventions
# against both modules so a change to the sweep also reaches the reader.
COUNT_DISTRIBUTIONS = ('herg_ic50', 'uniform_1_to_4')
RHOS = (0., .3, .7)
TAU_FRACS = (0., .5)
NOISE_DRAWS = (0, 1, 2)
N_SOURCES = 8
LEVELS = {'full_knn': (.5, 1., 1.5), 'fast_knn': (1.,)}
REQUIRED = ('weights_n19_fitted', 'weights_rho0_oracle', 'weights_true_rho_oracle',
            'offset_removed')
WITHIN_VARIANCE = ('weights_within_var', 'offset_removed_within_var_weights')


def _expected_sources(summary, dataset, folds):
    models, spaces = model_inputs(dataset, summary['input_fingerprint']['noise_hybrid_roles'])
    group = summary['knn_group']
    levels = LEVELS['full_knn' if dataset in ('qm9', 'qm9_mu', 'qm9_alpha') else group]
    if (summary.get('dataset', dataset) != dataset or summary['noise_condition'] != 'sources'
            or summary['experiment'] != 'n46_structure_specific_fixes'
            or summary['folds_run'] != list(folds) or group not in LEVELS
            or summary['models'] != models or summary['models_decided'] != models
            or sorted(summary['model_inputs']) != sorted(spaces)
            or summary['n_sources'] != N_SOURCES
            or summary['count_distributions'] != list(COUNT_DISTRIBUTIONS)
            or summary['rhos'] != list(RHOS) or summary['tau_fracs_of_sigma_e'] != list(TAU_FRACS)
            or summary['sigma_e_levels'] != list(levels) or summary.get('errors')):
        raise ValueError(f'{dataset}: wrong or failed n46 source settings')
    repeats = summary['has_repeat_measurements']
    real_folds = list(folds) if repeats else []
    if (type(repeats) is not bool or (summary.get('search_condition_suffix') and not repeats)
            or [v['fold'] for v in summary['real_data_block']] != real_folds):
        raise ValueError(f'{dataset}: incomplete n46 real measurements')

    missing = {}
    unavailable = dict(summary['unavailable'])
    exceptions = dict(summary['source_exceptions'])
    # Clean selections have no simulated source condition.
    real = {v['fold']: v['per_configuration'] for v in summary['real_data_block']}
    for fold in folds:
        available = set()
        for model, space in product(models, spaces):
            key = f'fold{fold}|{model}:{space}'
            if key not in unavailable:
                available.add(f'{model}:{space}')
            elif not unavailable_input(space, unavailable.pop(key)):
                raise ValueError(f'{dataset}: invalid source exclusion for {key}')
        if repeats and set(real[fold]) != available:
            raise ValueError(f'{dataset}: missing n46 real measurements in fold {fold}')
    for fold, cd, level, rho, tf, draw in product(
            folds, COUNT_DISTRIBUTIONS, levels, RHOS, TAU_FRACS, NOISE_DRAWS):
        name = f'{cd}|rho{rho:g}|tau{tf:g}'
        label = f'fold{fold}|{name}|{level}|{draw}'
        info = exceptions.pop(label, {})
        if (set(info) - {'residual_df', 'distinct_counts'}
                or ('residual_df' in info and (type(info['residual_df']) is not int
                                               or info['residual_df'] > 0))
                or ('distinct_counts' in info and (type(info['distinct_counts']) is not int
                                                   or info['distinct_counts'] != 1))):
            raise ValueError(f'{dataset}: invalid source variance evidence for {label}')
        methods = REQUIRED if 'residual_df' in info else REQUIRED + WITHIN_VARIANCE
        for model, space in product(models, spaces):
            config = f'{model}:{space}'
            key = f'{label}|{config}'
            if key in unavailable:
                if not unavailable_input(space, unavailable.pop(key)):
                    raise ValueError(f'{dataset}: invalid source exclusion for {key}')
                continue
            for method in methods:
                identity = (fold, f'sources|{name}', level, draw, model, config, f'sources/{method}')
                missing[identity] = method == 'weights_n19_fitted' and 'distinct_counts' in info
    if unavailable or exceptions:
        raise ValueError(f'{dataset}: unknown n46 source exclusion')
    return missing


def check_structure_scores(rows, summary, dataset, condition, folds):
    """Match every available n46 source fit to its own pass and model input."""
    if condition != 'sources':
        yield from rows
        return
    try:
        missing = _expected_sources(summary, dataset, tuple(folds))
        count = len(missing)
        for row in rows:
            key = (row['fold'], row['noise_condition'], row['level'], row['draw'],
                   row['model'], row['model_input'], row['method'])
            if (row['dataset'] != dataset or row['experiment'] != summary['experiment']
                    or row['metric'] != summary['metric'] or row['lower_is_better'] is not summary['lower_is_better']
                    or type(row['fold']) is not int or type(row['draw']) is not int
                    or type(row['level']) not in (float, int)
                    or key not in missing or row['method_setting'] != f'n_sources={N_SOURCES}'
                    or row['similarity_setting'] != 'none'
                    or any(type(row[k]) not in (float, int) or not math.isfinite(row[k])
                           for k in ('score_D', 'score_clean'))):
                raise ValueError(f'{dataset}: unexpected or duplicate n46 source score {key}')
            no_slope = missing.pop(key)
            treated = row['score_Dprime']
            if treated is not None and (type(treated) not in (int, float) or math.isinf(treated)):
                raise ValueError(f'{dataset}: invalid n46 source score {key}')
            if treated is None or math.isnan(treated):
                from experiments.noise.noise_cache import WEIGHTS_NOT_RUN
                if not no_slope and (row['method'] == 'sources/offset_removed'
                                     or row.get('dprime_not_run') != WEIGHTS_NOT_RUN):
                    raise ValueError(f'{dataset}: unexplained n46 source score refusal {key}')
            elif no_slope or row.get('dprime_not_run'):
                raise ValueError(f'{dataset}: inconsistent n46 source score refusal {key}')
            yield row
        if missing:
            raise ValueError(f'{dataset}: missing {len(missing)} n46 source scores, including {next(iter(missing))}')
        saved = summary['rows']
        if saved['rows_on_disk_at_start'] + saved['rows_written_this_run'] != count:
            raise ValueError(f'{dataset}: inconsistent n46 source score count')
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f'{dataset}: malformed n46 source result ({exc})') from exc
