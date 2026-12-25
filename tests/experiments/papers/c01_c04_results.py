"""Verify the complete C01 and C04 files on first read and after a restart."""
import math
from pathlib import Path

import numpy as np

from experiments.papers import plan, training_views
from experiments.papers.view_results import _check_folds, _positive, _views


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _c01(data, widths, samples, info):
    from experiments.complexity.c01_rep_characterization import valid_profile

    meta = data['_meta']
    if (meta.get('error') or data['metric_name'] != info.metric
            or data['lower_is_better'] is not info.lower_is_better):
        raise ValueError('Invalid c01 metric or error record')
    sizes = meta['outer_split']['held_out_rows_per_fold']
    for name in meta['representations']:
        view = data[name]
        if name in training_views.RULES:
            for k, item in enumerate(view['profiles_by_fold']):
                width = item['training_view_widths'][name]
                if item.get('error') or not valid_profile(item['profile'], width, samples - sizes[k]):
                    raise ValueError(f'Incomplete c01 view statistics for {name} fold {k}')
        elif not valid_profile(view, widths[name], samples):
            raise ValueError(f'Incomplete c01 view statistics for {name}')


def _mean(scores, count):
    if (not isinstance(scores, list) or len(scores) != count
            or not all(_number(value) for value in scores)):
        raise ValueError('Missing c04 fold scores')
    return float(np.mean(scores))


def _c04(data, count, info):
    from experiments.complexity import c04_importance_as_metric as writer

    if (data['result_identity'] != writer.RESULT_IDENTITY or data['n_outer_folds_requested'] != count
            or info.task_type != 'regression' or data['task_type'] != info.task_type
            or data['metric_name'] != 'r2' or data['lower_is_better'] is not False):
        raise ValueError('Different c04 comparison')
    folds = data['per_fold']
    total = _check_folds(data, [f['n_held_out_rows'] for f in folds])
    for fold in folds:
        if (fold.get('error') or fold['selection_scope'] != 'fold_train_rows'
                or not _positive(fold['n_train_rows'])
                or fold['n_train_rows'] + fold['n_held_out_rows'] != total):
            raise ValueError('Invalid c04 split')
    for method, record in data['methods'].items():
        sim = record['similarity']
        if (record.get('error') or sim.get('error') or sim['n_weight_shuffles'] != writer.N_WEIGHT_SHUFFLES
                or sim['distance_metric'] != data['distance_metric']):
            raise ValueError(f'Invalid c04 comparison for {method}')
        for metric in ('dataset_metric', 'r2'):
            for prefix in ('weighted', 'unweighted'):
                field = f'{prefix}_{metric}'
                scores = sim[f'{field}_per_fold']
                name = f'neighbours10_{prefix}' + (f'__{method}' if prefix == 'weighted' else '')
                saved = [fold[f'held_out_{metric}'][name] for fold in folds]
                if (not _number(sim[field]) or _mean(scores, count) != sim[field]
                        or not all(map(_number, saved)) or scores != saved):
                    raise ValueError(f'Inconsistent c04 {field} for {method}')
            field = f'shuffled_{metric}_per_shuffle'
            scores = sim[f'{field}_per_fold']
            if (len(scores) != writer.N_WEIGHT_SHUFFLES or not all(map(_number, sim[field]))
                    or [_mean(values, count) for values in scores] != sim[field]):
                raise ValueError(f'Inconsistent c04 {field} for {method}')
        if (not all(_number(sim[k]) for k in ('unweighted_mae', 'weighted_mae', 'delta_mae', 'delta_r2'))
                or not _number(record['sim_delta_r2'])
                or sim['delta_mae'] != sim['unweighted_mae'] - sim['weighted_mae']
                or sim['delta_r2'] != sim['weighted_r2'] - sim['unweighted_r2']
                or record['sim_delta_r2'] != sim['delta_r2']):
            raise ValueError(f'Inconsistent c04 differences for {method}')


def check_saved(data, dataset, key, count, directory):
    """An in-memory comparison has no file metadata until the suite saves it."""
    from experiments.complexity.complexity_helpers import COMPLEXITY_ALIGNMENT
    from kirby.registry import require

    if ('complexity_alignment' not in data and 'has_computed_results' not in data
            and (directory is None or not plan.result_file(
                Path(directory).parent, 'paper2', dataset, key).is_file())):
        return
    try:
        source = data['input_fingerprint']
        widths = data['_rep_dims']['per_rep']
        samples = source['n_samples']
        if (data['dataset'] != dataset or data['prediction_task'] != dataset
                or data['result_status'] != 'ok' or data['has_computed_results'] is not True
                or data.get('error') or data['complexity_alignment'] != COMPLEXITY_ALIGNMENT
                or source.get('dataset', dataset) != dataset or source.get('prediction_task', dataset) != dataset
                or source['n_splits'] != count
                or not _positive(samples) or type(source['labels_hash']) is not int
                or (source['groups_hash'] is not None and type(source['groups_hash']) is not int)
                or source['reps'] != sorted([name, n] for name, n in widths.items())
                or any(not _positive(widths[v]) for v in _views(dataset))):
            raise ValueError(f'Inconsistent saved {key} inputs or status for {dataset}')
        if key == 'c01':
            _c01(data, widths, samples, require(dataset))
        else:
            _c04(data, count, require(dataset))
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f'Incomplete saved {key} result for {dataset} ({exc})') from exc
