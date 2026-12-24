"""Match the features measured in S03 to those kept by the hybrid."""
import math

from experiments.papers import selected_features as selected


def inputs(data):
    from experiments.papers.search_inputs import digest
    from experiments.papers.training_views import TrainingView

    return {key: {name: x.source if isinstance(x, TrainingView) else digest(x)
                  for name, x in (data.get(key) or {}).items()}
            for key in ('reps', 'augmentations')}


def measured(reps, augmentations, info, record):
    """Return the original views and any extra views used by this particular hybrid."""
    from experiments._shared import hybrid_feature_signature

    condition = record.get('aug_condition') or 'none'
    selected.add_widths(record, condition, augmentations)
    indices = dict(hybrid_feature_signature(info))
    record['features_by_rep'] = {k: len(v) for k, v in indices.items() if v}
    values = dict(reps)
    for name, idx in indices.items():
        if not idx:
            continue
        if name.startswith(selected.PREFIX) and condition != 'none':
            raw = name[len(selected.PREFIX):]
            if raw not in (augmentations or {}):
                raise ValueError(f'Missing S03 augmentation view {raw}')
            values[name] = augmentations[raw]
        if (name not in values or len(set(idx)) != len(idx)
                or min(idx) < 0 or max(idx) >= values[name].shape[1]):
            raise ValueError(f'Different S03 selected features for {name}')
    return values, {name: {'selected_indices': list(idx)} for name, idx in indices.items()}


def score(metric):
    number = (metric or {}).get('held_out')
    if (type(number) not in (int, float) or not math.isfinite(number)
            or metric.get('error') or metric.get('error_held_out')):
        raise ValueError('Missing held-out feature information in S03')
    return number


def validate(record, full, original):
    widths = {name: full[name]['n_features'] for name in original}
    condition = record.get('aug_condition') or 'none'
    budget = record.get('budget_features')
    if type(budget) is not int or budget <= 0:
        raise ValueError('Missing S03 hybrid feature budget')
    available = selected.check_counts(record, widths, condition, budget,
                                      record.get('n_features_built'), where='S03')
    counts = record['features_by_rep']
    if (record.get('error') or set(record['per_rep']) != set(original) | set(counts)
            or any(n <= 0 for n in counts.values())):
        raise ValueError('S03 is missing a view used by the hybrid')
    for name, item in record['per_rep'].items():
        if (item.get('n_selected') != counts.get(name, 0)
                or item.get('n_features') != available[name]
                or full[name]['n_features'] != available[name]):
            raise ValueError(f'Different numbers of S03 features in {name}')
        if name not in counts:
            continue
        score(full[name]['summed_component_mi_full'])
        kept = score(item['summed_component_mi_selected'])
        for comparison in ('random', 'pca'):
            other = score(item[f'summed_component_mi_{comparison}'])
            if item.get(f'summed_component_mi_selected_minus_{comparison}_held_out') != kept - other:
                raise ValueError(f'Incorrect S03 comparison with {comparison} on {name}')


def check_sources(data, settings):
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import search_inputs

    task = data['dataset']
    if (task in MOLECULE_MEAN_SEARCH_DATASETS or 'searches' not in settings
            or settings.get('experiments_search') != 'pruned'):
        return
    for fold in data['folds']:
        for method in selected.conditions(task):
            saved, _ = search_inputs._saved(settings, task, 'pruned', fold['fold'], method)
            if (not saved or saved['views_sha256'] != data['s03_inputs']['reps']
                    or saved['train_sha256'] != fold['train_sha256']
                    or saved['heldout_sha256'] != fold['heldout_sha256']):
                raise ValueError(f'Different S03 inputs for {task} on fold {fold["fold"]}')
            if method != 'none' and saved['augmentation']['values_sha256'] != data['s03_inputs']['augmentations']:
                raise ValueError(f'Different S03 augmentation features for {task} on fold {fold["fold"]}')


def check_loaded(saved, task, data, config, root):
    from pathlib import Path
    from experiments.papers import ledger, paper2, paper2_views

    try:
        prepared = dict(data, reps=paper2_views.prepare(data))
        if saved.get('s03_inputs') != inputs(prepared):
            raise ValueError('Different S03 view values')
        paper2_views.check_loaded(saved, 's03', prepared, config['n_splits'])
        paper2.validate(saved, task, 's03', ledger.read_settings(Path(root)),
                        complexity_dir=Path(root) / 'complexity')
    except (TypeError, KeyError, AttributeError, IndexError) as exc:
        raise ValueError('Incomplete S03 comparison') from exc
