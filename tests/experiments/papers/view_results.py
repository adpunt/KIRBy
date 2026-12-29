"""Check the single views and held-out PCA scores used in Paper 2."""

import math

from experiments.papers import fit_coverage, paper2, selected_features, training_views


def _views(dataset):
    from experiments.complexity.complexity_helpers import DATASET_REPS

    # The worker registers an alias for the list of names only. The audit
    # reads the same names without registering a new dataset in this process.
    name = 'herg_ki' if dataset == 'herg_ic50' else dataset
    return sorted(DATASET_REPS[name]['general'])


def _positive(value):
    return type(value) is int and value > 0


def _check_folds(data, sizes):
    """Every V sample is held out once. One split is a standalone holdout."""
    total = sum(sizes)
    saved = (data.get('input_fingerprint') or {}).get('n_samples')
    if (not all(_positive(n) for n in sizes)
            or (len(sizes) > 1 and saved is not None and saved != total)):
        raise ValueError('Inconsistent held-out sample counts')
    return total if len(sizes) > 1 else saved


def _metric(record, expected):
    return (record['metric'] == expected.metric
            and record['lower_is_better'] is expected.lower_is_better)


def _fold_widths(record, widths, description):
    training_views.check(record, widths, description)
    actual = record.get('training_view_widths', {})
    if (not isinstance(actual, dict) or set(actual) != training_views.RULES.keys() & widths.keys()
            or any(not _positive(n) for n in actual.values())):
        raise ValueError(f'Wrong training view widths for {description}')
    return {**widths, **actual}


def _measurement_source(data, dataset, key, count):
    source = data.get('input_fingerprint') or {}
    if (data.get('dataset') != dataset or source.get('n_splits') != count
            or not _positive(source.get('n_samples'))
            or any(type(source.get(field)) is not int for field in ('labels_hash', 'groups_hash'))):
        raise ValueError(f'Unverified measurement inputs for {dataset} {key}')
    return source['labels_hash'], source['groups_hash'], source['n_samples']


def _measurement_views(data, dataset, key, count, names):
    """Comparable records for experiments that keep every measurement."""
    source = _measurement_source(data, dataset, key, count)
    if key == 'c01':
        sizes = data['_meta']['outer_split']['held_out_rows_per_fold']
    else:
        sizes = [f['n_held_out_rows' if key == 'c04' else 'n_val'] for f in data['per_fold']]
    if len(sizes) != count:
        raise ValueError(f'Incomplete measurement folds for {dataset} {key}')
    _check_folds(data, sizes)
    records = {}
    for name in names:
        folds = data[name]['profiles_by_fold'] if key == 'c01' else data['per_fold']
        paper2.check_folds(folds, count)
        for k, fold in enumerate(folds):
            _fold_widths(fold, dict.fromkeys([name] if key == 'c01' else names), f'{dataset} fold {k}')
            records[name, k] = (fold['training_views'][name], fold['training_view_widths'][name])
    return (*source, sizes, records)


def _check_measurements(current, data, dataset, key, count, names):
    # Compare with the same original measurements in C01, C02 and C04.
    # The main search has one row per molecule and different training folds.
    import json
    from experiments.papers import full_check, plan

    # C06 and C33 can run only the first folds. C23 records each fold
    # separately for every model and evaluator.
    partial = key in ('c06', 'c23', 'c33')
    expected = (_measurement_source(data, dataset, key, count) if partial
                else _measurement_views(data, dataset, key, count, names))
    stage = current.stage_of(current.row(dataset), 'paper2')
    if stage is None:
        raise ValueError(f'Missing Paper 2 plan for {dataset}')
    for other in ('c01', 'c02', 'c04'):
        if other == key or stage['units'].get(other, {}).get('status') != 'ok':
            continue
        path = plan.result_file(current.root, 'paper2', dataset, other)
        full_check._plain(current.root, path)
        saved = json.loads(path.read_text())
        actual = _measurement_views(saved, dataset, other, count, names)
        if saved.get('result_status') != 'ok' or (actual[:3] if partial else actual) != expected:
            raise ValueError(f'Different measurement inputs in {dataset} {key} and {other}')
        if partial:
            for row in data['per_fold']:
                k = row['fold']
                if (key != 'c23' and row['n_test' if key == 'c33' else 'n_val'] != actual[3][k]
                        or any((row['training_views'][name], row['training_view_widths'][name])
                               != actual[4][name, k] for name in names)):
                    raise ValueError(f'Different measurement features in {dataset} {key} and {other} fold {k}')


def check_sources(data, dataset, key, count, directory):
    """Compare training features with the main search once that fold is complete."""
    from pathlib import Path
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import ledger, main_augmentation, pruned_winners

    if key in ('c01', 'c04'):
        from experiments.papers import c01_c04_results
        c01_c04_results.check_saved(data, dataset, key, count, directory)
    names = training_views.RULES.keys() & set(_views(dataset))
    if directory is None or not names:
        return
    root = Path(directory).parent
    settings = ledger.read_settings(root)
    current = ledger.PapersLedger(root)
    if dataset in MOLECULE_MEAN_SEARCH_DATASETS:
        current.load()
        return _check_measurements(current, data, dataset, key, count, names)
    independent = key in ('c01', 'c04') and current.path.is_file()
    if independent:
        current.load()
        stage = current.stage_of(current.row(dataset), 'search_pruned')
        if stage is None:
            raise ValueError(f'Missing pruned search plan for {dataset}')
    for k in range(count):
        if key == 'c04':
            _fold_widths(data['per_fold'][k], dict.fromkeys(names), f'{dataset} fold {k}')
        if independent:
            # C01 and C04 use the original views directly. Check against the
            # corresponding search as soon as it finishes, even if the two
            # augmentation conditions are still running.
            if stage['units'][main_augmentation.key(k, 'none')]['status'] != 'ok':
                continue
            original = pruned_winners.load(root, settings, dataset, k, method='none')['input_record']
        else:
            original = pruned_winners.load(root, settings, dataset, k)['input_record']
        for name in names:
            result = (data[name]['profiles_by_fold'][k] if key == 'c01' else data['per_fold'][k])
            if (original.get('training_views', {}).get(name) != result['training_views'][name]
                    or original['widths'].get(name) != result['training_view_widths'][name]):
                raise ValueError(f'Different {name} features in {key} for {dataset} fold {k}')


def validate_c01(data, dataset, count):
    import numpy as np

    from experiments import dataset_policy  # noqa: F401
    from experiments.complexity import c01_rep_characterization as writer
    from experiments.decided_grid import decided_models
    from kirby.registry import require

    info = require(dataset)
    models = sorted(decided_models(dataset))
    try:
        meta = data['_meta']
        views = _views(dataset)
        split = meta['outer_split']
        sizes = split['held_out_rows_per_fold']
        widths = data['_rep_dims']['per_rep']
        if (not views or not models or meta['result_version'] != writer.RESULT_VERSION
                or meta['task_type'] != info.task_type or not _metric(meta, info)
                or meta['fit_scope'] != 'fold_train_rows' or meta['selection_scope'] != 'no_selection'
                or meta.get('aug_condition', 'none') != 'none'
                or split['splitter'] != 'nested_cv_outer_folds' or split['seed'] != writer.OUTER_SEED
                or split['n_folds_requested'] != count or split['n_folds_used'] != count
                or len(sizes) != count or sorted(meta['representations']) != views
                or meta['representations_missing'] or meta['models_skipped']
                or sorted(meta['models_decided']) != models or sorted(meta['models_fitted']) != models):
            raise ValueError(f'Wrong c01 views, models, metric or split for {dataset}')
        total = _check_folds(data, sizes)
        for view in views:
            width = widths[view]
            fitted = data[view]['baselines']
            if not _positive(width) or sorted(fitted) != models or data[view].get('error'):
                raise ValueError(f'Incomplete c01 baselines for {dataset} {view}')
            expected = [width] * count
            if view in training_views.RULES:
                profiles = data[view]['profiles_by_fold']
                paper2.check_folds(profiles, count)
                for k, record in enumerate(profiles):
                    expected[k] = _fold_widths(record, {view: width}, f'{dataset} fold {k}')[view]
                    if record['profile']['intrinsic_dim']['nominal_dim'] != expected[k]:
                        raise ValueError(f'Wrong c01 training view for {dataset} {view} fold {k}')
            for model, result in fitted.items():
                rows = result['per_fold']
                paper2.check_folds(rows, count)
                scores = [paper2._score(row, 'held_out_score') for row in rows]
                offered = (result['n_features_offered_per_fold'] if view in training_views.RULES
                           else [result['n_features_offered']] * count)
                if (not _metric(result, info) or offered != expected
                        or result['n_features_fitted_per_fold'] != expected
                        or result['fold_scores'] != scores
                        or paper2._score(result, 'score_mean') != float(np.mean(scores))
                        or (count > 1 and paper2._score(result, 'score_std') != float(np.std(scores)))
                        or (count == 1 and result['score_std'] is not None)
                        or any(row['n_features_fitted'] != n or row['n_held_out'] != size
                               or not _positive(row['n_train'])
                               or (total is not None and row['n_train'] + size != total)
                               for row, size, n in zip(rows, sizes, expected))):
                    raise ValueError(f'Inconsistent c01 scores for {dataset} {view} {model}')
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError(f'Incomplete c01 result for {dataset} ({exc})') from exc


def _task_scores(item, dataset, n_val, mutation_groups=None):
    if dataset in paper2.CHEMBL:
        paper2._score(item, 'mae')
    if dataset in paper2.TZ:
        return paper2.check_mutation_scores(item['by_mutation_count'], n_val,
                                            expected=mutation_groups)


def _training_scores(record, dataset, models, budgets):
    from experiments.complexity.c02_complexity_grid import CONFIGURATION_FIELDS, _selected_config
    from experiments.papers import budget_selection
    from kirby.registry import require

    lower = require(dataset).lower_is_better
    better = min if lower else max
    configs = {model: [] for model in models}
    expected = set(selected_features.conditions(dataset))
    best, by_method = {}, {}
    for result in record['configs']:
        # The writer needs these fields when combining checkpoints. A missing
        # field must be repaired at fold level before the summary is built.
        if (not all(key in result for key in CONFIGURATION_FIELDS)
                or 'n_features' not in result or result.get('error')):
            raise ValueError(f'Incomplete c02 configuration for {dataset} fold {record["fold"]}')
        # Only evaluated configurations contribute. Pruning can leave
        # different configurations on different outer folds.
        pair = result['model'], result['budget']
        if pair[0] not in models or pair[1] not in budgets:
            raise ValueError(f'Unexpected c02 configuration for {dataset}: {pair}')
        score = result['score_mean']
        if type(score) in (int, float) and math.isfinite(score):
            method = result.get('aug_condition', 'none')
            if method not in expected:
                raise ValueError(f'Unexpected c02 augmentation for {dataset}')
            configs[pair[0]].append(result)
            best[pair] = better(best.get(pair, score), score)
            scores = by_method.setdefault(pair, {})
            scores[method] = better(scores.get(method, score), score)
    if (len(best) != len(models) * len(budgets)
            or any(set(s) != expected for s in by_method.values())):
        raise ValueError(f'Missing c02 training scores for {dataset} fold {record["fold"]}')
    if len(expected) > 1:
        for (model, budget), scores in by_method.items():
            table = record['heatmap'][model]
            summary = table.get(budget) or table[str(budget)]
            tied = sorted(m for m, score in scores.items() if score == best[model, budget])
            if summary.get('aug_condition') not in tied or summary.get('tied_conditions') != tied:
                raise ValueError(f'Inconsistent c02 winning condition for {dataset} {model} {budget}')
    additional, scores = budget_selection.c02(dataset, record['fold'])
    if (('c33_training_scores' in record) != (scores is not None)
            or record.get('c33_training_scores') != scores):
        raise ValueError(f'Different C33 scores for {dataset} fold {record["fold"]}')
    for model in models:
        first = record['standard_selection'][model]['hybrids'][0]
        tested = dict(first, model=model, score_mean=paper2._score(first, 'train_score'))
        candidates = configs[model] + [r for r in additional if r['model'] == model]
        winner = _selected_config(tested, candidates, lower)
        saved = record['best_by_model'][model]
        table = record['heatmap'][model]
        if winner in additional:
            summary = winner
        else:
            summary = table.get(first['budget']) or table[str(first['budget'])]
        if (any(saved[k] != winner[k] for k in (*CONFIGURATION_FIELDS, 'score_mean', 'n_features'))
                or saved.get('aug_condition', 'none') != first['aug_condition']
                or summary.get('aug_condition', 'none') != first['aug_condition']
                or summary['n_features'] != winner['n_features']):
            raise ValueError(f'Inconsistent c02 winning hybrid for {dataset} {model} fold {record["fold"]}')
    return best


def validate_c02_fold(record, dataset, index, count, n_train, n_val, models, widths, *, saved=False):
    """Use the same requirements for a checkpoint, a new fit and the final report."""
    from experiments import _shared
    from experiments.complexity.c02_complexity_grid import SEED
    from kirby.find_best_hybrid import nested_cv_cache_namespace

    budgets = _shared.FULL_BUDGETS
    fit_coverage.validate_fold('c02', record, models, budgets)
    try:
        if (record['fold'] != index or record['n_train'] != n_train or record['n_val'] != n_val
                or not _positive(n_val) or record['selection_scope'] != 'fold_train_rows'
                or record['cache_namespace'] != nested_cv_cache_namespace(index, count, SEED)
                or not widths or any(not _positive(w) for w in widths.values())):
            raise ValueError(f'Different c02 fold or views for {dataset} fold {index}')
        widths = _fold_widths(record, widths, f'{dataset} fold {index}')
        width = sum(widths.values())
        best = _training_scores(record, dataset, models, budgets)
        from experiments.papers import budget_selection
        for b, results in record['pca'].items():
            if int(b) not in budgets and any(r['n_components'] != min(int(b), width, n_train - 1)
                                             for r in results.values()):
                raise ValueError(f'Wrong PCA width for a C33 selection on {dataset} fold {index}')
        for budget in budgets:
            key = str(budget) if saved else budget
            expected = min(budget, width, n_train - 1)
            for model in models:
                pca = record['pca'][key][model]
                if not _positive(pca['n_components']) or pca['n_components'] != expected:
                    raise ValueError(f'Wrong PCA width for {dataset} fold {index} {model} at {budget} features')
                if paper2._score(record['heatmap'][model][key], 'score') != best[model, budget]:
                    raise ValueError(f'Inconsistent c02 training score for {dataset} {model} at {budget} features')
        mutation_groups = None
        for model in models:
            selected = record['standard_selection'][model]
            base, hybrids = selected['base'], selected['hybrids']
            if (len(base) > _shared.STANDARD_N_BASE
                    or (len(base) < _shared.STANDARD_N_BASE and not selected['base_shortfall'])
                    or len({item['rep'] for item in base}) != len(base)
                    or len(hybrids) > _shared.STANDARD_N_HYBRIDS
                    or (len(hybrids) < _shared.STANDARD_N_HYBRIDS
                        and not selected['hybrids_skipped_identical_features'])):
                raise ValueError(f'Incomplete c02 selection for {dataset} fold {index} {model}')
            for i, item in enumerate(base, 1):
                if item['slot'] != f'base{i}' or item['n_features'] != widths[item['rep']]:
                    raise ValueError(f'Wrong c02 base view for {dataset} fold {index} {model}')
            for i, item in enumerate(hybrids, 1):
                eligible = (item['budget'] in budgets or budget_selection.matches(
                    index, model, item, item['train_score']))
                if (item['slot'] != f'hybrid{i}' or not eligible
                        or not _positive(item['n_features_built'])
                        or item['aug_condition'] not in selected_features.conditions(dataset)):
                    raise ValueError(f'Wrong c02 hybrid for {dataset} fold {index} {model}')
                if len(selected_features.conditions(dataset)) > 1:
                    selected_features.check_counts(item, widths, item['aug_condition'],
                                                   item['budget'], item['n_features_built'],
                                                   where=f'c02 {dataset} fold {index} {model}')
            for item in base + hybrids:
                paper2._score(item, 'train_score')
                mutation_groups = _task_scores(item, dataset, n_val, mutation_groups)
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError(f'Incomplete c02 fold {index} for {dataset} ({exc})') from exc


def validate_c02(data, dataset, count, models):
    import numpy as np

    from experiments import _shared
    from experiments.complexity.c02_complexity_grid import RESULT_FORMAT, _configuration_means

    try:
        views = _views(dataset)
        if (data['result_format'] != RESULT_FORMAT or data['models_dropped']
                or data['selection_scope'] != 'fold_train_rows'
                or data['budgets'] != _shared.FULL_BUDGETS or data['pca_representations'] != views
                or any(data[key] != count for key in ('n_outer_folds', 'n_outer_folds_asked',
                                                       'n_outer_folds_scored'))):
            raise ValueError(f'Wrong c02 views, models, budgets or split for {dataset}')
        widths = {name: data['rep_dims'][name] for name in views}
        folds = data['per_fold']
        total = _check_folds(data, [f['n_val'] for f in folds])
        for index, fold in enumerate(folds):
            n_train = total - fold['n_val'] if total is not None else fold['n_train']
            validate_c02_fold(fold, dataset, index, count, n_train, fold['n_val'],
                              models, widths, saved=True)
        # c09 reads these means independently of c02's per-fold scores.
        expected = _configuration_means(folds)
        if len(expected) != len(data['configs']):
            raise ValueError(f'Missing c02 configurations for {dataset}')
        for original, stored in zip(expected, data['configs']):
            if not original['fold_scores'] and math.isnan(stored['score_mean']):
                # The writer uses NaN for a configuration without a score.
                # Compare the other fields without mutating the saved record.
                original = dict(original, score_mean=None)
                stored = dict(stored, score_mean=None)
            if original != stored:
                raise ValueError(f'Inconsistent c02 scores supplied to c09 for {dataset}')
        for key in map(str, _shared.FULL_BUDGETS):
            for model in models:
                entries = [fold['pca'][key][model] for fold in folds]
                scores = [item['heldout_score'] for item in entries]
                components = [item['n_components'] for item in entries]
                if (data['pca_baseline_fold_scores'][key][model] != scores
                        or data['pca_baseline_widths'][key][model] != components
                        or data['pca_baselines'][key][model] != float(np.mean(scores))):
                    raise ValueError(f'Inconsistent c02 PCA scores for {dataset} {model} at {key} features')
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise ValueError(f'Incomplete c02 result for {dataset} ({exc})') from exc
