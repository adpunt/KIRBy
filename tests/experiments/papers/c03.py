"""Compare the budgets selected in C02 with the properties of each dataset.

The prediction scores come from C02. Descriptors describe all samples in the
original views, as in c03_cross_dataset_transfer. They never select features,
budgets or models for a prediction.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


KEY = 'c03'
DESCRIPTORS = ('erank', 'participation_ratio', 'n_over_erank', 'C1', 'C2', 'L1', 'S3')


def _groups(settings):
    from experiments.papers import plan

    request = (settings.get('paper2') or {}).get(KEY)
    if request is None:
        return {}
    if not isinstance(request, dict) or set(request) - {'groups', 'min_datasets'}:
        raise ValueError('Check paper2.c03.groups and paper2.c03.min_datasets')
    groups = request.get('groups')
    if groups is None:
        return {}
    if not isinstance(groups, dict) or not groups:
        raise ValueError('Expected named groups of prediction tasks in paper2.c03.groups')
    for name, members in groups.items():
        if (not isinstance(name, str) or not name.strip()
                or not isinstance(members, list) or not members
                or any(not isinstance(task, str) or task not in plan.PAPER2_DATASETS for task in members)
                or len(set(members)) != len(members)):
            raise ValueError(f'Check paper2.c03.groups.{name} for distinct registered Paper 2 tasks')
    return groups


def tasks(settings):
    """Each requested task is needed once, even when it belongs to several groups."""
    return sorted({task for members in _groups(settings).values() for task in members})


def hold(settings, rows):
    from experiments.papers import ledger

    try:
        names = tasks(settings)
    except ValueError as exc:
        return str(exc)
    if not names:
        return 'waiting for paper2.c03.groups'
    request = settings['paper2'][KEY]
    if 'min_datasets' not in request:
        return 'waiting for paper2.c03.min_datasets'
    minimum = request['min_datasets']
    if minimum is not None and (type(minimum) is not int or minimum < 2):
        return 'Expected a minimum of at least two datasets or an explicit null for no extra minimum'
    if settings.get('experiments_search') != 'pruned':
        return 'C03 requires C02 from the main pruned searches'
    for task in names:
        if task not in rows or rows[task].get('dataset') != task or task in settings.get('future_work', ()):
            return f'C03 needs {task} in this run'
        for step, unit in (('reps', 'reps'), ('paper2', 'c02')):
            stage = ledger.PapersLedger.stage_of(rows[task], step)
            if not stage or stage['units'].get(unit, {}).get('status') != 'ok':
                return f'C03 is waiting for {task} {unit}'
    return None


def command(python, root):
    return [python, '-u', str(Path(__file__).resolve()), '--run', str(root)]


def result_file(root):
    return Path(root) / 'comparisons' / 'c03.json'


def _model(row, model):
    """Use the training scores for selection and preserve exact ties across conditions."""
    best = min if row['lower_is_better'] else max
    folds = []
    for fold in row['per_fold']:
        table = fold['heatmap'][model]
        score = best(entry['score'] for entry in table.values())
        winners = {int(b): entry.get('tied_conditions', ['none'])
                   for b, entry in table.items() if entry['score'] == score}
        selection = fold['standard_selection'][model]
        hybrid, base = selection['hybrids'][0], selection['base'][0]
        if (hybrid['train_score'] != score
                or hybrid['aug_condition'] not in winners.get(hybrid['budget'], ())):
            raise ValueError(f'C02 training winner differs for {row["dataset"]} {model} fold {fold["fold"]}')
        # The ledger uses the smallest tied budget. C02 can have scored
        # another tied hybrid, so retain its budget beside its actual width.
        folds.append(dict(
            fold=fold['fold'], budget=min(winners), train_score=score,
            tied=[dict(budget=b, conditions=winners[b]) for b in sorted(winners)],
            scored_budget=hybrid['budget'], aug_condition=hybrid['aug_condition'],
            n_features_built=hybrid['n_features_built'], heldout_score=hybrid['heldout_score'],
            base=base['rep'], base_heldout_score=base['heldout_score']))
    return dict(budget=statistics.median(f['budget'] for f in folds),
                dim=statistics.median(f['n_features_built'] for f in folds), per_fold=folds)


def _variance(group):
    """One value per dataset and model. A dataset can have more than two models."""
    by_task = {name: [m['budget'] for m in row['models'].values()] for name, row in group.items()}
    all_values = [x for values in by_task.values() for x in values]
    if len(group) < 2 or not any(len(v) > 1 for v in by_task.values()):
        return dict(reason='Need two datasets and one with at least two models')
    mean = statistics.mean(all_values)
    total = sum((x - mean) ** 2 for x in all_values)
    between = sum(len(v) * (statistics.mean(v) - mean) ** 2 for v in by_task.values())
    within = sum(sum((x - statistics.mean(v)) ** 2 for x in v) for v in by_task.values())
    return dict(n_values=len(all_values), ss_total=total, ss_dataset=between,
                ss_model_within_dataset=within, pct_dataset=100 * between / total if total else None,
                pct_model_within_dataset=100 * within / total if total else None)


def _group(group, minimum):
    from scipy.stats import spearmanr

    def correlation(x, y):
        if len(set(x)) == 1 or len(set(y)) == 1:
            return None
        return float(spearmanr(x, y).statistic)

    by_model = {}
    for model in sorted({m for row in group.values() for m in row['models']}):
        members = sorted(task for task, row in group.items() if model in row['models'])
        record = dict(datasets=members, n_datasets=len(members), descriptors={})
        by_model[model] = record
        if len(members) < 2 or (minimum is not None and len(members) < minimum):
            record['reason'] = 'Too few datasets for this model'
            continue
        scores = [group[t]['models'][model] for t in members]
        for field in DESCRIPTORS:
            values = [group[t]['complexity'][field] for t in members]
            record['descriptors'][field] = dict(
                rho_vs_budget=correlation(values, [s['budget'] for s in scores]),
                rho_vs_dim=correlation(values, [s['dim'] for s in scores]))
    return dict(by_model=by_model, budget_variance=_variance(group))


def _input_identity(task, data, views):
    """Match the search loader, including tasks searched using one mean per molecule."""
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import search_inputs, training_views

    if task in MOLECULE_MEAN_SEARCH_DATASETS:
        from experiments.noise.noise_helpers import molecule_mean_data
        data = molecule_mean_data(data, task)
        if data is None:
            raise ValueError(f'Missing molecule groups for {task}')
        views = training_views.prepare(data, data['reps'])
    return dict(labels_sha256=search_inputs.digest(data['labels']),
                groups_sha256=search_inputs.digest(data['groups']),
                views_sha256={key: x.source if isinstance(x, training_views.TrainingView)
                              else search_inputs.digest(x) for key, x in views.items()})


def _check_searches(root, settings, task, identity):
    from experiments.papers import pruned_winners

    for fold in range(settings['n_outer_folds']):
        source = pruned_winners.load(root, settings, task, fold, method='none')['input_record']
        for key in ('labels_sha256', 'groups_sha256', 'views_sha256'):
            if source[key] != identity[key]:
                raise ValueError(f'{task} {key} differs from the main search on fold {fold}')


def _describe(root, settings, task, scores):
    """Load one task at a time and verify the samples and views against C02."""
    import numpy as np
    from experiments import _shared
    from experiments.complexity.c02_complexity_grid import SEED
    from experiments.papers import ledger, representation_cache, training_views
    from kirby.find_best_hybrid import nested_cv_outer_folds

    cache = ledger.search_cache(settings, 'pruned')
    representation_cache.check_complete(settings['cache_dir'], task, cache)
    names = scores['pca_representations']
    data = _shared.load_data(task, rep_preset='all', rep_names=names)
    folder = Path(cache) / 'rep_cache' / representation_cache.folder_name(task)
    representation_cache.verify_loaded(folder, names, data)
    original = scores['input_fingerprint']
    actual = _shared.input_fingerprint(data)
    for field in ('n_samples', 'labels_hash', 'groups_hash', 'reps', 'distance_metric'):
        if actual[field] is None or actual[field] != original[field]:
            raise ValueError(f'{task} {field} differs from C02')
    reps = training_views.prepare(data, data['reps'])
    identity = _input_identity(task, data, reps)
    _check_searches(root, settings, task, identity)
    if training_views.RULES.keys() & reps.keys():
        folds = nested_cv_outer_folds(reps, data['labels'], data['groups'], settings['n_outer_folds'],
                                      SEED, data['task_type'])
        if len(folds) != len(scores['per_fold']):
            raise ValueError(f'{task} folds differ from C02')
        for k, (train, _) in enumerate(folds):
            matched = training_views.fold_details(training_views.for_fold(reps, train))
            if any(scores['per_fold'][k].get(field) != value for field, value in matched.items()):
                raise ValueError(f'C03 views differ from C02 for {task} fold {k}')
        # One descriptive matrix for this task. Never join different folds'
        # columns or write these values to a cache used for prediction.
        reps = training_views.for_fold(reps, np.arange(len(data['labels'])))
    details = _shared.compute_dataset_complexity(reps, np.asarray(data['labels']), include_mle=False)
    return identity, {k: details[k] for k in ('n_samples', 'n_features', *DESCRIPTORS)}


def _ready(root, settings):
    from experiments.papers import ledger

    current = ledger.PapersLedger(root)
    current.load()
    if current.state.get('kind') != 'papers':
        raise ValueError('Expected a Papers run for C03')
    why = hold(settings, current.state['rows'])
    if why:
        raise ValueError(why)
    if current.settings() != settings:
        raise ValueError('Settings changed while checking C03')
    return current


def _source(root, task):
    from experiments.papers import full_check, plan

    path = plan.result_file(root, 'paper2', task, 'c02')
    full_check._plain(root, path)
    return path


def _results(settings, by_task):
    request = settings['paper2'][KEY]
    groups = {name: _group({t: by_task[t] for t in members}, request['min_datasets'])
              for name, members in _groups(settings).items()}
    result = dict(result_status='ok', experiment=KEY, request=request, tasks=by_task,
                  descriptor_scope='whole_dataset', selection_scope='fold_train_rows',
                  s3_excludes_self=True,
                  undefined_correlation='constant descriptor or constant budget or width', groups=groups)
    result['sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return result


def validate(data, root, settings):
    """Check the exact C02 files and totals without loading large matrices during an audit."""
    from experiments.papers import pretraining_inputs, selected_features

    _ready(root, settings)
    try:
        if sorted(data['tasks']) != tasks(settings):
            raise ValueError('Different C03 prediction tasks')
        for task, saved in data['tasks'].items():
            expected = selected_features.expected(settings, task, 'paper2', 'c02')
            if expected != saved['conditions']:
                raise ValueError(f'Different C02 search conditions for {task}')
            if saved['c02_sha256'] != pretraining_inputs.checked_digest(_source(root, task)):
                raise ValueError(f'Changed C02 result for {task}')
            _check_searches(root, settings, task, saved['inputs'])
            values = saved['complexity']
            if any(type(values[k]) not in (float, int) or not math.isfinite(values[k]) for k in DESCRIPTORS):
                raise ValueError(f'Incomplete C03 descriptors for {task}')
        if data != _results(settings, data['tasks']):
            raise ValueError('Different C03 settings, scores or correlations')
    except (KeyError, AttributeError, IndexError, TypeError) as exc:
        raise ValueError(f'Incomplete C03 result. {exc}') from exc


def run(root, settings):
    from experiments.papers import selected_features

    current = _ready(root, settings)
    by_task = {}
    for task in tasks(settings):
        path = _source(root, task)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        scores = json.loads(raw)
        del raw
        current.validate_result(path, task, 'paper2', 'c02', scores)
        print(f'C03 | {task} | checked C02 and computing dataset descriptors', flush=True)
        identity, complexity = _describe(root, settings, task, scores)
        by_task[task] = dict(c02_sha256=digest, metric=scores['metric_name'],
                             lower_is_better=scores['lower_is_better'],
                             conditions=selected_features.expected(settings, task, 'paper2', 'c02'),
                             models={model: _model(scores, model) for model in scores['models']},
                             inputs=identity, complexity=complexity)
        del scores
    return _results(settings, by_task)


def main(argv=None):
    from experiments.papers import full_check, ledger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    root = parser.parse_args(argv).run.resolve()
    settings = ledger.read_settings(root)
    active = os.environ.get('KIRBY_PAPERS_RUN')
    if settings['open'].get('paper2') is not True or not active or Path(active).resolve() != root:
        raise ValueError('Run C03 through an open Paper 2 ledger')
    result = run(root, settings)
    validate(result, root, settings)
    full_check._save(root, result_file(root), result)
    print(f"C03 | {len(result['tasks'])} prediction tasks | {len(result['groups'])} groups")


if __name__ == '__main__':
    main()
