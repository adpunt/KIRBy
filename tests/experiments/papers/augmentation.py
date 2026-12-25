"""Paper 2 augmentation settings and checks, separate from the main search."""
import json
import os
from pathlib import Path


VARIABLE = 'KIRBY_C21_COMPARISON'
VERSION = 'c21_training_samples_2026_12_24'
OTHER_VIEWS = 'other_views'
NO_ENGINEERED = 'No engineered augmentation features are registered for this prediction task.'


def _positive(value):
    return type(value) is int and value > 0


def views_for(task):
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM
    return DATASET_REPS[REP_LIST_FROM.get(task, task)]


def request(settings, task):
    """Read only settings supplied for this prediction task."""
    options = settings.get('paper2') or {}
    choices = options.get('c21_admission')
    methods = choices.get(task) if isinstance(choices, dict) else None
    if (not isinstance(methods, list) or not methods
            or any(m not in ('capped', 'uncapped', 'all') for m in methods)
            or len(set(methods)) != len(methods)):
        raise ValueError(f'waiting for paper2.c21_admission.{task}')
    comparisons = options.get('c21_comparison')
    comparison = comparisons.get(task) if isinstance(comparisons, dict) else None
    if not isinstance(comparison, dict):
        raise ValueError(f'waiting for paper2.c21_comparison.{task}')
    fields = {'view', 'hybrid', 'n_seeds', 'top_n'}
    views = views_for(task)
    if not views.get('augmentation'):
        # Only an explicit request can run the comparison that is defined
        # without engineered features. Missing files never select this path.
        if comparison.get('sources') != OTHER_VIEWS:
            raise ValueError(f'{NO_ENGINEERED} Choose the other views explicitly for {task}')
        if len(set(views['general'])) < 2:
            raise ValueError(f'C21 needs a second general view for {task}')
        fields.add('sources')
    if 'all' in methods:
        fields.add('augmentation_budget')
    if any(m != 'all' for m in methods):
        fields.update(('candidate_ranking', 'max_candidates'))
    if comparison.get('hybrid') == 'fixed':
        fields.add('hybrid_budgets')
        budgets = comparison.get('hybrid_budgets')
        if (not isinstance(budgets, list) or not budgets or not all(map(_positive, budgets))
                or len(set(budgets)) != len(budgets)):
            raise ValueError(f'Check the fixed C21 hybrid budgets for {task}')
    elif comparison.get('hybrid') != 'pruned_winner':
        raise ValueError(f'Choose the fixed hybrid or the pruned winner for {task}')
    else:
        from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
        if task in MOLECULE_MEAN_SEARCH_DATASETS:
            raise ValueError(
                f'{task} C21 uses individual measurements. The pruned winner used one mean '
                'per molecule. Choose how to select a hybrid for the measurement folds.')
    if set(comparison) != fields:
        raise ValueError(f'Check C21 settings {sorted(fields.symmetric_difference(comparison))} for {task}')
    for name in fields & {'top_n', 'n_seeds', 'max_candidates', 'augmentation_budget'}:
        if not _positive(comparison[name]):
            raise ValueError(f'Check C21 {name} for {task}')
    if ('candidate_ranking' in fields and comparison['candidate_ranking']
            not in ('residual_correlation', 'rf_importance')):
        raise ValueError(f'Check the C21 candidate ranking for {task}')
    if comparison['view'] not in views['general']:
        raise ValueError(f'Choose a registered single view for {task}')
    return dict(methods=methods, **comparison)


def from_environment(task):
    if os.environ.get('KIRBY_PAPER2_TASK') != task:
        raise ValueError(f'C21 was requested for a different task than {task}')
    comparison = json.loads(os.environ.get(VARIABLE, 'null'))
    methods = os.environ.get('KIRBY_C21_STRATEGIES', '').split(',')
    return {'c21_admission': {task: methods}, 'c21_comparison': {task: comparison}}


def arguments(task):
    options = request({'paper2': from_environment(task)}, task)
    return dict(base_reps=[options['view']], strategies=options['methods'],
                paper_comparison=options, **{
                    k: v for k, v in options.items() if k not in ('view', 'hybrid', 'methods', 'sources')})


def single_conditions(top_n, *, other_views_only=False):
    if other_views_only:
        return (f'C_topreps_n{top_n}', f'R_rand_n{top_n}')
    return ('B_aug', f'C_topreps_n{top_n}', f'D_both_n{top_n}',
            f'R_rand_n{top_n}', 'R_randaug')


ENGINEERED = 'engineered features alone'
TOP_FEATURES = 'top features from other views alone'
BOTH = 'both sources together'


def source_gaps(*, full_view, fixed_hybrid, other_views_only):
    """Compare the two starting points independently against the Paper 2 outline."""
    required = (TOP_FEATURES,) if other_views_only else (ENGINEERED, TOP_FEATURES, BOTH)
    if all(source in full_view and source in fixed_hybrid for source in required):
        return ''
    scope = ('no engineered features registered | other views require an explicit choice'
             if other_views_only else 'engineered features registered')
    gaps = [scope]
    for start, covered in (('full view', full_view), ('fixed hybrid', fixed_hybrid)):
        missing = [source for source in required if source not in covered]
        if missing:
            gaps.append(f'{start} missing ' + ', '.join(missing))
        else:
            gaps.append(f'{start} covers ' + ', '.join(required))
    return ' | '.join(gaps)


def writer_gaps(*, other_views_only):
    """Preview supported comparisons independently of settings and job status."""
    return source_gaps(full_view={TOP_FEATURES} if other_views_only else {ENGINEERED, TOP_FEATURES, BOTH},
                       fixed_hybrid=set() if other_views_only else {ENGINEERED},
                       other_views_only=other_views_only)


def _source_evidence(data):
    """Match the writer's conditions and recorded offers, including zero additions."""
    spec = data['paper2_comparison']
    top_n = spec['top_n']
    engineered = set(data['aug_reps']) - {spec['view']}
    other = set(data['base_dims']) - {spec['view']}
    # The writer records the real sources from _build_conditions before adding decoy donors.
    # The baseline and random controls cannot supply any of these comparisons.
    offers = {'B_aug': (ENGINEERED, engineered),
              f'C_topreps_n{top_n}': (TOP_FEATURES, other),
              f'D_both_n{top_n}': (BOTH, engineered | other)}
    full_view = {}
    for condition, (source, donors) in offers.items():
        names = sorted(donors)
        full_view[source] = {
            (item['model'], item['augmentation_strategy']) for item in data['rep_results']
            if item['condition'] == condition and item['aug_status'] == 'ok'
            and names and item.get('aug_pool_reps') == names}

    # H1 offers engineered features only. H0 is the unchanged hybrid, including
    # when no engineered features are registered.
    fixed_hybrid = {ENGINEERED: set()}
    for item in data['hybrid_results']:
        method = item['augmentation_strategy']
        if (method in spec['methods'] and item['aug_status'] == 'ok'
                and item.get('condition_family') == f'H1_hybrid_aug__{method}'
                and data['aug_reps'] and item.get('aug_pool_reps') == data['aug_reps']):
            fixed_hybrid[ENGINEERED].add((item['model'], method, item['budget']))
    return full_view, fixed_hybrid


def result_gaps(data):
    """Check source coverage after _check_c21 has verified the comparisons and folds."""
    spec = data['paper2_comparison']
    full_view, fixed_hybrid = _source_evidence(data)
    expected = {(model, method) for model in data['models'] for method in spec['methods']}
    # A pruned winner records its selected budget inside each fold.
    budgets = spec['hybrid_budgets'] if spec['hybrid'] == 'fixed' else [None]
    hybrids = {(model, method, b) for model, method in expected for b in budgets}
    return source_gaps(
        full_view={source for source, seen in full_view.items() if expected <= seen},
        fixed_hybrid={source for source, seen in fixed_hybrid.items() if hybrids <= seen},
        other_views_only=spec.get('sources') == OTHER_VIEWS)


def _source(root, task, fold):
    from experiments.papers import ledger, pruned_winners

    return pruned_winners.load(root, ledger.read_settings(root), task, fold, method='none')


def _check_winner(source, task, model, bp, score):
    winner = source['models'][model]
    budget = bp['budget']
    choice = {k: bp.get(k) for k in ('allocation_method', 'importance_method',
                                      'internal_evaluator', 'rep_count')}
    if (budget not in winner['top_budgets'] or score != winner['score']
            or choice not in winner['budgets'][str(budget)]['winners']):
        raise ValueError(f'C21 differs from the pruned winner for {task} {model}')


def check_sources(data, task, directory):
    if data['paper2_comparison']['hybrid'] != 'pruned_winner':
        return
    if directory is None:
        raise ValueError('C21 needs the run containing its pruned folds')
    root = Path(directory).parent
    for i in range(data['n_folds']):
        source = _source(root, task, i)
        for item in data['hybrid_results']:
            record = item['per_fold'][i]
            if record.get('source_sha256') != source['source_sha256']:
                raise ValueError(f'Changed C21 search for {task} fold {i}')
            _check_winner(source, task, item['model'], record['original_blueprint'],
                          record['training_rows_score'])


def prepare(data, views, folds, task, models, metric, comparison):
    """Fit the views once per split. Read each winning hybrid once for both fits."""
    from experiments._shared import fold_standard_selection
    from experiments.papers import training_views

    inputs = training_views.prepare(data, views)
    fitted = [training_views.for_fold(inputs, train) for train, _ in folds]
    if comparison['hybrid'] == 'fixed':
        return fitted, None
    if os.environ.get('KIRBY_PAPERS_CLEAN_READ') != '1':
        raise ValueError('C21 needs the verified pruned searches')
    winners = []
    for i, (train, _) in enumerate(folds):
        source = _source(Path(os.environ['KIRBY_PAPERS_RUN']), task, i)
        selected = fold_standard_selection(
            fitted[i], data['labels'], data['groups'], train_idx=train, fold_i=i,
            n_outer_folds=len(folds), dataset_name=task, models=list(models),
            task_type=data['task_type'], metric=metric, n_base=1, n_hybrids=1,
            augmentations=data.get('augmentations'), original_only=True,
            require_complete_search=True)
        chosen = {}
        for model in models:
            entries = (selected.get(model) or {}).get('hybrids') or []
            if len(entries) != 1 or entries[0].get('signature_error'):
                raise ValueError(f'Missing C21 winner for {task} fold {i} {model}')
            entry = entries[0]
            bp = entry['blueprint']
            if (entry['aug_condition'] != 'none' or bp.augmentation_strategy != 'none'
                    or bp.forced_augmentations or bp.objective != 'predictive'
                    or bp.metric != metric or bp.task_type != data['task_type']):
                raise ValueError(f'Unexpected C21 winner for {task} fold {i} {model}')
            _check_winner(source, task, model, bp.to_dict(), entry['score_mean'])
            chosen[model] = dict(entry, source_sha256=source['source_sha256'])
        winners.append(chosen)
    return fitted, winners
