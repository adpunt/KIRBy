"""Paper 2 comparisons with one result per prediction task."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCAFFOLD = 'opig_scaffold_hybrid'
CENSUS = 'opig_shared_vectors_census'
REMEDY = 'opig_shared_vectors_remedy'
CGR = 'opig_cgr_comparison'
SCRIPTS = (SCAFFOLD, CENSUS, REMEDY, CGR)
CHEMBL = ('chembl_qsar_d2', 'chembl_qsar_fxa', 'chembl_qsar_mpro')
TZ = ('tz_her2_binary', 'tz_her2_multiclass')
META_TOP_N = 5  # PAPER_2_OUTLINE.md, 2026-11-05


def meta_decisions():
    """Adelaide, 2026-11-05 in PAPER_2_OUTLINE.md. Tasks and learners remain separate."""
    return dict(candidate_models=['rf', 'dnn', 'lightgbm', 'svm', 'gp', 'xgboost', 'ngboost'],
                net_sizes=['dnn_small', 'dnn_wide'], inner_folds=5, min_rows=500)


def meta_settings_hold(settings):
    cfg = settings.get('meta_learner')
    if not isinstance(cfg, dict):
        return 'Missing meta_learner settings'
    for field, decided in meta_decisions().items():
        value = cfg.get(field)
        if isinstance(decided, list):
            valid = (isinstance(value, list) and all(isinstance(v, str) for v in value)
                     and sorted(value) == sorted(decided))
        else:
            valid = type(value) is int and value == decided
        if not valid:
            return f'Expected meta_learner.{field} to match Paper 2 ({decided})'
    return None


def meta_fold_hold(settings, c02, fold):
    """Check the worker's model limits against the recorded outer training set."""
    from kirby.find_best_hybrid import DEFAULT_MODELS

    saved = c02['per_fold']
    if fold >= len(saved) or saved[fold].get('fold') != fold:
        return f'No verified c02 result on fold {fold}'
    n = saved[fold].get('n_train')
    held_out = saved[fold].get('n_val')
    if any(type(size) is not int or size < 1 for size in (n, held_out)):
        return f'Missing c02 training or held-out sample count on fold {fold}'
    cfg = settings['meta_learner']
    if n + held_out < cfg['min_rows']:
        return f"Fewer than {cfg['min_rows']} samples in c02"
    missing = []
    for name in cfg['candidate_models'] + cfg['net_sizes']:
        if name not in DEFAULT_MODELS:
            missing.append(f'{name} is unavailable')
            continue
        limit = DEFAULT_MODELS[name].get('_max_samples')
        if limit is not None and n > limit:
            missing.append(f'{name} accepts at most {limit} training samples')
    if missing:
        return f"c02 fold {fold} has {n} training samples. " + '. '.join(missing)
    return None


def mutation_sizes(mutations, n_samples):
    """Number of held-out HER2 samples for each observed mutation count."""
    import numpy as np
    counts = np.asarray(mutations)
    if (np.ma.is_masked(mutations) or counts.shape != (n_samples,) or n_samples <= 0
            or counts.dtype.kind not in 'iuf' or (counts < 0).any()
            or (counts.dtype.kind == 'f' and (not np.isfinite(counts).all()
                                            or (counts != np.floor(counts)).any()))):
        raise ValueError('HER2 requires one nonnegative integer mutation count per sample')
    values, sizes = np.unique(counts, return_counts=True)
    return {str(int(v)): int(n) for v, n in zip(values, sizes)}


def check_mutation_scores(scores, n_samples, *, expected=None):
    """Check all HER2 groups, including those with an undefined metric."""
    if not isinstance(scores, dict) or not scores:
        raise ValueError('Missing HER2 scores by mutation count')
    sizes = {}
    for count, item in scores.items():
        if (not isinstance(count, str) or not count.isascii() or not count.isdecimal()
                or (len(count) > 1 and count.startswith('0'))
                or not isinstance(item, dict) or type(item.get('n_samples')) is not int
                or item['n_samples'] <= 0 or item.get('error') or 'heldout_score' not in item):
            raise ValueError('Invalid HER2 mutation group')
        sizes[count] = item['n_samples']
        value, reason = item['heldout_score'], item.get('reason')
        if value is None:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('Unexplained missing HER2 score by mutation count')
        elif type(value) not in (float, int) or not 0 <= value <= 1 or reason:
            raise ValueError('Invalid HER2 score by mutation count')
    if sum(sizes.values()) != n_samples or (expected is not None and sizes != expected):
        raise ValueError('Inconsistent HER2 sample counts by mutation count')
    return sizes


def task_metrics(dataset, labels, predictions, metric_fn, mutations):
    import numpy as np
    if dataset in CHEMBL:
        return {'mae': float(np.mean(np.abs(np.asarray(labels) - predictions)))}
    if dataset not in TZ:
        return {}
    if np.ma.is_masked(labels) or np.ma.is_masked(predictions):
        raise ValueError('Masked HER2 labels or predictions')
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if (labels.ndim != 1 or predictions.shape != labels.shape
            or any(a.dtype.kind not in 'biuf' or not np.isfinite(a).all()
                   for a in (labels, predictions))):
        raise ValueError('HER2 needs one finite label and prediction per sample')
    sizes = mutation_sizes(mutations, len(labels))
    mutations = np.asarray(mutations)
    scores = {}
    for count in sizes:
        mask = mutations == int(count)
        y, pred = labels[mask], predictions[mask]
        item = {'n_samples': sizes[count], 'heldout_score': None}
        try:
            score = float(metric_fn(y, pred))
        except ValueError:
            if dataset != 'tz_her2_binary' or len(np.unique(y)) != 1:
                raise
            score = float('nan')
        if np.isfinite(score):
            item['heldout_score'] = score
        elif np.isnan(score) and dataset == 'tz_her2_binary' and len(np.unique(y)) == 1:
            item['reason'] = 'metric undefined'
        else:
            raise ValueError(f'Invalid HER2 score for mutation count {count}')
        scores[count] = item
    check_mutation_scores(scores, len(labels), expected=sizes)
    return {'by_mutation_count': scores}


def defaults():
    return {'c16_sweeps': {}, 'c21_admission': {}, 'census_tasks': None, 'meta_learners': None}


def scripts_for(ds, domain, settings=None):
    if domain == 'reaction' and settings:
        from experiments.papers import reaction_comparison
        selected = (settings.get('paper2') or {}).get('cgr_representations') or {}
        if not isinstance(selected, dict) or set(selected).difference(reaction_comparison.TASKS):
            raise ValueError('Check the prediction tasks in paper2.cgr_representations')
        if ds in selected:
            yield CGR
    if ds in ('flab_expression_koenig', 'flab_binding_koenig',
              'flab_expression_adams', 'flab_binding_adams'):
        yield SCAFFOLD
    if domain in ('molecular', 'antibody'):
        yield CENSUS
    if ds in ('herg_ki', 'caco2', 'logd'):
        yield REMEDY


def result_file(root, ds, key):
    name = f'{key}_{ds}' if key == SCAFFOLD else key
    return Path(root) / 'comparisons' / key / ds / (name + '.json')


def _census_hold(ds, settings):
    """Only scheduling and dispatch depend on which counts are unfinished."""
    from experiments.papers import plan

    tasks = (settings.get('paper2') or {}).get('census_tasks')
    if tasks is None:
        return 'waiting for the list of unfinished census prediction tasks'
    # A single string could otherwise select both herg and herg_ki, or
    # both qm9 and qm9_alpha. Use the same list as the experiment plan.
    if (not isinstance(tasks, list)
            or any(not isinstance(t, str) or t not in plan.PAPER2_DATASETS
                   or CENSUS not in scripts_for(t, plan.dataset_info(t)[0]) for t in tasks)
            or len(tasks) != len(set(tasks))):
        return ('Check paper2.census_tasks. List each molecular or antibody '
                'prediction task once using its exact name.')
    if ds not in tasks:
        return 'not selected in paper2.census_tasks'
    return None


def _pending_choice(ds, key, settings):
    if key == CGR:
        from experiments.papers import reaction_comparison
        return reaction_comparison.hold(settings, ds)
    if key == REMEDY:
        from experiments.papers import remedy_results
        try:
            remedy_results.request(settings, ds)
        except ValueError as exc:
            return str(exc)
    if key == SCAFFOLD:
        from experiments.papers import scaffold_results
        try:
            scaffold_results.positions(ds, settings)
        except ValueError as exc:
            return str(exc)
    if key == 'c19':
        from experiments.papers import training_weights_results
        try:
            training_weights_results.request(settings, ds)
        except ValueError as exc:
            return str(exc)


def hold(settings, row, stage, key):
    ds = row['dataset']
    options = settings.get('paper2') or {}
    if key == CENSUS:
        return _census_hold(ds, settings)
    choice = _pending_choice(ds, key, settings)
    if choice:
        return choice
    if key == 'c17':
        from experiments.papers.feature_selection_results import limits
        try:
            limits(settings)
        except ValueError as exc:
            return str(exc)
    if key == SCAFFOLD and ds == 'flab_binding_koenig':
        if stage['units'].get('c02', {}).get('status') != 'ok':
            return 'waiting for Koenig binding c02'
    if key == 'c04' and row.get('task_type') == 'classification':
        return 'Paper 2 lists c04 for regression only'
    if key == 'c16':
        from experiments.decided_grid import decided_models
        sweeps = options.get('c16_sweeps') or {}
        from experiments.papers import regularization_results
        for model in decided_models(ds):
            if model in regularization_results.FAMILY_MODEL.values():
                try:
                    regularization_results.values(model, sweeps)
                except ValueError as exc:
                    return str(exc)
    if key == 'c21':
        from experiments.papers.augmentation import request
        try:
            request(settings, ds)
        except ValueError as exc:
            return str(exc)
    if key.startswith('meta_f') and ds in ((settings.get('meta_learner') or {}).get('datasets') or []):
        if ds in ('flab_binding_adams', 'flab_expression_adams'):
            return 'Adams has 4 training groups for 5 inner folds'
        if not options.get('meta_learners'):
            return 'waiting for paper2.meta_learners'
        minimum = meta_decisions()['min_rows']
        if row.get('n_samples') is not None and int(row['n_samples']) < minimum:
            return f'fewer than {minimum} samples'
    return None


def command(py, root, ds, key, settings, env, *, verify_only=False):
    """Set the experiment options in the worker environment before dispatch."""
    choice = _census_hold(ds, settings) if key == CENSUS else _pending_choice(ds, key, settings)
    # Read-only verification can inspect standalone commands without
    # claiming work, running a script or accepting a result.
    if choice and not (verify_only and key in SCRIPTS):
        raise ValueError(choice)
    options = settings.get('paper2') or {}
    env['KIRBY_PAPER2_TASK'] = ds
    from experiments.papers import reaction_comparison
    env.pop(reaction_comparison.VARIABLE, None)
    if key == CGR:
        output = result_file(root, ds, key)
        env.pop('KIRBY_PAPERS_CLEAN_READ', None)
        cmd = reaction_comparison.command(py, root, ds, settings, env, output, verify_only=verify_only)
        return cmd, env, output.parent
    if key == 'c19':
        from experiments.papers import training_weights_results as weights
        env.pop(weights.VARIABLE, None)
        if weights.request(settings, ds) is not None:
            env[weights.VARIABLE] = json.dumps({ds: options['c19_multiclass'][ds]})
    if key == SCAFFOLD:
        from experiments.papers import scaffold_results
        env.pop(scaffold_results.VARIABLE, None)
        if ds in scaffold_results.ADAMS and not choice:
            env[scaffold_results.VARIABLE] = str(scaffold_results.positions(ds, settings))
    if key == 'c08':
        # Older checkouts read this when selecting a different model.
        env.pop('KIRBY_C08_MISMATCHED_MODELS', None)
    if key.startswith('meta_f'):
        env['KIRBY_PAPER2_META_LEARNERS'] = json.dumps(options.get('meta_learners'))
    if key == 'c16':
        env['KIRBY_C16_SWEEPS'] = json.dumps(options.get('c16_sweeps') or {})
    if key == 'c17':
        from experiments.papers.feature_selection_results import VARIABLES, limits
        # Checking the reduced search request does not execute C17. Keep
        # undecided values absent and block every actual dispatch as before.
        for name in VARIABLES.values():
            env.pop(name, None)
        if not verify_only or options.get('c17_mrmr') is not None:
            for name, value in zip(VARIABLES.values(), limits(settings)):
                env[name] = str(value)
    if key == 'c21':
        from experiments.papers.augmentation import VARIABLE, request
        comparison = request(settings, ds)
        env['KIRBY_C21_STRATEGIES'] = ','.join(comparison.pop('methods'))
        env[VARIABLE] = json.dumps(comparison)
    if key == 's03':
        folder = Path(root) / 'similarity'
        return ([py, '-u', str(HERE.parent / 'run_dataset.py'), 'similarity', ds,
                 '--experiments', key, '--output', str(folder)], env, folder)
    if key not in SCRIPTS:
        return None
    folder = result_file(root, ds, key).parent
    cmd = [py, '-u', str(HERE.parent / (key + '.py')), '--datasets', ds,
           '--output-dir', str(folder)]
    if key == REMEDY:
        from experiments.papers import remedy_results
        env.pop(remedy_results.VARIABLE, None)
        if not choice:
            env[remedy_results.VARIABLE] = remedy_results.request(settings, ds)
        cmd.extend(['--compare', 'A', 'C'])
    return cmd, env, folder


def check_folds(records, count):
    if [r.get('fold') for r in records] != list(range(count)):
        raise ValueError(f'Expected {count} distinct outer folds in order')


def comparison_folds(ds, key, count):
    """Follow the worker's fold list without inheriting a login shell override."""
    from experiments._shared import ALL_FOLDS_DATASETS, OUTER_FOLDS_RUN

    if ds not in ALL_FOLDS_DATASETS:
        count = min(OUTER_FOLDS_RUN.get(key, count), count)
    return list(range(count))


def _score(obj, field='heldout_score'):
    value = (obj or {}).get(field)
    if type(value) not in (int, float) or not math.isfinite(value) or obj.get('error'):
        raise ValueError(f'Missing or invalid {field}')
    return value


def _check_meta(data, settings, count, lower):
    from experiments.papers.meta_learner_summary import verify_augmentation, verify_base_pair
    why = meta_settings_hold(settings)
    if why:
        raise ValueError(why)
    cfg = settings['meta_learner']
    expected = cfg['candidate_models'] + cfg['net_sizes']
    learners = (settings.get('paper2') or {}).get('meta_learners')
    searches = data.get('candidate_searches') or {}
    if (not learners or data.get('learners_requested') != learners
            or data.get('candidates') != expected or set(searches) != set(expected)
            or any(data.get(k) != cfg[k] for k in ('inner_folds', 'min_rows'))
            or data.get('top_n_models') != META_TOP_N
            or data.get('candidates_unavailable') or data.get('n_rows', 0) < cfg['min_rows']
            or data.get('n_outer_folds') != count):
        raise ValueError('Incomplete meta-learner settings or searches')
    verify_augmentation(data, lower)

    # Match the search's alphabetical tie break, in the task's metric direction.
    sign = 1 if lower else -1
    ranked = sorted(searches, key=lambda m: (sign * _score(searches[m], 'score'), m))
    chosen = ranked[:META_TOP_N]
    models = data.get('models') or {}
    if len(chosen) != META_TOP_N or data.get('top_models') != chosen or set(models) != set(chosen):
        raise ValueError('Expected the five best training scores')
    for model in chosen:
        _score(models[model])
    results = data.get('meta_learners') or {}
    if set(results) != set(learners) | {'equal_weights'}:
        raise ValueError('Incomplete meta-learner scores')
    for result in results.values():
        _score(result)
        _score(result, 'train_rows_cv_score')
    best = min(learners, key=lambda m: (sign * results[m]['train_rows_cv_score'], m))
    comparison = data.get('comparison') or {}
    winner = comparison.get('meta_learner_that_counts') or {}
    first = comparison.get('best_model_hybrid') or {}
    pair = comparison.get('best_model_base_pair') or {}
    if (winner.get('name') != best or _score(winner) != _score(results[best])
            or first.get('model') != chosen[0] or _score(first) != _score(models[chosen[0]])
            or _score(comparison.get('plain_average_of_5')) != _score(results['equal_weights'])):
        raise ValueError('Incomplete or inconsistent meta-learner comparisons')
    verify_base_pair(searches, pair, lower)
    _score(pair)


def _check_c04(data, ds, count, settings):
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_search, fast_space_lists, full_space_lists
    # The worker registers the IC50 alias only inside the experiment process.
    views = DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general']
    if (data.get('representations') != sorted(set(views)) or data.get('aug_condition') != 'none'
            or data.get('n_outer_folds') != count or data.get('selection_scope') != 'fold_train_rows'):
        raise ValueError('Expected c04 on all general views without augmentation')
    space = settings.get('searches', {}).get(settings.get('experiments_search'), {}).get('space')
    # complexity_helpers also validates saved results inside the worker, with
    # the search space supplied to decided_config through the environment.
    grid = {'fast': fast_space_lists, 'full': full_space_lists}.get(space)
    methods = (grid(use_environment=False) if grid else decided_search(ds))['importance_methods']
    if (not data.get('paper2_joined_views') or not methods or not isinstance(data.get('methods'), dict)
            or set(data['methods']) != set(methods) or not isinstance(data.get('importance_methods'), list)
            or not all(isinstance(m, str) for m in data['importance_methods'])
            or sorted(data['importance_methods']) != sorted(methods)):
        raise ValueError('Expected c04 on joined views for every importance method')
    for method in methods:
        result = data['methods'][method]
        if not isinstance(result, dict) or not isinstance(result.get('similarity'), dict):
            raise ValueError(f'Incomplete c04 scores for {method}')
        sim = result['similarity']
        shuffled = sim.get('shuffled_dataset_metric_per_shuffle_per_fold')
        if not isinstance(shuffled, list) or len(shuffled) != 3:
            raise ValueError('Expected 3 weight permutations per fold')
        for scores in [sim.get('unweighted_dataset_metric_per_fold'),
                       sim.get('weighted_dataset_metric_per_fold'), *shuffled]:
            if not isinstance(scores, list) or len(scores) != count or any(
                    type(v) not in (float, int) or not math.isfinite(v) for v in scores):
                raise ValueError(f'Incomplete c04 scores for {method}')


def _check_c11(data, models, count):
    from experiments.papers.selected_features import conditions
    methods = conditions()
    if len(methods) > 1 and data.get('aug_conditions') != list(methods):
        raise ValueError('Different c11 search conditions')
    if (data.get('n_outer_folds') != count or data.get('selection_scope') != 'fold_train_rows'
            or data.get('hybrid_recipe_search') != 'per_fold'):
        raise ValueError('Expected c11 selection on each outer fold’s training rows')
    comparisons = data.get('head_to_head') or {}
    required = {(m, 'ensemble_s1_auto'): 'ensemble_auto_fold_scores' for m in models}
    required['optimal', 'ensemble_s2_auto'] = 'ensemble_auto_fold_scores'
    for model in models:
        required[model, 'base_top1'] = 'base_top1_fold_scores'
        required[model, 'hybrid_top1'] = 'hybrid_fold_scores'
    seen = set()
    for row in data.get('results') or []:
        model, method = row.get('model'), row.get('method')
        key = model, method
        if key not in required:
            if method in ('ensemble_s1_auto', 'ensemble_s2_auto'):
                raise ValueError(f'Unexpected c11 ensemble for {model}')
            continue
        comparison = comparisons.get(model) or {}
        scores = row.get('fold_scores') or []
        if (key in seen or row.get('selection_scope') != 'fold_train_rows'
                or comparison.get('selection_scope') != 'fold_train_rows'
                or len(scores) != count or scores != comparison.get(required[key])
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores)):
            raise ValueError(f'Incomplete or inconsistent c11 scores for {model} {method}')
        seen.add(key)
        if method == 'hybrid_top1' and len(methods) > 1:
            added = row.get('added_features_per_fold') or []
            recipes = row.get('recipes_per_fold') or []
            if (len(added) != count or len(recipes) != count
                    or any(type(n) is not int or n < 0 or not isinstance(h, dict)
                           or h.get('aug_condition') not in methods
                           or h['aug_condition'] == 'none' and n
                           or type(h.get('n_features')) is not int or n > h['n_features']
                           or h.get('heldout_score') != score
                           for n, h, score in zip(added, recipes, scores))
                    or row.get('augmented') is not any(added)):
                raise ValueError(f'Inconsistent c11 augmentation for {model}')
        if method.endswith('_auto'):
            choices = row.get('auto_choice_per_fold') or []
            members = row.get('members_per_fold') or []
            if (choices != comparison.get('ensemble_auto_choice_per_fold')
                    or len(choices) != count or len(members) != count
                    or any(not isinstance(c, str) or not c for c in choices)
                    or any(not isinstance(group, list) or not group for group in members)):
                raise ValueError(f'Missing c11 ensemble choice or members for {model}')
        else:
            arm = 'base' if method == 'base_top1' else 'hybrids'
            for fold, score in zip(data['per_fold'], scores):
                selected = (fold.get('models', {}).get(model) or {}).get(arm) or []
                if not selected or selected[0].get('slot') != method or _score(selected[0]) != score:
                    raise ValueError(f'Inconsistent c11 held-out score for {model} {method}')
    if seen != set(required):
        raise ValueError(f'Missing c11 comparisons for {sorted(set(required) - seen)}')


def _check_c16(data, models, settings):
    from experiments._shared import FULL_BUDGETS
    from experiments.papers import paper2_views, regularization_results as regularization

    budgets = data.get('searched_budgets')
    if budgets != data.get('budgets') or budgets != sorted(FULL_BUDGETS):
        raise ValueError('Expected the searched budgets for c16')
    families = {family: model for family, model in regularization.FAMILY_MODEL.items()
                if model in models}
    if (data.get('result_identity') != regularization.IDENTITY
            or data.get('families_run') != families or set(families.values()) != set(models)
            or not isinstance(data.get('paper2_sweeps'), dict)):
        raise ValueError('Expected c16 with fixed features and complete families')
    sweeps = (settings.get('paper2') or {}).get('c16_sweeps') or {}
    for model in models:
        if model not in regularization.FIXED:
            expected = regularization.values(model, sweeps)
            if regularization.values(model, data['paper2_sweeps']) != expected:
                raise ValueError(f'Wrong c16 sweep for {model}')
    widths = data.get('width_per_rep')
    if (not isinstance(widths, dict) or not widths
            or any(type(w) is not int or w <= 0 for w in widths.values())
            or sum(widths.values()) != data['total_dim']):
        raise ValueError('Different c16 view widths')
    for k, fold in enumerate(data['per_fold']):
        regularization.check_fold(fold, k, paper2_views.widths(fold, widths),
                                  budgets, families, sweeps)


def _check_c21_view(fold, method):
    """Verify the contribution of added features against the same full view."""
    from experiments._shared import ECHO_DONOR, NOISE_DONOR

    before = _score(fold, 'base_heldout_score')
    after = _score(fold, 'aug_heldout_score')
    names = ('base_dim', 'n_base_kept', 'n_base_removed', 'n_base_displaced', 'n_added', 'final_dim')
    counts = [fold.get(key) for key in names]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('Missing or invalid c21 feature count')
    width, kept, removed, displaced, added, final = counts
    details = fold.get('kept_detail')
    if (not width or not final or kept + removed != width or kept + added != final
            or not isinstance(details, dict)
            or any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in details.items())
            or sum(details.values()) != added or sorted(details) != fold.get('kept')
            or fold.get('decoys') != {'noise': details.get(NOISE_DONOR, 0), 'echo': details.get(ECHO_DONOR, 0)}):
        raise ValueError('Inconsistent c21 donor or starting feature counts')
    if (displaced > min(added, removed) or (method == 'capped' and final > width)
            or (method != 'capped' and removed) or (not added and (removed or before != after))):
        raise ValueError('Inconsistent c21 starting view or zero-addition score')


def _check_c21(data, ds, settings, count, models):
    from experiments.papers import augmentation
    comparison = augmentation.request(settings, ds)
    methods = comparison['methods']
    view = comparison['view']
    other_views_only = comparison.get('sources') == augmentation.OTHER_VIEWS
    conditions = augmentation.single_conditions(comparison['top_n'], other_views_only=other_views_only)
    expected_names = augmentation.views_for(ds)
    reason = augmentation.NO_ENGINEERED if other_views_only else None
    budgets = comparison.get('hybrid_budgets', [None])
    summary = data.get('summary') or {}
    if (data.get('result_version') != augmentation.VERSION
            or data.get('paper2_comparison') != comparison
            or data.get('admission_methods_run') != methods
            or data.get('base_reps') != [view] or data.get('top_n') != comparison['top_n']
            or data.get('selection') != comparison['hybrid']
            or data.get('selection_scope') != 'fold_train_rows'
            or data.get('augmentation_skipped_reason') or data.get('h1_skipped_reason') != reason
            or data.get('aug_reps') != sorted(expected_names.get('augmentation') or ())
            or set(data.get('base_dims') or {}) != set(expected_names['general'])
            or summary.get('n_tests') != len(models) * len(methods) * len(conditions)
            or summary.get('n_skipped') != 0 or data.get('n_folds') != count):
        raise ValueError(f'Incomplete c21 augmentation for {ds}')
    for group in ('rep_results', 'hybrid_results'):
        single = group == 'rep_results'
        if single:
            expected = {(m, 'none', 'A_baseline') for m in models}
            expected.update((m, s, c) for m in models for s in methods for c in conditions)
        else:
            strategies = ['none'] if other_views_only else ['none', *methods]
            expected = {(m, s, b) for m in models for s in strategies for b in budgets}
        seen = set()
        originals = {}
        for item in data.get(group) or []:
            strategy = item.get('augmentation_strategy')
            key = (item.get('model'), strategy, item.get('condition' if single else 'budget'))
            if key in seen or key not in expected or (single and item.get('base_rep') != view):
                raise ValueError(f'Unexpected or repeated c21 comparison in {group}')
            seen.add(key)
            if (item.get('error') or item.get('aug_status') !=
                    ('baseline' if single and strategy == 'none' else 'ok')):
                raise ValueError(f'Failed c21 comparison for {ds}')
            check_folds(item.get('per_fold') or [], count)
            for fold in item['per_fold']:
                if strategy != 'none':
                    decoys = fold.get('decoys') or {}
                    if (item.get('decoys_planted') is not True or any(
                            type(decoys.get(name)) is not int or decoys[name] < 0 or
                            len(item.get(f'decoy_{name}_per_fold') or []) != count or
                            item[f'decoy_{name}_per_fold'][fold['fold']] != decoys[name]
                            for name in ('noise', 'echo'))):
                        raise ValueError('Missing c21 decoys')
                reference = (key[0], fold['fold'], None if single else key[2])
                if single:
                    original = (_score(fold, 'base_heldout_score'), fold['base_dim'])
                    if strategy != 'none':
                        _check_c21_view(fold, strategy)
                else:
                    _score(fold)
                    if comparison['hybrid'] == 'fixed':
                        continue
                    blueprint = fold.get('original_blueprint') or {}
                    if (not fold.get('winner') or blueprint.get('augmentation_strategy') != 'none'
                            or blueprint.get('budget') != fold.get('budget') or not fold.get('budget')):
                        raise ValueError(f'Missing c21 pruned winner for {ds}')
                    original = (fold['winner'], blueprint, _score(fold, 'training_rows_score'))
                if originals.setdefault(reference, original) != original:
                    raise ValueError(f'Different original c21 inputs for {ds}')
        if seen != expected:
            raise ValueError(f'Missing c21 comparisons in {group}')


def _check_s03(data, models):
    from experiments.papers import s03_features, view_results

    original = view_results._views(data['dataset'])
    if set(data.get('s03_inputs', {}).get('reps', {})) != set(original):
        raise ValueError('Different original S03 views')
    if data.get('format') != 's03_held_out_2026_12_16':
        raise ValueError('Expected held-out s03')
    for fold in data['folds']:
        for model in models:
            block = (fold.get('models') or {}).get(model) or {}
            if not block.get('hybrids'):
                raise ValueError(f'Missing s03 hybrid for {model}')
            for hybrid in block['hybrids']:
                s03_features.validate(hybrid, fold['rep_full'], original)



def _validate_vector(data, ds, key, settings, count):
    from experiments import dataset_policy  # noqa: F401  populate the registry
    from experiments.decided_grid import decided_models
    from kirby.registry import require
    meta = key.startswith('meta_f')
    info = require(ds)
    metric_field = 'dataset_metric_name' if key == 'c04' else (
        'metric_name' if key in ('c02', 'c11', 'c21') else 'metric')
    direction = 'dataset_lower_is_better' if key == 'c04' else 'lower_is_better'
    if data.get(metric_field) != info.metric or data.get(direction) != info.lower_is_better:
        raise ValueError(f'Wrong {key} metric for {ds}')
    if meta:
        return _check_meta(data, settings, count, info.lower_is_better)
    if key != 'c21':
        check_folds(data.get('folds' if key == 's03' else 'per_fold') or [], count)
    if key == 'c04':
        return _check_c04(data, ds, count, settings)
    models = [m for m in decided_models(ds) if m != 'knn']
    actual = data.get('decided_models' if key == 'c16' else 'models') or []
    if not models or sorted(actual) != sorted(models):
        raise ValueError(f'Wrong {key} models for {ds}')
    if key == 'c02':
        from experiments.papers.view_results import validate_c02
        validate_c02(data, ds, count, models)
    elif key == 'c11':
        from experiments.papers import ensemble_costs
        _check_c11(data, models, count)
        ensemble_costs.validate(data)
    elif key == 'c16':
        _check_c16(data, models, settings)
    elif key == 'c21':
        _check_c21(data, ds, settings, count, models)
    elif key == 's03':
        from experiments.papers import s03_features
        _check_s03(data, models)
        s03_features.check_sources(data, settings)


def validate(data, ds, key, settings, *, complexity_dir=None):
    from experiments.papers import selected_features
    evidence = data if key in SCRIPTS else data.get('input_fingerprint')
    with selected_features.checking(settings, ds, 'paper2', key, evidence):
        return _validate(data, ds, key, settings, complexity_dir=complexity_dir)


def _validate(data, ds, key, settings, *, complexity_dir=None):
    from experiments.papers import additional_search

    choice = _pending_choice(ds, key, settings)
    if choice:
        raise ValueError(choice)
    count = settings.get('n_outer_folds') or 5
    if data.get('result_status') not in (None, 'skipped', 'ok'):
        raise ValueError(f'Incomplete {key} result for {ds}')
    if not data.get('skipped') and data.get('result_status') != 'skipped':
        evidence = data if key in SCRIPTS else data.get('input_fingerprint')
        additional_search.require_importance(
            evidence, ds, features=additional_search.uses_importance('paper2', key))
        from experiments.papers import paper2_views
        paper2_views.validate(data, ds, key, count, complexity_dir)
    if key in SCRIPTS and (data.get('prediction_task') != ds or data.get('result_status') != 'ok'):
        raise ValueError(f'Expected a complete {key} comparison for {ds}')
    if key == CGR:
        from experiments.papers import reaction_comparison
        return reaction_comparison.validate(data, ds, settings)
    if key in (CENSUS, REMEDY):
        tasks = data.get('per_dataset') or []
        if (not isinstance(tasks, list) or len(tasks) != 1 or not isinstance(tasks[0], dict)
                or tasks[0].get('dataset') != ds or tasks[0].get('error')):
            raise ValueError(f'Missing {ds} comparison')
        if key == CENSUS:
            if not data.get('per_representation') or data.get('hybrid_search_failures'):
                raise ValueError('Incomplete shared vector census')
            if additional_search.importance_identity(ds, features=False):
                from experiments.opig_shared_vectors_census import AUC_CEILING_METHOD, _current_ceilings
                joined = data.get('whole_pool_concatenated') or []
                if (tasks[0].get('metric') != 'auc'
                        or tasks[0].get('auc_ceiling_method') != AUC_CEILING_METHOD
                        or data.get('auc_ceiling_method') != AUC_CEILING_METHOD
                        or not isinstance(joined, list) or len(joined) > 1
                        or not _current_ceilings(data['per_representation'],
                                                 joined[0] if joined else None, tasks[0])):
                    raise ValueError(f'Missing or invalid attainable AUROC for {ds}')
            from experiments.papers.census_results import validate as census
            return census(data, ds, count)
        from experiments.papers import remedy_results
        return remedy_results.validate(data, ds, count, method=remedy_results.request(settings, ds))
    if key == SCAFFOLD:
        from experiments.papers.scaffold_results import validate as scaffold
        return scaffold(data, ds, count, settings=settings)
    task = data.get('dataset') or (data.get('input_fingerprint') or {}).get('dataset')
    if (task or data.get('prediction_task')) != ds or data.get('prediction_task', ds) != ds:
        raise ValueError(f'Expected prediction task {ds}')
    if key.startswith('meta_f') and key != f"meta_f{data.get('fold')}":
        raise ValueError(f'Expected {key}')
    if key == 's03':
        from experiments.papers.model_limits import validate_model_sizes
        validate_model_sizes(data, ds, key, range(count))
    if key in ('c06', 'c23', 'c33'):
        from experiments.papers import budget_results, capacity_results, evaluator_results
        if (data.get('n_outer_folds') != count or data.get('skipped')
                or data.get('result_status') == 'skipped'):
            raise ValueError(f'Expected {key} on the original {count}-fold split for {ds}')
        if key == 'c33':
            from experiments.papers import budget_schedule, budget_training
            required = budget_schedule.comparison_folds(settings, ds, count)
            if ds in settings.get(budget_schedule.FIELD, {}) and budget_training.FIELD not in data:
                raise ValueError(f'{ds}: expected C33 settings from each training fold')
        else:
            required = comparison_folds(ds, key, count)
        reader = {'c06': capacity_results, 'c23': evaluator_results, 'c33': budget_results}
        return reader[key].validate(data, ds, required)
    if ds == 'herg_ic50':
        from experiments.papers.fit_coverage import validate_summary
        try:
            validate_summary(data, key)
        except (KeyError, AttributeError, TypeError, IndexError) as exc:
            raise ValueError(f'Incomplete {key} fits for {ds} ({exc})') from exc
    if key in ('c01', 'c02', 'c08', 'c09', 'c16', 'c17', 'c18', 'c19', 'c22', 'c24'):
        if (data.get('skipped') or data.get('result_status') == 'skipped' or data.get('error')
                or data.get('has_computed_results') is False):
            raise ValueError(f'Expected a complete {key} comparison for {ds}')
        if key == 'c01':
            from experiments.papers.view_results import check_sources, validate_c01
            validate_c01(data, ds, count)
            return check_sources(data, ds, key, count, complexity_dir)
        if key == 'c08':
            from experiments.papers.conformal_results import validate as calibration
            return calibration(data, ds, count, settings=settings)
        if key == 'c09':
            from experiments.papers.formal_results import validate as formal
            return formal(data, ds, count, complexity_dir, settings=settings)
        if key == 'c17':
            from experiments.papers.feature_selection_results import limits, validate as selection
            return selection(data, ds, count, *limits(settings))
        if key == 'c18':
            from experiments.papers.diversity_results import validate as diversity
            return diversity(data, ds, count)
        if key == 'c19':
            from experiments.papers.training_weights_results import validate as training_weights
            return training_weights(data, ds, count, settings=settings)
        if key == 'c22':
            from experiments.papers.permutation_results import validate as permutations
            return permutations(data, ds, count)
        if key == 'c24':
            from experiments.papers.transfer_results import validate as transfers
            return transfers(data, ds, count)
    if data.get('skipped') or data.get('result_status') == 'skipped':
        if key == 'c21':
            raise ValueError(f'Missing c21 augmentation for {ds}')
        if key == 'c04':
            raise ValueError(f'Missing c04 scores for {ds}')
        if data.get('result_status') == 'ok':
            raise ValueError(f'Contradictory status for {key}')
        return
    if key == 'c21':
        from experiments.papers.augmentation import check_sources
        _validate_vector(data, ds, key, settings, count)
        return check_sources(data, ds, complexity_dir)
    if key in ('c02', 'c04'):
        from experiments.papers.view_results import check_sources
        _validate_vector(data, ds, key, settings, count)
        return check_sources(data, ds, key, count, complexity_dir)
    if key in ('c11', 'c16', 's03') or key.startswith('meta_f'):
        return _validate_vector(data, ds, key, settings, count)
