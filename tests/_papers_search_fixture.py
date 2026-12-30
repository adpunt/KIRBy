"""A synthetic search. No loader, fitting or server access."""
import json
import sys

from experiments.decided_grid import decided_models
from experiments.papers import ledger, plan
from experiments.reduced_search import clean_tier
from experiments.reduction_record import source_path
from kirby.result_cache import ResultCache


def write_pretraining_choice(root, choice, names, *, width=None):
    """Write a LogD fold 0 selection using the same NPZ writer as the worker."""
    import numpy as np
    from experiments.papers import pretraining_inputs
    from kirby.find_best_hybrid import Blueprint, nested_cv_cache_namespace
    from kirby.stored_feature_choice import write_feature_choice

    score, budget, allocation, importance, evaluator, count = choice
    if width is None:
        width = budget
    reps = sorted(names)
    blueprint = Blueprint(reps, allocation, importance, budget, internal_evaluator=evaluator,
                          augmentation_strategy='none', metric='rmse', rep_count=count,
                          n_folds=5, lower_is_better=True)
    network_id = '1' * 64
    report = plan.result_file(root, plan.PRETRAINING_STEP, 'logd', 'hidden_features__f0')
    path = report.with_suffix('.networks') / network_id / 'feature_choice.npz'
    write_feature_choice(
        path, feature_info={reps[0]: dict(selected_indices=np.arange(width))}, matrix_width=width,
        dataset='logd', fold=0, n_outer_folds=5, seed=42, search_namespace=nested_cv_cache_namespace(0, 5, 42),
        tier='general', aug_condition='none', model='dnn', score_mean=score, score_metric='rmse',
        lower_is_better=True, blueprint=blueprint, n_train_molecules=10,
        extra={'step': plan.PRETRAINING_STEP, 'objective': 'hidden_features'})
    return dict(network_id=network_id, feature_choice=str(path),
                feature_choice_sha256=pretraining_inputs.digest(path), metric='rmse',
                lower_is_better=True, n_train=10, blueprint_score_mean=score, blueprint_reps=reps,
                blueprint_budget=budget, n_features=width, blueprint_allocation=allocation,
                blueprint_importance=importance, aug_condition='none')


def write_entropy(folder, heavy, light):
    """Use the residue cache writer with synthetic position maps and vectors."""
    from unittest.mock import patch
    import numpy as np
    from experiments.papers import representation_cache as cache
    from kirby.representations import antibody

    def encode(sequences, **kwargs):
        for seq in sequences:
            yield np.ones((len(seq), 1280), dtype=np.float32)

    with patch.object(antibody, 'get_imgt_position_map', lambda seq: {1: 0}), \
            patch.object(antibody, '_iter_per_residue_esm2_chain', encode):
        return antibody.esm2_entropy_table(heavy, light, folder.resolve() / cache.ENTROPY_INPUTS)


def write_views(settings, task):
    """Supply the checked view files for a synthetic completed representation step."""
    from pathlib import Path
    import numpy as np
    from experiments.papers import representation_cache as cache

    folder = Path(settings['cache_dir']) / 'rep_cache' / cache.folder_name(task)
    folder.mkdir(parents=True, exist_ok=True)
    names = cache.required_views(task)
    identity = dict(n_rows=2, sha1='a' * 40)
    if folder.name == 'qm9':
        from experiments.papers.qm9_structures import ORDER
        identity = dict(n_rows=ORDER[0], sha1=ORDER[1])
    if cache.ENTROPY_VIEW in names:
        from experiments import _shared
        heavy, light = ['AC', 'CA'], ['DE', 'ED']
        identity = _shared._rep_identity(_shared._ab_row_identity(heavy, light))
        write_entropy(folder, heavy, light)
    (folder / '_identity.json').write_text(json.dumps(dict(
        **identity, stamped_by='the run that built the arrays')))
    for name in names:
        if name == cache.ENTROPY_VIEW:
            continue
        path = folder / f'{name}.npy'
        if not path.exists():
            np.save(path, np.ones((identity['n_rows'], 1)))
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    return folder


def write_pruning_record(path, details, tier, grid, keys):
    from experiments.papers import saved_search
    from kirby.find_best_hybrid import (
        DEFAULT_PRUNING_SCHEDULE, _pruned_keys_sha256, _search_cache_path,
    )

    count = sum(1 for m in grid['models'] for _ in saved_search._order(grid, details['widths'], m))
    method = details.get('augmentation', {}).get('method', 'none')
    stem = _search_cache_path(path.stem, tier, method, details['condition']).stem
    report = path.parent.parent / 'searches' / (stem + '.pruning.json')
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(dict(
        search=stem, schedule=DEFAULT_PRUNING_SCHEDULE,
        vote_folds=list(range(DEFAULT_PRUNING_SCHEDULE['vote_folds'])),
        configs_before=count, configs_after=len(keys), survivors_sha256=_pruned_keys_sha256(keys))))


def _pruned_scores(store, name, details, base, models, budgets, distance, similarity):
    """Keep the selected configurations separate from the scores saved so far."""
    from experiments.papers import full_search_audit

    searches = full_search_audit._searches(name, grids=(details['general'], details['distance']))
    for (tier, objective), (title, metric, grid) in searches.items():
        if (title == 'distance' and not distance) or (title == 'similarity' and not similarity):
            continue
        values = dict(full_search_audit._constants(name), **base)
        values.update(tier=tier, objective=objective, metric=metric, ranking_metric=metric,
                      score_std=base.get('score_std', 0.), blueprint={'synthetic': True})
        importance = 'treeshap' if details['fold'] == 1 else 'deeplift'
        evaluator = 'knn' if title == 'distance' else 'rf'
        keys = [('all', a, b, importance, model, evaluator, None)
                for model in grid['models'] for b in grid['budgets']
                for a in ('performance_weighted', 'power_2')]
        write_pruning_record(store.path, details, tier, grid, keys)
        store.upsert_rows([
            dict(values, model=m, allocation_method=a, budget=b, importance_method=i,
                 internal_evaluator=ev, rep_count=n)
            for _, a, b, i, m, ev, n in keys
            if title != 'general' or m in models and b in budgets])


def write_scores(root, name, search, fold, *, models=None, budgets=None, input_record=None,
                 distance=True, similarity=None, complete_general=False, winners=False,
                 method='none', **changes):
    from experiments._shared import DISTANCE_BUDGETS, FULL_BUDGETS
    from experiments.dataset_policy import similarity_objective_undefined
    from kirby import _ranking
    from kirby.find_best_hybrid import _objective_metric_name
    from kirby.registry import require

    settings = ledger.read_settings(root)
    from experiments.papers import main_augmentation as aug
    cache = str(aug.cache(settings, search, method))
    path = source_path(cache, name, settings['n_outer_folds'], fold)
    if models is None:
        models = decided_models(name)
    if budgets is None:
        budgets = FULL_BUDGETS
    if similarity is None:
        similarity = similarity_objective_undefined(name) is None
    base = dict(score_mean=0.2, fold_scores=[0.2]*5, tier=clean_tier(name), objective='predictive',
                aug_strategy='none', rep_subset='all', seed=42, task_type=plan.dataset_info(name)[1],
                input_kind='V', metric=require(name).metric, n_folds=5, labels_hash=7, groups_hash=8,
                rep_pool=repr((('synthetic', 2048),)))
    base.update(changes)
    if 'search_' + search in plan.ACTIVE_SEARCH_STEPS:
        from experiments.papers import full_search_audit, search_inputs
        from kirby.find_best_hybrid import _distance_identity_token
        cfg = settings['searches'][search]
        excluded = sorted(cfg.get('reps_excluded') or ())
        widths = {k: 2048 for k in full_search_audit._representations(name) if k not in excluded}
        general, knn = search_inputs.expected_grid(name, cfg['space'])
        details = input_record or dict(
            task=name, fold=fold, n_outer_folds=settings['n_outer_folds'], seed=42,
            space=cfg['space'], pruning=cfg['pruning'], excluded=excluded,
            metric=base['metric'], general=general, widths=widths, distance=knn,
            **_ranking.identity(base['metric']),
            condition=clean_tier(name).partition('__cond-')[2] or None, inner_folds=5,
            labels_hash=str(base['labels_hash']), groups_hash=str(base['groups_hash']),
            view_order=list(widths), distance_metric=_distance_identity_token(),
            views_sha256=dict.fromkeys(widths, '0' * 64),
            **{k + '_sha256': '0' * 64 for k in ('train', 'heldout', 'labels', 'groups', 'inner_splits')})
        from experiments.papers.training_views import RULES
        if input_record is None and RULES.keys() & widths.keys():
            details['training_views'] = {
                k: dict(rule=RULES[k], features_sha256='1' * 64, values_sha256='2' * 64)
                for k in RULES.keys() & widths.keys()}
        if method != 'none':
            base.update(aug_strategy=method, aug_names=repr(tuple(sorted(aug.donors(name)))))
            if input_record is None:
                for kind in ('general', 'distance'):
                    details[kind]['aug_conditions'] = [method]
                names = list(aug.donors(name))
                details['augmentation'] = dict(method=method, order=names, widths=dict.fromkeys(names, 3),
                                               values_sha256=dict.fromkeys(names, '3' * 64),
                                               require_complete_fits=True)
        inputs = path.parent.parent / 'papers_inputs' / (path.stem + '.json')
        inputs.parent.mkdir(exist_ok=True, parents=True)
        inputs.write_text(json.dumps(details))
        if 'rep_pool' not in changes:
            base['rep_pool'] = repr(tuple(sorted(details['widths'].items())))
    with ResultCache(path.stem, cache_dir=cache) as store:
        assert store.path == path

        def write_grid(grid, tier, objective, metric):
            from experiments.papers.saved_search import _order
            values = dict(full_search_audit._constants(name), **base)
            values.update(tier=tier, objective=objective, metric=metric, ranking_metric=metric,
                          score_std=0., blueprint={'synthetic': True})
            store.upsert_rows([
                dict(values, model=m, allocation_method=a, budget=b, importance_method=i,
                     internal_evaluator=ev, rep_count=n)
                for m in grid['models'] for a, b, i, ev, n in _order(grid, details['widths'], m)])

        if search == 'pruned':
            _pruned_scores(store, name, details, base, models, budgets, distance, similarity)
        elif search == 'fast' or (search == plan.REPS_EXCLUDED_SEARCH and complete_general):
            grid = dict(details['general'], models=models, budgets=budgets)
            write_grid(grid, base['tier'], 'predictive', base['metric'])
        elif complete_general:
            from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM
            from experiments.papers.saved_search import _order
            from experiments.reduction_record import standard_grid
            from kirby.find_best_hybrid import _distance_identity_token, _rep_pool_key
            grid = standard_grid(name)
            reps = [(key, 2048) for key in DATASET_REPS[REP_LIST_FROM.get(name, name)]['general']]
            base.update(rep_pool=_rep_pool_key([(k, (w,)) for k, w in reps]), aug_names='()', cv_splitter_id='',
                        rep_factories_id='', distance_metric=_distance_identity_token())
            store.upsert_rows([
                dict(base, model=m, allocation_method=a, budget=b, importance_method=i,
                     internal_evaluator=ev, rep_count=n, blueprint={'synthetic': True})
                for m in grid['models'] for a, b, i, ev, n in _order(grid, reps, m)])
        else:
            store.upsert_rows([dict(base, model=model, budget=budget)
                               for model in models for budget in budgets])
        # Some tests supply their own general search and request only the
        # other two searches for the same pre-fit record.
        complete_others = (search == 'fast' or (search == plan.REPS_EXCLUDED_SEARCH
                           and (complete_general or input_record is not None)))

        if distance and search != 'pruned':
            tier = base['tier'].replace('general', 'general_distance', 1)
            if complete_others:
                write_grid(details['distance'], tier, 'predictive', base['metric'])
            else:
                store.upsert_rows([dict(base, model='knn', tier=tier, budget=b)
                                   for b in DISTANCE_BUDGETS])
        if similarity and search != 'pruned':
            tier = base['tier'].replace('general', 'general__obj-similarity', 1)
            metric = _objective_metric_name('similarity')
            if complete_others:
                write_grid(details['general'], tier, 'similarity', metric)
            else:
                store.upsert_rows([dict(base, model=models[0], tier=tier, objective='similarity',
                                        budget=b, ranking_metric=metric, metric=metric)
                                   for b in FULL_BUDGETS])
    if winners:
        from experiments.papers import pruned_winners
        pruned_winners.save(root, settings, name, fold, details, method=method)
    return path


def search_stub(root, names, *, failed=False):
    """Replace a worker command with only the search summary from search_unit.py."""
    models = {name: sorted(decided_models(name)) for name in names}
    stub = root / 'synthetic_command'
    stub.write_text(f'#!{sys.executable}\n'
                    'import sys\n'
                    'if sys.argv[3].endswith("/search_unit.py"):\n'
                    '    name, fold = sys.argv[4], sys.argv[6]\n'
                    f'    models = {json.dumps(models)}[name]\n'
                    f'    failed = models[:1] if {failed} else []\n'
                    '    print(f"{name} fold {fold}: searches stored in 1s; models {models}; failed {failed}")\n')
    stub.chmod(0o755)
    return str(stub)


def plan_all_methods(run):
    """Add each donor search through the same preview and apply as the December run."""
    from experiments.papers import enable_augmentation as enable, main_augmentation as aug

    cfg = run.settings()
    cfg['experiments_search'] = 'pruned'
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    (run.root / 'cache' / 'rep_cache').mkdir(parents=True, exist_ok=True)
    proposal = enable.change(run.root, aug.METHODS)
    enable.change(run.root, aug.METHODS, proposal)
    run.load()
    return run.settings()
