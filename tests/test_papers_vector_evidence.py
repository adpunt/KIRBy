"""Synthetic Paper 2 comparisons, without loading samples or fitting models."""
from copy import deepcopy

import pytest

from test_paper2_vector import meta_result
from experiments.papers import paper2
from experiments.papers.ledger import default_settings


@pytest.mark.parametrize('ds', ['logd', 'herg_ic50'])
@pytest.mark.parametrize('search', ['pruned', 'fast'])
def test_c04_expected_views_and_methods(ds, search):
    from experiments import dataset_policy  # noqa: F401
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from kirby.find_best_hybrid import DEFAULT_IMPORTANCE_METHODS, FAST_IMPORTANCE_METHODS
    from kirby.registry import require
    settings = default_settings('unused', None)
    settings['experiments_search'] = search
    views = sorted(DATASET_REPS['herg_ki' if ds == 'herg_ic50' else ds]['general'])
    methods = list(FAST_IMPORTANCE_METHODS if search == 'fast' else DEFAULT_IMPORTANCE_METHODS)
    sim = dict(unweighted_dataset_metric_per_fold=[1.] * 5,
               weighted_dataset_metric_per_fold=[.8] * 5,
               shuffled_dataset_metric_per_shuffle_per_fold=[[.9] * 5 for _ in range(3)])
    result = dict(dataset=ds, paper2_joined_views=True, aug_condition='none',
                  n_outer_folds=5, selection_scope='fold_train_rows',
                  dataset_metric_name=require(ds).metric, dataset_lower_is_better=require(ds).lower_is_better,
                  per_fold=[dict(fold=f) for f in range(5)], representations=views,
                  importance_methods=methods, methods={m: dict(similarity=sim) for m in methods})
    paper2.validate(result, ds, 'c04', settings)
    for changes in (dict(representations=views[:-1]), dict(representations=views + ['unknown']),
                    dict(importance_methods=methods + [methods[0]]), dict(aug_condition='all'),
                    dict(importance_methods=methods[:-1], methods={m: result['methods'][m] for m in methods[:-1]})):
        with pytest.raises(ValueError):
            paper2.validate(dict(result, **changes), ds, 'c04', settings)


def c11(ds='logd'):
    from experiments import dataset_policy  # noqa: F401
    from experiments.decided_grid import decided_models
    from kirby.registry import require
    models = [m for m in decided_models(ds) if m != 'knn']
    scope = 'fold_train_rows'
    results, comparisons = [], {}
    from experiments.papers import ensemble_costs
    folds = [dict(fold=f, models={}, final_score_fits_by_model=dict.fromkeys(models, 20))
             for f in range(5)]
    for fold in folds:
        fold['single_view_costs'] = {f'{m}:view': dict(model_bytes=10, fit_s=1., predict_s=.2) for m in models}
    choice = dict(label='example', budget=10, aug_condition='none', n_features=8, heldout_score=.8,
                  model_bytes=9, fit_s=1., predict_s=.3, build_s=.4)
    for model in models + ['optimal']:
        comparison = comparisons[model] = dict(selection_scope=scope)
        if model != 'optimal':
            for fold in folds:
                fold['models'][model] = dict(base=[dict(slot='base_top1', heldout_score=1.)],
                                             hybrids=[dict(choice, slot='hybrid_top1', added_features=0,
                                                           features_by_rep={'view': 8})])
            for method, name, score in [('base_top1', 'base_top1_fold_scores', 1.),
                                        ('hybrid_top1', 'hybrid_fold_scores', .8)]:
                comparison[name] = [score] * 5
                results.append(dict(model=model, method=method, selection_scope=scope,
                                    fold_scores=[score] * 5, recipes_per_fold=[dict(choice) for _ in folds],
                                    width_built_per_fold=[8] * 5, added_features_per_fold=[0] * 5))
        method = 'ensemble_s2_auto' if model == 'optimal' else 'ensemble_s1_auto'
        comparison.update(ensemble_auto_fold_scores=[.9] * 5,
                          ensemble_auto_choice_per_fold=['all|mean'] * 5)
        results.append(dict(model=model, method=method, selection_scope=scope,
                            fold_scores=[.9] * 5, auto_choice_per_fold=['all|mean'] * 5,
                            members_per_fold=[[f'{models[0] if model == "optimal" else model}:view']
                                              for _ in folds]))
    data = dict(dataset=ds, models=models, result_status='ok', metric_name=require(ds).metric,
                rep_dims={'view': 20}, single_reps=['view'], n_inner_folds=[4] * 5,
                search_fit_scope=ensemble_costs.SCOPE, search_cost_model_fits=100 * len(models),
                search_fits_per_fold=[20 * len(models)] * 5,
                lower_is_better=require(ds).lower_is_better, selection_scope=scope,
                hybrid_recipe_search='per_fold', n_outer_folds=5, per_fold=folds,
                results=results, head_to_head=comparisons)
    return ensemble_costs.record(data)


def test_c11_needs_both_ensemble_comparisons_on_every_fold():
    data = c11()
    paper2.validate(data, 'logd', 'c11', {})
    for row in data['results']:
        with pytest.raises(ValueError):
            paper2.validate(dict(data, results=[r for r in data['results'] if r != row]), 'logd', 'c11', {})
    for method in ('ensemble_s1_auto', 'ensemble_s2_auto'):
        for field, value in [('fold_scores', float('nan')), ('members_per_fold', []),
                             ('auto_choice_per_fold', None), ('fold_scores', .7)]:
            changed = deepcopy(data)
            row = next(r for r in changed['results'] if r['method'] == method)
            row[field][3] = value
            with pytest.raises(ValueError):
                paper2.validate(changed, 'logd', 'c11', {})
    data['per_fold'][1]['models'][data['models'][0]]['hybrids'][0]['heldout_score'] = .3
    with pytest.raises(ValueError):
        paper2.validate(data, 'logd', 'c11', {})


def test_meta_settings_names_and_counts_are_independent_of_task_and_learner_choices():
    cfg = paper2.meta_decisions()
    assert cfg == dict(candidate_models=['rf', 'dnn', 'lightgbm', 'svm', 'gp', 'xgboost', 'ngboost'],
                       net_sizes=['dnn_small', 'dnn_wide'], inner_folds=5, min_rows=500)
    cfg['candidate_models'].reverse()
    assert paper2.meta_settings_hold(dict(meta_learner=cfg)) is None
    for field, value in [('candidate_models', cfg['candidate_models'] + ['rf']),
                         ('net_sizes', [None, 'dnn_wide']), ('inner_folds', '5'), ('min_rows', None)]:
        assert field in paper2.meta_settings_hold(dict(meta_learner={**cfg, field: value}))


def test_meta_rejects_consistent_changes_to_decided_settings_and_wrong_base_pair():
    settings = default_settings('unused', None)
    settings['paper2']['meta_learners'] = ['ridge_a1']
    for field, value in [('candidate_models', ['svm', 'rf', 'gp', 'xgboost']),
                         ('net_sizes', ['dnn_small']), ('inner_folds', 4), ('min_rows', 400)]:
        changed = deepcopy(settings)
        cfg = changed['meta_learner']
        cfg[field] = value
        result = meta_result('logd', cfg['candidate_models'] + cfg['net_sizes'])
        result.update(inner_folds=cfg['inner_folds'], min_rows=cfg['min_rows'])
        with pytest.raises(ValueError):
            paper2.validate(result, 'logd', 'meta_f0', changed)
    cfg = settings['meta_learner']
    result = meta_result('logd', cfg['candidate_models'] + cfg['net_sizes'])
    paper2.validate(result, 'logd', 'meta_f0', settings)
    result['comparison']['best_model_base_pair'].update(model=result['candidates'][0],
                                                        train_folds_score=len(result['candidates']))
    with pytest.raises(ValueError):
        paper2.validate(result, 'logd', 'meta_f0', settings)
