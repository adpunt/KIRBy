"""Synthetic saved comparisons. No searches, data loads or fits."""
from copy import deepcopy

import pytest

from test_paper2_vector import c02, meta_result
from experiments.papers import paper2, plan


def rejected(result, key, settings=None):
    with pytest.raises(ValueError):
        paper2.validate(result, result['dataset'], key, settings or {})


@pytest.mark.parametrize('ds', plan.PAPER2_DATASETS)
def test_c02_models_metrics_and_pca(ds):
    result = c02(ds)
    paper2.validate(result, ds, 'c02', {})
    rejected(dict(result, metric_name='wrong'), 'c02')
    rejected(dict(result, models=result['models'][:1]), 'c02')
    model = result['models'][-1]
    fold = result['per_fold'][-1]
    fold['pca']['25'][model]['heldout_score'] = None
    rejected(result, 'c02')


@pytest.mark.parametrize('ds', paper2.CHEMBL + paper2.TZ)
def test_c02_extra_scores_and_undefined_mutation_groups(ds):
    result = c02(ds)
    paper2.validate(result, ds, 'c02', {})
    item = result['per_fold'][2]['standard_selection'][result['models'][-1]]['hybrids'][0]
    if ds in paper2.CHEMBL:
        item['mae'] = float('nan')
    else:
        counts = item['by_mutation_count']
        counts['2'].pop('reason')
        rejected(result, 'c02')
        counts.pop('2')
    rejected(result, 'c02')


def test_c04_requires_joined_scores_and_every_permutation():
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_search
    methods = decided_search('logd')['importance_methods']
    sim = dict(unweighted_dataset_metric_per_fold=[1.] * 5,
               weighted_dataset_metric_per_fold=[.8] * 5,
               shuffled_dataset_metric_per_shuffle_per_fold=[[.9] * 5 for _ in range(3)])
    result = dict(dataset='logd', paper2_joined_views=True,
                  representations=sorted(DATASET_REPS['logd']['general']),
                  aug_condition='none', n_outer_folds=5, selection_scope='fold_train_rows',
                  metric_name='r2', lower_is_better=False,
                  dataset_metric_name='rmse', dataset_lower_is_better=True,
                  per_fold=[dict(fold=i) for i in range(5)],
                  importance_methods=methods, methods={m: dict(similarity=sim) for m in methods})
    paper2.validate(result, 'logd', 'c04', {})
    for name in sim:
        changed = deepcopy(result)
        changed['methods'][methods[0]]['similarity'].pop(name)
        rejected(changed, 'c04')
    sim['shuffled_dataset_metric_per_shuffle_per_fold'][2][3] = None
    rejected(result, 'c04')


def regularization_example():
    from experiments._shared import FULL_BUDGETS
    from experiments.papers import paper2_views, regularization_results
    budgets = sorted(FULL_BUDGETS)
    settings = dict(paper2=dict(c16_sweeps=dict(dnn=[.1, .4])))
    models = {'DNN': 'dnn', 'SVM': 'svm'}
    widths = {'left': budgets[-1] - 1, 'right': 1}
    excluded = paper2_views.c16_exclusions(budgets, sum(widths.values()))
    fold = dict(base_cells={}, cells={}, selection={}, excluded_budgets=excluded)
    for family, model in models.items():
        values = regularization_results.values(model, settings['paper2']['c16_sweeps'])

        def scores(width):
            return {str(v): dict(val=.8, train=.7, width=width) for v in values}

        fold['base_cells'][family] = {f'base{i}': dict(rep=name, settings=scores(width))
                                     for i, (name, width) in enumerate(widths.items(), 1)}
        fold['cells'][family] = {}
        for b in budgets[:-1]:
            selected = dict(budget=b, aug_condition='none', training_rows_score=.75,
                            n_features=b, features_by_rep={'left': b},
                            feature_signature=[['left', list(range(b))]])
            fold['selection'].setdefault(str(b), {})[model] = dict(
                base=list(widths), hybrids=[selected])
            fold['cells'][family][str(b)] = scores(b)
    result = dict(dataset='logd', metric='rmse', lower_is_better=True,
                  budgets=budgets, searched_budgets=budgets, families_run=models,
                  result_identity=regularization_results.IDENTITY, width_per_rep=widths,
                  decided_models=list(models.values()), total_dim=max(budgets),
                  paper2_sweeps=settings['paper2']['c16_sweeps'],
                  per_fold=[dict(deepcopy(fold), fold=k) for k in range(5)])
    return result, settings


def test_c16_excludes_only_full_width_and_checks_each_fit():
    result, settings = regularization_example()
    budgets = result['budgets']
    paper2.validate(result, 'logd', 'c16', settings)
    rejected(dict(result, budgets=budgets[:-1], searched_budgets=budgets[:-1]), 'c16', settings)
    rejected(dict(result, result_identity='old'), 'c16', settings)
    changed = deepcopy(result)
    changed['per_fold'][0]['excluded_budgets'].clear()
    rejected(changed, 'c16', settings)
    changed = deepcopy(result)
    changed['per_fold'][0]['cells']['SVM'][str(budgets[0])]['1.0']['width'] += 1
    rejected(changed, 'c16', settings)
    result['per_fold'][1]['cells']['DNN'][str(budgets[0])].pop('0.4')
    rejected(result, 'c16', settings)


def test_c21_requires_both_comparisons_and_accepts_null_baseline_augmentation():
    from experiments.papers import augmentation
    example = dict(view='ecfp4', hybrid='fixed', hybrid_budgets=[100], top_n=3,
                   n_seeds=1, candidate_ranking='residual_correlation', max_candidates=4)
    settings = dict(paper2=dict(c21_admission={'logd': ['capped']},
                                c21_comparison={'logd': example}))
    conditions = augmentation.single_conditions(example['top_n'])
    views = augmentation.views_for('logd')
    result = dict(dataset='logd', metric_name='rmse', lower_is_better=True,
                  models=['svm', 'dnn'], admission_methods_run=['capped'], n_folds=5,
                  result_version=augmentation.VERSION, top_n=example['top_n'],
                  paper2_comparison=dict(example, methods=['capped']),
                  selection='fixed', selection_scope='fold_train_rows', base_reps=['ecfp4'],
                  base_dims={v: 2048 for v in views['general']},
                  aug_reps=sorted(views['augmentation']),
                  rep_results=[], hybrid_results=[],
                  summary=dict(n_tests=2 * len(conditions), n_skipped=0))
    for model in result['models']:
        for strategy in ['none', 'capped']:
            augmented = strategy != 'none'
            common = dict(model=model, augmentation_strategy=strategy, decoys_planted=augmented)
            controls = {}
            if augmented:
                common.update(decoy_noise_per_fold=[0]*5, decoy_echo_per_fold=[1]*5)
                controls = dict(decoys=dict(noise=0, echo=1))
            for condition in conditions if augmented else ['A_baseline']:
                result['rep_results'].append(dict(
                    common, condition=condition, base_rep='ecfp4', aug_status='ok' if augmented else 'baseline',
                    per_fold=[dict(fold=i, base_heldout_score=.8, base_dim=2048,
                                   aug_heldout_score=.7 if augmented else None,
                                   n_base_kept=2047 if augmented else 2048, final_dim=2048,
                                   n_added=int(augmented), n_base_displaced=int(augmented),
                                   n_base_removed=int(augmented), kept=['__echo__'] if augmented else [],
                                   kept_detail={'__echo__': 1} if augmented else {},
                                   **controls) for i in range(5)]))
            result['hybrid_results'].append(dict(common, aug_status='ok', budget=100,
                per_fold=[dict(fold=i, heldout_score=.7, **controls) for i in range(5)]))
    paper2.validate(result, 'logd', 'c21', settings)
    rejected(result, 'c21', dict(paper2=dict(c21_admission={'logd': ['capped']})))
    rejected(dict(result, h1_skipped_reason='not run'), 'c21', settings)
    rejected(dict(result, hybrid_results=result['hybrid_results'][:-1]), 'c21', settings)
    result['rep_results'][-1]['per_fold'][2]['aug_heldout_score'] = float('nan')
    rejected(result, 'c21', settings)


def information_example():
    from experiments.papers import view_results
    names = view_results._views('logd')
    used = names[0]
    view = dict(n_selected=4, n_features=8, summed_component_mi_selected=dict(held_out=.5),
                summed_component_mi_random=dict(held_out=.4),
                summed_component_mi_pca=dict(held_out=.3),
                summed_component_mi_selected_minus_random_held_out=.5 - .4,
                summed_component_mi_selected_minus_pca_held_out=.5 - .3)
    full = {v: dict(n_features=8) for v in names}
    full[used]['summed_component_mi_full'] = dict(held_out=.6)
    measured = {v: dict(n_selected=0, n_features=8) for v in names}
    measured[used] = view
    hybrid = dict(per_rep=measured, budget_features=4, n_features_built=4,
                  features_by_rep={used: 4}, aug_condition='none')
    models = ['svm', 'dnn']
    result = dict(dataset='logd', metric='rmse', lower_is_better=True, models=models,
                  format='s03_held_out_2026_12_16',
                  s03_inputs=dict(reps={v: f'{i:064x}' for i, v in enumerate(names)}, augmentations={}),
                  folds=[dict(fold=i, models={m: dict(hybrids=[hybrid]) for m in models},
                              rep_full=full)
                         for i in range(5)])
    return result, used


def test_s03_requires_held_out_measures_only_for_contributing_views():
    result, used = information_example()
    view = result['folds'][0]['models']['svm']['hybrids'][0]['per_rep'][used]
    paper2.validate(result, 'logd', 's03', {})
    rejected(dict(result, s03_inputs={}), 's03')
    changed = deepcopy(result)
    changed['folds'][0]['models']['svm']['hybrids'][0]['features_by_rep'][used] = 3
    rejected(changed, 's03')
    rejected(dict(result, folds=[dict(fold=i) for i in range(5)]), 's03')
    view['summed_component_mi_pca'] = dict(train=.2)
    rejected(result, 's03')


def test_meta_all_nine_candidates_and_training_selection():
    from experiments.papers.ledger import default_settings
    settings = default_settings('unused', None)
    cfg = settings['meta_learner']
    candidates = cfg['candidate_models'] + cfg['net_sizes']
    assert len(candidates) == 9
    settings['paper2']['meta_learners'] = ['ridge_a1', 'equal_weights']
    result = meta_result('logd', candidates)
    result['learners_requested'] = settings['paper2']['meta_learners']
    paper2.validate(result, 'logd', 'meta_f0', settings)
    for change in (dict(n_rows=499), dict(top_models=candidates[1:6]),
                   dict(top_models=candidates[:4] + ['invented'])):
        rejected(dict(result, **change), 'meta_f0', settings)
    for comparison in result['comparison']:
        copy = deepcopy(result)
        copy['comparison'].pop(comparison)
        rejected(copy, 'meta_f0', settings)
    result['candidate_searches'][candidates[-1]]['score'] = None
    rejected(result, 'meta_f0', settings)
