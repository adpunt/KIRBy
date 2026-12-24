"""Complete S08 and S10 scores with no model fitting."""
from itertools import product


def selection(models, base):
    return dict(knn_base=list(base), distance_hybrid=dict(label='distance', budget=10),
                similarity_hybrid=dict(label='similarity', budget=10),
                models={m: dict(base=list(base), hybrids=[dict(label=m, budget=10)]) for m in models})


def rows(axes):
    return [dict(distance=d, k=k, scheme=s, score=.75)
            for d, k, s in product(axes['metrics'], axes['ks'], axes['schemes'])]


def geometry(models, axes, general, distance, names, fold=0):
    from experiments.similarity import s02_hybrid_similarity as s02

    sel = dict(selection(models, names[:2]), unavailable={})
    rows = [dict(distance=d, weighting=w, sac_rho=.25)
            for d, w in product(axes['metrics'], ['unweighted', 'lightgbm_gain'])]
    singles = {name: dict(scores=rows, training_scores=rows, dim=1) for name in names}

    def block(budget=None):
        knn = 'knn/distance_hybrid' if budget is None or budget in distance else None
        pairs = s02._model_pairs(sel['models'], None, distance_arm=knn, similarity_arm='similarity_hybrid')
        hybrids = {f'{m}/hybrid1': sel['models'][m]['hybrids'][0] for m in models}
        hybrids['similarity_hybrid'] = sel['similarity_hybrid']
        if knn:
            hybrids[knn] = sel['distance_hybrid']
        values = {name: dict(record=entry if budget is None else dict(budget_features=budget),
                             width_built=1, scores=rows) for name, entry in hybrids.items()}
        return dict(hybrids=values, comparisons=s02._comparisons(
            singles, values, pairs, axes=axes, weight_methods=['lightgbm_gain']))

    by_budget = {str(b): dict(block(b), selected_counts={m: 1 for m in models},
                              budget_features=b, unavailable={}) for b in general}
    return dict(block(), fold=fold, n_train=32, n_test=8, selection=sel, singles=singles, by_budget=by_budget)


def neighbours(models, axes, names, fold=0):
    sel = selection(models, names[:2])
    arms = {f'single_knn{i}': dict(kind='single', representation=name)
            for i, name in enumerate(sel['knn_base'], 1)}
    arms.update({f'general_{m}_1': dict(kind='hybrid', hybrid=sel['models'][m]['hybrids'][0])
                 for m in models})
    for key in ('distance_hybrid', 'similarity_hybrid'):
        arms[key] = dict(kind='hybrid', hybrid=sel[key])
    for arm in arms.values():
        arm.update(width_built=1, training_feature_kind='continuous', overlap_distances={},
                   conditions_unavailable={}, conditions={
            c: dict(rows=rows(axes), training=rows(axes)) for c in ('unweighted', 'importance_weighted')})
    missing = {f'general_{m}_2':
               f'the per-fold general search gave {m} fewer than 2 hybrids with distinct selected features'
               for m in models}
    return dict(sel, fold=fold, n_train=32, n_val=8, metric='rmse', unavailable={}, arms=arms,
                arms_missing=missing)


def dimensions(*, fold_i, train_idx, val_idx, models, gen_budgets, axes, **kwargs):
    base = ['first', 'second']
    scores = {metric: dict(sac_unweighted=.1, sac_weighted=.2, dist_corr_with_full=.3,
                           dist_corr_with_full_weighted=.4, violation_rate={str(k): .1 for k in axes['ks']})
              for metric in axes['metrics']}
    neighbour = dict(by_distance=scores, knn_rows=rows(axes))
    singles = [dict(representation=r, held_out_score=.2, width_built=1, neighbour=neighbour) for r in base]
    family = {str(b): dict(neighbour=neighbour, width_built=b, budget_asked=b) for b in gen_budgets}
    predictions = {m: {b: dict(hybrids=[dict(cell, rank=1, held_out_score=.5)],
                                shortfall=f'the per-fold search holds 1 hybrid(s) for {m} at {b} features')
                       for b, cell in family.items()} for m in models}
    return dict(fold=fold_i, n_train=len(train_idx), n_held_out=len(val_idx), metric='rmse',
                selection=selection(models, base), unavailable={}, prediction=predictions,
                prediction_base={m: singles for m in models}, neighbour_base=singles,
                distance_family=family, similarity_family=family.copy())


def knn(*args, axes, **kwargs):
    return dict(unweighted=rows(axes), importance_weighted=rows(axes))


def qrasar(*args, axes, factories, **kwargs):
    scores = {m: .25 for m in factories}
    q = dict(base_only=scores, screen={}, rows=[])
    for cond in ('unweighted', 'importance_weighted'):
        table = [dict(r, scored_on='inner_holdout', kept=i < 3)
                 for i, r in enumerate(rows(axes))]
        kept = [dict(distance=r['distance'], k=r['k'], scheme=r['scheme']) for r in table if r['kept']]
        q['screen'][cond] = dict(scored_on='inner_holdout', table=table, kept=kept)
        q['rows'].extend(dict(row, condition=cond, screen_rank=i, scores=scores)
                         for i, row in enumerate(kept, 1))
    return q


def gp(*args, **kwargs):
    return {start: dict(unweighted=.2, importance_weighted=.3,
                        unweighted_fit=dict(at_bound=False, lengthscale_start=start, constant_predictor=False),
                        importance_weighted_fit=dict(at_bound=True, lengthscale_start=start, constant_predictor=True))
            for start in ('fixed', 'median')}
