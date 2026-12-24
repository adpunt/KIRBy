"""Complete S08 and S10 scores with no model fitting."""
from itertools import product


def selection(models, base):
    return dict(knn_base=list(base), distance_hybrid=dict(label='distance', budget=10),
                similarity_hybrid=dict(label='similarity', budget=10),
                models={m: dict(base=list(base), hybrids=[dict(label=m, budget=10)]) for m in models})


def rows(axes):
    return [dict(distance=d, k=k, scheme=s, score=.75)
            for d, k, s in product(axes['metrics'], axes['ks'], axes['schemes'])]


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
