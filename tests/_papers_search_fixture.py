"""A synthetic search. No loader, fitting or server access."""
import json
import sys

from experiments.decided_grid import decided_models
from experiments.papers import ledger, plan
from experiments.reduced_search import clean_tier
from experiments.reduction_record import source_path
from kirby.result_cache import ResultCache


def write_scores(root, name, search, fold, *, models=None, budgets=None,
                 distance=True, similarity=True, **changes):
    from experiments._shared import DISTANCE_BUDGETS, FULL_BUDGETS
    from kirby.find_best_hybrid import _objective_metric_name
    from kirby.registry import require

    settings = ledger.read_settings(root)
    cache = ledger.search_cache(settings, search)
    path = source_path(cache, name, settings['n_outer_folds'], fold)
    if models is None:
        models = decided_models(name)
    if budgets is None:
        budgets = FULL_BUDGETS
    base = dict(score_mean=0.2, fold_scores=[0.2]*5, tier=clean_tier(name), objective='predictive',
                aug_strategy='none', rep_subset='all', seed=42, task_type=plan.dataset_info(name)[1],
                input_kind='V', metric=require(name).metric, n_folds=5, labels_hash=7, groups_hash=8,
                rep_pool=repr((('synthetic', 2048),)))
    base.update(changes)
    with ResultCache(path.stem, cache_dir=cache) as store:
        assert store.path == path
        store.upsert_rows([dict(base, model=model, budget=budget)
                           for model in models for budget in budgets])
        if distance:
            tier = base['tier'].replace('general', 'general_distance', 1)
            store.upsert_rows([dict(base, model='knn', tier=tier, budget=b)
                               for b in DISTANCE_BUDGETS])
        if similarity:
            store.upsert_rows([dict(base, model=models[0], objective='similarity', budget=b,
                                    metric=_objective_metric_name('similarity'))
                               for b in FULL_BUDGETS])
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
