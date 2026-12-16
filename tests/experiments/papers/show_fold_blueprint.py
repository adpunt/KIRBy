#!/usr/bin/env python3
"""Print one fold's best-scoring blueprint from one of the searches.

What it is for: the search with three representations left out
(plan.REPS_EXCLUDED_SEARCH) has to produce a blueprint that takes features of
none of those three. This prints the blueprint that search stored and says, by
name, whether any of the left-out representations is in it.

    python tests/experiments/papers/show_fold_blueprint.py caco2 --fold 0 --run <run>

The default reads a completed fold directly. Missing or mismatched scores
stop the check. Only --run-the-search-if-missing permits a new search.

The settings and the cache are the run's own, the same ones the unit runs with
(ledger.settings_env), so the search it reads is the search the unit stored.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.papers import plan as P                            # noqa: E402
from experiments.papers.ledger import (read_settings, resolve_run,  # noqa: E402
                                       settings_env)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--run', default=None)
    ap.add_argument('--search', default=P.REPS_EXCLUDED_SEARCH, choices=P.SEARCHES)
    ap.add_argument('--run-the-search-if-missing', dest='run_search',
                    action='store_true',
                    help='run the search here when the fold has none stored, '
                         'instead of refusing. It is the same work the ledger '
                         "unit does, and it writes into the run's own store.")
    ap.add_argument('--model', default=None,
                    help='one of the models recorded for this dataset in '
                         'decided_grid.json; every one of them if left out')
    a = ap.parse_args(argv)
    if a.dataset not in P.PAPER2_DATASETS:
        ap.error('Expected a registered vector prediction task')
    if a.search == P.REPS_EXCLUDED_SEARCH and a.dataset not in P.PRETRAINING_DATASETS:
        ap.error('No pretraining search for this prediction task')

    root = resolve_run(a.run)
    if root is None:
        sys.exit('no papers run: pass --run or set KIRBY_PAPERS_RUN')
    st = read_settings(root)
    for var in ('KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_SEARCH_BUDGETS', 'KIRBY_REDUCED_SEARCH',
                'KIRBY_STANDARD_PRUNED', 'KIRBY_TUNE'):
        os.environ.pop(var, None)
    os.environ.update(settings_env(st, a.search))
    left_out = [x for x in (os.environ.get('KIRBY_SEARCH_REPS_EXCLUDE') or '').split(',') if x]

    import numpy as np
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, nested_cv_outer_folds
    from experiments import dataset_policy  # noqa: F401  fills the registry
    if a.run_search:
        from experiments._shared import get_fold_best_search
    else:
        from experiments.papers.saved_search import get_fold_best_search
    from experiments.decided_grid import decided_models
    from experiments.noise.noise_helpers import (MOLECULE_MEAN_SEARCH_SUFFIX,
                                                 load_noise_data, molecule_mean_data)
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS

    ds = a.dataset
    n_outer = int(st.get('n_outer_folds') or DEFAULT_N_FOLDS)
    if not 0 <= a.fold < n_outer:
        ap.error(f'Expected an outer fold from 0 to {n_outer - 1}')
    if not a.run_search:
        from experiments.papers.audit import _search_stamp
        from experiments.reduction_record import source_path
        path = source_path(os.environ['KIRBY_CACHE_DIR'], ds, n_outer, a.fold)
        if not path.is_file():
            sys.exit(f'Missing saved search at {path}')
        _search_stamp(path)
    data, rep_names = load_noise_data(ds)
    suffix = None
    if ds in MOLECULE_MEAN_SEARCH_DATASETS:
        data = molecule_mean_data(data, ds)
        suffix = MOLECULE_MEAN_SEARCH_SUFFIX
    labels = np.asarray(data['labels'])
    groups = data.get('groups')
    groups = np.asarray(groups) if groups is not None else None
    task_type = data.get('task_type') or 'regression'
    folds = nested_cv_outer_folds(data['reps'], labels, groups, n_outer, 42, task_type)
    train_idx = np.asarray(folds[a.fold][0])

    models = [a.model] if a.model else list(decided_models(ds, 'general'))
    print(f'{ds} fold {a.fold} of {n_outer}, search {a.search}, '
          f'{len(rep_names)} representations in the candidate list')
    print(f'left out of the candidate list: {", ".join(left_out) or "none"}')
    bad = []
    for model in models:
        search, meta = get_fold_best_search(
            data['reps'], labels, groups, train_idx=train_idx, fold_i=a.fold,
            n_outer_folds=n_outer, downstream_model=model, dataset_name=ds,
            augmentations=data.get('augmentations'), task_type=task_type,
            seed=42, verbose=False, condition_suffix=suffix)
        if search is None:
            sys.exit(f'Missing saved search for {ds} {model}, fold {a.fold}')
        bp = meta['best_config']['blueprint']
        reps = list(getattr(bp, 'reps', []))
        inside = [r for r in left_out if r in reps]
        bad += [(model, r) for r in inside]
        print(f'  {model:10s} budget {getattr(bp, "budget", None)} features, '
              f'score {meta.get("score_mean")}, allocation '
              f'{getattr(bp, "allocation_method", None)}, importance '
              f'{getattr(bp, "importance_method", None)}')
        print(f'  {"":10s} representations: {", ".join(reps)}')
        print(f'  {"":10s} left-out representations in it: '
              f'{", ".join(inside) or "none"}')
    if bad:
        sys.exit(f'FAILED: {json.dumps(bad)} — a representation left out of the '
                 f'candidate list is in the blueprint the search stored')
    print('every blueprint above takes features of no left-out representation')
    return 0


if __name__ == '__main__':
    sys.exit(main())
