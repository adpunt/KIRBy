"""Write down which feature of each representation one fold's best-scoring
configuration took.

    python tests/experiments/orchestrate/write_fold_feature_choice.py DATASET \
        --fold 2 --model dnn

It reads the per-fold search that is already stored for this dataset, this
fold and this model, takes that fold's best-scoring configuration, rebuilds
that configuration on this fold's TRAINING molecules with
`kirby.find_best_hybrid.apply_blueprint`, and writes the `feature_info` the
rebuild returns to one `.npz`
(`kirby.stored_feature_choice.write_feature_choice`). With that file,
`kirby.hybrid.apply_feature_selection` takes the same features from a
different set of molecules.

Nothing here changes a search. `return_fitted` is never set, `search_on_fold`
is not touched, and the search is read through
`tests/experiments/_shared.get_fold_best_search`, which serves it from the
stored pickle. The run refuses before loading anything when that pickle is
absent (it names the path it looked for and exits non-zero) and sets
KIRBY_NO_COLD_SEARCH=1 so the engine refuses rather than searching if the
stored search misses on its metadata.

TWO SETTINGS ARE LEFT OPEN AND THIS SCRIPT RESOLVES NEITHER.

1. Which of the five outer folds' configurations becomes the one fixed choice
   for the dataset. `--fold` is required and has no default; the script writes
   one file per fold and holds no code that picks among folds, ranks them or
   averages them.
2. Which model the configuration is taken for. Each dataset has two recorded
   models in `tests/experiments/decided_grid.json`. `--model` is required and
   has no default; absent, the run stops and names both recorded models.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TIER = 'general'
# Every one of the eleven datasets searches under the single augmentation
# condition 'none' (decided_grid.decided_aug_conditions), and that is the
# condition whose stored search this script looks for.
BASE_AUG_CONDITION = 'none'

OPEN_SETTING_FOLD = (
    'which of the five outer folds\' configurations becomes the one fixed '
    'choice for the dataset')
OPEN_SETTING_MODEL = (
    'which of the dataset\'s two recorded models the configuration is taken '
    'for')


def default_out_dir() -> Path:
    """Where the files land. Not a cache: a wiped cache must not take the
    stored feature choice with it."""
    return Path(os.environ.get('KIRBY_FEATURE_CHOICE_DIR',
                               '/Volumes/seagate/kirby_feature_choice'))


def stored_search_path(dataset, namespace, condition_suffix=None,
                       aug_condition=BASE_AUG_CONDITION):
    """The pickle the per-fold search for this fold is stored in."""
    from kirby.find_best_hybrid import _search_cache_path
    return _search_cache_path(f'{dataset}__{namespace}', TIER, aug_condition,
                              condition_suffix=condition_suffix)


def out_path(out_dir, dataset, namespace, model, condition_suffix=None):
    stem = f'{dataset}__{namespace}__{TIER}__{BASE_AUG_CONDITION}__model-{model}'
    if condition_suffix:
        stem = f'{stem}__{condition_suffix}'
    return Path(out_dir) / f'{stem}.npz'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset')
    # Required, and with no default on purpose: see the two open settings in
    # the module docstring. argparse's own `required=True` would print "the
    # following arguments are required", which names no setting, so both are
    # checked below instead and the message says which setting is open.
    ap.add_argument('--fold', type=int, default=None,
                    help='outer fold to write the feature choice for '
                         '(required; no default)')
    ap.add_argument('--model', default=None,
                    help='downstream model the configuration is taken for '
                         '(required; no default)')
    ap.add_argument('--n-folds', type=int, default=None,
                    help='outer folds (default DEFAULT_N_FOLDS)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--budget', type=int, default=None,
                    help='take the best configuration at this budget only; '
                         'omitted, the best over every budget the search ran')
    ap.add_argument('--out-dir', default=None)
    a = ap.parse_args(argv)

    from kirby.find_best_hybrid import DEFAULT_N_FOLDS
    n = int(a.n_folds or DEFAULT_N_FOLDS)

    if a.fold is None:
        sys.exit(
            f'--fold is required and has no default. OPEN SETTING: '
            f'{OPEN_SETTING_FOLD}. This script writes one file per fold and '
            f'picks among none of them; run it once per fold in 0..{n - 1}.')
    if not 0 <= a.fold < n:
        sys.exit(f'--fold must be in 0..{n - 1}')

    from experiments.decided_grid import decided_models
    recorded = list(decided_models(a.dataset, TIER))
    if a.model is None:
        sys.exit(
            f'--model is required and has no default. OPEN SETTING: '
            f'{OPEN_SETTING_MODEL}. {a.dataset} has two recorded models in '
            f'tests/experiments/decided_grid.json: {recorded}. Name one.')
    if a.model not in recorded:
        sys.exit(f'{a.dataset}: --model {a.model!r} is not one of the recorded '
                 f'models {recorded}.')

    # The engine refuses a cold search rather than running one if the stored
    # search misses on its metadata (find_best_hybrid._refuse_cold_search).
    os.environ.setdefault('KIRBY_NO_COLD_SEARCH', '1')

    import numpy as np
    from kirby.find_best_hybrid import (
        BUILTIN_METRICS, apply_blueprint, get_model, nested_cv_cache_namespace,
        nested_cv_outer_folds, _is_geometry_objective)
    from kirby.stored_feature_choice import write_feature_choice
    from experiments.noise.noise_helpers import (
        load_noise_data, molecule_mean_data, MOLECULE_MEAN_SEARCH_SUFFIX)
    from experiments._shared import get_fold_best_search
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS

    namespace = nested_cv_cache_namespace(a.fold, n, a.seed)
    # The same suffix search_unit.py files this dataset's searches under: a
    # dataset searched on one molecule per row is a different set of molecules
    # and a different name.
    suffix = (MOLECULE_MEAN_SEARCH_SUFFIX
              if a.dataset in MOLECULE_MEAN_SEARCH_DATASETS else None)

    stored = stored_search_path(a.dataset, namespace, suffix)
    if not stored.exists():
        sys.exit(
            f'{a.dataset} fold {a.fold}: the per-fold search is not stored. '
            f'Looked for {stored}. No search is run here — build it first with '
            f'tests/experiments/orchestrate/search_unit.py {a.dataset} '
            f'--fold {a.fold}.')
    print(f'reading the stored per-fold search {stored}')

    out_dir = Path(a.out_dir) if a.out_dir else default_out_dir()
    target = out_path(out_dir, a.dataset, namespace, a.model, suffix)

    t0 = time.time()
    data, rep_names = load_noise_data(a.dataset)
    if suffix is not None:
        n_rows = len(data['labels'])
        data = molecule_mean_data(data, a.dataset)
        if data is None:
            sys.exit(f'{a.dataset}: the loader exposes no repeat structure, '
                     f'so there are no molecule rows to search')
        print(f"{a.dataset}: {n_rows} measurements -> {len(data['labels'])} "
              f"molecules (mean label); searches filed under {suffix!r}")

    labels = np.asarray(data['labels'])
    groups = data.get('groups')
    task_type = data.get('task_type') or 'regression'
    folds = nested_cv_outer_folds(data['reps'], labels, groups, n, a.seed,
                                  task_type)
    train_idx, held_out = folds[a.fold]
    train_idx = np.asarray(train_idx)
    print(f'{a.dataset} fold {a.fold} of {n}: {len(train_idx)} training '
          f'molecules, {len(held_out)} held out, {len(rep_names)} '
          f'representations')

    search, meta = get_fold_best_search(
        data['reps'], labels, groups, train_idx=train_idx, fold_i=a.fold,
        n_outer_folds=n, downstream_model=a.model, budget=a.budget,
        dataset_name=a.dataset, augmentations=data.get('augmentations'),
        task_type=task_type, seed=a.seed, verbose=False,
        condition_suffix=suffix)
    if search is None:
        sys.exit(f'{a.dataset} fold {a.fold}: the stored search holds no usable '
                 f'configuration for model {a.model!r}'
                 + (f' at budget {a.budget}' if a.budget else ''))

    blueprint = meta['best_config']['blueprint']
    aug_condition = meta['aug_condition']
    print(f'best configuration for {a.model}: budget '
          f'{getattr(blueprint, "budget", None)} features, allocation '
          f'{getattr(blueprint, "allocation_method", None)}, importance '
          f'{getattr(blueprint, "importance_method", None)}, internal '
          f'evaluator {getattr(blueprint, "internal_evaluator", None)}, '
          f'representations {list(getattr(blueprint, "reps", []))}, '
          f'{search.metric_name} {meta["score_mean"]:.4f}')

    objective = getattr(blueprint, 'objective', 'predictive')
    if _is_geometry_objective(objective):
        sys.exit(
            f'{a.dataset} fold {a.fold}: this configuration was searched under '
            f'objective {objective!r}, which fits no downstream model, so the '
            f'rebuild below (which passes the model and the dataset metric) '
            f'would not reproduce it. This script covers the general search '
            f'only.')

    # ── THE THREE ARGUMENTS apply_blueprint's DOCSTRING IS EXPLICIT ABOUT ──
    #
    # base_reps: this fold's TRAINING molecules only. The search itself scored
    #   every configuration on these molecules (search_on_fold slices every
    #   array to train_idx), and each rebuild scores the representations on the
    #   molecules it is given, so the budget split comes out of the same
    #   molecules the search split it on.
    #
    # groups: the groups slice for those same molecules, groups[train_idx].
    #   Omitting it makes create_hybrid fall back to a RandomState(42) 20%
    #   split for its internal held-out carve, so a scaffold-grouped dataset
    #   would be rebuilt under a different split from the one _run_search used
    #   — and the docstring says every blueprint consults that split now that
    #   each rebuild scores its own representations.
    #
    # model: the downstream estimator INSTANCE this choice is for, with
    #   metric_fn, because the search scored every allocation trial and every
    #   augmentation keep/drop by fitting that model and calling the dataset's
    #   metric. Omitting the model does not cost a little precision: those
    #   decisions would fall back to the internal evaluator on
    #   r2_score/accuracy_score, and internal_evaluator='match' (the Blueprint
    #   default) would silently resolve to 'lightgbm' whatever the search
    #   matched it to, so the rebuild would reproduce a DIFFERENT configuration
    #   from the one the search picked.
    #
    # lower_is_better is left as None on purpose: metric_fn below IS the
    # blueprint's own metric, so the blueprint's direction is the right one and
    # apply_blueprint reads it off the blueprint.
    train_reps = {k: np.asarray(v)[train_idx] for k, v in data['reps'].items()}
    train_groups = (np.asarray(groups)[train_idx] if groups is not None
                    else None)
    train_augs = None
    if aug_condition != 'none' and data.get('augmentations'):
        train_augs = {k: np.asarray(v)[train_idx]
                      for k, v in data['augmentations'].items()}

    metric_name = search.metric_name
    if metric_name not in BUILTIN_METRICS:
        sys.exit(f'{a.dataset}: metric {metric_name!r} is not in '
                 f'BUILTIN_METRICS, so the rebuild has no metric to score the '
                 f'model branch with.')
    metric_fn = BUILTIN_METRICS[metric_name][0]

    model_instance = get_model(a.model, task_type=task_type,
                               n_samples=len(train_idx))
    if model_instance is None:
        sys.exit(f'{a.dataset}: get_model({a.model!r}) returned None at '
                 f'{len(train_idx)} training molecules (its _max_samples '
                 f'guard). Rebuilding without the model reproduces a different '
                 f'configuration, so nothing is written.')

    X_h, feature_info = apply_blueprint(
        train_reps, blueprint, labels=labels[train_idx],
        augmentations=train_augs, groups=train_groups, model=model_instance,
        metric_fn=metric_fn, lower_is_better=None,
        is_clf=(task_type == 'classification'))

    # write_feature_choice checks the width BEFORE it writes anything: the
    # matrix's feature count against the sum of the index counts.
    written = write_feature_choice(
        target,
        feature_info=feature_info,
        matrix_width=int(X_h.shape[1]),
        dataset=a.dataset,
        fold=a.fold,
        n_outer_folds=n,
        seed=a.seed,
        search_namespace=namespace,
        tier=TIER,
        aug_condition=aug_condition,
        condition_suffix=suffix,
        model=a.model,
        score_mean=meta['score_mean'],
        score_metric=metric_name,
        lower_is_better=bool(search.lower_is_better),
        blueprint=blueprint,
        n_train_molecules=int(len(train_idx)),
        extra={'stored_search_path': str(stored)},
    )
    print(f'{a.dataset} fold {a.fold} model {a.model}: {X_h.shape[1]} features '
          f'written to {written} in {time.time() - t0:.0f}s')
    print('OPEN SETTING, not resolved here: '
          f'{OPEN_SETTING_FOLD}. One file per fold; nothing here picks among '
          f'them.')
    print('OPEN SETTING, not resolved here: '
          f'{OPEN_SETTING_MODEL}. {a.dataset} has {recorded}.')


if __name__ == '__main__':
    main()
