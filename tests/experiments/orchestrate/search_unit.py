"""Build one outer fold's per-fold searches for a dataset, before any
experiment on it runs.

    python tests/experiments/orchestrate/search_unit.py DATASET --fold 2

It loads the dataset the way the suites do (noise_helpers.load_noise_data:
the pruned representations, the NaN guard, the augmentation representations)
and calls _shared.fold_neighbour_space_recipes on that fold's training rows.
That function runs the three per-fold searches every suite reads back
through the result store -- general, general_distance, and general with the
similarity objective -- on the dataset's decided grid, filed under the
namespace ocv{n}f{fold}s{seed} that every experiment asks for. Nothing is
fitted beyond the searches; no result file is written.

Why a unit of its own: the ledger gives each fold to one job, so five jobs
build five folds at once in five result stores, and the experiments that
follow read instead of fit. Two experiments building one fold's search at
the same time would share one store (KIRBY_SEARCH_REVERSE spreads them, but
the store is single-writer).

The outer split is kirby.find_best_hybrid.nested_cv_outer_folds with
DEFAULT_N_FOLDS and seed 42, the split noise_outer_folds and c02 use. The
federated suite searches with its own binarised labels and is not covered.

A dataset in plan.MOLECULE_MEAN_SEARCH_DATASETS (herg_ic50; Adelaide
2026-10-07) is searched on one row per molecule instead of the loader's one
row per measurement: noise_helpers.molecule_mean_data, each molecule's mean
label, its first row's features and scaffold group. The folds are
nested_cv_outer_folds over those molecule rows, so every measurement of a
molecule is on one side of every fold, and the three searches are filed under
noise_helpers.MOLECULE_MEAN_SEARCH_SUFFIX. Those are the rows, folds and name
n17, n19, n26 and n29 search under, so they read these searches back.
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


def random_row_draw(data, n, seed):
    """`n` rows of `data` drawn at random with `seed`, each class keeping its
    share of the rows (classification), rows kept in their original order.
    The representations are sliced from the loaded arrays, so the cached
    embeddings of the whole dataset are reused and nothing is rebuilt. The
    chromosome groups ride along, so the folds stay grouped by chromosome."""
    import numpy as np
    labels = np.asarray(data['labels'])
    total = len(labels)
    if n >= total:
        sys.exit(f'--n-sequences {n} is not below the dataset\'s {total} rows')
    rng = np.random.default_rng(seed)
    task = data.get('task_type') or ''
    if task == 'classification':
        classes, counts = np.unique(labels, return_counts=True)
        take = np.floor(counts * n / total).astype(int)
        # hand the rows lost to rounding to the classes with the largest remainder
        rem = counts * n / total - take
        for i in np.argsort(-rem)[: n - int(take.sum())]:
            take[i] += 1
        idx = np.concatenate([
            rng.choice(np.flatnonzero(labels == c), size=k, replace=False)
            for c, k in zip(classes, take)])
    else:
        idx = rng.choice(total, size=n, replace=False)
    idx = np.sort(idx)
    out = dict(data)
    # v[idx], not np.asarray(v)[idx], for a view that is not an ndarray: a lazy
    # per-time-step view (kirby.timeseries.WindowedView) gathers every window
    # under np.asarray -- 21.15 GiB on FI-2010 -- while indexing it returns
    # another view of the chosen samples and gathers nothing.
    def _rows(v):
        return v[idx] if hasattr(v, 'shape') else np.asarray(v)[idx]

    out['reps'] = {k: _rows(v) for k, v in data['reps'].items()}
    if data.get('augmentations'):
        out['augmentations'] = {k: _rows(v)
                                for k, v in data['augmentations'].items()}
    for k, v in data.items():
        if k in ('reps', 'augmentations'):
            continue
        if isinstance(v, (list, np.ndarray)) and len(v) == total:
            out[k] = np.asarray(v, dtype=object if isinstance(v, list) else None)[idx]
    out['labels'] = labels[idx]
    out['row_index'] = idx
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset')
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--n-folds', type=int, default=None,
                    help='outer folds (default DEFAULT_N_FOLDS)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-sequences', type=int, default=None,
                    help='search a random draw of this many rows instead of the '
                         'whole dataset (one class share kept, seed --seed). '
                         'Omitted: the whole dataset, as the ledger runs it.')
    a = ap.parse_args(argv)

    import numpy as np
    from kirby.find_best_hybrid import DEFAULT_N_FOLDS, nested_cv_outer_folds
    from experiments.noise.noise_helpers import (
        load_noise_data, molecule_mean_data, MOLECULE_MEAN_SEARCH_SUFFIX)
    from experiments._shared import fold_neighbour_space_recipes
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS

    n = int(a.n_folds or DEFAULT_N_FOLDS)
    if not 0 <= a.fold < n:
        sys.exit(f'--fold must be in 0..{n - 1}')
    t0 = time.time()
    data, rep_names = load_noise_data(a.dataset)
    suffix = None
    if a.dataset in MOLECULE_MEAN_SEARCH_DATASETS:
        n_rows = len(data['labels'])
        data = molecule_mean_data(data, a.dataset)
        if data is None:
            sys.exit(f'{a.dataset}: the loader exposes no repeat structure, '
                     f'so there are no molecule rows to search')
        suffix = MOLECULE_MEAN_SEARCH_SUFFIX
        print(f"{a.dataset}: {n_rows} measurement rows -> {len(data['labels'])} "
              f"molecule rows (mean label); searches filed under {suffix!r}")
    if a.n_sequences is not None:
        if suffix is not None:
            sys.exit('--n-sequences is not built for datasets searched on '
                     'one row per molecule')
        n_rows = len(data['labels'])
        data = random_row_draw(data, a.n_sequences, a.seed)
        suffix = f'random_{a.n_sequences}_rows_seed{a.seed}'
        print(f"{a.dataset}: {n_rows} rows -> random draw of "
              f"{len(data['labels'])} rows, class shares kept; searches filed "
              f"under {suffix!r}")
    labels = np.asarray(data['labels'])
    # The kind of input and the label horizon, as the loader recorded them (06
    # line 72: "The input kind is recorded at load time. Walk-forward folds and
    # the label-horizon gap follow the recorded kind, not the shape after
    # windowing."). Both are KEYWORD arguments to nested_cv_outer_folds: it has
    # 59 call sites that pass its six parameters positionally. Without them a
    # per-series or per-time-step dataset reached the search as 'vector' and
    # raised at check_input_kind, so no walk-forward fold was ever built here.
    input_kind = data.get('input_kind') or 'vector'
    label_horizon = int(data.get('label_horizon') or 0)
    folds = nested_cv_outer_folds(data['reps'], labels, data.get('groups'),
                                  n, a.seed, data.get('task_type') or 'regression',
                                  input_kind=input_kind,
                                  label_horizon=label_horizon)
    tr, va = folds[a.fold]
    papers = os.environ.get('KIRBY_PAPERS_RUN')
    if input_kind == 'vector' and papers:
        from experiments.papers import main_augmentation, search_inputs
        method = os.environ.get(main_augmentation.VARIABLE, 'none')
        inputs = search_inputs.log(a.dataset, data, tr, va, fold=a.fold, n=n,
                                   seed=a.seed, suffix=suffix, method=method)
        settings = search_inputs.begin(papers, inputs, outer_folds=folds)
        if method != 'none':
            main_augmentation.run(papers, settings, inputs, data, tr, t0)
            return
    _period_unit = data.get('period_unit')
    print(f"\n{a.dataset}: per-fold searches, fold {a.fold} of {n} "
          f"(train {len(tr)}, held out {len(va)}, {len(rep_names)} representations)")
    if input_kind == 'per_time_step':
        _unit = _period_unit or 'period'
        _n_periods = int(np.unique(np.asarray(data['groups'])).shape[0])
        print(f"  input kind {input_kind}: walk-forward folds over "
              f"{_n_periods} {_unit}s, label horizon {label_horizon} {_unit}s")
    else:
        print(f"  input kind {input_kind}: group-aware folds, no "
              f"label-horizon gap")
    out = fold_neighbour_space_recipes(
        data['reps'], labels, data.get('groups'),
        train_idx=np.asarray(tr), fold_i=a.fold, n_outer_folds=n,
        dataset_name=a.dataset, augmentations=data.get('augmentations'),
        task_type=data.get('task_type') or 'auto', seed=a.seed, verbose=True,
        condition_suffix=suffix,
        require_complete_search=bool(papers and input_kind == 'vector'),
        input_kind=input_kind, label_horizon=label_horizon)
    failed = [m for m, e in out.items() if e is None]
    if papers and input_kind == 'vector' and inputs['excluded'] and out and not failed:
        # A complete database alone cannot rebuild the winning blueprint. Check
        # the baseline and allocation files now, while the fold is still loaded.
        from experiments.papers import saved_search
        saved_search.get_fold_best_search(
            data['reps'], labels, data.get('groups'), train_idx=tr, fold_i=a.fold,
            n_outer_folds=n, downstream_model='dnn', dataset_name=a.dataset,
            task_type=data.get('task_type') or 'regression', seed=a.seed,
            condition_suffix=suffix)
    print(f"\n{a.dataset} fold {a.fold}: searches stored in "
          f"{time.time() - t0:.0f}s; models {sorted(out)}; failed {failed}")
    for m, e in out.items():
        if e is None:
            continue
        unavail = e.get('unavailable') or {}
        if unavail:
            print(f"  {m}: unavailable {unavail}")
    if os.environ.get('KIRBY_STANDARD_PRUNED'):
        from experiments.reduced_search import pruned_gaps
        if failed or not out or a.n_sequences is not None or a.seed != 42:
            sys.exit(f'{a.dataset}: standard pruned search incomplete, failed {failed}')
        pruned_gaps(os.environ['KIRBY_CACHE_DIR'], a.dataset, n, a.fold)
        if input_kind == 'vector' and papers:
            from experiments.papers import pruned_winners
            pruned_winners.save(papers, settings, a.dataset, a.fold, inputs)
    if failed and len(failed) == len(out):
        sys.exit(1)


if __name__ == '__main__':
    main()
