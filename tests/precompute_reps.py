#!/usr/bin/env python
"""Build the pruned representation pool for a dataset and stop.

Fills `$KIRBY_CACHE_DIR/rep_cache/<dataset>/<rep>.npy` — one array per
representation, computed once over every row. Fits no model, runs no
cross-validation, chooses no recipe.

WHICH REPRESENTATIONS. `DATASET_REPS[ds]['general']`, the pool the user signed
off during rep pruning (REP_PRUNING_LOG.md). Nothing else: not `augmentation`,
not `similarity`, not `ft_reps`. `--include-augmentation` adds the augmentation
list; the other two have no whole-dataset matrix, because each is fitted inside
a fold.

WHY IT IS NOT ONE load_data CALL. `_cache_rep_dict` hands every missing name to
the builder in one call (_shared.py:284), and the molecular and TCGA builders
raise when everything in that call fails (find_best_hybrid_molecular.py:649,
find_best_hybrid_tcga.py:438). The exception escapes load_data, so the
representations already on disk are discarded and the dataset load dies. That is
what stopped herg in August with 17 of 18 representations cached. This script
tries the whole pool first, and on an exception retries one representation at a
time so a single failure costs one representation.

EXIT CODE. Non-zero when any requested representation is still absent at the
end, with the names printed. A run that builds nine of ten exits 1.

A VIEW THAT IS NEVER WRITTEN. A per-time-step dataset's raw view is held
lazily (kirby.timeseries.WindowedView: the panel plus the entity and time step
of each sample, windows gathered in batches), so there is no one array to
write: FI-2010's windows are 21.15 GiB and LOBench's are larger. Writing the
PANEL instead does not work either — its first axis is entities (5 for FI-2010,
50 for LOBench) while every row count in this layer is samples, so
_finalize_load_data's row-count guard and _check_or_write_rep_identity both
refuse it. Such a view is reported as "built on load" and counted as present:
the step succeeds, writes nothing and exits 0.

Usage:
    python tests/precompute_reps.py logd
    python tests/precompute_reps.py logd caco2 herg_ki
    python tests/precompute_reps.py --all
    python tests/precompute_reps.py --list          # roster, one name per line
    python tests/precompute_reps.py --list-missing  # only the incomplete ones
    python tests/precompute_reps.py logd --dry-run  # what is missing, build nothing
    python tests/precompute_reps.py ginkgo_purity --reps esm2,ablang2,prot_t5

--reps replaces the pruned pool with a list from the caller. It is the only way
to build a dataset that has no entry in DATASET_REPS, which is the case for
twelve of the datasets the geometry survey runs on.

One dataset per process. Two processes on the same dataset race: the temporary
file `_shared.py` writes before its atomic rename is `<rep>.tmp.npy`, the same
path in both (_shared.py:213).
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from experiments._shared import (  # noqa: E402
    dataset_input_kind, load_data, _rep_cache_dir, _rep_cache_name)
from experiments.complexity.complexity_helpers import DATASET_REPS  # noqa: E402


def built_on_load(dataset, names):
    """The names of `names` that are built every time the dataset is loaded
    and so are never written to rep_cache.

    Two kinds today, and both are the raw view of a grid dataset:

    - PER-TIME-STEP (kirby.datasets.per_time_step.PER_TIME_STEP_VIEW_NAME).
      The loader builds a lazy WindowedView over the stored panel on every
      load, and there is no one array to cache — see the module docstring.
    - PER-SERIES (kirby.datasets.per_series.PER_SERIES_VIEW_NAME). The loader
      reads the stored file and reorders its axes to (samples, time steps,
      features) on every load; it does not go through _cache_rep_dict, so no
      rep_cache file is ever written for it either. Counting it as missing
      would fail the step for every per-series dataset too, and
      papers/ledger.py's hold_reason would then hold every search step of that
      row forever.
    """
    kind = dataset_input_kind(dataset)
    if kind == 'per_time_step':
        from kirby.datasets.per_time_step import PER_TIME_STEP_VIEW_NAME
        raw = PER_TIME_STEP_VIEW_NAME
    elif kind == 'per_series':
        from kirby.datasets.per_series import PER_SERIES_VIEW_NAME
        raw = PER_SERIES_VIEW_NAME
    else:
        return []
    return [r for r in names if r == raw]


def wanted_reps(dataset, include_augmentation=False, override=None):
    """The representation names this script is responsible for.

    `override` is the --reps list. It replaces the pruned pool entirely and it
    is the only way to build a dataset that is not in DATASET_REPS: twelve of
    the datasets the geometry survey runs on have no pruned pool, and without a
    list from the caller there is nothing to build.
    """
    if override:
        return list(override)
    cfg = DATASET_REPS[dataset]
    names = list(cfg.get('general', []))
    if include_augmentation:
        for r in cfg.get('augmentation', []):
            if r not in names:
                names.append(r)
    return names


def on_disk(dataset, names):
    """Split names into (cached, missing, on_load) by what rep_cache holds.

    `on_load` is the names built_on_load reports: they are in neither of the
    other two lists, because no file is expected for them and their absence is
    not a gap. Every caller treats them as present.
    """
    # The folder load_data writes to: qm9_mu and qm9_alpha share qm9's files.
    d = _rep_cache_dir() / _rep_cache_name(dataset)
    on_load = built_on_load(dataset, names)
    rest = [r for r in names if r not in on_load]
    if os.environ.get('KIRBY_PAPERS_RUN'):
        from experiments.papers.representation_cache import check_arrays, view_present
        cached = [r for r in rest if view_present(d, r)]
        if cached:
            check_arrays(d, cached)
    else:
        cached = [r for r in rest if (d / f'{r}.npy').exists()]
    missing = [r for r in rest if r not in cached]
    return cached, missing, on_load


def _build_missing(dataset, names):
    """Allow residue extraction only during the requested Papers build."""
    from experiments.papers.representation_cache import ENTROPY_VIEW

    key = 'KIRBY_PAPERS_BUILD_ENTROPY'
    if not os.environ.get('KIRBY_PAPERS_RUN') or ENTROPY_VIEW not in names:
        return load_data(dataset, rep_preset='all', rep_names=names)
    previous = os.environ.get(key)
    try:
        os.environ[key] = '1'
        return load_data(dataset, rep_preset='all', rep_names=names)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def build(dataset, names):
    """Build `names` for `dataset`. Returns the names that raised."""
    if not names:
        return []
    try:
        _build_missing(dataset, names)
        return []
    except Exception:
        print(f"  {dataset}: the pool raised as one call — retrying one at a "
              f"time so the survivors are kept", flush=True)
        traceback.print_exc()

    failed = []
    for r in names:
        _, still_missing, _ = on_disk(dataset, [r])
        if not still_missing:
            continue
        try:
            _build_missing(dataset, [r])
        except Exception:
            print(f"  {dataset}/{r}: FAILED", flush=True)
            traceback.print_exc()
            failed.append(r)
    return failed


def run(dataset, include_augmentation=False, dry_run=False, override=None):
    """Build one dataset's pool. Returns the names still absent at the end."""
    names = wanted_reps(dataset, include_augmentation, override)
    cached, missing, on_load = on_disk(dataset, names)
    print(f"\n=== {dataset}: {len(names)} representations, "
          f"{len(cached)} cached, {len(on_load)} built on load, "
          f"{len(missing)} to build", flush=True)
    if cached:
        print(f"  cached:  {', '.join(cached)}", flush=True)
    if on_load:
        print(f"  built on load (no file is written for these, and none is "
              f"expected): {', '.join(on_load)}", flush=True)
    if missing:
        print(f"  to build: {', '.join(missing)}", flush=True)

    if dry_run:
        return missing
    if missing:
        if os.environ.get('KIRBY_PAPERS_RUN'):
            from experiments.papers.check_numbering import require_for
            require_for(missing)
        build(dataset, missing)
    elif not os.environ.get('KIRBY_PAPERS_RUN'):
        return []

    # Ask the disk, not the return value: load_data drops a representation that
    # raised inside the builder without raising itself.
    _, still_missing, _ = on_disk(dataset, names)
    if still_missing:
        print(f"  {dataset}: MISSING {len(still_missing)} of {len(names)}: "
              f"{', '.join(still_missing)}", flush=True)
    else:
        if os.environ.get('KIRBY_PAPERS_RUN') and not on_load:
            # An array header cannot prove the loader still produces the
            # same ordered samples. Check before releasing any search folds.
            from experiments.papers.representation_cache import verify_loaded
            data = load_data(dataset, rep_preset='all', rep_names=names)
            verify_loaded(_rep_cache_dir() / _rep_cache_name(dataset), names, data, rebuild=True)
        print(f"  {dataset}: all {len(names)} on disk", flush=True)
    return still_missing


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('datasets', nargs='*', help='dataset names')
    p.add_argument('--all', action='store_true',
                   help='every key in DATASET_REPS')
    p.add_argument('--list', action='store_true',
                   help='print the roster in the order --all uses, and stop')
    p.add_argument('--list-missing', action='store_true',
                   help='print one name per line for every dataset whose pool '
                        'is not complete on disk, and stop. Reads the '
                        'filesystem only; loads no dataset.')
    p.add_argument('--reps', type=str, default=None,
                   help='comma-separated representation names to build instead '
                        'of the pruned pool. The only way to build a dataset '
                        'that is not in DATASET_REPS.')
    p.add_argument('--include-augmentation', action='store_true',
                   help="also build DATASET_REPS[ds]['augmentation']")
    p.add_argument('--dry-run', action='store_true',
                   help='report what is missing, build nothing')
    args = p.parse_args()

    roster = sorted(DATASET_REPS.keys())
    override = [r.strip() for r in args.reps.split(',')] if args.reps else None

    if args.list:
        for ds in roster:
            print(ds)
        return 0

    if args.list_missing:
        for ds in (args.datasets or roster):
            names = wanted_reps(ds, args.include_augmentation, override)
            _, missing, _ = on_disk(ds, names)
            if missing:
                print(ds)
        return 0

    if args.all:
        datasets = roster
    elif args.datasets:
        datasets = args.datasets
    else:
        p.error('give dataset names, or --all, or --list')

    # A name outside DATASET_REPS has no pruned pool, so --reps is the only
    # thing that says what to build for it.
    unknown = [d for d in datasets if d not in DATASET_REPS]
    if unknown and not override:
        print(f"ERROR: not in DATASET_REPS: {', '.join(unknown)}. Pass --reps "
              f"with the names to build.", file=sys.stderr)
        return 2

    print(f"rep_cache root: {_rep_cache_dir()}")
    print(f"KIRBY_CACHE_DIR={os.environ.get('KIRBY_CACHE_DIR', '(unset)')}")

    incomplete = {}
    failed = {}
    for ds in datasets:
        try:
            still_missing = run(ds, args.include_augmentation, args.dry_run,
                                override)
        except Exception as error:
            if os.environ.get('KIRBY_PAPERS_RUN'):
                failed[ds] = f'{type(error).__name__} {error}'
                traceback.print_exc()
                continue
            print(f"  {ds}: the dataset itself did not load", flush=True)
            traceback.print_exc()
            still_missing = wanted_reps(ds, args.include_augmentation, override)
        if still_missing:
            incomplete[ds] = still_missing

    print("\n=== summary")
    for ds in datasets:
        if ds in failed:
            print(f"  {ds:28s} FAILED during load or verification | {failed[ds]}")
            continue
        names = wanted_reps(ds, args.include_augmentation, override)
        gap = incomplete.get(ds, [])
        state = 'COMPLETE' if not gap else f"MISSING {len(gap)}: {', '.join(gap)}"
        print(f"  {ds:28s} {len(names) - len(gap):2d}/{len(names):2d}  {state}")

    if failed:
        return 1
    if args.dry_run:
        return 0
    return 1 if incomplete else 0


if __name__ == '__main__':
    sys.exit(main())
