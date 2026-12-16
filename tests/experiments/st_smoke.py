"""Section 10 of the implementation brief: the four modes of per-series and
per-time-step input, run end to end on one dataset entry each.

    LSST          per-series,     flag off  -> mode S
    LSST          per-series,     flag on   -> mode S->V
    corporate     per-time-step,  flag off  -> mode T
    bond panel    per-time-step,  flag on   -> mode T->V

Her words of 2026-12-16: "all of this will be run on the server" and "smoke
tests feel more srun". So this file has two callers and they are not the same
thing:

  THE SERVER SMOKE RUN -- normal settings, one `srun ... --pty /bin/bash` line
  that Adelaide runs, written out in S_AND_T_IMPLEMENTATION/08_smoke_report.md.
  Normal settings means every value the dataset's search grid holds
  (tests/experiments/decided_grid.json): every importance method, both internal
  evaluators, both downstream models, five allocation methods, eight budgets,
  four representation counts.

  THE LOCAL CRASH CHECK -- `--crash-check`, which narrows the search to one
  importance method, one internal evaluator, one downstream model, one
  allocation method, one budget and one representation count, and time-boxes
  each mode. Its only purpose is to find and fix bugs before the server run.
  It is not a smoke test and no number it prints is a score: every record it
  writes carries `"crash_check": true` and every printed line says so.

WHAT ONE RUN COMPUTES. One outer fold (fold 0 of the dataset's five), the
search on that fold's training samples only, then the winning blueprint and
every single view scored on the samples the search never saw, in the dataset's
own metric. `kirby.find_best_hybrid.nested_cv_evaluate` through
`experiments._shared.run_nested_cv`, with `first_outer_folds=1`: the same
entry point every experiment uses, so nothing here is a parallel code path.

The outer folds are group-aware for LSST (one group per light curve) and
walk-forward for the bond panel (TimeSeriesSplit over the 218 months, the
month as the group, one month dropped before the test block for the label
horizon). The flag does not change the samples or the folds; it changes the
views the search is given.

The mode's row name carries the flag: `lsst` is per-series with the flag off
and `lsst_tabular` is the same samples with the flag on
(tests/experiments/dataset_policy.py TABULAR_TRANSFORMATION_SUFFIX). This file
resolves that name to the dataset entry its loader knows and to the value of
`tabular_transformation`, and loads the entry.

Usage:

    python tests/experiments/st_smoke.py --mode S --out DIR
    python tests/experiments/st_smoke.py --all --crash-check --minutes 30 \
        --out DIR

Written for brief section 10. The per-entry server smoke run of brief section
11 is a different thing and lives in the experiments ledger.
"""
import argparse
import json
import os
import platform
import signal
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
REPO = TESTS.parent
for _p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# tsfresh compiles its feature calculators with numba and numba looks for a CUDA
# driver as it imports, so this is set before anything imports tsfresh (the
# transformation into vectors does, with the flag on). setup.sh exports the
# same variable; this file is also run without it.
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')


# ── the four modes ───────────────────────────────────────────────────────────
#
# 'row' is the name in the registry and in the experiments ledger, and it is
# what carries the flag. 'published' is what the dataset's own source reports in
# the dataset's own metric, with where it was read; the report puts KIRBy's
# score beside it. Sources:
#   LSST  -- Middlehurst et al. 2026, "The Multiverse of Time Series Machine
#            Learning", arXiv 2603.20352, Tables 17-18, and the LSST row of
#            results/multiverse/accuracy_mean.csv in the multiverse clone.
#            Accuracy on the 2,466 archive test curves.
#   bonds -- NBER working paper 33320, Table 2 (the source's notebook cells 44
#            to 47). Uncentred R2 in percent, pooled over firm-months,
#            1 - sum((y - p)^2) / sum(y^2).
MODES = {
    'S': {
        'row': 'lsst',
        'what': 'per-series, flag off',
        'metric_unit': 'accuracy',
        'published': ('FreshPRINCE 0.7028, HC2 0.6740, Catch22 0.6695, '
                      'QUANT 0.6452, 1NN-DTW 0.5511; majority class 0.3151'),
        'published_range': '0.55 to 0.70',
        'published_source': ('Middlehurst et al. 2026, arXiv 2603.20352, '
                             'Tables 17-18'),
    },
    'S_to_V': {
        'row': 'lsst_tabular',
        'what': 'per-series, flag on (transformation into vectors)',
        'metric_unit': 'accuracy',
        'published': ('FreshPRINCE 0.7028, Catch22 0.6695, QUANT 0.6452; '
                      'majority class 0.3151'),
        'published_range': '0.55 to 0.70',
        'published_source': ('Middlehurst et al. 2026, arXiv 2603.20352, '
                             'Tables 17-18. FreshPRINCE and Catch22 are '
                             'themselves summary features of the series, so '
                             'they are the nearest published comparison for '
                             'this mode'),
    },
    'T': {
        'row': 'corporate_bonds',
        'what': 'per-time-step, flag off',
        # KIRBy's r2_uncentred is a FRACTION and the source's table is the
        # same quantity in percent, so the published numbers are divided by 100
        # here. Printed side by side in two units they read as a 100-fold
        # disagreement that is not there.
        'metric_unit': 'uncentred R2, as a fraction',
        'published': ('random forest 0.1334, EBM 0.1210, XGBoost 0.1197, '
                      'LASSO 0.0799, OLS -0.0234 (the source\'s Table 2 gives '
                      'the same five as 13.34, 12.10, 11.97, 7.99, -2.34 '
                      'percent)'),
        'published_range': '0.08 to 0.13',
        'published_source': 'NBER working paper 33320, Table 2',
    },
    'T_to_V': {
        'row': 'corporate_bonds_tabular',
        'what': 'per-time-step, flag on (transformation into vectors)',
        'metric_unit': 'uncentred R2, as a fraction',
        'published': ('random forest 0.1334, EBM 0.1210, XGBoost 0.1197, '
                      'LASSO 0.0799, OLS -0.0234 (the source\'s Table 2 gives '
                      'the same five as 13.34, 12.10, 11.97, 7.99, -2.34 '
                      'percent)'),
        'published_range': '0.08 to 0.13',
        'published_source': ('NBER working paper 33320, Table 2. The source '
                             'fits its trees on one month of features at a '
                             'time, which is nearer this mode than the other'),
    },
}
MODE_ORDER = ['S', 'S_to_V', 'T', 'T_to_V']

# One outer fold, fold 0, of the dataset's five. Her rule for the number of
# outer folds is "it should always be 5" (INTAKE_STEPS.md lines 57-62), so the
# layout is five and only the first fold is run.
N_OUTER_FOLDS = 5
FIRST_OUTER_FOLDS = 1
SEED = 42

# What `--crash-check` narrows the search to. Each value is a member of the
# dataset's own search grid, so `decided_grid.apply_decided_grid` keeps it
# instead of dropping it. ONE importance method, ONE internal evaluator, ONE
# downstream model, ONE allocation method, ONE budget, ONE representation
# count. This is the whole of what makes the crash check not a smoke test.
#
# The importance method named for each grid kind is a FLATTENED one, which
# needs no network. The twenty-odd methods that are computed on a network carry
# the network in their name -- 'ts_saliency_abs@fcn_placeholder', one name per
# (method, network) pair, from find_best_hybrid.ts_importance_methods_for.
# tests/experiments/decided_grid.json held the bare 'ts_saliency_abs' until
# 2026-12-16, which no run can compute; build_decided_grid.py now writes the
# (method, network) names, 51 per per-series row and 45 per per-time-step row.
CRASH_CHECK = {
    'per_series': {
        'importance_methods': ['ts_flat_lightgbm_gain'],
        'internal_evaluators': ['quant'],
        'models': ['quant'],
    },
    'per_time_step': {
        'importance_methods': ['ts_flat_lightgbm_gain'],
        'internal_evaluators': ['lightgbm_per_time_step'],
        'models': ['lightgbm_per_time_step'],
    },
    'vector': {    # what both _tabular rows get: the flag gives vector defaults
        'importance_methods': ['lightgbm_gain'],
        'internal_evaluators': ['lightgbm'],
        'models': ['lightgbm'],
    },
}
CRASH_CHECK_SHARED = {
    'allocation_methods': ['performance_weighted'],
    'budgets': [25],
    'rep_counts': [None],
}


def _cores() -> int:
    """How many cores this process may use.

    `os.sched_getaffinity` is what a Slurm allocation answers; `os.cpu_count`
    on the server would report the whole node and oversubscribe it. macOS has
    no `sched_getaffinity`, so the local crash check falls back. This is a
    speed setting: it changes how long a transformation takes and no score.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


class TimeBox(BaseException):
    """Raised in the run's own thread when its time box runs out.

    A `BaseException` and not an `Exception`, for the same reason
    `KeyboardInterrupt` is one: the engine catches `Exception` around each
    view, each importance method and each configuration and carries on, so a
    time box raised as an `Exception` was recorded as one failed view and the
    run continued past its box. On LSST with the flag on that happened at
    tsfresh's comprehensive set and the next transformation started.
    """


def _time_box(minutes):
    """Arm a time box of `minutes`, or do nothing when minutes is 0.

    SIGALRM, not a kill from outside, so the run's own traceback says which
    call was in progress when the box ran out -- which is the one fact a
    time-boxed crash check is for.
    """
    if not minutes:
        return lambda: None

    def _fire(signum, frame):
        raise TimeBox(f'the time box of {minutes} minutes ran out')

    old = signal.signal(signal.SIGALRM, _fire)
    signal.alarm(int(minutes * 60))

    def _disarm():
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

    return _disarm


def _resolve_mode(mode):
    """(row name, dataset entry name, tabular_transformation) for one mode."""
    from experiments.dataset_policy import (base_dataset_name,
                                            tabular_transformation)
    row = MODES[mode]['row']
    return row, base_dataset_name(row), bool(tabular_transformation(row))


def _loader_kwargs(entry):
    """Arguments one dataset entry's own loader needs and has no default for.

    Neither LSST nor the corporate bond panel has one: LSST's groups are one
    per light curve and the bond panel's label horizon is the one month its own
    label definition gives. The option panel's ten entries need
    `label_horizon_periods`, which Adelaide has not answered, and UCR Crop and
    RoBo6 need `groups`, which are their own intake. None of the three is a
    mode of this file, and nothing here supplies a value for any of them.
    """
    return None


def _scores(result, mode, fold=0):
    """KIRBy's numbers from one NestedCVResult, in the dataset's own metric.

    Per downstream model: the hybrid's score on the samples the search never
    saw, and the best single view's score on the same samples. With one view
    and the flag off the two are the same question asked twice -- the budget
    can only take features from that one view -- and with the flag on there is
    one view per transformation, so they differ.
    """
    out = {
        'metric': result.metric_name,
        'lower_is_better': bool(result.lower_is_better),
        'by_model': {},
    }
    for model, block in (result.by_model or {}).items():
        hybrid = block.get('hybrid_fold_scores') or []
        single = block.get('best_single_fold_scores') or []
        out['by_model'][model] = {
            'hybrid': (float(hybrid[fold])
                       if len(hybrid) > fold and hybrid[fold] is not None
                       else None),
            'best_single_view': (float(single[fold])
                                 if len(single) > fold
                                 and single[fold] is not None else None),
            'best_single_view_name': (
                (block.get('best_single_reps_per_fold') or [None] * (fold + 1))
                [fold]),
        }
    out['every_view'] = {
        model: {rep: (float(d['fold_scores'][fold])
                      if d.get('fold_scores')
                      and len(d['fold_scores']) > fold
                      and d['fold_scores'][fold] is not None else None)
                for rep, d in reps.items()}
        for model, reps in (result.baselines_by_model or {}).items()}
    return out


# The value of `--max-feature-matrix-gb` that means "no limit, build whatever
# the transformation asks for". A real number and this word are the only two
# things the argument accepts, so the size check is always a stated choice.
NO_SIZE_LIMIT = 'none'


def run_one(mode, *, crash_check, minutes, out_dir, max_feature_matrix_gb,
            crash_check_model=None, verbose=True):
    """One mode, start to finish. Returns the record it also writes as JSON."""
    import numpy as np
    from experiments._shared import load_data, run_nested_cv, get_config

    row, entry, flag = _resolve_mode(mode)
    record = {
        'mode': mode,
        'what': MODES[mode]['what'],
        'row_name': row,
        'dataset_entry': entry,
        'tabular_transformation': flag,
        'crash_check': bool(crash_check),
        'time_box_minutes': minutes,
        'n_outer_folds': N_OUTER_FOLDS,
        'outer_folds_run': FIRST_OUTER_FOLDS,
        'seed': SEED,
        'started': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'machine': platform.node(),
        'python': sys.version.split()[0],
        'status': 'started',
        'seconds': None,
        'scores': None,
        'error': None,
        'published': MODES[mode]['published'],
        'published_range': MODES[mode]['published_range'],
        'published_source': MODES[mode]['published_source'],
        'metric_unit': MODES[mode]['metric_unit'],
    }
    banner = ('CRASH CHECK (not a smoke test, no number below is a score)'
              if crash_check else 'smoke run, normal settings')
    print(f"\n{'=' * 78}\n{mode}: {MODES[mode]['what']} -- {banner}\n"
          f"  row {row!r}, dataset entry {entry!r}, "
          f"tabular_transformation={flag}\n{'=' * 78}", flush=True)

    t0 = time.time()
    disarm = _time_box(minutes)
    try:
        data = load_data(entry, loader_kwargs=_loader_kwargs(entry))
        input_kind = data.get('input_kind') or 'vector'
        record['input_kind'] = input_kind
        record['n_samples'] = int(len(np.asarray(data['labels'])))
        record['views'] = {k: list(getattr(v, 'shape', ()))
                           for k, v in data['reps'].items()}
        record['label_horizon'] = int(data.get('label_horizon') or 0)
        record['n_groups'] = data.get('n_groups')

        kwargs = dict(
            dataset_name=row,
            task_type=data.get('task_type') or 'auto',
            metric='auto',
            domain=data.get('domain'),
            n_outer_folds=N_OUTER_FOLDS,
            first_outer_folds=FIRST_OUTER_FOLDS,
            seed=SEED,
            verbose=verbose,
            input_kind=input_kind,
            label_horizon=record['label_horizon'],
            tabular_transformation=flag,
        )
        if flag:
            # Every transformation of her table is built on this many cores.
            # The engine's own default is one core, which on LSST left
            # tsfresh's comprehensive set running for over 20 minutes on the
            # first of five folds.
            #
            # The size check is brief line 119's: "Keep f41's size check before
            # computing. A transformation too large to compute ... is recorded
            # as failed for that dataset with its size, and the run continues
            # with the other views." f41's own `--max-feature-matrix-gb` has no
            # default and no document names a number, so the limit is given on
            # the command line and never from here.
            _limit = (None if max_feature_matrix_gb == NO_SIZE_LIMIT
                      else float(max_feature_matrix_gb))
            kwargs['transformation_settings'] = {
                'n_jobs': _cores(), 'max_feature_matrix_gb': _limit}
            record['transformation_n_jobs'] = _cores()
            record['max_feature_matrix_gb'] = _limit
        # Epochs are per dataset, in her words "It's dataset sepcific - there is
        # no rule". Nothing here sets one: `epochs=None` leaves every network at
        # the value her hyperparameter table gives, which is the placeholder
        # until each dataset's intake sets its own.
        if crash_check:
            narrow = dict(CRASH_CHECK['vector' if flag else input_kind])
            if crash_check_model:
                narrow['models'] = [crash_check_model]
                narrow['internal_evaluators'] = [crash_check_model]
            kwargs.update(narrow)
            kwargs.update(CRASH_CHECK_SHARED)
            record['crash_check_narrowing'] = {**narrow, **CRASH_CHECK_SHARED}

        result = run_nested_cv(
            data['reps'], np.asarray(data['labels']), data.get('groups'),
            get_config(argparse.Namespace(mode='full')),
            augmentations=None, **kwargs)
        record['scores'] = _scores(result, mode)
        record['status'] = 'finished'
    except TimeBox as e:
        record['status'] = 'slow: time box ran out'
        record['error'] = str(e)
        record['traceback'] = traceback.format_exc()
        print(f'  {mode}: {e}. Recorded as slow, not shrunk.', flush=True)
    except BaseException as e:                      # noqa: BLE001 -- recorded
        record['status'] = 'failed'
        record['error'] = f'{type(e).__name__}: {e}'
        record['traceback'] = traceback.format_exc()
        print(record['traceback'], flush=True)
    finally:
        disarm()
        record['seconds'] = round(time.time() - t0, 1)

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = 'crash_check' if crash_check else 'smoke'
        path = out_dir / f'{tag}_{mode}.json'
        path.write_text(json.dumps(record, indent=2, default=str))
        print(f'  {mode}: {record["status"]} in {record["seconds"]}s -> {path}',
              flush=True)
    return record


def print_table(records):
    """One line per mode. A line above says what one line is."""
    crash = any(r.get('crash_check') for r in records)
    print('\n' + '=' * 78)
    print('One line is one mode of one dataset entry. "KIRBy" is the winning '
          'blueprint\'s score on the samples the search never saw, in the '
          'dataset\'s own metric.')
    if crash:
        print('CRASH CHECK: every number below is from a narrowed search and '
              'is NOT a score.')
    print('=' * 78)
    head = f'{"mode":8} {"row":26} {"status":22} {"seconds":>8}  KIRBy / published'
    print(head)
    for r in records:
        sc = r.get('scores') or {}
        cell = '-'
        by_model = sc.get('by_model') or {}
        if by_model:
            cell = ', '.join(
                f'{m} {v["hybrid"]:.4f}' if v.get('hybrid') is not None
                else f'{m} none' for m, v in sorted(by_model.items()))
        print(f'{r["mode"]:8} {r["row_name"]:26} {r["status"]:22} '
              f'{r["seconds"] if r["seconds"] is not None else "-":>8}  '
              f'{cell} / {r["published_range"]}')
    print('=' * 78, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mode', choices=MODE_ORDER, action='append',
                    help='a mode to run; repeat for several')
    ap.add_argument('--all', action='store_true', help='all four modes')
    ap.add_argument('--crash-check', action='store_true',
                    help='narrow the search to one value of every setting and '
                         'label every output a crash check. Not a smoke test '
                         'and not a result.')
    ap.add_argument('--minutes', type=float, default=0,
                    help='time box per mode in minutes; 0 (the default) for no '
                         'box, which is what the server smoke run uses')
    ap.add_argument('--out', default=None,
                    help='folder for one JSON record per mode')
    ap.add_argument('--max-feature-matrix-gb', default=None,
                    help='the size above which a transformation is recorded as '
                         'failed instead of computed, in GB as float64, or '
                         f'{NO_SIZE_LIMIT!r} for no limit. NO DEFAULT: f41\'s '
                         'own check has none and no document names a number. '
                         'Required for a mode that carries the flag '
                         '(S_to_V, T_to_V) and read by no other mode.')
    ap.add_argument('--crash-check-model', default=None,
                    help='the one downstream model and internal evaluator the '
                         'crash check uses, in place of the name in '
                         'CRASH_CHECK. The placeholder pair is two models per '
                         'kind and the crash check runs one at a time, so this '
                         'is how the other one is reached. Read only with '
                         '--crash-check.')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args(argv)

    modes = MODE_ORDER if a.all or not a.mode else [
        m for m in MODE_ORDER if m in set(a.mode)]
    if not modes:
        ap.error('give --mode or --all')
    if (any(MODES[m]['row'].endswith('_tabular') for m in modes)
            and a.max_feature_matrix_gb is None):
        ap.error('--max-feature-matrix-gb is required for S_to_V and T_to_V '
                 'and has no default. Give a number of gigabytes, or '
                 f'{NO_SIZE_LIMIT!r} to build whatever the transformation '
                 'asks for.')
    if (a.max_feature_matrix_gb is not None
            and a.max_feature_matrix_gb != NO_SIZE_LIMIT):
        try:
            float(a.max_feature_matrix_gb)
        except ValueError:
            ap.error('--max-feature-matrix-gb takes a number of gigabytes or '
                     f'{NO_SIZE_LIMIT!r}')

    records = []
    for m in modes:
        records.append(run_one(m, crash_check=a.crash_check,
                               minutes=a.minutes, out_dir=a.out,
                               max_feature_matrix_gb=a.max_feature_matrix_gb,
                               crash_check_model=a.crash_check_model,
                               verbose=not a.quiet))
    print_table(records)
    if a.out:
        Path(a.out, 'records.json').write_text(
            json.dumps(records, indent=2, default=str))
    bad = [r['mode'] for r in records if r['status'] != 'finished']
    if bad:
        print(f'not finished: {bad}', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
