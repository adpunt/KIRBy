#!/usr/bin/env python
"""Which of her eight transformations each per-series or per-time-step dataset
gets, at a given job memory.

Every row of her two transformation tables is probed through f41's size check,
which counts features without computing one -- `n_features_expected` asks the
library how many features it returns on two samples. Nothing is fitted and no
window is gathered, so this runs in seconds on a dataset whose transformations
take hours.

    python tests/experiments/st_transformation_sizes.py --job-memory-gb 128
    python tests/experiments/st_transformation_sizes.py --job-memory-gb 64 \
        --datasets corporate_bonds option_panel --json sizes.json

The limit is `kirby.timeseries.transform_base.size_limit_for_job_memory`: the
job's own memory, because the check counts float64 and the stored view is
float32, so a view measured at the job's memory occupies half of it. A dataset
is reported in one of three groups:

    all eight          every row of her table is under the limit
    some               at least one row is under the limit and one is above
    none               every row of her table is above the limit

`--job-memory-gb` has no default: the number is the `--mem` of the job the
transformations will run in, and nothing here reads Slurm.
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, '..', '..', 'src'),
           os.path.join(_HERE, '..'), _HERE):
    _p = os.path.abspath(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from kirby.timeseries.transform_base import (  # noqa: E402
    feature_matrix_gigabytes, size_limit_for_job_memory)
from kirby.timeseries.transform_per_series import (  # noqa: E402
    PER_SERIES_TABLE_ROW, PER_SERIES_TRANSFORMATIONS,
    per_series_view_factories)
from kirby.timeseries.transform_per_time_step import (  # noqa: E402
    PER_TIME_STEP_TABLE_ROW, PER_TIME_STEP_WINDOW_TRANSFORMATIONS,
    per_time_step_view_factories)

# The two rows of her per-time-step table that read a label or a date rather
# than the window of features. Their widths are the window length and the
# number of calendar fields, so neither needs a probe.
LAGGED_TARGETS_ROW = 'lagged targets'
CALENDAR_ROW = 'calendar variables'


def _per_time_step_datasets():
    from kirby.datasets.per_time_step import (PER_TIME_STEP_ENTRIES,
                                              PER_TIME_STEP_PANELS)
    out = []
    for panel in PER_TIME_STEP_PANELS:
        names = [k for k, e in PER_TIME_STEP_ENTRIES.items()
                 if e.panel == panel]
        out.append((panel, names[0]))
    return out


def _probe_per_time_step(panel, entry_name, limit, mmap=True):
    from kirby.datasets.per_time_step import load_per_time_step
    from kirby.timeseries.transform_calendar import (
        CALENDAR_BY_PANEL, CALENDAR_DATE_FIELDS, DATE_VARIABLES)
    data = load_per_time_step(entry_name, mmap=mmap).as_dict()
    view = data['reps'][next(iter(data['reps']))]
    n_samples = int(len(data['labels']))
    rows = []
    factories = per_time_step_view_factories(
        view, max_feature_matrix_gb=None, task_type=data.get('task_type'),
        feature_names=data.get('feature_names'))
    for kind in PER_TIME_STEP_WINDOW_TRANSFORMATIONS:
        rows.append(_one_row(panel, kind, PER_TIME_STEP_TABLE_ROW[kind],
                             factories[kind], n_samples, limit))
    n_steps = int(data['n_steps'])
    rows.append(_row_from_width(panel, 'lagged_targets', LAGGED_TARGETS_ROW,
                                n_steps, n_samples, limit))
    # Her six calendar fields where the panel's stored time axis holds dates;
    # the other two panels get no calendar view at all, which is f41's own
    # reason and not a size.
    if CALENDAR_BY_PANEL.get(panel) == CALENDAR_DATE_FIELDS:
        rows.append(_row_from_width(panel, 'calendar', CALENDAR_ROW,
                                    len(DATE_VARIABLES), n_samples, limit))
    return rows


def _probe_per_series(name, limit, groups=None):
    from kirby.datasets.per_series import load_per_series
    data = load_per_series(name, groups=groups)
    view = data['reps'][next(iter(data['reps']))]
    n_samples = int(len(data['labels']))
    factories = per_series_view_factories(
        view, max_feature_matrix_gb=None, task_type=data.get('task_type'),
        feature_names=data.get('feature_names'))
    return [_one_row(name, kind, PER_SERIES_TABLE_ROW[kind], factories[kind],
                     n_samples, limit)
            for kind in PER_SERIES_TRANSFORMATIONS]


def _one_row(dataset, kind, label, factory, n_samples, limit):
    try:
        n_features, gib = factory.check_size(n_samples=n_samples)
    except Exception as exc:
        return dict(dataset=dataset, kind=kind, row=label, samples=n_samples,
                    features=None, gib_float64=None, under_limit=None,
                    error=f'{type(exc).__name__}: {exc}'[:300])
    return _row_from_width(dataset, kind, label, n_features, n_samples, limit,
                           gib=gib)


def _row_from_width(dataset, kind, label, n_features, n_samples, limit,
                    gib=None):
    if gib is None:
        gib = feature_matrix_gigabytes(n_features, n_samples)
    return dict(dataset=dataset, kind=kind, row=label, samples=n_samples,
                features=int(n_features), gib_float64=float(gib),
                under_limit=bool(gib <= limit), error=None)


def group_of(rows):
    """'all eight', 'some' or 'none' for one dataset's rows."""
    verdicts = [r['under_limit'] for r in rows if r['under_limit'] is not None]
    if not verdicts:
        return 'not probed'
    if all(verdicts):
        return 'all'
    if any(verdicts):
        return 'some'
    return 'none'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job-memory-gb', type=float, required=True,
                    help="the job's --mem, in GB. No default.")
    ap.add_argument('--datasets', nargs='*', default=None,
                    help='panels or per-series names; default every one that '
                         'loads on this machine')
    ap.add_argument('--json', default=None, help='write every probe here')
    ap.add_argument('--no-mmap', action='store_true',
                    help='read a panel into memory instead of mapping it')
    args = ap.parse_args(argv)

    limit = size_limit_for_job_memory(args.job_memory_gb)
    print(f'Job memory {args.job_memory_gb:g} GB, so the size check refuses a '
          f'view above {limit:g} GB as float64.')
    print('One row is one transformation of one dataset. "fits" is whether '
          'the size check lets it be computed.\n')
    print(f'{"dataset":<24}{"transformation":<42}{"features":>16}'
          f'{"GB float64":>13}  fits')

    wanted = set(args.datasets) if args.datasets else None
    all_rows = []
    for panel, entry_name in _per_time_step_datasets():
        if wanted is not None and panel not in wanted:
            continue
        try:
            rows = _probe_per_time_step(panel, entry_name, limit,
                                        mmap=not args.no_mmap)
        except Exception as exc:
            print(f'{panel:<24}could not be loaded: {str(exc)[:90]}')
            continue
        _print_rows(rows)
        all_rows.extend(rows)

    from kirby.datasets.per_series import PER_SERIES_DATASETS
    for name in PER_SERIES_DATASETS:
        if wanted is not None and name not in wanted:
            continue
        try:
            rows = _probe_per_series(name, limit)
        except Exception as exc:
            print(f'{name:<24}could not be loaded: {str(exc)[:90]}')
            continue
        _print_rows(rows)
        all_rows.extend(rows)

    print('\nBy dataset:')
    by_dataset = {}
    for r in all_rows:
        by_dataset.setdefault(r['dataset'], []).append(r)
    names = {'all': 'every transformation', 'some': 'some transformations',
             'none': 'no transformation', 'not probed': 'not probed'}
    for group in ('all', 'some', 'none', 'not probed'):
        members = [d for d, rs in by_dataset.items() if group_of(rs) == group]
        if not members:
            continue
        print(f'  {names[group]}: {", ".join(sorted(members))}')
        for d in sorted(members):
            refused = [r['row'] for r in by_dataset[d]
                       if r['under_limit'] is False]
            if refused:
                print(f'    {d} is refused: {", ".join(refused)}')

    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(dict(job_memory_gb=args.job_memory_gb, limit_gib=limit,
                           rows=all_rows), fh, indent=1)
        print(f'\n{len(all_rows)} probes written to {args.json}')
    return 0


def _print_rows(rows):
    for r in rows:
        if r['error'] is not None:
            print(f'{r["dataset"]:<24}{r["row"]:<42}'
                  f'{"probe failed":>16}{"":>13}  {r["error"][:40]}')
            continue
        print(f'{r["dataset"]:<24}{r["row"]:<42}'
              f'{format(r["features"], ","):>16}'
              f'{r["gib_float64"]:>13,.2f}  {"yes" if r["under_limit"] else "NO"}')


if __name__ == '__main__':
    raise SystemExit(main())
