# Section 10: the four modes run locally

Written 2026-12-16. The runner is `tests/experiments/st_smoke.py`, called with
`--crash-check --minutes 45`, outer fold 0 of the five-fold layout, seed 42, on
this machine (16 GiB, 8 cores). One mode at a time.

**Every number in this file is a crash check, not a score and not a result.**
`--crash-check` narrows the search to one importance method, one internal
evaluator, one downstream model, one allocation method, one budget (25
features) and one view count, so no number here was produced by the search she
will run. The published numbers are beside them only to show the run is not
returning nonsense.

One row is one (dataset entry, mode).

| mode | dataset entry and row | status | seconds | crash-check number | published, same metric | source |
|---|---|---|---|---|---|---|
| T | corporate_bonds, flag off | finished | 21.6 | uncentred R2 -0.1123 (**crash check**) | 0.08 to 0.13 | NBER working paper 33320, Table 2 |
| S | lsst, flag off | finished | 213.9 | accuracy 0.6518 (**crash check**) | 0.55 to 0.70 | Middlehurst et al. 2026, arXiv 2603.20352, Tables 17-18, and the LSST row of results/multiverse/accuracy_mean.csv |
| S→V | lsst_tabular, flag on | slow: the 45-minute box ran out | 2702.0 | none (**crash check**, no number reached) | 0.55 to 0.70 | as above |
| T→V | corporate_bonds_tabular, flag on | slow: the 45-minute box ran out | 3074.6 | none (**crash check**, no number reached) | 0.08 to 0.13 | as above |

The published LSST numbers in that metric are FreshPRINCE 0.7028, HC2 0.6740,
Catch22 0.6695, QUANT 0.6452, 1NN-DTW 0.5511, and the majority class 0.3151.
The published corporate bond numbers are random forest 0.1334, EBM 0.1210,
XGBoost 0.1197, LASSO 0.0799, OLS -0.0234; the source's Table 2 prints the same
five as 13.34, 12.10, 11.97, 7.99 and -2.34 percent, and KIRBy's
`r2_uncentred` is the same quantity as a fraction.

No mode crashes. Two finished and two ran out of the clock.

Both flag-off modes were run again after every fix below was in place and gave
the same two numbers, 0.6518 and -0.1123, in 125.9 and 21.3 seconds (the second
run reads the first's stored search, which is why S is faster).

## Why T is 21.6 seconds and -0.1123

The corporate bond panel holds 106,265 samples over 218 months. Outer fold 0 of
the walk-forward layout trains on 13,971 samples and tests on 13,035, so a run
of fold 0 touches a quarter of the panel. The one view is 81 features wide and
the crash check's budget is 25 features, so the blueprint took 25 of the 81.
The inner search said 0.0182 on its own folds and the held-out block scored
-0.1123. That gap between a training block and the next block is the thing a
walk-forward fold measures, and one fold of one narrowed configuration says
nothing about it.

## What ran out of the clock, and what it was doing

**S→V, 2702 seconds.** The six rows of her per-series table were built on outer
fold 0 in 2060.6 seconds: quantiles 0.7, tsfresh all of it 1064.7, the TSF set
0.0, tsfresh selected features 958.2, catch22 13.4, signatures 23.6 (training
rows plus held-out rows, both halves). The two tsfresh rows are 98 percent of
that. The search then started and the box fired inside a LightGBM fit of one
full-dimension baseline; the last line of output was
`Evaluating full-dimension baselines [accuracy, BIGGER IS BETTER]...`. The six
views are 2,610, 4,698, 126, 2,006, 132 and 42,000 features wide.

**T→V, 3074 seconds.** Three of the eight rows of her per-time-step table were
built on outer fold 0: quantiles 891 features in 2.0 seconds, the TSF set 243
features in 1.0 second, catch22 1,782 features in 481.0 seconds. The search ran
and the box fired inside `scipy.spatial.distance.cdist` on the held-out block,
called from `_readacross_objective_score` through `_geometry_metrics` in
`find_best_hybrid.py`. That is the side number that predicts each sample's
label from its five nearest neighbours in the space, and it needs the distance
between every pair of the fold's 13,035 held-out samples. It is computed on
every outer fold, inside a `try/except` that cannot fail, and nothing in
section 10 asks for it. Its cost grows with the square of the held-out samples,
so on the whole panel on the server it is larger again. Whether it runs is
yours; nothing here changed it.

## Five rows of her transformation table that the local T→V run did not build

The three refused by f41's size check, with the sizes it measured on outer fold
0's 27,006 samples, against the `--max-feature-matrix-gb 4` given on the
command line:

- tsfresh, all of it: 63,423 features, 12.76 GB as float64.
- tsfresh, selected features: 63,423 features, 12.76 GB as float64.
- Signatures: 686,555,250 features, 138,100 GB as float64.

The signature count is what the signature transform gives on an 81-feature
panel. It is not a size any machine holds, and a limit that admits it does not
exist. On the whole panel's 106,265 samples the first two are 47.73 GB each
(measured 2026-12-16 with the probe, on the prepared view).

`--max-feature-matrix-gb` has no default. The 4 above was a local command-line
choice and nothing else. Since 2026-12-16 the number the server run takes comes
from `kirby.timeseries.transform_base.size_limit_for_job_memory`: the job's own
`--mem` in GB, because the check counts float64 while the stored view is
float32, so a view measured at the job's memory occupies half of it, and the
search holds the view's training block and held-out block, which together are
the whole sample count. `tests/experiments/st_transformation_sizes.py
--job-memory-gb <n>` prints which of her eight transformations each dataset
gets at that number; the groups at 128 GB are in `PAPER_2_DATASET_SOURCES.md`
under "Which of her eight transformations each dataset gets".

The two remaining rows were not built for a different reason, on both the local
run and any other: **lagged targets** and **calendar variables** are computed
from the panel's own labelled times and time axis, which reach
`tabular_transformation_views` through its `meta` argument, and no caller
passes one. The run records
`the loader of this panel recorded none of what this view is computed from, so
it was not built` and goes on with the other rows. The corporate bond loader
returns `panel`, `entity`, `period`, `period_unit`, `n_steps`,
`feature_names`, `window_rule` and `label_horizon`; the two views read
`n_lags`, `n_entities`, `labelled_entity`, `labelled_time_step`,
`labelled_value`, `query_entity`, `query_time_step`, `time_step` and
`time_of_time_step`. Which loader field answers which of those is not written
anywhere I opened, and guessing it would put a number in her table that she did
not choose, so it is left for you.

## Bugs found by these runs and fixed

1. **Every S→V and T→V run died before its first hybrid.**
   `nested_cv_evaluate` builds her transformation table on each outer fold and
   hands the resulting 2-D views to the inner search with the kind of input
   unchanged. The inner search then called `check_input_kind`, which refuses a
   2-D view under `per_series` or `per_time_step`, and raised
   `view 'quant' is 2-D (shape (3940, 2610))` on every outer fold.
   `find_best_hybrid` next counted the per-series views it was to transform,
   found 0 where it wants exactly 1, and raised again.
   `src/kirby/find_best_hybrid.py`: `check_input_kind` takes
   `tabular_transformation`, which turns off that one check and nothing else
   (lines 150-184); the call site passes it (line 10336); the transformation
   block is skipped when no view of the grid kind is left (lines 10350-10362).
   The kind of input still carries the walk-forward folds and the
   label-horizon gap to the splitter, which is what section 5 says it does.

2. **The QUANT row of every per-time-step panel with a missing value was
   silently dropped.** f41's size check probes two samples through the library
   to count the features, and it probed the raw view. QUANT refuses a missing
   value, so on the corporate bond panel the probe raised
   `Data seen by instance of QUANTTransformer has missing values` and the view
   was recorded as not built — on a panel whose missing values the per-fold
   preparation fills before QUANT ever sees them.
   `src/kirby/timeseries/transform_base.py`: `n_features_expected` and
   `check_size` take the view to probe, and `VectorView.__call__` prepares the
   fold's view first and then checks the size of it. Nothing is computed in
   between, so the check still guards what it guarded. Measured after the fix:
   QUANT gives 847 features, 0.6706 GB as float64 over all 106,265 samples.

3. **The search grid named 52 importance methods that no run can compute.**
   `tests/experiments/build_decided_grid.py` wrote the bare method name
   (`ts_saliency_abs`) into the per-series and per-time-step rows of
   `tests/experiments/decided_grid.json`, while the search computes and stores
   one name per (method, network) pair (`ts_saliency_abs@fcn_placeholder`),
   which is what `find_best_hybrid.ts_importance_methods_for` returns. With the
   bare names in the grid, every per-series and per-time-step search under
   normal settings is narrowed to names nothing computes. The builder now calls
   `ts_importance_methods_for`. The regenerated grid changes 29 rows and
   nothing else: 28 names to 51 on each of the 7 per-series entries, 24 to 45
   on each of the 22 per-time-step entries, with every other field of those
   rows and all 91 other datasets byte-identical.

4. **The grid builder could not be run as its own docstring says.**
   `python tests/experiments/build_decided_grid.py` raised
   `ModuleNotFoundError: No module named 'experiments'`, because the
   per-series and per-time-step block imports `experiments.dataset_policy`,
   `kirby.models.ts_defaults` and `kirby.find_best_hybrid` and nothing put
   `src`, `tests` or `tests/experiments` on the path. Those three lines are
   now at the top of the file.

5. **A run with the flag on printed nothing for 36 minutes.**
   `VectorView` was given `verbose` and read it nowhere, so tsfresh's
   comprehensive set on 3,940 light curves ran 852.6 seconds in silence and a
   terminal could not tell it from a hang. `VectorView._compute` now prints one
   line before and one after each transformation, with the sample count and the
   seconds. Every transformation time quoted in this file came from those
   lines.

6. **The two per-time-step modes printed their number and the published one in
   different units.** `st_smoke.py` carried the source's Table 2 in percent
   beside KIRBy's `r2_uncentred`, which is a fraction, so the printed table read
   as a hundred-fold disagreement that is not there. The published numbers in
   `MODES` are now fractions, with the source's own percent figures named in
   the same string.

## Nothing here gave an open setting a default

Checked this session, by calling each:

- The option panel's gap: `load_option_panel()` raises
  `missing 1 required keyword-only argument: 'label_horizon_periods'`. All ten
  entries are unrunnable until you set it.
- LOBench's already-scaled prices: `preprocessing_for('lobench')` raises
  `lobench needs lobench_source_scaling, which has no default`.
- The inner fold count on a short training block:
  `WalkForwardGroupSplit` raises `N ordered periods, and 5 walk-forward folds
  need at least 6 periods ... Nothing here picks a smaller fold count.`
- Qlib's and MASTER's training-label transforms: **not enforced anywhere I
  opened.** `load_data('qlib_csi300_alpha158')` and
  `load_data('master_last_day_h2')` both load with no argument, and
  `preprocessing_for` builds for both with no argument. So those two run today
  on whatever transform the stored labels already carry, with no argument
  asking you which. Nothing was added to make that a default; it was never one.
  This is the one open setting of the four that a run can pass without
  answering.

## What is not proven

- No mode finished with the flag on, so no S→V or T→V number exists, locally or
  anywhere.
- Section 10's check that the vector runs give identical results before and
  after is not in this file. It is the before-and-after comparison in
  `/Volumes/seagate/claude_tmp/st_impl/before/`, recorded in `07_progress.md`.
- The server smoke run of section 11 is a different thing and is not here.
