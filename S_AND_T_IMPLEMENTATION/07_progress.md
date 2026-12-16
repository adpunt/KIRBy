# Progress of the per-series and per-time-step implementation

Started 2026-12-15. The brief is `06_brief_for_the_implementing_chat.md`.
Work happens in `/Users/apunt/repos/KIRBy`. `/Users/apunt/repos/KIRBy_st` (branch st-wiring-fable) is an unchanged copy made 2026-12-15 22:36: leave it unchanged, it is the "before" code for the identical-results check.
Temporary files: `/Volumes/seagate/claude_tmp/st_impl/`.
After a summary: re-read 06, this file, and the parts of 00, 01, 02, 03 for the current section.

| section of 06 | status |
|---|---|
| reading of the code | done 2026-12-16. Eight maps in /Volumes/seagate/claude_tmp/st_impl/: map_f41_code, map_importance_scripts, map_nested_and_blueprint, map_datasets_per_time_step, map_search_core, map_hybrid_module, map_ledger_and_experiments, map_datasets_per_series, plus map_check (every map checked against 02 and 06) |
| vector results saved before any change | done 2026-12-16. /Volumes/seagate/claude_tmp/st_impl/before/ : vector_check.py, compare.py, run1, run2, compare_run1_run2.txt. 23 checks, 2-D only, 0 failures in both runs. Not repeatable between two runs of the same code: svm roc_auc (SVC(probability=True) has no random_state, find_best_hybrid.py:2861), rf-derived floats to 9.1e-14 relative, and clock fields |
| 1 detection of the kind of input | done 2026-12-16, commit 9207cef4. input_kind with the three code values, detect_input_kind and check_input_kind in find_best_hybrid.py, both task-type guesses off the search path, the kind on tier and on Blueprint and SearchResult, single view allowed for per_series and per_time_step |
| 2 samples and folds | done 2026-12-16, commit 9207cef4. src/kirby/timeseries/walk_forward.py: WalkForwardGroupSplit (TimeSeriesSplit over the ordered periods, the period as groups) and walk_forward_holdout, both with the label-horizon gap and no default for it. Measured: FI-2010 and LOBench hold 10 periods, so outer fold 0 trains on 5 and five inner walk-forward folds raise rather than silently take fewer |
| 3 look-back window | done 2026-12-16, commit 9207cef4. N per entry in per_time_step.py: FI-2010 100, LOBench 100, Qlib 20, MASTER 8, bonds 12, options 12 |
| 4 preprocessing | written 2026-12-16 (src/kirby/timeseries/preprocess.py: per-fold mean and SD over samples and time steps of the training rows, the option panel's within-month rank-to-normal-score, RoBo6 non-zero only, MASTER unscaled, Qlib's all-missing drop, and the tree-model-reads-missing-values rule). NOT YET CALLED by any loader or fold: that is part C. LOBench's path has no default and waits on her answer |
| 5 transformation flag | written and wired 2026-12-16 (src/kirby/timeseries/transform_*.py; flag on gives vector defaults, same samples and folds, one vector view per transformation, per-fold hook for the label-reading ones) |
| 6 models and metrics | written 2026-12-16 (src/kirby/models/ts_quant.py, ts_fcn.py, ts_lstm.py, ts_lightgbm.py, ts_kernels.py, ts_defaults.py; metrics registered in 9207cef4: macro F1, daily rank correlation, uncentred R2, period_context). NOT YET REACHABLE by a search: _resolve_models raises "Unknown model 'quant'". Wiring is part C |
| 7 importance methods | written and wired 2026-12-16 (src/kirby/importance/ts_*.py: 51 names for per-series, 45 for per-time-step, two networks per kind, the network in the store key, a 20-minute limit per method per fold, a failed method not recomputed) |
| 8 views | single view allowed, done 2026-12-16, commit 9207cef4. Extra views are the last step |
| 9 datasets | done 2026-12-16, commit 9207cef4. 29 entries, one per task: src/kirby/datasets/per_series.py (7) and per_time_step.py (22), registry entries in dataset_policy.py, the load branches and ALL_FOLDS_DATASETS in tests/experiments/_shared.py |
| 10 smoke tests | local crash check of the four modes done 2026-12-16, written up in `08_smoke_report.md`. No mode crashes. T finished in 21.6s and S in 213.9s; S->V and T->V ran out of the 45-minute box at 2702.0s and 3074.6s. Six bugs fixed: the inner search refused the flag's own 2-D views (find_best_hybrid check_input_kind and the transformation block), the size check probed an unprepared view and lost QUANT on every panel with a missing value (transform_base), decided_grid.json named 52 importance methods no run computes (build_decided_grid), the grid builder could not run at all (path), VectorView read its own verbose nowhere, and st_smoke printed the bond panel's number and the published one in different units. Still unproven: no run with the flag on has finished, and the lagged-targets and calendar-variables rows of her T table are not built by any caller because none passes their meta |
| 11 ledger and server smoke lines | in progress 2026-12-16: rows in the experiments ledger (orchestrate/), registered and not queued |

## File:line facts
The maps hold them: `/Volumes/seagate/claude_tmp/st_impl/map_*.md`. They were started by another chat on 2026-12-15, which she paused; this chat continues it.

## Design (changes no score)
- A view is 2-D, or 3-D with features on the last axis. Width is shape[-1]; selection is X[..., idx]; stacking is on the last axis.
- T windows are held lazily (working name WindowedView: panel plus entity and time step per sample) and built in batches.

## Her answers

## Files changed
Commit 9207cef4 (2026-12-16): src/kirby/find_best_hybrid.py, hybrid.py, registry.py, datasets/per_series.py, datasets/per_series_beans_bats.py, datasets/per_series_speck.py, datasets/per_time_step.py, timeseries/ (windowed_view.py, window_rules.py, walk_forward.py), tests/experiments/dataset_policy.py, tests/test_timeseries_windows.py, tests/test_period_context_and_walk_forward.py. The tests/experiments/_shared.py half of the same work is in commit 415eb1e5, swept in by another session's git add -A.


## What failed
- 2026-12-16 01:54: another session committed with git add -A (415eb1e5) and swept this work's tests/experiments/_shared.py edits into it, without src/kirby/registry.py, which _shared.py:4719 imports. Every dataset load raised ImportError at HEAD until commit 9207cef4. While two chats share this repository, neither can stage files.
- 2026-12-16: the reading workflow failed at nothing. The same script ran all six remaining parts on Opus 5 in 63 minutes, 0 errors (run wf_7556fd47-734).
- 2026-12-15: workflow wf_33475b07-d19. Safeguards stopped 6 of its 7 agents. Four errors carried the label [bio] (hybrid search, importance and allocation code, ledger, check of all maps). Two agents (per-series datasets, vector results) were stopped with no label given. Their parts are NOT done and no result of theirs may be assumed. No KIRBy code was changed.

## Vector runs: what changed, for the section 10 list
The four recursive fallbacks inside hybrid._evaluate_allocation (the dnn_small/dnn_wide, dnn, cnn and bnn branches) now forward model, metric_fn, lower_is_better, objective, is_clf and groups_val, which they dropped before. It fires only when a gp, dnn, cnn or ngboost import or fit fails on a fold. Before this work that fold was re-scored as regression on the default metric; now it is scored with the caller's metric and task type. This is a second difference from 06 line 168's single allowed exception, kept because the old behaviour was a bug, and it is why a vector classification dataset with a failing dnn fit can move. The saved before/after comparison does not show it, because no fit failed in those runs.

## Decided here, changes no score (06 line 18)
1. Class coding for S labels: sort the distinct labels as integers where every label parses as an integer, otherwise as strings, one rule for every S loader. LSST's stored y is dtype <U2 ('6','15',...), so the three existing scripts coded its classes three different ways; accuracy and macro F1 are the same under any one-to-one coding, so this is a code choice, not hers.
2. RoBo6 groups stay an input with no default (06 line 92), so meta.csv's id column (5,393 values, one label and one period each) is wired as the value she can pass, not as a default.

## To settle from 02, 03 and 00 while coding sections 4 and 9
The five per-time-step items map_datasets_per_time_step raised: LOBench's stored X already scaled with days 1-7 statistics, FI-2010's 40 or 144 features, Qlib's and MASTER's source label transforms, the option panel's gap, five inner folds impossible on FI-2010's and LOBench's first outer fold. Each is checked against 02, 03 section 15 and 00 first (06 line 16). Only an item that changes a score and that no document decides goes to her, with the others, in one message (06 lines 19-22).

## Decided by her in this chat, 2026-12-16
- The smoke runs and every S and T run go on the server, not locally. Her words: "all of this will be run on the server". The identical-results check of section 10 stays local on both sides, because the before-picture was made with this checkout on this machine.
- Server runs are one `srun ... --pty /bin/bash` line with plain commands inside, not sbatch. Her words: "smoke tests feel more srun". This replaces 06 line 181.
- The new datasets are registered but NOT queued in the experiments ledger. Her words: "these new datasets should not be run in the experimental ledger quite yet. I need all the code ready to go, but I'll be going through individually and adding dataset-specific views and models that I want to test." The section 11 server smoke run still happens, into its own run root tests/results/st_smoke_<date>, because it is what proves the wiring.
- The ledger is the experiments ledger, tests/experiments/orchestrate/ (dataset_roster, search_unit.py), which 06 line 175 names. Not tests/experiments/papers/.

## Next step
Sections 4 and 6, with the twelve mismatches the checking agent found in sections 1, 2, 3 and 9.

## 2026-12-16, after the four local modes

Adelaide answered two of the settings that had no default:

- **The option panel's walk-forward gap is 0 months** ("0 go"). The ten option
  entries carry `label_horizon=0`; `load_option_panel`'s
  `label_horizon_periods` defaults to it. Checked: the five folds' last
  training month and first test month are adjacent (57/58, 110/111, 163/164,
  216/217, 269/270), so no month is dropped. Commit `028854b6`.
- **LOBench's scaling is undone and refitted per fold** ("yes"), recorded in
  `LOBENCH_SOURCE_SCALING_DEFAULT`. Commit `078cb438`.

The transformation size limit is no longer a number she has to name.
`size_limit_for_job_memory(job_memory_gib)` returns the job's own memory,
because f41's check counts float64 while `VectorView` returns float32.
`tests/experiments/st_transformation_sizes.py --job-memory-gb <n>` probes every
row of both transformation tables on every dataset that loads and prints the
three groups. At 128 GB: `lsst` gets all eight; `corporate_bonds`, `lobench`
and the option panel get all but signatures; FI-2010, Qlib, MASTER and the
three Speck entries get neither tsfresh row nor signatures. `ucr_crop` and
`robo6` need their groups and BEANS bats has no input on disk, so the three are
probed on the server.

The nearest-neighbour side number stays on. It is computed once per outer fold
on the winning features, not per configuration, and Adelaide's point was that
the papers share results, so switching it off on the time-series datasets would
leave it missing where Paper 3 may want it.
