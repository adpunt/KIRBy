# Progress of the per-series and per-time-step implementation

Started 2026-12-15. The brief is `06_brief_for_the_implementing_chat.md`.
Work happens in `/Users/apunt/repos/KIRBy`. `/Users/apunt/repos/KIRBy_st` (branch st-wiring-fable) is an unchanged copy made 2026-12-15 22:36: leave it unchanged, it is the "before" code for the identical-results check.
Temporary files: `/Volumes/seagate/claude_tmp/st_impl/`.
After a summary: re-read 06, this file, and the parts of 00, 01, 02, 03 for the current section.

| section of 06 | status |
|---|---|
| reading of the code | done 2026-12-16. Eight maps in /Volumes/seagate/claude_tmp/st_impl/: map_f41_code, map_importance_scripts, map_nested_and_blueprint, map_datasets_per_time_step, map_search_core, map_hybrid_module, map_ledger_and_experiments, map_datasets_per_series, plus map_check (every map checked against 02 and 06) |
| vector results saved before any change | done 2026-12-16. /Volumes/seagate/claude_tmp/st_impl/before/ : vector_check.py, compare.py, run1, run2, compare_run1_run2.txt. 23 checks, 2-D only, 0 failures in both runs. Not repeatable between two runs of the same code: svm roc_auc (SVC(probability=True) has no random_state, find_best_hybrid.py:2861), rf-derived floats to 9.1e-14 relative, and clock fields |
| 1 detection of the kind of input | not started |
| 2 samples and folds | not started |
| 3 look-back window | not started |
| 4 preprocessing | not started |
| 5 transformation flag | not started |
| 6 models and metrics | not started |
| 7 importance methods | not started |
| 8 views | not started |
| 9 datasets | not started |
| 10 smoke tests | not started |
| 11 ledger and server smoke lines | not started |

## File:line facts
The maps hold them: `/Volumes/seagate/claude_tmp/st_impl/map_*.md`. They were started by another chat on 2026-12-15, which she paused; this chat continues it.

## Design (changes no score)
- A view is 2-D, or 3-D with features on the last axis. Width is shape[-1]; selection is X[..., idx]; stacking is on the last axis.
- T windows are held lazily (working name WindowedView: panel plus entity and time step per sample) and built in batches.

## Her answers

## Files changed

## What failed
- 2026-12-16: nothing. The same script ran all six remaining parts on Opus 5 in 63 minutes, 0 errors (run wf_7556fd47-734).
- 2026-12-15: workflow wf_33475b07-d19. Safeguards stopped 6 of its 7 agents. Four errors carried the label [bio] (hybrid search, importance and allocation code, ledger, check of all maps). Two agents (per-series datasets, vector results) were stopped with no label given. Their parts are NOT done and no result of theirs may be assumed. No KIRBy code was changed.

## Decided here, changes no score (06 line 18)
1. Class coding for S labels: sort the distinct labels as integers where every label parses as an integer, otherwise as strings, one rule for every S loader. LSST's stored y is dtype <U2 ('6','15',...), so the three existing scripts coded its classes three different ways; accuracy and macro F1 are the same under any one-to-one coding, so this is a code choice, not hers.
2. RoBo6 groups stay an input with no default (06 line 92), so meta.csv's id column (5,393 values, one label and one period each) is wired as the value she can pass, not as a default.

## To settle from 02, 03 and 00 while coding sections 4 and 9
The five per-time-step items map_datasets_per_time_step raised: LOBench's stored X already scaled with days 1-7 statistics, FI-2010's 40 or 144 features, Qlib's and MASTER's source label transforms, the option panel's gap, five inner folds impossible on FI-2010's and LOBench's first outer fold. Each is checked against 02, 03 section 15 and 00 first (06 line 16). Only an item that changes a score and that no document decides goes to her, with the others, in one message (06 lines 19-22).

## Next step
Code, in 06's order: sections 1 to 3 and 9 first.
