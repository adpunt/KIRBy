# Papers 2 and 3 checks · 24 December 2026

The Mac checks use small examples. No Mac test supplies a paper score.
The [December run](PAPERS_LEDGER_STATUS.md#arc-on-24-december) and the isolated hERG Ki check on ARC remain separate.

## What changed

| Calculation | Failure reproduced | Change and evidence | Still to check on ARC |
|---|---|---|---|
| Augmentation in Paper 2 | With no augmentation in the main searches, the separate experiment could skip the augmented hybrid. | `939b3677` takes the Paper 2 choices separately. It checks the original hybrid on each fold and counts both kinds of decoy. | Scores on held-out samples after the comparison settings are chosen. |
| Individual views and PCA | The searches learn features on each training split. The comparison expected one set of features across the five folds. This affects 10 molecular, 6 antibody and 2 reaction prediction tasks. | `953b3440` uses the features from each training split. A category unique to the first test fold gave 2 features in that fold and 3 in each other fold. Renaming the category repeated only the four affected folds. | Compare the saved features and scores with the first production pruned results for each affected domain. |

## Local queue

The queue started with 152 test files in nine groups. Each invocation stops after 115 seconds.
The commands, interpreter, file hashes, logs and exit codes are in `/Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324`.
The test names in `queue.json` identify the files. Each log has a matching JSON record.
These checks use a shared checkout. The records list local edits that were present alongside the stated revision.

| Check | Outcome | Time reported by the test runner |
|---|---|---:|
| Individual views, PCA, augmentation and training splits | 135 passed on the files committed in `953b3440` | 5.54 s |
| Search checks in one invocation | Reached the limit. The shorter checks below replace this attempt. | 115 s |
| Search inputs, available views, exclusions, budgets and reading saved searches | 79 passed, 31 warnings | 72.05 s |
| Full comparisons, search coverage, original inputs, winners and recovery after interruption | 211 passed, 17 warnings | 53.58 s |
| Reduced search settings, verification of saved scores and opening the main searches | 80 passed | 103.01 s |
| Paper 2 coverage, first group | 359 passed. One older example lacked the new comparison settings for LogD. The reader refused it. | 25.90 s |
| Paper 2 coverage, second group | 204 passed. One test expected hERG Ki to start after five pruned folds. Local changes outside `953b3440` require the full comparisons too. | 22.93 s |
| Paper 2 outline check repeated with a complete LogD example | 49 passed, including refusal of the incomplete example and acceptance of an empty augmentation score for the unaugmented view. These tests overlap the first group. | 2.87 s |
| Paper 2 opening checks using the published copies of `sections.py`, `ledger.py` and `audit.py` at `953b3440` | All 3 passed. The working copy has a separate change to the order in which calculations can start. | 4.65 s |
| Noise comparisons and checks on saved results | 220 passed. The checkout changed during this check. | 54.05 s |
| Paper 3 similarity and cliff comparisons, first group | 160 passed. Recovery after an interruption mistook a macOS metadata file starting with `._` for a saved score. | 34.90 s |
| Paper 3 similarity and cliff comparisons, second group including recovery | 200 passed after excluding macOS metadata. The recovery test also checked the original file after a failed write. | 20.55 s |
| Dispatch, scheduling, job status and progress | 251 passed. | 36.03 s |
| Ledger calculations and dependencies | 64 passed, 2 failed and 2 omitted. Both failures used an older hERG Ki example that lacked the training features for each fold. The omissions cover rewriting the plan and a separate test of all meta-learners. | 55.81 s |
| Updated examples, first retry | The result file check passed. A second set of fold sizes in the meta-learner example still used different graph features. | 4.43 s |
| Both hERG Ki ledger examples with their corresponding search inputs | 2 passed. The comparison still rejects a missing result or fold. | 4.33 s |
| Scheduling, models and queues together | Stopped at the time limit with five failures visible. Repeating in shorter groups. | 115 s |
| Model scheduling, resources and run changes | 153 passed. One TATA example expected an SVM warning after the model list had already changed. | 40.80 s |
| Queue commands | 43 passed. One copy of the command in a temporary directory could not import the experiment code. | 92.28 s |
| Antibody, molecular, genomic and cache checks, first group | 451 passed. | 39.16 s |
| Repeated TATA and isolated queue checks | 2 passed. The TATA test starts with the excluded model in its example. The queue checks the live pointer before importing submission helpers. | 3.10 s |
| Three-way ranking on synthetic scores | 12 passed. Two examples supplied rounded means inconsistent with the five stored scores. | 4.46 s |
| Three-way ranking with baseline coverage and read-only search checks | 71 passed. Same two examples reproduced before updating the stored means. | 22.95 s |
| Three-way ranking and search report | 21 passed. The tests cover lower RMSE, higher AUROC, exact ties, changed scores and donors, different splits, a missing method and an unchanged original database. | 5.19 s |
| 07_views | Stopped at 115 s after 165 checks, one failure to isolate. No files in the run changed. | 115.08 s |
| December queue report | The simulated ARC report ran on the earlier plan and changed neither file. It refused a missing switch beside planned comparisons and a second missing setting. One test passed. | 20.46 s |
