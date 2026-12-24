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
| Views, second group split by file | 97 passed. The main search code changed while this group ran. The tests cover molecular inputs, cache paths, hardware selection and numbering. | 95.36 s |
| Isolated view reuse, private rebuilds and QM9 inputs | 52 passed. The three-molecule example for QM9 cannot stand in for 4,992 distinct molecules. The sample count check refused it. | 34.92 s |
| Adding augmentation during searches | 19 passed. The example needs to identify a prediction task without augmentation features before counting the additions. | 6.64 s |
| Adding augmentation, corrected example | 20 passed. All original attempts and running jobs survived. The separate QM9 example failed because its SELFormer view had only two features. | 17.62 s |
| QM9 and reaction views, including the corrected isolated example | 53 passed. The synthetic source has an explicit order and 768 nonzero SELFormer features per molecule. The production checks are unchanged. | 20.09 s |
| Representation cache, required views and retries | 105 passed. Each part of the earlier group that hit the time limit has now run. | 27.59 s |
| Pretraining readiness, inputs and isolated checks | All 180 passed in the local checkout. The ARC molecule lists still need their own verification. | 71.85 s |
| Unpruned comparison and C21 | All 28 passed, including a better augmented score, tied methods, changed augmentation values and the original hybrid for C21. | 6.52 s |
| Remaining score and scheduling checks | 164 had passed at the time limit. Repeat the final group in smaller parts. | 115.09 s |
| Search selection, read-only inputs, unpruned results and C21 | 36 passed, including the condition with the lowest error and the original comparison. | 38.36 s |
| Remaining scheduling checks | The final 24 passed, including scope, time limits and missing views. The overlap covers the earlier stopping point. | 40.81 s |
| Reduced comparison, five original and augmented folds, openings | All 38 passed. The additional searches kept the better uncapped RMSE, and changing just the capped database invalidated the previous reduced search. | 20.03 s |
| Both papers reading the same completed fold | The paired example passed. It read all three searches from SQLite, selected RMSE 0.125 over 0.25, kept 0.25 for the C21 control, read distance and similarity searches, then refused changed features. New fits and writes were forbidden. | 12.15 s |
| Training samples passed to the main search | Both examples stopped before the call because the isolated test had not registered LogD. | 8.36 s |
| Training samples, second check | Both examples reached the lock that protects a search from simultaneous changes. The temporary folder still lacked a ledger file. | 12.08 s |
| Training samples through preview, application and dispatch | Both methods passed. The test intercepted the call to the estimator and checked labels, groups, features, all budgets, registered models and pruning across general prediction, kNN and similarity. No fit ran. | 3.69 s |
| Similarity winners, neighbour comparisons, s08 and an isolated pruned search with no paper chosen | 31 passed. Artificial scores favour different conditions at 10 and 25 features. The neighbour comparison keeps the winning condition. | 7.65 s |
| Compare names of general views and augmentation views on the 39 registered tasks | No name appeared in both lists on the same task. Five tasks name paratope or structural among the added features. The exclusion list in the census is empty. Its earlier search settings kept added features on only two of these tasks. | 2.8 s |
| Main search conditions in Paper 2 and Paper 3, C02 scores, count of identical samples and feature importance | 134 passed. A simulated tie kept both conditions and separate scores for all five folds. A missing budget, wrong total feature count or an earlier result without these conditions failed verification. | 19.31 s including process exit |
| Feature counts in C08, C09, C17, C18, C19 and C22 | 246 passed. All three failures correctly rejected inconsistent counts but omitted the experiment name in the error. Restore the name and fold in the message. | 14.96 s |
| C09 and C22 failures, selected feature indices in C17, matched views in C18, actual number of features in C22 | 42 passed. The refusal now names the experiment and fold. Corrupting an added feature index, a contributing view or an added feature count failed verification. | 3.98 s |
| C11, reading saved search scores and similarity reports, checkpoints and feature counts | 49 passed. Experiments keep their requested conditions separate. No model search was scheduled. | 19.52 s |
| C24 transfer between outer folds | 35 passed. In the artificial example each main fold picked two original and nine added features. The separate search with two folds left out picked two original features. The transfer kept the two sets distinct and rejected a changed count. | 4.36 s |
| 02u_added_signal | The synthetic search returned no SVM winner with one setting. Check how the search handles a single setting before interpreting the score. | 5.04 s |
| 02v_added_signal | The original SVM score was present. The capped search returned zero scores and no recorded failure. | 6.52 s |
| 02w_added_signal | Reproduced the cause. The engine skips LogD SVM for capped augmentation by prediction task name, even on 64 synthetic training samples. No ARC change. | 6.29 s |
| Main search model lists compared with the older time limits | Five molecular tasks would lose the SVM when capped and three antibody tasks when uncapped. An additional 5,000-sample limit applies to uncapped SVM fits. | 2.7 s |
| Synthetic SVM fit, selection and rebuild, 64 training and 16 held out | Passed. On the artificial example, inner RMSE was 1.0293 without augmentation, 0.6524 capped and 0.7888 uncapped. The search reported 10, 10 and 17 features. These exercise the LogD model policy. No LogD data or paper scores were used. | 7.32 s |
| Real search databases with artificial inputs | Passed. Each of the three private databases contained exactly its SVM score with the expected augmentation method and the correct list of extra views. Both rebuilt matrices matched the requested feature counts. | 7.94 s |
| Pruned searches and model coverage | 75 passed. The SVM was available for an uncapped comparison at 9,607 training samples. The original 10,000-sample limit still rejected 10,001. These two checks stopped before fitting. A missing requested model prevented acceptance. | 25.26 s |
| Read and rebuild after closing all three search databases | Passed with five inner folds. The same code used by the papers recovered each saved score, model, condition and feature set for the artificial data. Some fits used equal allocations or fewer than ten features because the original views held random numbers. The earlier two-fold RMSEs above describe a different software check. | 10.62 s |
| C08 three-model comparisons | 17 passed. Two tests expected a changed request to be refused, but the test still supplied the original pair. Correct the test input. | 6.05 s |
| C08 for Factor Xa and Mpro, plus checks of unanswered questions | 19 passed. Both one and two alternatives per model completed with artificial data. A changed choice, omitted fit, repeated target, target equal to the source model or unknown model failed verification. Missing answers keep the comparisons closed. | 14.16 s |
| Adams positional views, two tasks | 17 passed. With an explicit test setting, 229 positions gave 1,145 features. Changing that count in the saved output failed validation. The ledger continues to hold both comparisons when the setting is missing. The Koenig inputs still have 228 positions. | 4.02 s |
| C19 agreement with the ten nearest training samples | 42 passed. Renaming the three classes preserved the weights, and the binary example matched the original rule. One test of changing the request failed because its test code did not import copy. | 4.57 s |
| C19 agreement with the ten nearest training samples, checked again | 43 passed. The synthetic multiclass run stored all five comparisons. Removing either weighted comparison or changing the minimum prevented reuse. No HER2 scores were produced. | 4.31 s |
| Keeping the original view when comparing previously identical molecules | 14 passed. Both feature choices preserved the original features. The comparison rejected incomplete folds and required a choice for each task. These were artificial inputs. | 8.49 s |
| Reusing the comparison after changing the graph features for one fold | 15 passed. Only the two comparisons in the changed fold repeated. A second retry reused both. The checks also rejected a changed list of selected features and a mismatched saved fold. | 9.26 s |
| Starting a full comparison directly or through the ledger | Both checks passed. The full comparison waited for each requested method on fold 0 and could proceed while fold 1 remained unfinished. The existing check on a run without augmentation still passed. | 4.93 s |
| Rechecked with the ledger, audit and section reports from commit `28810552` | Six passed with 69 warnings. These covered the preview, direct and scheduled full comparisons, reduced comparisons, saved and rebuilt SVM searches, and reuse after changing one fold’s graph features. The small artificial inputs gave some zero importance values and left some feature budgets unfilled. | 15.89 s |
| C01, C04 and S01 with no main search | Initially all five examples waited. With the change, three hERG Ki and two binary trastuzumab–HER2 examples could start. Two initial test invocations stopped at import. In the first working invocation two assertions assumed a memory requirement for small tasks. After correcting the test, all six checks and the three isolated run checks passed. | 9.35 s, 4.84 s, 3.85 s |
| Paper 2 views | Eight checks passed including the training split comparison on 50 artificial samples. The ninth checked that the three hERG IC50 experiments compare the same measurements while the main search uses molecule means. All nine passed. | 3.71 s, 3.41 s |
| S01 | The first comparison used the in-memory example. The check on the saved file passed with the two dependency checks. It verified graph features and ESM-2 residue selection on each training split. | 4.18 s, 3.14 s |
| ChEMBL comparison | All 17 checks passed including selection from all three approved searches. These are checks on artificial results. | 24.37 s |
| First experiment checks on ARC · local preparation only | Three checks passed. The December settings stayed unchanged in the small example. A missing input held only the work that needed it. The command refused noninteractive jobs and waited if the allocation had too little time. | 2.89 s |
| General ARC jobs | Four checks passed using a simulated queue. Three ready calculations took one short and two medium jobs. Repeating both commands added none. If a calculation was taken during the estimate, the command stopped before submitting. The earlier numeric form still works. | 0.32 s |
| C03 | The four examples passed. In the synthetic example the variance between tasks was 180 and that between models within tasks was 100. A changed C02 source or training input prevented reuse. | 2.91 s |
| Paper 2 transfer | The first check found a missing import. The six examples passed after correction, including an interruption after two folds, restarting at fold 2 and checking 80 example scores. The final pass corrected a test that used the old message for shared samples. | 4.17 s, 4.41 s, 4.48 s |
| Reaction comparison | Three checks passed with artificial data. They checked 62 screen results, two different searches for each of five folds, restart and a changed held-out score. | 5.17 s, 5.16 s |
| C21 | Four checks passed. The original search is sufficient when comparing with its winner. A missing database or different labels stopped the read. The hERG IC50 measurement comparison cannot use a winner from molecule means. | 6.41 s |
| Scheduling | Four checks passed. The original LogD folds released C21 while C02 waited. C03 and transfer were added once. A reaction selection changed only the named task. C08 no longer depends on C02. C09 still needs both C02 and C06. | 6.21 s |
| Combining predictions in Paper 2 | Eleven synthetic checks and then 13 passed. Two registered models shared one read of the main results. The seven other candidates compared all three methods separately inside the experiment. The five selected models included capped and uncapped hybrids. Invalid predictions and changed features or winners prevented reuse. | 3.09 s, 3.04 s |
| Opening individual experiments | Two local examples passed. The December plan also passed on its own. The selected experiments could start without opening the rest of either paper. | 4.07 s, 3.73 s |
| Queue preview for tonight | The December example showed 195 original searches and 310 additions. One active fold and one confirmed timeout left four original searches available for hERG Ki. The preview left the main run and the isolated check untouched. Once both methods were added to the example, the report counted five capped and five uncapped hERG Ki searches without proposing them twice. | 4.38 s, 5.21 s |
| Paper 2 features on each training fold | Twelve experiments record the fitted features. Four and then seven small checks passed. The last C16 example recorded why 2,000 features exhaust one fold and required a score on a fold with 2,001 features. The C24 check also covered searches leaving two folds out and retained predictions where stability was undefined. | 2.82 s, 3.32 s, 2.41 s |
| S03 and the held-out labels | Four existing checks passed. After aligning the example with the Paper 2 format, the changed input check passed. Selection included the added view in the comparison and its summary for both capped and uncapped. Unchanged partial results were reused. A missing view was rejected. | 6.24 s, 2.98 s |
| S02, S05, S08, S09 and S10 | Twelve training input checks and eleven checks on saved scores passed. In a further 28 checks, 27 passed and an invalid GP exclusion gave the wrong error. The corrected case passed. Failed S08 and S10 fits are separated from undefined Spearman correlations for constant predictions. | 4.93 s, 5.86 s, 4.33 s for corrected case |
| Paper 2 prediction intervals, 24 December | Fourteen synthetic checks passed, including all three models on Factor Xa and Mpro, rejection of a switched model and held-out width and coverage checks. The December plan preview passed separately. It went from 526 to 528 calculations needing no more Paper 2 settings, with the original 877 planned. No ARC scores measured. | 5.93 s, 7.69 s |
| Identical vectors and scaffold comparisons | Three small examples checked feature identities, restart of a damaged fold, both augmentation conditions and rejection of a missing added view. The end-to-end file checks also rejected a census with the wrong training split. | 3.99 s, 4.09 s |
| Paper 3 similarity scores and restart | Five examples passed including a failed fit, a damaged saved fold, S09 inputs, training features, 72 settings on both sides and a stale summary. The files tested stayed unchanged while unrelated files changed. | 10.64 s |
| ARC queue and submission | Three small queue examples passed. Both commands counted the same one available retry out of five recorded attempts. One was active, one had failed, one timed out with all four attempts used and one had no matching accounting record. No claim changed. | 6.38 s |
| Remaining Paper 2 comparisons | Seven synthetic checks passed for official Matbench test identities, predictions, errors, saved work and missing inputs. Two more passed for the ledger plan and C03 and transfer dependencies. Unregistered tasks cannot run. No MODNet training or tentative comparisons started. | 3.82 s, 3.82 s |
