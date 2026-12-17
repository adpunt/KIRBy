# Papers 2 and 3 ledger · 17 December 2026

**Next on ARC** · [Read the November run and check the proposed extension](tests/slurm_scripts/runbook/PAPERS.md#check-the-november-run).
No new submission has been made here.
Keep the November run and all earlier search caches.

## Questions waiting for Adelaide

| Choice | Evidence | Work waiting |
|---|---|---|
| Second model for `nt_promoter_tata` | [October results](scratchpad/precompute_cuts/DECISIONS.md) include LightGBM at 0.7173 MCC, SVM at 0.7104 MCC and DNN at 0.6995 MCC. The [December policy](tests/experiments/dataset_policy.py) excludes SVM. | Searches on one prediction task |
| Losses and further training | Local report `PRETRAINING_ANSWERS_FOR_LEDGER.md` and [earlier measurements](#pretraining-evidence). | 55 units per objective, 220 units across 11 prediction tasks |
| First models to test on each new prediction task | [Intake](INTAKE_TAKE2.md) and [ledger checks](tests/experiments/papers/model_sweep.py). No new task has been opened here. | Initial sweep, then selection of 2 models per prediction task |
| Default models and importance methods for sequence classification and sequence labelling | The default model tests and the importance method tests are separate framework experiments. | Future per-series and per-time-step searches |
| Tasks for the meta-learner with separate hybrids | Selection uses results and runtime. | Corresponding Paper 2 units |
| Noise grid cuts | Review fold 0 on hERG Ki, Caco-2, QM9 HLG and LogD. | Selection after the representative results arrive |

## Search instructions

- “each prediction task requires its own search + whole process”
- “one result per budget per model” · The main pruned search covers all 8 budgets on each outer fold.
- “Actual full search - for each model, take the top budget.” · Compare the same prediction task, model, fold and budget without pruning.
- “just figure out an industry standard way to solve this” · For exact ties the ledger uses increasing feature count and keeps all tied scores.
  [Scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/model_selection/_search.py#L790-L803) selects the first best rank using [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.argmin.html).
  The increasing order is a ledger convention.
- “The reduced search is implemented using the approved conditional expansion up to three.” · Verify on ARC after all 195 standard pruned folds finish.
- “Default model testing stays out of the ledger” · The initial sweep on a new prediction task belongs in the ledger.
- “start fresh from the thesis results” · Earlier full searches need proof of unchanged settings and inputs before reuse.

## Queue and checks

The [November summary](PAPERS_LEDGER_PLAN_2026-12-16.md#ledger-update-17-december-2026) covers 39 vector prediction tasks.
Paper 3 shares 30 prediction tasks with Paper 2.
MoleculeACE has a separate benchmark.
Slurm reported timeouts for all 41 jobs still marked running.
The November ledger records 226 completed search units.
The 226 records still need verification.

The new plan has 80 model and prediction task combinations across 39 prediction tasks.
The main search records 3,200 best scores across 8 budgets and 5 outer folds.
The plan has 400 [unpruned comparisons](tests/slurm_scripts/runbook/PAPERS.md#verify-the-best-budget-per-model).
The second model decision for `nt_promoter_tata` holds 10 comparisons.
These counts describe planned work.
The time saved across all budgets remains unmeasured.

The isolated plan on 17 December contains 3,820 units.
Every unit remains pending in the isolated copy.
The initial model sweep has no finalized prediction tasks yet.

| Step | Planned units |
|---|---:|
| Representation builds | 39 |
| Main pruned search | 195 |
| Fast search | 195 |
| Unpruned comparison at the best budget | 400 |
| Pretraining search with exclusions | 55 |
| Paper 2 experiments | 877 |
| Pretraining | 220 |
| Paper 3 experiments including noise fold 0 | 1,039 |
| Noise folds 1 to 4 | 800 |

| Check | Status |
|---|---|
| Main search | The worker records labels, groups, fold indices, views and search settings. Missing evidence holds dependent work. |
| Unpruned comparison | A synthetic worker run verified the selected model, fold, budget and saved results. Server testing remains open. |
| Additional searches | The reduced settings come from the same prediction task. Verification on ARC waits for 195 completed standard pruned folds. |
| Legacy full search across all budgets | Keep results and attempts available for inspection. No further claims under the new instruction. |
| Fast tier | Separate comparison in the [Paper 2 outline](PAPER_2_OUTLINE.md). |
| Standard search with 3 representations excluded | Separate pretraining requirement on 11 prediction tasks. The 55 units stay at the back of the queue. |
| Pretraining | Closed. Verify both molecule lists, activity labels, the 11 exclusions and the server test. |
| Paper 3 | Verify the cliff results, the inclusive gap, mmpdb, grouped_flip, the noise grid and the fold 0 review on ARC. |
| Later noise folds | Folds 1 to 4 stay at the back of the queue. Queue order alone allows later folds to start when no earlier work can run. |
| Submission | Adelaide runs the server commands. Check measured starts and wall times before each submission. No priorities changed here. |

## Worker checks on 17 December

The [isolated worker checks](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md#search-checks-from-the-november-run) accept the earlier settings.
The local source ledger, settings and current run stayed unchanged.
The following Caco-2 checks used normal settings.
No completed search score came from the local checks.

| Local worker check | Outcome |
|---|---|
| Representations | All 15 representations were present. |
| Pruned search on fold 0 | The worker reached the 120 second limit after 8 single-view fits. The comparison still needs a completed search. |
| Pruned and fast searches on fold 1 | Both reached the 120 second limit during single-view fitting. All 10 general views, samples, labels and groups matched. |
| Search with exclusions on fold 2 | The search reached the 120 second limit during single-view fitting. Of the 3 exclusions, only `graph_kernel` appeared in the 10 general views. The search used 9 views. |
| DNN comparison on fold 0 | The worker waited for the pruned result and used 0 attempts. A real comparison still needs a completed pruned fold. |

The [model capacity check](tests/test_papers_reduced_nested.py) verifies the family evaluator and a separate cache for each fold.
The [worker checks on ARC](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md#check-the-ledger-and-worker-before-submission) remain open.

### Local tests

| Coverage | Passed checks |
|---|---:|
| Experiments, pretraining, cached views and pruning | 281 |
| Ledger, inputs, comparisons, reports and fold 0 review | 366 |
| Queues, workers and historical searches | 120 |
| Total | 767 |

The ledger rewrite test and the known Mac LightGBM crash test were excluded.
The synthetic Gaussian process test produced 9 convergence warnings.
Jupyter produced 1 warning about its path names.
The isolated plan passed verification with 0 completed results.
The representation audit reported 34 prediction tasks missing at least one verified view on the Mac.
Both checks preserved the ledger, progress document, events and settings.

### Checks before another attempt

- A failed configuration stops the search before a pruning vote can use an incomplete comparison.
- A missing input record or a changed score database holds the comparison before the worker claims the unit.
- The pretraining worker checks the held-out samples and views against the search with exclusions.
- A damaged noise score file stops the review with the path and byte offset.
- The fold 0 review and later noise folds require the same verified reduced searches as the saved scores.
- The queue uses successful timings from the same prediction task and matching work when checking a wall.
- An empty `--run` value stops a worker before a missing shell variable can send an isolated retry to the live run.

### Representation records

The local Caco-2 build record matched all 15 cached arrays with 2,158 molecules each.
Only 5 of the 39 local prediction tasks had every requested file and original build record.
The 5 tasks were hERG Ki, Caco-2, LogD, `flab_expression_koenig` and `nt_promoter_tata`.
The other 34 tasks had missing views or missing build evidence on the Mac.
The [build check](tests/experiments/papers/representation_cache.py) found 7 local caches with sample order recorded only at a later load.
The affected tasks are `abagym_EGFR`, `nt_H3K27me3`, `nt_H3K4me3`, `nt_H3K9ac`, `nt_H3K9me3`, `gb_human_enhancers_cohn` and `buchwald_hartwig`.
The local cache for `tz_her2_multiclass` was absent.
The [ARC check](tests/slurm_scripts/runbook/PAPERS.md#check-the-november-run) uses `audit --representations` to list missing views per task.
The hours required to rebuild any unverified views on ARC are unmeasured.

## Pretraining evidence

On 17 December Adelaide approved standardizing continuous features throughout and preserving binary features.
Adelaide wrote “I think this is a good rule”.
The [ledger](tests/experiments/papers/pretraining_inputs.py) requires `pretraining.standardize_features=true`.
The [worker](tests/experiments/papers/pretraining.py) reuses the same transform during further training and held-out scoring.
An extension keeps existing values. The audit reports incompatible values.

The separate chat report verified the local exclusion files for all 11 prediction tasks.
Together the files contain 35,737 distinct InChIKeys.
The local ChEMBL list lacks 5 required build fields and activity labels.
The combined list was absent from the local input directory.
Neither ARC list has been verified.
The current worker accepts fixed further training settings and has no matched fit from scratch.
The 4 saved full files for the [f29 survey](tests/experiments/framework/f29_model_and_tuning_survey.py) contain no tuned scores for any model.
Both [September timing runs](PRECOMPUTE_RUN_PLAN_2026_09_14.md#L929) used the same DNN settings.
The cost of tuning further training remains unmeasured.

The local ChEMBL build record reports 2,084,724 input molecules, 1 unreadable molecule, 18,145 exclusions and 2,066,578 retained molecules.
The local build record alone cannot establish activity labels or availability on ARC.
The [handoff](PRETRAINING_LEDGER_HANDOFF_2026-12-17.md) specifies checks against the recorded build.

The [earlier ECFP4 results](tests/results_server/comparisons/imrie_transfer_learning.json) compare training from scratch with further training.
The [script](tests/experiments/imrie_transfer_learning.py) changes initialization and learning rate together.
The score difference for the learning rate alone is unmeasured.

| Prediction task | From scratch, RMSE | Further training, RMSE |
|---|---:|---:|
| LogD | 0.5251 | 0.6813 |
| Caco-2 | 0.3001 | 0.3496 |

The [framework loss experiment](tests/experiments/framework/f34_loss_functions.py) has no saved scores in the local copies checked.
The October [noise experiment](tests/experiments/noise/n33_robust_training.py) used fixed hybrids without pretraining.
Each score below uses clean labels on outer fold 0 at 0% censoring.
Huber values multiply the residual scale.

| DNN loss | Caco-2 first hybrid RMSE | Caco-2 second hybrid RMSE | hERG Ki first hybrid RMSE | hERG Ki second hybrid RMSE | LogD first hybrid RMSE | LogD second hybrid RMSE |
|---|---:|---:|---:|---:|---:|---:|
| MSE | 0.23407 | 0.23963 | 0.59723 | 0.61203 | 0.39772 | 0.39464 |
| Huber × 0.5 | 0.23747 | 0.23886 | 0.62272 | 0.64000 | 0.40034 | 0.39401 |
| Huber × 1 | 0.23217 | 0.24238 | 0.62311 | 0.62033 | 0.39985 | 0.38610 |
| Huber × 1.5 | 0.23517 | 0.23957 | 0.62173 | 0.58755 | 0.39901 | 0.38514 |
| Huber × 2 | 0.23794 | 0.23726 | 0.63394 | 0.60318 | 0.39962 | 0.39098 |

The saved scores are in `/Volumes/seagate/kirby_results_2026-10-10b/noise/n33_robust_training/{caco2,herg_ki,logd}__censoring.json`.
The keys under `summary.per_level.0` are `hybrid` and `hybrid__general2`.
