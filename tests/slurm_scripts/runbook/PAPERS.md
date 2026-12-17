# Papers 2 and 3 on the server

See [the server environment](SERVER_ENVIRONMENT.md) and [the two ledgers](RUN_BOTH_LEDGERS.md) before submission.
The [plan](../../experiments/papers/plan.py) uses separate labels, folds, searches, blueprints, results and attempts for each prediction task.

Paper 2 has 39 vector prediction tasks.
Paper 3 shares 30 of those prediction tasks.
QM9 has 3 prediction tasks. Adams has 2 prediction tasks.
MoleculeACE adds 30 benchmark tasks across 29 target identifiers.
CHEMBL237 has separate Ki and EC50 results.
The MoleculeACE comparison uses supplied flags.
The 30 benchmark tasks have no KIRBy search units in this plan.

Per-series and per-time-step experiments await model lists, importance methods and finalized datasets.
The [importance comparison](../../experiments/framework/F44.md) runs separately.
The [Paper 2 outline](../../../PAPER_2_OUTLINE.md) uses the existing c07 and c15 results.

## Files in the run folder

| File | Contents |
|---|---|
| `RUN_SETTINGS.json` | Steps open for work, search settings and experiment inputs |
| `ledger.json` | Unit states and claims. Writes use `ledger.lock` |
| `PAPERS.md` | Progress, holds, elapsed hours and failed units |
| `events.jsonl` | Changes to the ledger |
| `logs/<task>__<step>__<unit>.log` | Unit output |
| `cache/` | Representations and downloaded data |
| `pruned_winners/<task>__f<fold>.json` | All 8 budget scores per model, tied settings and verified inputs for one outer fold |
| `full_check/<task>/full__<model>__f<fold>.json` | The unpruned comparison for one model and outer fold |
| `complexity/`, `similarity/`, `noise/`, `noise_rest/`, `cliffs/`, `comparisons/`, `meta_learner/`, `pretraining/` | Experiment results |

`tests/results/CURRENT_PAPERS` names the live run.
Use `ledger.py extend --all` to update an existing plan.
The [audit](../../experiments/papers/audit.py) reads the ledger without changing the run.
`ledger.py audit --verify` checks the plan and saved outputs for completed units.
Representation builds have no result file.
The audit reports skipped units separately.

## Check the November run

Run the read-only checks on ARC once the server checkout includes the commands.
The job check uses Slurm accounting on ARC and HTC.
The extension preview shows every step's added and retired units.
The preview keeps the saved work, attempt counts, claims, settings and priorities unchanged.

```bash
cd /data/stat-ecr/scat9264/KIRBy
RUN=/data/stat-ecr/scat9264/papers/run_2026_11_03
python3 tests/experiments/papers/ledger.py --run "$RUN" audit --jobs
python3 tests/experiments/papers/ledger.py --run "$RUN" audit --representations
python3 tests/experiments/papers/ledger.py --run "$RUN" extend --all --dry-run
python3 tests/experiments/papers/ledger.py --run "$RUN" audit --pretraining
python3 tests/experiments/papers/ledger.py --run "$RUN" audit --full-searches
```

The November run predates pretraining.
The representation audit checks saved build records and array headers for each prediction task.
The audit leaves the live run unchanged.
The loader compares the recorded sample order against the actual order before fitting.
The pretraining audit reports missing steps until the extension.
The [full search check](../../experiments/papers/full_search_audit.py) compares completed full searches with the complete grid and the original worker logs.
Names and widths alone cannot establish unchanged feature values.
New searches record their actual grids and hashes of the input arrays, labels, groups and fold indices.
The report checks the logged settings, view widths and training label and group hashes against the stored scores.
Older logs lack the hashes of the input arrays.
The 16 December archive holds earlier databases without `input_kind`.
If the directory containing the November full search databases is known, add `--full-search-archive DIR` to `audit --full-searches`.
The report separates archived scores from current scores.
Neither source grants automatic approval for reuse.

Only use `extend --all` on a live run after checking the preview and the saved work.
The extension preserves earlier settings, attempts and completed searches.
The earlier `search_full` step remains available for inspection only, even with an open setting.
The new `full_check` step starts closed.
An extension alone cannot make a missing or incompatible database usable.
Keep every original search cache intact.

## The caches

Each search uses a separate cache with an initially empty score store.
The main directories are `cache_pruned`, `cache_fast` and `cache_reps_excluded` inside the run.
Keep the historical `cache_full` unchanged.
Each comparison uses a separate folder in `cache_full_check` for the prediction task, fold, model, budget and source.
The elapsed hours per search unit cover all applicable searches for one prediction task and outer fold.

- The representation step uses `<run>/cache`.
- Each new search cache starts without search results, baselines, fold scores or checkpoints.
- New runs share downloaded data and link existing representation arrays with a verified build record.
- The build record must include the sample count and sample order from the original build.
- An identity recorded during a later load cannot confirm the sample order at build time.
- A new run builds any missing or unverified representations under its own `cache/rep_cache/`.
- The searches and comparisons share the same representation files within the run.
- An existing run with unverified arrays reports a hold before the worker can claim a unit.
- Keep the earlier files in place. Check the reported `_identity.json` and the original build before reusing the views.
- An isolated worker check keeps new files in the isolated run. Existing search scores stay in their original directories.
- `papers_inputs/` in each main cache records the inputs before fitting. Unidentified partial searches stay held.
- Clean reads use the saved pruned scores. Additional searches use separate names and the reduced settings for the prediction task.

## Steps and prerequisites

| Step | Work per prediction task | Prerequisites |
|---|---|---|
| `reps` | Build missing representations, including augmentation, and check existing files | Task on the run list |
| `search_pruned` | Full search space with calibrated pruning, one unit per outer fold | Successful representations and registered models |
| `search_fast` | Fast tier, one unit per outer fold | Same |
| `full_check` | General predictive search without pruning at the best budget for each model and outer fold | Verified pruned fold on the same prediction task |
| `search_reps_excluded` | Full search space without pruning, omitting `mordred`, `graph_kernel` and `dimenetpp` | Same, limited to 11 pretraining tasks |
| `paper2` | Vector experiments, comparisons and one meta-learner unit per outer fold | All 5 selected search folds and applicable settings |
| `pretraining` | One unit per objective and outer fold | All 5 `search_reps_excluded` folds and verified inputs |
| `paper3` | Similarity, small-molecule activity cliffs, comparisons and noise fold 0 | Selected search folds and applicable settings |
| `paper3_noise_rest` | Noise folds 1 to 4 in `noise_rest/` | Verified fold 0 and queue conditions below |
| `model_sweep` | Initial model comparison for a finalized prediction task | Registered implementation, settings for every fit and an open step |

Each step after `reps` also needs an open gate.
The later noise folds use the `paper3` gate.
Default model comparisons and importance method comparisons run outside the ledger.
The initial model comparison has a separate entry for each prediction task.
Use `ledger.py sweep-report TASK` to review scores and times before choosing models.
The comparison makes no automatic selection.
Read `experiments_search` in the current settings before opening either paper.
The reduced search requires `experiments_search` set to `pruned`.
The reduced search requires the standard pruned search for every expected fold.
The [reduced search settings](../../../PAPER3_IMPLEMENTATION/clean_cutoffs.md) apply separately from the noise review.

### Verify the reduced search on ARC

Adelaide wrote “Verify the integration on ARC once all standard pruned folds are complete.”
Use the current code in an allocated CPU session after the [queue check](SERVER_ENVIRONMENT.md#checking-partitions-and-start-times).
The command needs the Papers run with all 39 vector prediction tasks and 5 outer folds.
The progress report at commit `e3a50327` showed 85 of 195 standard pruned folds complete.
The verification command requires the newer ledger code.

```bash
python3 tests/experiments/papers/ledger.py audit --verify-reduced
```

The check reads the ledger first.
If any standard pruned fold is unfinished, the check reports the count and stops before opening any search file.
After all 195 folds finish, the check verifies each database, prediction task, model, metric, budget, input record and winning score.
The check rebuilds the approved conditional expansion up to 3 configurations in memory and compares any existing record.
The check covers Paper 2 searches and both searches in the comparison with kNN.
The check also covers fold 0, later folds, applicable cliff work and the comparison across the 4 representative tasks.
No models run, no units start and no files in the run change.
Preserve all databases on any error.
The check neither opens the Paper 3 gate nor changes the noise review.

Paper 3 includes `s09` after `s02`, `s05`, `s08` and `s10`.
The ChEMBL comparison requires D2, Factor Xa and Mpro.
The MoleculeACE comparison requires all 30 main Paper 3 tasks in the plan.
The comparison of hybrid metrics needs the 4 representative tasks.
The isolated Paper 3 check includes the MoleculeACE build, agreement, cliff model and classifier sweep.

### Noise fold 0 and queue order

Adelaide wrote “you don't need a formal pause, just after fold 0 the queue gets shifted”.
The standard runs of `n43` to `n47` write fold 0 to `noise/`.
The [16 December decision](../../../PAPER3_IMPLEMENTATION/02_her_decisions.md) replaces the earlier percentage with 4 representative prediction tasks.
The ledger announces the review once every standard fold 0 result for those tasks passes verification.
Other prediction tasks with the least progress on Paper 3 then take priority.
Use [review_fold0.py](../../experiments/papers/review_fold0.py) with the [walkthrough](../../../NOISE_GRID_CUT_WALKTHROUGH.md).
Neither isolated run supplies results for the review.
Adelaide chooses the cuts.

Folds 1 to 4 wait for verified fold 0 results on hERG Ki, Caco-2, QM9 gap and LogD.
Each later unit also waits for the matching verified fold 0 result on the same task.
Later noise folds, the search with 3 representations excluded and pretraining all wait behind other runnable work.
The queue can reach later folds before a review finishes.

The standard cleanup run of `n44` precedes the corresponding variant cleanups.
Use `paper3.cutoff_sweep` for selected cutoff settings and `paper3.variant_cleanups` for the path to the selected comparisons.
Run `ledger.py extend --all` after changing either selection.
The plan records the selection in the unit name and result path.
Earlier shell variables cannot activate a second run.

### Searches

A search unit runs `orchestrate/search_unit.py DATASET --fold k`.
The unit covers applicable general, kNN and similarity searches.
The registered models come from `decided_grid.json`.
The worker requires the latest attempt to finish with every registered model and no failed model.
If a configuration raises or returns a nonfinite mean, the main search stops before the next pruning vote or comparison.
The search keeps the successful scores already computed for a retry.
The worker and audit both read the general search database for the requested prediction task and outer fold.
Both checks require finite scores at every budget in the prediction task's metric.
The search with exclusions requires every general configuration and every model's blueprint.
Scores with different labels, groups, training folds or representations cannot complete one search.
The worker checks representation names against the exclusions.
An active SQLite journal prevents verification. Preserve the database and check again after the writer finishes.
The kNN check requires all 6 kNN budgets.
The similarity check requires all 8 budgets where the similarity objective is defined.
The [dataset rules](../../experiments/dataset_policy.py) identify the tasks with undefined similarity.

| setting | pruned and search with exclusions | fast |
|---|---|---|
| budgets, in features | 10, 25, 50, 100, 250, 500, 1000, 2000 | same |
| importance methods | deeplift, lightgbm_gain, treeshap | lightgbm_gain |
| allocation methods | performance_weighted, power_2, softmax_T1, rank_exp_d0.3, wglobal_power2 | performance_weighted, power_2, rank_exp_d0.3 |
| internal evaluators | match, rf, lightgbm, dnn | same |
| representation counts | 2, 3, 5, all | 3, all |

The kNN search uses 10, 25, 50, 100, 250 and 500 features.
The sole downstream model and internal evaluator are both kNN.
Pruning records under `cache_pruned/searches/` list the settings dropped, the voting folds and the configuration counts before and after pruning.

### Verify the best budget per model

Adelaide wrote “Actual full search - for each model, take the top budget.”
The pruned search reports the best unrounded inner score at each of the 8 budgets for each model on each outer fold.
The [comparison](../../experiments/papers/full_check.py) uses the best of those budgets.
Exact ties use the smallest feature count and the report keeps every tie.
The unpruned search keeps the same general settings, training samples, labels, groups and views for the selected model and budget.
The check requires every configuration at the chosen budget.
The comparison never schedules an additional kNN or similarity search.
The 55 search units with exclusions for pretraining still cover all budgets.

Run the summary or request all budgets on one prediction task.

```bash
python3 tests/experiments/papers/ledger.py search-report
python3 tests/experiments/papers/ledger.py search-report qm9
```

Positive gain means a better unpruned score in the prediction task’s own metric.
Check every negative gain and every shared winning configuration with different scores.
Each pruned time covers all models and budgets on one fold.
Each comparison time covers a single model and budget.
These times cannot give the percentage saved across all budgets in the [Paper 2 outline](../../../PAPER_2_OUTLINE.md).
The queue estimate uses completed comparisons on the same task and model.
The estimate lists historical full searches separately.

## Settings and holds

The worker reads `RUN_SETTINGS.json` at each claim.
Naming a unit preserves the same gates, prerequisites and attempt limits.
`future_work` holds unfinished tasks.
Missing model lists, failed representations and missing settings can also hold work.
Use `ledger.py audit` to see the reasons.

For Paper 3, check `paper3.cliff_experiments` and the [cliff settings](../../experiments/cliffs/CLIFF_SETTINGS.json).
The hybrid metric comparison needs `metric_folds` and `metric_repetitions`.
`s05` needs `s05_selection` and, for equal weighting, `s05_options`.
`s10` needs `importance_exponent` and `weight_convention`.

For Paper 2, check `paper2.c16_sweeps`, `paper2.c21_admission` and `paper2.census_tasks`.
The census runs only on named unfinished prediction tasks.
The scaffold comparison covers both Koenig and both Adams tasks.
The shared vector remedy covers hERG Ki, Caco-2 and LogD.

### Meta-learner over models with their own hybrids

Read c02 scores and hours before choosing prediction tasks.

```bash
python tests/experiments/papers/meta_learner_summary.py --c02
```

`meta_learner.datasets` names the chosen prediction tasks.
`paper2.meta_learners` names the methods to compare.
A task needs at least 500 samples and 5 feasible inner folds.
The Adams tasks have only 4 training groups.

The [experiment](../../experiments/papers/meta_learner_own_hybrids.py) searches 9 candidate models.
The 7 base models are RF, DNN, LightGBM, SVM, GP, XGBoost and NGBoost.
The 2 additional networks use hidden sizes of 64 and 32 units, or 512, 256 and 128 units.
Each outer fold selects exactly 5 models from the training samples.
Registered models read the ledger search.
Each additional model uses a separate search.

Results go to `meta_learner/<task>__meta_f<fold>.json`.
The adjacent `.predictions/` folder holds predictions for restarts.
The [summary](../../experiments/papers/meta_learner_summary.py) compares the held-out scores with c11.

```bash
python tests/experiments/papers/meta_learner_summary.py
```

## Pretraining

The [ledger handoff](../../../PRETRAINING_LEDGER_HANDOFF_2026-12-17.md) adds 55 search units and 220 pretraining units across 11 prediction tasks.
Both steps start closed when added to the November plan.
Only a JSON boolean `true` opens a step.
`ledger.py audit --pretraining` checks the saved plan, completed searches, results and available inputs even while the steps are closed.
The command returns a nonzero status for missing settings, invalid files or failed checks.
Pending work can still have valid inputs.

The [plan](../../experiments/papers/plan.py) has 220 units across 11 prediction tasks, 4 objectives and 5 outer folds.
Each unit uses the DNN blueprint from the same task and fold of `search_reps_excluded`.
The DNN has hidden sizes of 256, 128 and 64 units.
Every unit runs all 3 fractions of features hidden, 15%, 30% and 60%.

| Field under `pretraining.molecule_lists` | Objectives |
|---|---|
| `chembl` | `chembl_activity`, `hidden_features` |
| `chembl_zinc15` | `rdkit_descriptors`, `rdkit_functional_groups` |

The [builder](../../../scripts/build_pretraining_molecule_list.py) checks the exclusion list across all 11 tasks.
The current input check uses the count recorded by the builder after exclusions and unreadable molecules.
Compare each recorded count with the intended source and list size before opening the step.
Each molecule list needs the matching `.build.json` file.
The activity objective also requires matching `.pActivity` labels in molecule order.
The [input checks](../../experiments/papers/pretraining_inputs.py) compare file hashes before a claim.
The [ledger checks](../../experiments/papers/pretraining_files.py) also require the 11 individual exclusion files and `eleven_datasets.record.json`.
The [fold check](../../experiments/papers/pretraining_ready.py) requires the full unpruned general search with the specified exclusions.
A saved pretraining result must agree with the best DNN score and feature settings for the current prediction task and fold.

Set `pretraining.losses` for each objective except `hidden_features`.
The hidden feature objective scores hidden entries only.
Adelaide approved `pretraining.standardize_features=true` on 17 December 2026.
The worker fits the transform on pretraining training samples only.
Continuous features use the same transform during further training and held-out scoring.
Binary features keep their values.
An extension adds the setting only when absent.
An existing `false` or `null` keeps pretraining on hold.
`pretraining.further_training` needs `learning_rate`, `batch_size` and `patience`.
Missing settings hold the affected units.

Each unit writes `pretraining/<task>__<objective>__f<fold>.json`.
Each subfolder under the matching `.networks/` folder stores `feature_choice.npz` and the checkpoints for one set of inputs.
Before pretraining, the worker checks the saved search with exclusions for the same prediction task and outer fold.
The worker reads existing representation files without changing the files.
New representation batches and RDKit targets go under `pretraining/inputs/`.
Each active worker also needs temporary disk space for one selected feature matrix.
At 2,000 features the matrix needs 8 GB per million molecules.
The pretraining audit reports the measured molecule count and the corresponding matrix size for each available list.
The estimates exclude representations, targets and checkpoints.
Check current space and quota before opening the step.
The worker reserves temporary matrix space where the filesystem supports reservation.
Otherwise each batch checks the remaining space.
The activity objective gives held-out scores before and after further training.
The other 3 objectives give held-out scores after further training.
The result records why the original output width prevents the earlier score.

Every report of descriptor pretraining must state the difference in training set size from ChemBERTa.
ChemBERTa used 77,000,000 molecules.
Use `n_pretraining_molecules` from the saved descriptor result for the comparison.

## Never on htc-g011 (2026-11-02)

Every batch job and interactive session carries `--exclude=htc-g011`.
Jobs on the excluded node were stopped and restarted about every 4 hours.
The Papers submission scripts and the session commands printed by the queue check include the exclusion on both clusters.

## The commands

Every command, and what to do when a unit fails, is in `RUN_BOTH_LEDGERS.md`.
