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
| `reduced_check/<task>/reduced__<model>__f<fold>.json` | The reduced comparison across all 8 budgets for one model and outer fold |
| `complexity/`, `similarity/`, `noise/`, `noise_rest/`, `cliffs/`, `comparisons/`, `meta_learner/`, `pretraining/` | Experiment results |

`tests/results/CURRENT_PAPERS` names the live run.
Use `ledger.py extend --all` to update an existing plan.
The [audit](../../experiments/papers/audit.py) reads the ledger without changing the run.
`ledger.py audit --verify` checks the plan and saved outputs for completed units.
Representation builds have no result file.
The audit reports skipped units separately.

## Check the November run

Leave the November folder, caches and `CURRENT_PAPERS` unchanged.
Run the read-only checks on ARC once the server checkout includes the commands.
The job check uses Slurm accounting on ARC and HTC.
The extension preview shows every step's added and retired units.
The preview keeps the saved work, attempt counts, claims, settings and priorities unchanged.

```bash
cd /data/stat-ecr/scat9264/KIRBy
NOVEMBER=/data/stat-ecr/scat9264/papers/run_2026_11_03
timeout 30s python3 tests/experiments/papers/ledger.py --run "$NOVEMBER" audit --cache-history
python3 tests/experiments/papers/ledger.py --run "$NOVEMBER" audit --jobs
python3 tests/experiments/papers/ledger.py --run "$NOVEMBER" audit --representations
python3 tests/experiments/papers/ledger.py --run "$NOVEMBER" extend --all --dry-run
python3 tests/experiments/papers/ledger.py --run "$NOVEMBER" audit --pretraining
python3 tests/experiments/papers/ledger.py --run "$NOVEMBER" audit --full-searches
```

The November run predates pretraining.
The history check reads the first 16 KiB of named logs, build records and file metadata.
The worker revision identifies the job which requested the views.
Existing views may have been built by an earlier job.
A partial build could replace the record for the entire folder.
Dates indicate which views need further checks.
Dates alone cannot verify any view.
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
An unreadable `tests/experiments/decided_grid.json` stops the preview and the extension.
The extension also stops if a missing model list would retire every comparison on a prediction task.
The earlier `search_full` step remains available for inspection only, even with an open setting.
The new `full_check` and `reduced_check` steps start closed.
The preview reports every gate and the resulting pretraining settings.
The preview also counts Paper 3 prediction tasks, main pruned folds and the standard noise units required for the review.
The first missing setting per pending Paper 3 unit appears even while the gate is closed.
The preview skips the separate cleanup variants when checking settings.
The main search for experiments is `pruned`.
An extension preserves a saved `null` value for `experiments_search`.
An extension alone cannot make a missing or incompatible database usable.
Keep every original search cache intact.

The 17 December accounting report confirmed 41 timed-out units and 0 active claims.
Releasing a prediction task's claim leaves each unit's recorded status and attempts unchanged.
The worker checks Slurm before retrying a lost unit.
The 7 earlier full searches remain for inspection.
No claim release or job submission is part of an extension.

### Separate run for new results

Keep the November run for inspection.
Use a new directory for the Papers results after reviewing the checks above.
The [new run command](RUN_BOTH_LEDGERS.md#additional-papers-commands) leaves the pointer unchanged.
Use the new directory for all subsequent updates.
The following checks change neither directory.

```bash
python3 tests/experiments/papers/ledger.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" extend --all --dry-run
python3 tests/experiments/papers/ledger.py --run "$NEW_RUN" audit --pretraining
python3 tests/slurm_scripts/queue_ledgers.py estimate --run "$NEW_RUN"
```

Check for 400 closed unpruned comparisons and 400 closed reduced comparisons.
Check for 55 closed searches with exclusions and 220 closed pretraining units.
Missing inputs produce a nonzero audit status while the steps stay closed.
To read one step without a pipe, use `ledger.py --run "$RUN" show caco2 --step search_pruned`.

## The caches

Each search uses a separate cache with an initially empty score store.
The main directories are `cache_pruned`, `cache_fast` and `cache_reps_excluded` inside the run.
Keep the historical `cache_full` unchanged.
Each unpruned comparison uses a separate folder in `cache_full_check` for the prediction task, fold, model, budget and source.
The [reduced comparison](../../experiments/papers/reduced_check.py) uses a separate folder in `cache_reduced_check`.
The elapsed hours per search unit cover all applicable searches for one prediction task and outer fold.

- The representation step uses `<run>/cache`.
- Each new search cache starts without search results, baselines, fold scores, fine-tuned representations or checkpoints.
- Initialisation checks for earlier files in the run directory and every cache before creating links.
- Use a separate empty directory for any explicit cache path. Relative cache paths are saved as absolute paths.
- New runs share downloaded data and link existing representation arrays with a verified build record.
- The build record must include the sample count and sample order from the original build.
- An identity recorded during a later load cannot confirm the sample order at build time.
- A new run builds any missing or unverified representations under its own `cache/rep_cache/`.
- New runs rebuild `pdv` from raw descriptors and `onehot_components` from reaction components.
- The worker checks current sample order even when all requested views exist.
- For molecular views the worker compares linked values with available files indexed by ordered SMILES.
- A disagreement triggers a fresh calculation inside the new run. Neither earlier file changes.
- A missing independent copy appears in the log. The earlier build record and sample order checks still apply.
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
| `search_pruned` | Full search space with calibrated pruning, one search per outer fold and requested augmentation condition | Successful representations and registered models |
| `search_fast` | Fast tier, one unit per outer fold | Same |
| `full_check` | General predictive search without pruning at the best budget for each model and outer fold | Verified pruned fold on the same prediction task |
| `reduced_check` | Reduced predictive search across all 8 budgets for each model and outer fold | All 5 verified standard pruned folds on the same prediction task |
| `pretraining_searches` | Compare pruned, full and reduced general searches separately on each pretraining fold | Verified representations and registered models on the 11 pretraining tasks |
| `search_reps_excluded` | Full search space without pruning, omitting `mordred`, `graph_kernel` and `dimenetpp` | Successful representations and registered models on 11 pretraining tasks, after other runnable work |
| `paper2` | Vector experiments, comparisons and one meta-learner unit per outer fold | All 5 selected search folds and applicable settings |
| `pretraining` | One unit per objective and outer fold | All 5 folds of the selected search and verified inputs |
| `paper3` | Similarity, small-molecule activity cliffs, comparisons and noise fold 0 | Selected search folds and applicable settings |
| `paper3_noise_rest` | Noise folds 1 to 4 in `noise_rest/` | Verified fold 0 and queue conditions below |
| `model_sweep` | Initial model comparison for a finalized prediction task | Registered implementation, settings for every fit and an open step |

Each step after `reps` also needs an open gate.
The later noise folds use the `paper3` gate.
Default model comparisons and importance method comparisons run outside the ledger.
The initial model comparison has a separate entry for each prediction task.
Use `ledger.py sweep-report TASK` to review scores and times before choosing models.
The comparison makes no automatic selection.
The report gives a `review_id` only after every scheduled fit has a verified score and time.
The report also gives the attempts, elapsed time, error and log recorded by the ledger. Keep the measured score and fit time separate from the time spent on an unsuccessful attempt.

### Check the chosen models and views

Keep the new dataset on hold during review. The usual `sweep-report` shows all requested fits, including failures. After Adelaide chooses two tested models, the views and any augmentation donors, check the proposed search code in a separate checkout. Use the chosen order in `decided_grid.json` and the view lists. The following command reads the choices and the saved results. The command makes no selection and changes no files in the run.

```bash
python3 -Bu tests/experiments/papers/ledger.py --run "${NEW_RUN:?}" sweep-report "${TASK:?}" --selection
```

Compare the reported `models`, `views`, `donors` and `fit_keys` with Adelaide’s choices and the earlier report. Only after approval, keep the original sweep settings in `RUN_SETTINGS.json` and put the complete returned `selection` under `model_sweep.TASK`. The `review_id` identifies all reviewed scores and times. The `selection_id` identifies the chosen settings and inputs. The original fit keys stay unchanged.

For each new dataset the code that connects the initial fits to the ledger must provide `search_fits(task, models, views, donors)`. Read the settings from the same functions used to build the models and views for the search. Check that both models accept the combined features. Return the matching single-view fit specifications without fitting models or loading samples. Include preprocessing, split, source, metric, direction and comparison settings. Only the task name, fold number and fit time limit may be omitted. The ledger checks all matching fold results, both models on the chosen views and every selected view and donor. A fit marked `comparison.source_only` cannot supply these results.

A missing connection, untested choice or change to the scores or times holds the affected task for review. If Adelaide repeats the same choice after review, the search can reuse matching work. A different choice needs a separate search. A changed view order or donor list also prevents reuse. Test the connection with a real fit and check the saved results before opening the task.

For a newly registered main task use `extend --datasets TASK --dry-run` before `extend --datasets TASK`.
Use `extend --all` to update existing tasks and include configured sweeps.

### Check one initial model fit

Keep `open.model_sweep` closed in the production run during the first check.
Use a registered prediction task with every fit already planned.
The report lists the planned fit keys even before the first fit.

```bash
python3 tests/experiments/papers/ledger.py --run "${NEW_RUN:?}" sweep-report "${TASK:?}"
```

Choose a fit key from the report and an unused folder outside the production run and caches.

```bash
python3 tests/experiments/papers/ledger.py --run "${CHECK:?}" sweep-smoke --source "${NEW_RUN:?}" --task "${TASK:?}" --unit "${FIT:?}"
```

The check copies the full fit settings.
Only the selected fit can start.
Use the printed `--dataset` and `--unit` values in an allocated ARC session.
The isolated key differs from the production key.

```bash
python3 tests/slurm_scripts/see_every_kind.py model_sweep --run "${CHECK:?}" --dataset "${SWEEP_TASK:?}" --unit "${CHECK_FIT:?}" --unit-timeout 300
python3 tests/experiments/papers/ledger.py --run "${CHECK:?}" audit --verify
```

The 300-second limit applies only to the crash check.
The isolated score is debug output.
The production reader rejects the isolated key.

### Augmentation in the main pruned search

The original searches continue. They remain the comparison without added features. The [decision record](../../../PAPERS_LEDGER_QUESTIONS.md#22-can-augmentation-change-which-hybrid-wins) records Adelaide’s choice to include both capped and uncapped. At a budget of 500, capped augmentation replaces features within the 500. Uncapped augmentation can increase the total beyond 500.

On the December plan, 31 of 39 prediction tasks have features available for augmentation. Each chosen method adds 155 searches. The other eight tasks keep their 40 original searches. There are still 195 outer folds. Both papers use the same verified results.

#### Read the plan before changing anything

Run this preview from the KIRBy checkout with the project environment active. The example shows what both methods together would add. It changes no settings and submits no jobs.

```bash
cd /data/stat-ecr/scat9264/KIRBy &&
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7 &&
python3 -Bu tests/experiments/papers/enable_augmentation.py --run "$NEW_RUN" --methods capped uncapped --fast-uncapped
```

Check the isolated run on ARC before applying the change to the December run. Review the preview for those exact methods. Only the same command with `--apply` followed by its preview ID adds searches. A different run, setting or method list needs another preview. The operation refuses to change the search for a task whose dependent comparisons have started. Leave those results in place and review them.

The program sets `searches.pruned.augmentation` and adds the corresponding searches under the ledger lock. Keep the top-level `aug_conditions` at its original value. No extension or resubmission of existing searches is needed to add these comparisons.

With `--fast-uncapped`, fast tries uncapped augmentation on 155 folds and the original views on the other 40. That still gives 195 fast searches. It leaves the fast switch closed. The preview refuses a change if an affected fast search has started or has saved work. Without the option, the existing fast settings stay in place. Pretraining has its own searches.

- Fold 0 keeps `search_f0`. The two possible additions are `search_f0__capped` and `search_f0__uncapped`. Each starts before pruning and uses the original training samples, models and budgets.
- The extra searches have separate `cache_pruned_capped` and `cache_pruned_uncapped` directories. They use the same verified views. The saved names in `pruned_winners` carry the same suffix as the search.
- Check remaining queue coverage with `queue_ledgers.py status` after the change. The report counts a fold when every requested search on that fold is recorded complete and a prediction task when all its folds are complete. Check the scores separately with `audit --verify`. The number of searches does not specify how many new jobs to submit.

#### Read the results

For a task such as QM9, the report gives the time for each method and the best score at every budget once the requested comparisons in a fold have passed verification. These are inner validation scores. The outer test molecules play no part in selecting the winner.

```bash
python3 -Bu tests/experiments/papers/ledger.py --run "${NEW_RUN:?}" search-report qm9
```

A full comparison needs every requested method on its own fold. A reduced comparison needs them on all five folds. The earlier November plan remains separate.

#### Choose the prediction result

For each outer fold and model, pruning chooses the feature budget. Full then compares every configuration at that budget, including original, capped and uncapped when available. The best inner score selects the hybrid for prediction. The test samples take no part in either choice.

Preview this **after** adding both augmentation methods to the ledger and **before** starting any experiments that read a main hybrid. In the production checkout with the project environment active, run

```bash
cd /data/stat-ecr/scat9264/KIRBy &&
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7 &&
python3 -Bu tests/experiments/papers/search_start.py --run "$NEW_RUN" --steps full_check --use-full-winners
```

On the complete December plan, expect 400 model and fold comparisons with 206,400 general configurations across the selected budgets. The preview opens nothing. After checking the results on ARC, repeat the command with `--apply` to open full comparisons and record the choice. Paper 2, Paper 3, fast, reduced and pretraining retain their existing switches. No jobs are submitted. An earlier prediction experiment that has already started prevents the change.

The ledger checks only the relevant tasks. C01, C04, S01 and the independent MoleculeACE check can still run before the searches finish. C21 can still use its fixed hybrid or its original pruned winner. Other feature budgets, kNN and similarity retain their own pruned scores. The full comparisons do not change the lists for reduced searches. Saved predictions are checked against the scores used to select their features.

#### Compare each search with full

For each model, how often did a shorter search miss the best result? How much did it lose? Did a cap help? Use the summary first. Replace `logd` with the prediction task you want.

```bash
python3 -Bu tests/experiments/papers/ledger.py --run "${NEW_RUN:?}" search-report logd --summary
```

The report shows both mean inner scores for each prediction task and model, the number of verified fold pairs, the number with a worse score, and the mean and largest loss in the task’s metric. Each fold counts once. A positive loss favours full. The separate cap comparison uses full on both sides. There, a positive loss favours uncapped and a negative loss favours capped. Full covers only the budget chosen by pruning for that fold and model. Another budget could have worked better.

For each shared configuration the report checks the individual inner fold scores, even if the means agree. It also checks each fold’s feature count when both searches saved them. A difference excludes that pair from the summary. The report says whether the best scores agree. It shows the largest absolute difference in scores on individual inner folds and in their means, and the largest difference in feature counts when those disagree. Incomplete coverage is shown as a fraction of the planned folds. Scoring times use only the folds and budgets timed on both sides. If timing is incomplete the report names the timed folds. Missing times never count as zero. The cap comparison also shows the range of features used by the winners and ties when every inner fold has a recorded count.

For raw scores, feature counts and timings on each fold, run

```bash
python3 -Bu tests/experiments/papers/ledger.py --run "${NEW_RUN:?}" search-report logd --matched
```

Read one comparison at a time. The prediction task, outer fold, model, feature budget and augmentation are the same. At present full tries every setting at the budget selected by pruned. For an error such as RMSE, loss is the shorter search’s error minus full’s error. For a score such as AUROC it is full’s score minus the shorter search’s score. Positive means worse in either case. If a shared configuration gave different scores, check why before attributing any loss to the shorter list.

For new results the range covers every inner fold of the winner and any ties. If any winner has only an older rounded mean, the report gives the means rounded down for all winners and labels them. These older results cannot establish whether every fold stayed within the cap. Scoring seconds cover this model, budget and augmentation choice on the same fold. Pruned now includes the early evaluations, even when a setting was later removed, plus the evaluations on all inner folds. The detailed report gives both costs. Earlier records and some restored scores lack separate times for early fits. For those folds the score comparison remains available and the time saving is unknown. The time saved is the reference time minus the shorter search’s time. The report says when a shorter list cost more.

Setup, other budgets, interruptions and work shared across configurations can change total search time. Measure the whole search on the same work before quoting a speedup. Comparing an entire pruned fold with one full model at one budget would be misleading.

### How to use a reduced search

Use reduced when an experiment needs many more searches on the same prediction task. LogD is an example.

1. Set `experiments_search` to `pruned` through the main search preview. Finish and verify all five pruned folds for LogD, with every requested augmentation condition. Keep all eight budgets.
2. Let [the reduction code](../../experiments/reduced_space.py) build four lists for LogD. It ranks combinations of importance method, allocation method, internal evaluator and number of views by their best inner score across budgets. It finds the smallest set of lists that can recover a winner for each model, fold and condition.
3. If some settings were never scored, the code tries restoring them and covering the best three distinct combinations, then two, then one. At depths three and two it keeps ties at the cutoff. It accepts an expansion only if every model would score fewer configurations than in the pruned searches. Otherwise it keeps the smallest lists.
4. Run `reduced_check` for LogD. It tries the resulting combinations without pruning at all eight budgets. Compare with full using the command above. Report the score difference at the same budget and the work saved. The lists were derived from those pruned searches, so this checks recovery on the same task.
5. Use the verified lists for further searches within the LogD experiments. Save their scores separately. Repeat the procedure for each new prediction task. Keep outer test scores out of the choice.

The [reduced search settings](../../../PAPER3_IMPLEMENTATION/clean_cutoffs.md) apply separately from the noise review.

### Verify the reduced search on ARC

Adelaide wrote “Verify the integration on ARC once all standard pruned folds are complete.”
Use the current code in an allocated CPU session after the [queue check](SERVER_ENVIRONMENT.md#checking-partitions-and-start-times).
The command needs the Papers run with all 39 vector prediction tasks and 5 outer folds.
Keep the earlier progress report at `e3a50327` separate from the [December production run](../../../PAPERS_TONIGHT.md#where-to-resume).
The verification command requires the newer ledger code.

```bash
python3 tests/experiments/papers/ledger.py --run "${NEW_RUN:?}" audit --verify-reduced
```

The check reads the ledger first.
If any standard pruned fold is unfinished, the check reports the count and stops before opening any search file.
After all requested conditions on all 195 folds finish, the check verifies each database, prediction task, model, metric, budget, input record and winning score.
The check rebuilds the approved conditional expansion up to 3 configurations in memory and compares any existing record.
The check covers Paper 2 searches and both searches in the comparison with kNN.

An `N43 waiting` message identifies an additional DNN search for which Fast and Reduced have no compatible setting. The ordinary Reduced search can still retain every winning score. A successful retention check leaves those N43 calculations waiting. The worker checks the actual task before starting an attempt, for both fold 0 and folds 1–4. Check the specific method and the verified lists with Adelaide. This message authorises no change of method.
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
For the first review, use [review_fold0.py](../../experiments/papers/review_fold0.py) with the [walkthrough](../../../NOISE_GRID_CUT_WALKTHROUGH.md) and `--representative-only`. The four tasks supply 124 standard calculations on fold 0. Each calculation can contain many scores. The option keeps other finished tasks out of this report, even if they finish before Adelaide reads it. The report does not pause the queue or change the plan. Without the option the review still includes other tasks with complete fold 0 results.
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

The [pretraining search comparison](../../experiments/papers/pretraining_searches.py) adds 55 units through `extend --all`.
The gate `open.pretraining_searches` starts closed.
One unit covers one prediction task and outer fold.
All three searches exclude `mordred`, `graph_kernel` and `dimenetpp` before feature selection.

The pruned search uses calibrated pruning on the training molecules of the current outer fold.
Each downstream model's full search uses the best budget from that fold, with the smallest budget winning an exact tie.
The reduced search applies [the same rule](../../../PAPER3_IMPLEMENTATION/clean_cutoffs.md) to that fold's pruned scores alone.
All eight budgets remain available to every registered model.
The ledger checks the saved scores against `pretraining_searches/<task>/search_f<fold>.json`.
The comparisons have separate files under `cache_pretraining_searches`.
When `open.pretraining_searches` is true, training waits for an explicit `pretraining.blueprint_search` in `RUN_SETTINGS.json`.
The comparison itself can run while the choice is open.

Each value selects the DNN blueprint for the current task and outer fold.

| `pretraining.blueprint_search` | DNN scores used |
|---|---|
| `pruned` | Calibrated pruning across all eight budgets |
| `full` | All configurations at the best DNN budget from the pruned search |
| `reduced` | The reduced search across all eight budgets |

All four objectives use the same choice. The ledger waits for five verified comparison units on the task.
The worker checks the fold inputs and DNN score before applying the blueprint.
A change of source invalidates the previous result even when the winning scores match.
The private copy script `pretraining_smoke.py` verifies all five folds and copies the selected DNN inputs.
The script checks each copied database against the production scores before creating the private ledger.

For the interactive search check, set `NEW_RUN` to the production Papers folder and run
`bash tests/slurm_scripts/check_pretraining_search.sh` inside the allocation.
The script creates a separate ledger beside the production folder.
The script checks the LogD representations and starts the fold 0 comparison, allowing 600 seconds per unit.
A timeout after scoring confirms startup only. The production gate remains closed.

The [ledger handoff](../../../PRETRAINING_LEDGER_HANDOFF_2026-12-17.md) adds 55 search units and 220 pretraining units across 11 prediction tasks.
Both steps start closed when added to the November plan.
Only a JSON boolean `true` opens a step.
`ledger.py audit --pretraining` checks the saved plan, completed searches, results and available inputs even while the steps are closed.
The command returns a nonzero status for missing settings, invalid files or failed checks.
Pending work can still have valid inputs.

The [plan](../../experiments/papers/plan.py) has 220 units across 11 prediction tasks, 4 objectives and 5 outer folds.
Earlier runs without the setting and with the comparison closed continue to read `search_reps_excluded`.
The DNN has hidden sizes of 256, 128 and 64 units.
Every unit runs all 3 fractions of features hidden, 15%, 30% and 60%.

| Field under `pretraining.molecule_lists` | Objectives |
|---|---|
| `chembl` | `chembl_activity`, `hidden_features` |
| `chembl_zinc15` | `rdkit_descriptors`, `rdkit_functional_groups` |

The [builder](../../../scripts/build_pretraining_molecule_list.py) checks the exclusion list across all 11 tasks.
Build each list at a new output path on the server.
Use the exclusion files at their final location because each build records the absolute path.
The ChEMBL list needs `--activity-field` with the measured pActivity field from the source file.
The combined ChEMBL and ZINC15 build omits this argument.
The builder keeps only one writer per output path until both the list and its records are complete.
The operating system releases the lock when the job ends.
An interrupted build can leave partial files at the original path.
Check the existing files before choosing a new output path.
The current input check uses the count recorded by the builder after exclusions and unreadable molecules.
Compare each recorded count with the intended source and list size before opening the step.
Each molecule list needs the matching `.build.json` file.
The activity objective also requires matching `.pActivity` labels in molecule order.
The [input checks](../../experiments/papers/pretraining_inputs.py) compare file hashes before a claim.
The [ledger checks](../../experiments/papers/pretraining_files.py) also require the 11 individual exclusion files and `eleven_datasets.record.json`.
The ledger rejects identical files and matching molecule hashes across the 2 lists.
A saved `.record.json` must agree with the build on source and molecule count.
Each list must leave samples for both training and early stopping.
Use the two completed builds to check both candidate lists before adding either path to the settings.
The check needs neither training settings nor an open gate.
The first argument is the ChEMBL list with measured activities.
The second argument is the ChEMBL and ZINC15 list.

```bash
python3 tests/experiments/papers/ledger.py audit --pretraining-lists "${CHEMBL_LIST:?Set the ChEMBL list path}" "${CHEMBL_ZINC15_LIST:?Set the combined list path}"
```

`smoke_api_1000.list` belongs to the separate server test.
The ledger rejects the test filename, links to the known file and build records naming the test source.
The original test build record also identifies a renamed copy through the molecule file hash.
The 979 molecules in the test list do not define a length requirement.
Check the recorded sources against the downloads separately.

The [fold check](../../experiments/papers/pretraining_ready.py) verifies the selected search and the specified exclusions.
A saved pretraining result must agree with the best DNN score and feature settings for the current prediction task and fold.
The result and saved network also record the search input hash for the entire fold.
Any change to a view, sample order, label, group or fold prevents reuse.
The ledger checks `cache_reps_excluded/result_db` and the corresponding `cache_reps_excluded/papers_inputs` record.
A matching database filename in the shared cache cannot establish the training and held-out samples.
When two searches share a database, only scores from the recorded view names and widths count.
The restriction applies to the general, distance and similarity scores and the DNN comparison.
The search worker reads the saved DNN blueprint, single-view scores and allocation scores before reporting a completed search.
The audit also reports an unidentified partial search before a worker takes an attempt.

The extension adds the approved losses when absent.

| Objective | Loss |
|---|---|
| ChEMBL activity | Mean squared error |
| RDKit descriptors | Mean squared error on targets standardized using only the training samples |
| RDKit functional groups | Binary cross-entropy |
| Hidden features | One mean squared error across hidden binary and continuous entries together |

The first 3 objectives use `pretraining.losses`.
The [worker](../../experiments/papers/pretraining.py) specifies the hidden feature loss directly.
Visible entries never contribute to the reconstruction loss.

Adelaide approved `pretraining.standardize_features=true` on 17 December 2026.
The worker fits the transform on pretraining training samples only.
Continuous features use the same transform during further training and held-out scoring.
Binary features keep their values.
An extension adds the setting only when absent.
An existing `false` or `null` keeps pretraining on hold.
Adelaide wrote “Sure test both learning rates” for fine-tuning.
She answered “yep” to testing the same learning rates from scratch.
Each objective and fold shares 2 fits from scratch across the 3 fractions of features hidden.
Each fraction uses the same saved network for both fine-tuning rates.
Both starting points use the same scaled inputs, task labels, early stopping split and held-out samples.

| Field under `pretraining.further_training` | Value |
|---|---|
| `learning_rates` | 0.001 and 0.0001 |
| `batch_size` | 256 samples |
| `patience` | 20 epochs without improvement |
| `frozen_layers` | 0 layers |
| `compare_from_scratch` | `true` |

The ledger retains both scores for each comparison.
The earlier single-rate command remains available for the standalone server test.
The ledger holds an earlier single-rate setting or a saved null value.
The pretraining optimizer and learning rate schedule remain unchanged.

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
The result stores `from_scratch_by_learning_rate` once per unit and `trained_further_by_learning_rate` once per fraction.
Each pair records the initial weight hashes and the early stopping split hash.

After the first completed pretraining unit, check the saved scores for the corresponding prediction task.
For LogD, use the following command inside the allocated session.

```bash
python3 tests/experiments/papers/ledger.py --run "${RUN:?Set RUN to the Papers folder}" pretraining-report logd
```

The report verifies the saved result, source search and network records before printing the held-out scores.
Each learning rate has a matching score from scratch and 3 fine-tuning scores.
Only the activity objective also reports scores before fine-tuning.
An unverified unit contributes no scores.
The report leaves both rates available for comparison.

Every report of descriptor pretraining must state the difference in training set size from ChemBERTa.
ChemBERTa used 77,000,000 molecules.
Use `n_pretraining_molecules` from the saved descriptor result for the comparison.

## Never on htc-g011 (2026-11-02)

Every HTC batch job and interactive session carries `--exclude=htc-g011`.
Jobs on the excluded node were stopped and restarted about every 4 hours.
ARC rejects the HTC node name.
The queue check and the Papers submission scripts omit the exclusion on ARC.
Slurm chooses the node within the selected partition on each cluster.

## The commands

Every command, and what to do when a unit fails, is in `RUN_BOTH_LEDGERS.md`.

## Pause searches for one prediction task

A failed fit can start on another job if it has used only one of two attempts. A Slurm time limit has a separate limit of four attempts. The [ARC report](#one-report-for-tonight) shows the attempts on each failed fold and whether a job can take it now.

Use the separate checkout on the login node. This example previews a pause on Ginkgo AC-SINS. It leaves the other Ginkgo tasks open.

```bash
P=/data/stat-ecr/scat9264/papers
cd "$P/preview_${REV:?Use the revision printed by the report}" &&
test "$(git rev-parse HEAD)" = "$REV" &&
export NEW_RUN="$P/run_2026_12_18_72fe9ec7" KIRBY_SKIP_INSTALLS=1 &&
source ./setup.sh && export PYTHONPATH="$PWD/src:$PWD/tests" &&
python3 -Bu tests/experiments/papers/search_start.py --run "$NEW_RUN" --pause-task ginkgo_acsins
```

To apply the preview, repeat the Python command with `--apply`. This changes the list of open searches for the named task. It holds new pruned, fast, full and reduced searches, including later additions for capped and uncapped augmentation. Older jobs at `b0ea8b23` also read the list of open tasks when choosing work. Running fits keep going. Saved attempts and scores are unchanged. Repeat any earlier preview of a change to the run settings, as its identifier may have changed.

Several names after `--pause-task` or `--resume-task` make one change. The command checks every name before writing. For example, `--pause-task ginkgo_acsins ginkgo_hic` previews both tasks together. A pause covers all folds of the named tasks. Other tasks and independent experiments keep their existing requirements.

The ARC report checks each ready capped and uncapped search against the original search on the same fold. A failed original does not prove the augmented search would fail. The report lists affected folds and recounts available work if new searches for the named tasks pause. If the first experiments are also being considered, the report shows the combined count with and without the proposed pause. Use the line matching the intended work. A pause leaves independent experiments available. Each preview leaves the plan intact. Use a fresh preview of augmentation after applying a pause.

Once the failed fit is understood and corrected, replace `--pause-task` with `--resume-task`. Preview first and use `--apply` to lift the pause. All earlier prerequisites and attempt limits still apply. Lifting a pause cannot retry a fold that used both attempts.

## Check Ginkgo and the first experiments in one ARC session

Use the [separate checkout](#one-report-for-tonight) and its printed `REV`. The [allocation command below](#first-experiments-on-arc) runs separately. Wait for the compute node prompt. The login node cannot run the checks.

```bash
P=/data/stat-ecr/scat9264/papers
cd "$P/preview_${REV:?Use the checked revision}" &&
test "$(git rev-parse HEAD)" = "$REV" && git diff --quiet HEAD &&
export KIRBY_SKIP_INSTALLS=1 &&
source ./setup.sh &&
PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/slurm_scripts/papers_early_checks.py \
  --run "$P/run_2026_12_18_72fe9ec7" --check "$P/check_pruned_herg_ki_14327266" \
  --moleculeace-dir /data/stat-ecr/scat9264/moleculeace_benchmark \
  --only failed-searches s01 c04 c01 moleculeace augmentation --use-remaining
```

Use `--only failed-searches` to check the failed original folds of AC-SINS, Ginkgo HIC and AbCoV KD together. The earlier `--only ginkgo` still checks AC-SINS alone. The command checks the latest attempt against saved training samples and scores. A failure during pruning needs the inner folds used for pruning. A later failure needs all inner folds. The earlier logs omit the representation count, so the check tries every matching count.

An interrupted check can show five AC-SINS folds before HIC or AbCoV KD finishes. The [queue report](#one-report-for-tonight) keeps the completed observations and names the missing checks. A change to the failed original attempts marks the earlier report as historical. A successful retry of a different task or a new augmented search leaves the original comparison intact. A check that reports finite scores still needs the original searches to complete before either paper can use the results.

The printed summary gives examples. Each fit stays in the printed log directory. The report counts distinct validation labels and predictions. A Gaussian process reports the fitted kernel. LightGBM reports how many times the trees split and how many features the splits used.

The report compares the earlier choice of views with the highest finite scores. When the choices differ, it tries each on the same training samples and prints the Spearman correlation or the reason the fit failed. If both fail, the change in selection alone cannot explain the error. The report names the outer folds with a failed fit under the current selection and lists incomplete checks separately. Either outcome gives a nonzero exit code. The other independent checks still run. A finite score on these examples does not verify the whole search. The report records the predictions and labels as counts. The diagnostic leaves production unchanged. To stop an automatic retry while checking a failure, [pause the affected task](#pause-searches-for-one-prediction-task).

The next checks cover distances in each representation, feature importance and distances, the properties of each view, and the independent MoleculeACE comparison. A failure on any of the three antibody searches leaves the other checks free to run. Each check before augmentation has up to 600 seconds. Augmentation uses the remaining time apart from the final five minutes. If time runs out, use only the unfinished checks. Keep the revision and the printed `--resume-augmentation` argument when continuing a compatible check. Use `--use-remaining` when the list includes augmentation or when retrying one timed-out check. If the antibody check reached its time limit, use `--only failed-searches --use-remaining` by itself to repeat the diagnostic fits with the rest of the allocation, apart from the final five minutes. All example scores stay out of production.

### Continue after an interrupted session

The [login report](#one-report-for-tonight) with `--check` shows the private checks recorded for the current settings and the latest antibody checks. Check any calculation marked running against Slurm. A saved status is historical. The experiment command reads the saved result again before reporting FINISHED.

- WAIT means the check did not start. Use `--only` with its name in the next session.
- For a confirmed TIMEOUT, read the log. Where the report shows an attempt left, repeat the command above in an allocated session with just the indicated last line. For example, replace the entire line beginning with `--only` with `--only c01 --retry-timeout --use-remaining`. This allows one more attempt at C01 using the time left apart from five minutes. Any fit without reusable saved output can run again.
- A different failure needs investigation. The retry checks the original time limit, log, settings and current inputs before using an attempt. It leaves successful calculations alone. Opening another of the four independent experiments does not start the checks over.
- Augmentation has its own `--resume-augmentation` option. Antibody checks and the saved work report have no ledger attempts.

These commands only change the separate checks. Follow [the production instructions](#open-just-the-checked-experiments) for each one that passes.

## First experiments on ARC

Use [the separate checkout below](#one-report-for-tonight). Check current interactive allocations and the queue on the ARC login node first.

```bash
P=/data/stat-ecr/scat9264/papers
cd "$P/preview_${REV:?Use the revision printed by the report}" &&
export NEW_RUN="$P/run_2026_12_18_72fe9ec7" KIRBY_SKIP_INSTALLS=1 &&
source ./setup.sh && export PYTHONPATH="$PWD/src:$PWD/tests"
squeue -M arc -h -u "$USER" -o '%i %a %P %T %L %C %m %R' | awk '$3=="interactive"'
python3 -Bu tests/slurm_scripts/queue_ledgers.py check --summary --interactive --cpus 8 --mem 64G --time 00:59:00 --run "$NEW_RUN"
```

Reuse an existing ARC interactive session with enough time and memory. If one is needed and the queue check confirms this request, run this line on the ARC login node.

```bash
srun --clusters=arc -p interactive --time=00:59:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

Inside the ARC allocation, use the same revision printed by the report. If reconnecting, set `REV` to the printed value first. These checks cannot open experiments in the live run. There is no batch submission.

```bash
P=/data/stat-ecr/scat9264/papers
cd "$P/preview_${REV:?Use the revision printed by the report}" &&
test "$(git rev-parse HEAD)" = "$REV" &&
export KIRBY_SKIP_INSTALLS=1 &&
source ./setup.sh &&
PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/slurm_scripts/papers_early_checks.py \
  --run "$P/run_2026_12_18_72fe9ec7" --saved-work \
  --moleculeace-dir /data/stat-ecr/scat9264/moleculeace_benchmark
```

The separate augmentation check below reuses the training molecules from hERG Ki fold 0. For the DNN and SVM, it takes the best recorded settings from the original search and tries each once with capped features and once with uncapped features. Look for four `Read back` lines reporting inner RMSE, feature counts and seconds. Each run writes to a fresh directory under the separate check’s logs. These four examples cannot select a winner. The production search tests the full set of settings for each method. Omit `--check` on a repeat if the four fits have already passed for this revision.

To check just the four fits inside an existing ARC interactive session, from the separate checkout with setup loaded, use the command below. The command reserves five minutes before the allocation ends. After a timeout, read the counts of saved scores and rebuilt features. If the check prints `--resume-augmentation check_augmentation_...`, append those arguments on the same revision in the next session. If the check reports missing original inputs, start a separate check. Leave an active check running. The check verifies the original fold, donor features, settings and saved score before continuing. Earlier directories without a record of the requested inputs need a new check.

```bash
P=/data/stat-ecr/scat9264/papers
PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/slurm_scripts/papers_early_checks.py \
  --run "$P/run_2026_12_18_72fe9ec7" --check "$P/check_pruned_herg_ki_14327266" \
  --only augmentation --use-remaining
```

Look for FINISHED for the hERG Ki views, S01, C04, C01 and the separate MoleculeACE comparison. Each has up to 600 seconds. The command allows 300 seconds for the end of the allocation. WAIT means there was too little time to start that calculation. TIMEOUT means the calculation started and needs its log reviewed. Repeating with unchanged source settings checks earlier saved results and leaves failed attempts in place. Check each log before opening the corresponding production work. Main searches stay closed in both private runs.

For an interrupted MoleculeACE comparison, the separate check and the time limit report count targets that the next attempt can reuse. A target needs matching input data and valid agreement scores on all five training folds. The job log records the count after each target is saved. Even with 30 saved targets, the final comparison must pass verification before opening the production calculation. A progress report cannot retry the comparison or open the experiment.

The first command checks saved work after timeouts, then the independent experiments. On another allocation, use `--only` with the names still needed. For example, append `--only s01 c04` to the command above to read the views first, then check these two experiments. The available names are `ginkgo`, `augmentation`, `saved-work`, `reps`, `s01`, `c04`, `c01` and `moleculeace`. Supply `--check` for augmentation and `--moleculeace-dir` for MoleculeACE.

The December search uses the first two inner folds to decide which configurations to keep. New databases save both scores for a discarded configuration. An older database may contain only their mean. When an interrupted search resumes, it first checks the saved pruning file and model settings. It repeats any missing fits. Early scores never count as a completed search.

The `Rebuild` lines in both reports name pending builds with previous attempts. Three QM9 properties use one shared set of files. Only one build counts towards the queue while the files are incomplete. Each property has its own checks after the build. hERG blocking uses a separate folder. An existing job, a reserved build or a failed order check can keep a request out of the ready total.

In the December run, jobs launched at `6882e345` treat valid rebuild requests as unfinished checks. Version `b0ea8b23` accepts the four saved requests. Check the launch versions and the waiting jobs before requesting more work. Keep the existing rebuild requests and previous attempts.

The line `Included in ready work` in both queue reports explains the ready total. It separates first attempts, work returned to pending and retries after a failure or a time limit. These are already counted. The gap after matching the waiting jobs shows the extra jobs needed for work that is ready now.

The timeout check reads work saved by jobs that Slurm confirms timed out and the ledger still lists as running. A later attempt takes precedence. If a search timed out during pruning, the report counts early scores in the saved pruning file separately from configurations with scores on all inner folds. A configuration can appear in both counts. The next job checks which work it can reuse. Fast counts refer to saved configurations. Full and reduced counts use the model and settings for that fold and show how many scores are left. A missing or invalid file cannot establish completion. The FLAb counts use verified predictions for distinct sequences in that task. Different tasks can share sequences. Do not add their counts. No job is restarted by this report.

The hERG Ki check can keep zero augmentation features. That is a valid outcome only when the recorded validation scores show that the original features did at least as well as the alternatives. The check never requires an improvement.

## Top up general ARC jobs

Use this after checking the progress report, saved work from timeouts and the time each job needs. On the ARC login node, use the production checkout. The following example uses the 48-hour request already used for the December run. A calculation with no recorded duration is counted separately because the time needed is unknown.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 -Bu tests/slurm_scripts/queue_ledgers.py submit ready --papers-only --run "$NEW_RUN" --time 2-00:00:00 --dry-run
```

The preview counts each waiting ARC job once and reports work needing longer. It includes confirmed retries. Work marked running without confirmed accounting stays out. It does not predict when later experiments will become eligible. For the reviewed wall time, remove `--dry-run` to make a fresh count and submit the difference. The ledger assigns the next available work when each job starts. A job can take more work when it finishes. Check the count again after opening further work. Explicit numeric requests for future work still behave as before. GPU requests are separate.

The regular queue covers 64G work. If the report shows uncovered work needing at least 100G, preview it separately on ARC. C03 belongs to this group. This example uses the current ledger minimum. A larger allocation gives this work priority and can then take other calculations. A waiting job counts towards just one group. Check the wall time against the actual job before submission.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 -Bu tests/slurm_scripts/queue_ledgers.py submit ready --papers-only --run "$NEW_RUN" --time 2-00:00:00 --mem 100G --dry-run
```

## Retry a corrected antibody search

For AC-SINS, HIC and AbCoV KD, use the preview printed by the [failed search check](#check-ginkgo-and-the-first-experiments-in-one-arc-session). The command reads the saved check and lists the exact original folds. It runs no models. A fold appears only if the check reproduced the earlier failure and the changed selection gave finite Spearman correlations on every fit checked for that fold. A fit that happened to succeed on both selections gives no evidence for a retry.

Use the updated reader for the preview even if the check was run at `7359cb53`. It compares the recorded model, feature budget, methods and validation folds with the last production error. An undefined Spearman correlation and an inability to allocate features are different failures. For the latter, a report of all folds failing needs evidence on every inner fold checked for the same number of views. An unrelated error, a different configuration or a missing paired score leaves the fold closed. The original check log is sufficient for this review.

Review the errors and the paired scores in the check log. If the correction explains the failures listed, use the same preview command with the printed `--apply` value from that run. Use the checked code in the checkout used by waiting jobs. A check that stopped before the final report cannot release a retry. A report from before the paired fits were recorded cannot release one either.

The ledger keeps the fold marked failed until a worker takes the reviewed retry. An older job still sees both automatic attempts used. A paused task stays paused. A change to the attempt or training inputs blocks the retry. A worker keeps the earlier error, time and attempt count and verifies the complete search before recording a result. A further failure gets no automatic retry. Check `status --track --details` afterwards. Leave the original searches and their saved scores in place.

## Open just the checked experiments

**For the December run**, the checks on hERG Ki established that the three experiments ran. Before opening C01, settle [which training examples tell the prediction network when to stop](../../../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) and verify the chosen split. C04 and S01 do not use that network. Confirm the order of work with Adelaide first. [The installation](../../../PAPERS_ARC_NEXT.md) leaves the experiments closed if they were closed before.

For the December run, the [C04 preview](../../../PAPERS_ARC_NEXT.md#preview-c04-alone) checks which tasks can run the distance comparison while C01 and both papers remain closed to other work.

Use these previews in the production checkout after checking the private runs above. Leave off any name that still needs checking. C01 and C04 use the views for a prediction task. S01 uses its representations. MoleculeACE uses separate source files. These experiments do not need a main search.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
L=tests/experiments/papers/ledger.py
python3 -Bu "$L" --run "$NEW_RUN" paper2-start --only c01 c04
python3 -Bu "$L" --run "$NEW_RUN" paper3-start --only s01
```

After reconnecting, the login report verifies the separate MoleculeACE result against its 30 inputs before printing `MOLECULEACE_CHECK`. A saved count of 30 targets still needs the final comparison to pass.

The independent MoleculeACE comparison needs the 30 CSV files from the separate five-fold check. After that check reports FINISHED, paste its printed `MOLECULEACE_CHECK=...` line in the production shell. Preview this comparison separately. A missing file here leaves S01 available.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 -Bu tests/experiments/papers/ledger.py --run "$NEW_RUN" paper3-start \
  --only opig_moleculeace_cliff_check --moleculeace-check "${MOLECULEACE_CHECK:?Use the path printed after FINISHED}"
```

Look for `30 files checked`. The count of eligible calculations can still be zero before copying. Adding `--apply` verifies the isolated result again and copies just the 30 inputs. Existing files must match. For an earlier copy with no record, the command checks all 30 files against the successful separate check and records their identities. The original files remain in place. The worker checks the contents before fitting. Result verification compares the files and the saved result against the same record. The production run computes its own results. No download is needed.

Check names and counts. Adding `--apply` to the reviewed command opens those calculations for general jobs on the updated code. Later uses of `--only` add to that list. Both full paper switches stay closed. Jobs already running older code still see closed papers. Opening an entire paper later removes its separate list. First check that no job using the old choice of winner can start that paper and that each planned output is ready to check.

## Which results are missing?

Use these reports in the checkout being checked, after setup. Each lists the comparisons in one outline, including the comparisons absent from the saved plan. A planned calculation can still be waiting for a decision or an earlier result. For the exact requirements use `paper2-start` or `paper3-start` without `--apply`.

```bash
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 -Bu tests/experiments/papers/ledger.py --run "$NEW_RUN" paper-results 2
python3 -Bu tests/experiments/papers/ledger.py --run "$NEW_RUN" paper-results 3
```

The counts come from the ledger. Use `audit --jobs` to check which jobs are still running. Add `--verify` to a `paper-results` command on an allocated CPU to read that paper’s completed result files. The verified count excludes files that fail the checks. A calculation missing from the saved plan despite being requested in the settings appears under `Missing`. The report changes no files and submits no jobs.

For Paper 2, `paper-results 2 --verify` also checks which C21 comparisons the saved files can support. An offer of extra features can legitimately add zero. A missing comparison on the fixed hybrid still appears under `Incomplete` even when the recorded scores are valid. For pending work the report checks what the current code can measure without reading an unfinished file. Exit code 1 means there are findings to review. Code 2 means the report itself failed. These checks leave experiment eligibility unchanged.

Use `search-report` for the searches, `pretraining-report` for pretraining and `sweep-report` for initial model fits. Each has separate results.

## One report for tonight

For routine monitoring use the block below with `--summary` in place of `--fast-uncapped`. Keep `--track` to compare progress across readings. Keep `--scores` to verify completed searches and show the counts and any errors. Omit `--check` and its path if you only want production work.

**Noise experiments.** Updated workers print the first new save and the next save after each five-minute interval. The detailed report shows how many records were already present when the attempt began. A record can also say a cleanup declined. The count alone cannot establish a finished fold or the time remaining.

The short report shows current coverage first. **Ready again** counts confirmed timeouts that already contribute to ready work. **Waiting on other requirements** counts timeouts with another attempt available when prerequisites are met. **Check attempts** covers missing or exhausted attempt counts. A failed search that has used both attempts stays separate. Each warning lists the affected jobs. A job can have several warnings. Replace `--summary` with `--details` for the tasks, log positions and time remaining.

This checks the December run and previews both approved searches on it and the separate hERG Ki check. It reads Slurm and reports the effect of opening C01, C04, S01 and the independent MoleculeACE experiment. It saves a progress reading under `logs/progress`. Settings, results and jobs stay unchanged.

```bash
cd /data/stat-ecr/scat9264/KIRBy &&
git fetch origin similarity-metrics-study &&
export REV="$(git rev-parse FETCH_HEAD)" && (
  P=/data/stat-ecr/scat9264/papers
  D="$P/preview_$REV"
  if ! test -d "$D"; then git worktree add --detach "$D" "$REV" || exit 1; fi
  cd "$D" && test "$(git rev-parse HEAD)" = "$REV" && git diff --quiet HEAD || exit 1
  echo "REV=$REV"
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/slurm_scripts/papers_tonight.py \
    --run "$P/run_2026_12_18_72fe9ec7" --check "$P/check_pruned_herg_ki_14327266" \
    --worker-repo /data/stat-ecr/scat9264/KIRBy --fast-uncapped --scores --track
)
```

The `--scores` option verifies the completed pruned searches against the saved inputs, pruning records and score databases. A completed original search can appear while capped and uncapped are pending. An outer fold counts as verified only once the requested methods all pass and use matching samples. Scores are from inner validation. The budgets are requested feature counts. Uncapped hybrids can use more features. Each time covers the recorded attempt across all models, excluding earlier attempts. The report shows failed calculations and whether any attempts remain. A saved error is printed once for each group of folds with that message on the same task and step. Read the individual log if an error is missing or shortened. A timeout and a failed calculation have separate retry rules.

The report gives alternative totals, each using the same waiting jobs. Read **Now** for the current plan. **First experiments with current searches** estimates coverage after opening C01, C04, S01 and the independent MoleculeACE comparison wherever their inputs are ready. It requires no change to the searches. **With both searches** adds the missing capped and uncapped searches to the current plan. **Including those experiments** shows the two changes together. Never add these totals.

An invalid search preview leaves the independent estimates visible and ends the report with an error. When `--check` points to an incomplete hERG Ki example, the report omits the command to change the search settings. The first experiments can still proceed after their own checks.

The isolated check reports how many of the four scores were saved and how many have a matching record of the rebuilt features. Look for `Final comparison with the original hERG Ki fold verified` and the revision that ran the check. Four saved scores alone cannot establish that the original search stayed unchanged. An empty score database contributes zero. An interrupted check with a matching input record can continue on the indicated revision.

The preview ID covers the exact settings in the report, including `--fast-uncapped`. If the report shows an earlier fast search has run, preserve the earlier scores and review the separate comparison before making any change.

Waiting jobs from the December submission run the code in `/data/stat-ecr/scat9264/KIRBy` when Slurm starts them. The report compares tracked files there with the copy under `preview_$REV`. If these differ or either copy cannot be checked, the report labels the queue counts as estimates after updating the code. Jobs already running can still use earlier code.

The `Active jobs` lines group running jobs by the revision printed when each job started. The report compares the tracked job files in that revision with the reviewed commit. It cannot detect local edits present only at launch. A missing or conflicting log leaves the revision unknown. Check the listed job numbers before opening full, fast, reduced or either entire paper.

For example, on `b0ea8b23`, only names such as `search_f0` can start a pruned search. That revision ignores `search_f0__capped` and `search_f0__uncapped`. Full and fast comparisons keep their earlier names, so an older job could apply the earlier rules to those comparisons. Opening only C01, C04, S01 or the independent MoleculeACE comparison keeps the main paper switches closed for older jobs.

Only confirmed active work counts as running. The report checks known time limits and the 64G request. Jobs can end before a long calculation finishes, especially when there are no previous timings. Add `--details` to `papers_tonight.py` to read each running job’s progress and time left. The `--track` option saves counts under `logs/progress` and shows what changed since the previous check. These records also work with `queue_ledgers.py status --track`. Only jobs confirmed active by Slurm contribute to the progress warnings. Recheck the files in `audit --verify` before treating a result as verified.

### What happened after a retry?

`queue_ledgers.py status` and `papers_tonight.py` count each calculation once under its latest outcome. The line beginning `After an earlier attempt` shows how many are now complete, active, pending, failed or awaiting a check. The line beginning `Earlier attempts` counts the previous jobs separately. A retry can therefore finish successfully while the earlier timeout remains visible.

Use `--details` on either report, or `ledger.py --run "$NEW_RUN" show logd --step search_pruned` for one task. The worker saves the previous job number, error and elapsed seconds when a new attempt starts. For timeouts only Slurm can confirm the elapsed seconds, measured from the start of the calculation. A replacement using older code may have kept only the attempt count. Those earlier attempts appear as `without details`. An interrupted job with no confirmed time limit stays separate from a timeout. The job log can contain several attempts.

### Reading a retry

Use `queue_ledgers.py status --run "$NEW_RUN" --track --details` to see which calculations resumed. `Earlier` gives the previous job, time and outcome where available. Read `Retry` for the latest attempt.

- **Found** counts pruning scores in the progress file. **Read** counts scores loaded from the database. The new job still checks which ones can be used.
- **Pruning scores reused** counts scores actually used while pruning. The job does not count skipped settings or rejected duplicate scores as new fits.
- **Scores reused across all inner folds** refers to the later evaluation. Keep the counts for separate searches separate. A configuration can contribute to both pruning and evaluation.

An older job can report a saved file without saying how many scores it reused. An absent count means reuse is unknown. Only count a fold as complete after its scores and saved inputs pass verification.

## Use the checked revision for the waiting jobs

**December ARC checkout with local edits** · Follow the [installation instructions](../../../PAPERS_ARC_NEXT.md) to preserve and check the six pretraining files. Skip the direct Git merge below. Review the four H3 results before changing experiment settings.

For a clean checkout, after the [interactive checks](#first-experiments-on-arc), return to the login node. Use the `REV=...` line printed for the checkout that passed. This fast-forwards the production checkout to that revision and previews the two searches again. It leaves the settings and jobs alone. If Git reports local edits or the checkout has advanced, inspect the difference before proceeding.

```bash
cd /data/stat-ecr/scat9264/KIRBy &&
test "$(git branch --show-current)" = similarity-metrics-study &&
git merge-base --is-ancestor HEAD "${REV:?Use the checked revision}" &&
git merge --ff-only "$REV" &&
test "$(git rev-parse HEAD)" = "$REV" &&
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7 KIRBY_SKIP_INSTALLS=1 &&
source ./setup.sh &&
python3 -Bu tests/slurm_scripts/papers_tonight.py --run "$NEW_RUN" --worker-repo "$PWD" \
  --check /data/stat-ecr/scat9264/papers/check_pruned_herg_ki_14327266 --fast-uncapped --scores
```

Use the **Production** preview for the December run. It should add 310 searches on 31 tasks if neither method has been added yet. Keep the 195 original searches. The separate hERG Ki preview applies only to its own folder. Check that the report shows matching code. After the ARC checks, use the single command printed at the end of the matching production report. It includes the run path, methods and preview ID. The equivalent commands below also repeat the report after the change. Use the `PRODUCTION_PREVIEW=...` line from this same report.

```bash
cd /data/stat-ecr/scat9264/KIRBy &&
test "$(git rev-parse HEAD)" = "${REV:?Use the checked revision}" &&
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7 &&
python3 -Bu tests/experiments/papers/enable_augmentation.py --run "$NEW_RUN" \
  --methods capped uncapped --fast-uncapped --apply "${PRODUCTION_PREVIEW:?Use the reviewed December preview}" &&
python3 -Bu tests/slurm_scripts/papers_tonight.py --run "$NEW_RUN" --worker-repo "$PWD" --fast-uncapped
```

Once both methods are in the December run, [preview additional general jobs](#top-up-general-arc-jobs). Recount after opening each group of experiments.
