# Papers 2 and 3 · what still needs doing

**24 December · one of five immediate tasks complete.** Three are in progress. Opening the first experiments on ARC comes next. None of the [five conditions for monitoring alone](#what-has-to-be-true-before-only-monitoring-remains) is fully met. The two papers have no production experiment results yet.

**Next on ARC** · Check capped and uncapped augmentation on hERG Ki and read the saved work after time limits. Then update the checkout that the waiting jobs use and add the two approved searches. Check the first experiments separately. Each can open when its own inputs pass. [Steps and commands](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc).

### How far along are we?

| Immediate task | State | What will finish it |
|---|---|---|
| Identify the searches each experiment needs | Done | [List by experiment](#which-searches-do-the-experiments-need) |
| Resume interrupted work | In progress | Check twelve timeouts. Confirm that ARC resumes from verified scores, pruning records and sequence predictions. |
| Include both kinds of augmentation | In progress | Both ARC previews succeeded. Verify four example fits, add the 310 searches and confirm the 195 originals are intact. |
| Cover the work with jobs | In progress | Replace the older code used by waiting jobs after checking the update. Count again and cover the gaps. |
| Open the first experiments | Awaiting ARC | Verify hERG Ki and MoleculeACE separately. Open each checked experiment, then read a production result. |

### ARC report at 20:32 UK time

| Work in the December run | Finished | What still needs to happen |
|---|---:|---|
| Build and check the views | 31 of 39 | Resume four FLAb builds after their time limits. Finish the private rebuilds for three QM9 properties and hERG blocking. |
| Main searches | 0 of 195 original folds | 7 confirmed running. Add 155 capped and 155 uncapped searches on the same folds. |
| Full comparisons | 0 of 400 | Check the full search at the selected budget for each model and fold. |
| Reduced comparisons | Absent from this run | Add 400 after checking compatibility with existing jobs. |
| Paper 2 | 0 of 877 | Open the experiments with checked inputs and settings. Six further comparisons from the outline are listed below. |
| Paper 3 | 0 of 1,040, plus 800 later noise calculations | Start the independent MoleculeACE check. Verify the other experiments and review the first noise results before the later folds. |
| Pretraining | 37 of 55 search comparisons recorded, 0 of 220 training calculations | Verify the three newest comparisons, the molecule lists and the training checks. |
| New datasets and sequence comparisons | No initial model sweeps registered in this run | Add the new work after the input and model checks. Keep the current 39 vector tasks. |

The two papers share 30 prediction tasks. Count their searches once. One ARC job can finish several calculations. The report compared the code in the separate check (`6dd51f30`) with the checkout used by waiting jobs (`b0ea8b23`). They differed in 69 files. Seven main searches and ten pretraining comparisons were running. **Update the checkout after the checks, then count again before submitting.** The run changed during the report.

| Estimate with the checked code | Ready | Beyond 150 waiting ARC jobs |
|---|---:|---:|
| Current work including nine retries | 154 | 4 |
| After adding capped and uncapped searches | 384 | 234 |
| After also opening C01, C04 and S01 | 457 | 307 |

Use the line that matches the work actually open. These counts have no matching runtimes. The other three retries are pretraining comparisons waiting behind the main searches. MoleculeACE still needs the private files.

The [ARC queue preview](tests/slurm_scripts/runbook/PAPERS.md#top-up-general-arc-jobs) now subtracts existing waiting jobs. Check it again after adding the two searches. C03 needs at least 100G. The report matches those jobs separately from the usual 64G jobs. Work still closed needs a fresh count as it opens.

**What the 31 completed builds could support.** Of these, 23 have augmentation features. Five folds and two extra searches per fold give 230 searches after enabling augmentation. The eight unfinished tasks account for the other 80. Separately, the completed builds cover 31 C01, 20 C04 and 22 S01 calculations. These are potential counts based on the task list. The ARC report checks the files and the queue.

## One ARC report

On the login node use the [read-only report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight). Compare **Now**, **With both searches**, and **Including those experiments**. These are alternative totals. Use the last figure only after both changes have actually been made. Check the code used by [waiting jobs](tests/slurm_scripts/runbook/PAPERS.md#use-the-checked-revision-for-the-waiting-jobs). Changing the preview copy leaves those jobs on the original checkout. The number beyond waiting jobs estimates how many extra jobs could start distinct calculations today. Check again when more work opens.

**Paper 2 prediction intervals · [Question 18](PAPERS_LEDGER_QUESTIONS.md#18-prediction-intervals-on-factor-xa-and-mpro) closed.** Keep the same model for the hybrid and the best single view. Factor Xa and Mpro no longer need an extra choice. In the local December preview, 528 of 877 calculations need no further Paper 2 settings and 349 still need a choice or an earlier experiment. The ARC queue count is separate.

## What to do first

- [ ] **ARC progress chat** · Check how much work each of the twelve timed-out jobs saved. They are listed under ARC progress. Check FLAb, hERG IC50 and the two private rebuilds. Report the new queue count here.
- [ ] **Main ledger chat** · Run the [two previews](tests/slurm_scripts/runbook/PAPERS.md#augmentation-in-the-main-pruned-search) on the separate hERG Ki check and on the December run. Check the new searches and score reading on ARC. Add both to the December run, then confirm 505 searches across 195 outer folds. Preserve the original scores and attempts.
- [x] **Main ledger chat** · [Matched the experiments to the searches they need](#which-searches-do-the-experiments-need). The full and reduced comparisons stay in the plan. ARC verification is separate.
- [ ] **Main ledger chat** · Check that the existing jobs can still take work after each change. Preview the extra calculations. Compare each job's remaining time and memory with the work available. Use ARC for CPU work and HTC for GPU work. Submit general jobs to the ledger for any uncovered work.
- [ ] **Main ledger chat** · Check one saved result for each type of experiment on ARC, including recovery after a time limit. Open each verified route as soon as its requirements are met. Confirm that the ledger can read the saved results.

## Work the other chats can do at the same time

| Chat | Next work | Evidence to bring back |
|---|---|---|
| Paper 2 | Match the [outline](PAPER_2_OUTLINE.md) to the planned calculations. Check the separate augmentation experiment, the comparisons of identical samples, and transfer between tasks. | Which experiment produces each result, missing experiments, saved scores, and any setting still needed. |
| Paper 3 similarity and noise | Check the [outline](PAPER_3_OUTLINE.md), including experiments with their own searches. Check the neighbour comparison, feature weights, hybrid comparison, and noise settings. | An example score for each calculation, the 124 first noise results when ready, and what the review still needs. |
| Activity cliffs | Continue Adelaide’s settings work. Check the settings on ARC before opening each calculation. Keep the independent MoleculeACE check separate from the pair classifier. | Which similarity measures, detection and label handling methods, folds and repetitions are confirmed, which are open, and which results each one affects. |
| New datasets | Keep all six existing nucleotide vector tasks. Add direct sequences and transformed sequences using the same samples and folds. Check every other new dataset against the intake list. | Exact registered names, sample counts, model sweep results, approved models, and what to add to the run. |
| Pretraining | Verify the ChEMBL and combined ChEMBL and ZINC15 lists, exclusions, repeated measurements, encoder files and training checks. | Actual input locations and counts, matched comparisons, and which calculations are ready for HTC. |

Use this file across chats. Record the time, what actually ran, the result and the next action under your heading. A local check, an ARC check and a completed paper result are different. Leave changes to the shared ledger and job submissions with one chat at a time. Adelaide decides the scientific settings.

## Choices still needed

**Main search settled.** Adelaide chose “both uncapped and capped” on 24 December. At a budget of 500, capped keeps the total within 500. Uncapped can go over 500. Both compete with the original on training data. A task without extra views keeps the original search.

- **Paper 2** · [Questions and evidence](PAPERS_LEDGER_BLOCKERS.md#paper-2-decisions-after-the-main-search) cover C16 regularization, C17 feature selection, C19 multiclass weights, C21 augmentation of a fixed starting view or hybrid, combining predictions, Adams positions, transfer, and identifying and separating identical samples. Check existing results before asking for new runs.
- **Paper 3** · [Questions and evidence](PAPERS_LEDGER_BLOCKERS.md#paper-3-decisions-and-evidence) cover the neighbour comparison, feature weights, similarity measures, cliff cleanup, the separate pair classifier and the noise review. Bring each decision back with its effect on a named result.
- **New tasks** · Choose the sequence tasks, sample counts and final models from the initial results. Existing vector work continues.

## What has to be true before only monitoring remains

- [ ] Every result in the two outlines has a place to run and a check that reads its scores. New datasets are accounted for separately.
- [ ] Each open choice has an answer from Adelaide or a named result she needs to see first. No unrelated work waits for that answer.
- [ ] The live ledger includes all approved work, keeps completed results and resumes interrupted work. All running entries match Slurm or have an explained delay.
- [ ] Enough jobs are waiting for the work they can actually run. Check again as searches finish and experiments become ready. Report which work still needs a longer allocation or a GPU.
- [ ] The final check lists any missing, failed, incomplete or unverified results by experiment and prediction task.

## Reports from each chat

### Main ledger

24 December, 20:16 · The independent MoleculeACE comparison could offer work before the data were available. It now waits for the private CSV files. The [ARC instructions](tests/slurm_scripts/runbook/PAPERS.md#open-just-the-checked-experiments) copy only checked inputs. S01 can start separately.

The December run is `/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7`. The separate hERG Ki run is for checking the code. Its scores stay out of both papers.

24 December, 17:40 · In `052f75bd`, three experiments can start after a task’s views are checked. The separate MoleculeACE check can run as soon as its own data are available. These routes still need checking on ARC. In `97433b79`, the ChEMBL comparison reads all the methods in the main search. No experiment has been opened on ARC by either change.

#### Which searches do the experiments need?

**Check before combining changes from other chats.** A proposed schedule would make C01, C04 and S01 wait for every full comparison for the prediction task. These experiments do not use the winners. Keep the checks for starting them from the views alone when testing a change to the order of work.

**96 calculations can run without a main search** once their own inputs pass and the experiments are opened. That covers C01, C04, S01 and the independent MoleculeACE check across all planned tasks. The live report counts how many are ready on ARC.

| What can run | What must finish first |
|---|---|
| Paper 2 · C01, the complexity and prediction score of each view · 39 tasks | The views for that task |
| Paper 2 · C04, feature importance and neighbours · 26 regression tasks | The views for that task |
| Paper 3 · S01, distances in each representation · 30 tasks | The representations for that task |
| Paper 3 · MoleculeACE cliff check · one comparison | Its 30 checked source files, copied into the run without the test scores |
| Full comparison for a model and fold | All approved pruned searches on that fold |
| Reduced comparison | All approved pruned searches on all five folds of the task |
| Paper 2 · C02, C08, C11, C16 to C19, C22, S03 and the census of identical vectors | The main winners for that task. C08 compares the same model on the hybrid and its best single view. |
| Paper 2 · C03 and C09 | C03 reads C02 for the chosen groups. C09 needs C02 and C06. |
| Paper 2 · C21, the separate augmentation experiment | A fixed starting point needs no main search. Using the original winner needs the five original folds only. The choice is still open. |
| Paper 2 · C06, C23, C24, C33, combining predictions, scaffold comparisons, transfer, reaction fingerprints and separating identical vectors | The task’s main searches. Each experiment runs the additional searches it needs for the changed inputs or comparison. |
| Paper 3 · S02, S05 and S10 | The task’s main winners and each experiment’s own settings. |
| Paper 3 · S08 and S09 | S08 runs its additional searches at matched budgets. S09 reads the results of S02, S05 and S08. |
| Paper 3 · noise, activity cliffs and the two comparisons of similarity measures | The relevant tasks’ main folds and the settings for that calculation. Run any searches needed for changed training samples, labels or features inside the experiment. |
| Paper 3 · 800 later noise calculations | Review the 124 first results across hERG Ki, Caco-2, LogD and QM9 before opening later folds. |
| Pretraining | Its own matched searches, molecule lists, model files and training checks |

A task’s main winners come from its five folds, including both augmentation methods where available. Experiments that need a shorter list of settings can get it from those main searches. They can proceed while the full and reduced comparisons are still running. For hERG IC50, a result based on individual measurements needs its own search when the main search used molecule means.

[Check augmentation and the first four experiments on ARC](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc). One command checks that the hERG Ki DNN and SVM use the extra features, then reads the four saved scores and rebuilds the hybrids. The same command checks S01, C04 and C01 separately, plus the independent MoleculeACE calculation. It leaves the December run alone. The local check used synthetic data. The ARC check is outstanding.

### ARC progress

The time estimate and slow warning compare completed folds from the same search. The original, capped and uncapped methods each keep their own timings. Until the first fold of a method finishes for a task, the estimate for that method is unknown.

24 December, 20:38 · Factor Xa folds 2 and 3 both have records from adaptive pruning. Fold 3 logged 1,859 of 4,800 configurations. Check the records before counting saved scores. FLAb logs show 2,060 of 2,205 sequences for Adams binding, 2,300 of 2,401 for Adams expression, 1,220 of 3,788 for Koenig binding and 2,000 of 4,277 for Koenig expression. These positions still need checking against the saved predictions.

24 December, 20:36 · Five interrupted main searches held 10,415 scores in total. This includes scores from different searches and does not establish a completed fold. Two Factor Xa folds had no scores in the main table.

24 December, 20:32 · All twelve timeouts used the first of four attempts. Nine can resume now. The three pretraining comparisons wait behind the main searches. The six eligible builds cover the four FLAb tasks, one shared QM9 build and hERG blocking. HLM fold 0 and Factor Xa folds 0 and 3 are confirmed timeouts.

24 December, 20:22 · A general ARC job now considers its time left before resuming a timed-out calculation. If the previous attempt ran longer than that, the job tries other eligible work first. If there is no alternative it can still resume. This does not change the four-attempt limit. The previous attempt’s duration is not an estimate of the time left.

24 December, 20:05:55 · Eight main searches and ten pretraining comparisons were active. No build was running. All four FLAb builds reached their time limit. The three QM9 tasks and hERG blocking were waiting. Slurm accounting is still needed for Factor Xa main folds 0 and 3 (14323490 and 14323491). HLM fold 0 (14323492) had two minutes left. The four slow D2 folds advanced.

24 December, 18:13:51 · Slurm confirmed 11 main searches, 10 pretraining search comparisons and one build running. All seven missing jobs hit their time limit. The status command now uses the same timeout checks as submission. It reports the saved attempts and confirmed active jobs separately. The [interactive ARC command](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc) includes a read of the work each timed-out job saved. Keep finished files and attempt counts. The check ignores already resumed jobs.

| What timed out | Job numbers | Evidence so far |
|---|---|---|
| FLAb expression for Koenig | 14323488 | The log reached 2,000 of 4,277 sequences. Check the saved predictions. |
| Main search, HER2 binary fold 0 | 14323489 | 2,975 general search scores saved. The log reached 2,999 of 3,360 configurations. |
| Main search, Factor Xa fold 0 | 14323490 | 2,560 general search scores saved. The log reached 2,567 of 4,784. |
| Main search, Factor Xa folds 2 and 3 | 14323481 and 14323491 | Both main tables were empty. Both pruning files exist. Their contents still need checking. |
| Main search, HLM fold 0 | 14323492 | 3,360 general, 1,400 similarity and 120 kNN search scores saved. |
| Pretraining comparisons, hERG IC50 fold 0 and LogD fold 2 | 14323480 and 14323479 | Saved counts needed |
| Pretraining comparison, Factor Xa fold 1 | 14323472 | 75 of 180 LightGBM scores saved. Resume the remaining 105 in this comparison. The log reached 78. Verify the pruned search and DNN comparisons independently. |
| FLAb binding for Koenig, expression and binding for Adams | 14323474, 14323483 and 14323484 | Check finished views and saved ProstT5 predictions before estimating the remaining time. |

24 December, 17:14 · Revision `b0ea8b23` could read the December queue. Slurm confirmed 10 main searches, 11 pretraining comparisons and one FLAb build. The earlier verification read 34 completed search comparisons and checked all 31 completed builds.

### Paper 2

The [separate C21 comparison](PAPERS_LEDGER_QUESTIONS.md#16-which-comparisons-belong-in-the-separate-paper-2-augmentation-experiment) can use the other ordinary views on the eight antibody tasks with no engineered features. This needs an explicit choice. These eight already have their original main searches. The eight unfinished builds above concern different tasks.

S03 compares the label information in the features a hybrid took from each view with random features and principal components of the same size. The calculation now includes features added by augmentation. A small check passed for both methods and rejected a missing added view.

Local checks now cover training the features separately on each split in 12 more experiments. This affects the graph kernel for molecules, the ESM-2 entropy features for antibodies and the one-hot reaction features. Verify one task of each kind against the first completed searches on ARC. For hERG IC50, check the experiments that use individual measurements separately from the main search, which uses molecule means.

The census of identical vectors now separates the descriptive count over all samples from the counts made with each fold’s training features. The scaffold comparisons for Adams expression and Koenig binding also use ESM-2 features fitted on each training fold. The Adams position count is still open.

The December plan lacks these six comparisons from the outline. The two marked tentative need Adelaide’s decision before they become scheduled work.

| Comparison | Next step |
|---|---|
| C03, how the number of features varies between groups of datasets | Local check passed. Choose the groups and the minimum size. C03 reads the corresponding C02 results. |
| Transfer a hybrid from one prediction task to another | Local restart check passed. Confirm directions and check shared samples. Of 105 candidate pairs, 54 require nine additional QM9 properties. |
| Reaction fingerprints | Local check passed. Verify 62 B10 results per task and select the views for the two searches. |
| MODNet | The ledger now checks the published folds, saved features, selected hybrids and prediction errors. Register Matbench, choose the inputs and check the MODNet environment first. |
| Tentative · features used by a molecule generator | Check whether all four feature sets are distinct before deciding on a run. |
| Tentative · trastuzumab–HER2 | Confirm the zero-shot comparison. The existing script also runs other comparisons. |

### Paper 3 similarity and noise

For MoleculeACE the ledger now checks each Matthews correlation, recall and precision against the counts of molecules. It checks the combined results over 30 targets and keeps the last complete file if one calculation fails. The isolated five-fold check is still needed on ARC.

S01 now checks the held-out Spearman correlation for each representation, distance and fold. It compares the mean and spread with the fold scores. Four local checks passed. [The first ARC check](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc) still needs to run.

Local examples for S02, S05, S08 and S10 now fit the features on the training samples and use the same features for prediction. S08 and S10 reject missing fits before completion or reuse. An undefined Spearman correlation due to constant predictions is recorded separately. Check the saved scores on ARC. S02 checks the winning single representation against the training scores. S05 checks the fixed and selected scores. S09 verifies the three input comparisons before it reports them. S05 now includes Tanimoto and Dice for binary features, plus Soergel for counts. No new search is needed.

24 December, 18:40 · The noise experiments now select graph and ESM-2 features from the training samples. When an experiment uses molecule means, the graph feature list is learned after grouping the measurements. Eleven local checks passed, including recovery from interrupted fits. The four first prediction tasks still need their ARC checks. Compare the graph features by name across folds. [Question 24](PAPERS_LEDGER_QUESTIONS.md#24-what-should-count-as-the-same-feature-across-folds) now covers the stability summaries in both papers.

S05 compares predictions from nearest neighbours in a hybrid and in a single representation. A choice from more settings can look better just by chance. Across five folds of 30 tasks, the ordinary distances alone give 10,320 single settings and up to 30,060 hybrid settings when both importance conditions are included. Choosing on training samples would add up to 40,380 training scores for those distances. On each fold add 24 settings per binary representation and 36 per count representation. The real counts depend on the features that win each fold. The competing approach would compare equal numbers of settings. No fixed pair of hybrids is available on all 30 tasks. Keep both original readings and their counts. The additional comparison is still open.

### Activity cliffs

The December plan lists four calculations for each of 14 small-molecule prediction tasks. Check the selected definitions and settings on ARC before opening each one. The [Paper 3 outline](PAPER_3_OUTLINE.md) is being revised. Keep the following results distinct.

- **Definitions and error.** Identify flagged molecules, compare agreement with each of four reference sets using Matthews correlation, and compare overlap between definitions. Report the number and RMSE of flagged and unflagged test molecules using the same predictions.
- **Noise mitigation.** Compare Cliff put-back, ordinary cleanup, Random put-back and untreated labels. Confirm the detection and label handling methods separately from the choice of similarity measures.
- **Feasibility still to check.** Count the substitutions shared by training and test pairs before comparing errors in predicted changes in potency. Separately check whether activity cliffs among training neighbours improve prediction interval coverage at comparable widths on the same test molecules. This proposal needs its own calibration data. Neither proposal is a prerequisite for the main searches. Paper 2 Question 18 is closed.

The independent MoleculeACE check reads 30 source files. The pair classifier is separate. The comparison across ChEMBL tasks needs D2, Factor Xa and Mpro. The two comparisons of similarity measures need hERG Ki, Caco-2, QM9 and LogD. Confirm the folds and repetitions. Recovery also needs its own number of inner folds.

### New datasets

Keep the six current nucleotide vector tasks. Compare direct sequences with vectors made by transforming the sequences on the same samples, labels, groups and folds. The subset, sample counts and models for the new comparisons are open. Check the sequence dependencies on ARC before fitting.

The 24 December LSST review matched 622 earlier configurations to the model and view list. It accepted 465 direct sequence scores and six transformed vector scores. For 142 Transformer configurations the review could not establish that scaling used training samples alone. Nine Inception configurations timed out. The separate two-tree random forest check only tested whether the code ran. No production model sweep for LSST is in the December run.

### Pretraining

Small ARC training check (`PRETRAINING_CHECKS_2026-12-23.md`) · All four objectives completed in a separate check with 512 molecules per list. The large builds still need their storage, interruption and 8,192-molecule GROVER checks. Keep training closed until the actual lists, exclusions and files pass.

### Opening experiments as they become ready

[Preview just the first experiments](tests/slurm_scripts/runbook/PAPERS.md#open-just-the-checked-experiments) after the ARC checks. The two papers can stay closed to older jobs that used only the original search. Jobs started on updated code can take the named experiments. Tests using the December plan confirmed that the other experiments remained closed. No production setting changed here.
