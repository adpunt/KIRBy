# Papers 2 and 3 · decisions, work and ARC handoff

**[Tonight’s shared list and next actions](PAPERS_TONIGHT.md)** · 24 December 2026.
[Copy the ARC handoff](#optional-handoff-for-a-second-chat) · [Preview augmentation](tests/slurm_scripts/runbook/PAPERS.md#augmentation-in-the-main-pruned-search) · [Decision record](PAPERS_LEDGER_QUESTIONS.md) · [Search scores and hours](AUGMENTATION.md#how-much-time-did-the-searches-take) · [Checks and failures](PAPERS_LEDGER_CHECKS.md) · [Run history](PAPERS_LEDGER_STATUS.md)

## The main search comes first

Adelaide chose to let **augmentation compete during the main pruned search for Papers 2 and 3**.
Her words on 24 December were “Yes, I recommend letting augmentation compete during the main pruned search - then this needs to be fixed asap”.
The search compares alternatives on the training samples for each outer fold. The outer test samples stay out of the choice.
A hybrid that would have lost without augmentation must still be able to win with it.
Adding features only after picking a winner would miss that possibility.

**22 · All three versions compete.** On 24 December Adelaide wrote “And yes it seems like I need both uncapped and capped.”
Keep the original search. At a budget of 500 features, capped augmentation replaces features within the 500.
Uncapped augmentation can take the total above 500. The [ARC preview](tests/slurm_scripts/runbook/PAPERS.md#augmentation-in-the-main-pruned-search) adds both alongside existing results when applied.

- The registered lists give 31 of 39 tasks with donors, including all 3 QM9 tasks. That covers 155 of the 195 outer folds. Each version adds 155 comparisons at the level of task and fold. The other 40 folds have no registered donors.
- On QM9, the earlier best DNN RMSE was 0.31837 without augmentation, 0.31671 capped and 0.31998 uncapped. The means of the ten best scores were 0.32195, 0.32209 and 0.32200 respectively. Lower is better. These were search scores.
- Over 20,542 matched settings the times summed to 11.00, 107.46 and 100.86 hours respectively. These sums cannot predict the elapsed time of December jobs. The effect on held-out scores is unmeasured.
- [Ginkgo](AUGMENTATION.md#ginkgo-results-and-the-cost-of-augmentation) uses Spearman correlation. The October values 0.400 to 0.412 and 0.573 to 0.594 came from the general models. The table separates the kNN results.

**Development on 24 December.** Local examples passed for adding alternatives to searches already in progress, comparing unrounded RMSE and AUROC, keeping exact ties and refusing incomplete or changed inputs. The unpruned comparison checks each selected method at the winning budget. C21 keeps the original hybrid for its separate question about adding features. These checks used artificial scores. No change was applied to the ARC plan.

**Same models in each comparison.** A small SVM fit reproduced an older time-saving rule. It would have removed the SVM from capped searches on LogD, Caco-2 and the three ADME tasks. An older rule for uncapped searches would have removed it from Koenig expression, Koenig binding and Adams expression. The new comparisons use the original search's model list and training sample limits throughout. This includes the 10,000 training sample limit for SVM, so 9,607 training samples for hERG IC50 can qualify. No model is removed to save time. A missing score stops the comparison. Standalone searches keep their existing rules.

[The small fit](PAPERS_LEDGER_CHECKS.md) used artificial samples. It verified the SVM scores saved for all three methods and the features on held-out samples. The result gives no estimate of the benefit on any real prediction task.

**Reading the results.** C02 keeps each condition separate when averaging training scores. At a given budget it records all tied conditions. The shared vector census counts the hybrid that actually won, including the added features. C08, C09, C17, C18, C19 and C22 keep the requested budget and check how many features were actually used. C11 records added features per fold. C24 counts added features when measuring how consistently the same features win across folds. It distinguishes the hybrid chosen by the main search from a separate search that leaves out two folds. C18 uses the actual views and feature count in its matched comparison. C22 still measures the effect of shuffling each original view while keeping added features fixed. S02 and S08 now compare conditions at each budget. Local examples for each change are in the [check record](PAPERS_LEDGER_CHECKS.md).

**What remains on ARC.** Revision `28810552` contains the queue fix, the three possible search conditions and the full comparison checks. [Six local checks](PAPERS_LEDGER_CHECKS.md) passed with the committed ledger, audit and section reports. The last ARC report still predates this code. No ARC output yet verifies the new methods. Keep existing searches, original attempts and completed work. Verify that each condition uses the same samples, groups and inner splits.
Check donor names, order and values on reuse. Check all models, budgets and exact ties against stored scores in the original metric.
Verify that the unpruned comparisons and both papers read the winning condition with its selected features.
Keep separate pretraining searches independent. No changes to November or shared caches.

## Last report from ARC

The ARC report at 17:14 UK time on 24 December used `b0ea8b23`. The queue report worked. Its 150 waiting jobs covered 146 ready calculations before augmentation, all without matching timings. Check again after changing the plan.

| Work | Complete | Confirmed running | What remains |
|---|---:|---:|---|
| Build the views | 31 of 39 | 1 | Verify the other three FLAb jobs. The three QM9 properties share one build. The other pending task is hERG blocking. |
| Main pruned search | 0 of 195 | 10 | The isolated hERG Ki fold took 7.27 hours and passed. It supplies no production result. |
| Search comparisons for pretraining | 36 of 55 recorded | 11 | 34 verified in the earlier check. Verify the two most recent completions. Actual pretraining is separate. |
| Fast searches, full comparisons, Paper 2 and Paper 3 | Closed at the preceding report | 0 reported | Verify the main comparison before accepting dependent results. Check which comparisons have independent inputs. |

Slurm confirmed 22 of 29 jobs marked running. FXa pretraining search fold 1 (ARC 14323472) reached its time limit after 106,108 seconds on that fold. It had used 1 of 4 attempts. Check the saved progress before retrying and reconcile the other six jobs.
The December plan does not yet include `reduced_check`. The preview would add 400 closed comparisons. It was never applied.
All 31 completed builds passed the file and header checks. The loader checks the sample order and values before fitting.
Paper 2 reported 526 calculations with no further Paper 2 settings needed and 351 awaiting a choice or an earlier experiment. None was eligible in that preview. Paper 3 reported one independent MoleculeACE check eligible in its preview. Neither preview opened a paper.
The 02:09 timeout of ARC interactive job 14381669 is separate. The binary HER2 search moved on to 1,400 of 3,360 settings.
The isolated hERG Ki search verified SVM at 500 features (inner RMSE 0.56546) and DNN at 2,000 (0.56455). Only the unpruned comparison was previewed.
Do not repeat the two submissions based on these numbers. General jobs take more work from the ledger when time permits.
Check hERG IC50 and the four FLAb builds first for time remaining. Compare successive counts. A quiet log alone cannot prove a stall.
QM9 and hERG blocking have already been returned to the ledger. Do not apply either retry a second time.
QM9 uses stereochemistry, 4,992 distinct molecules from 5,000 conversions and scaffold groups kept together. All three properties are in Paper 3.
The hERG blocking MolCLR view uses explicit hydrogens.

## Paper 2 decisions after the main search

These questions affect individual comparisons. The labels match [the detailed record](PAPERS_LEDGER_QUESTIONS.md) and [the earlier results](PAPERS_LEDGER_STATUS.md#questions-waiting-for-adelaide).
Ask one at a time. A proposed setting is still open until Adelaide gives a value.

| Topic | What it changes and what evidence is needed |
|---|---|
| 7 · Identical molecules in one view | Keep all features in the original view on hERG Ki, Caco-2 and LogD. Add both partner views in full or just the features the hybrid selected. On LogD the full pair adds 3,661 features. Earlier hERG Ki SVM RMSE fell from 0.611 to 0.571 pKi with two other views, but the hybrid also dropped original features. The proposed comparison isolates the effect of adding features. |
| 16 · Separate augmentation experiment | Compare the same single view and the same hybrid with and without augmentation. Choose the tasks, view, hybrid and feature selection settings. Two decoy donors test what is selected by chance. This measures the effect of adding features to a fixed starting point. Question 22 concerns choosing the winner. |
| 21 · Count identical vectors | Check saved files before choosing which of 31 tasks still need counts. Earlier AbAgym EGFR results showed 432 of 659 antibodies shared amino acid composition. The first SVM and DNN hybrids had zero exact matches over five folds. Similar vectors and identical vectors answer different questions. |
| 10 · Adams | Keeping all 229 positions gives 1,145 features. The outline specifies 1,140. Resolve the position count for the two comparisons. The effect on AUROC and Spearman correlation is unmeasured. |
| 11 · Transfer | The list contains 105 candidate pairs and 131 shared-model comparisons. The 12 QM9 to LogD entries have 4,992 versus 5,028 molecules with the corrected QM9 selection. Confirm direction and remove no samples without a decision. Across all pairs, 54 involve nine QM9 properties still outside the main plan. Check for shared samples before fitting. |
| 14 · Combining predictions | Choose tasks and models after checking the five-fold scores and times for each model with its own hybrid. |
| 15 · Regularization | Specify the values to compare for LightGBM, XGBoost, GP and DNN where used. Report the earlier settings with the corresponding errors before asking. |
| 19 · Multiclass HER2 | Two of five training methods use agreement with ten neighbours. The classes are unordered. Agree how to measure agreement before assigning sample weights. |
| 23 · Comparing budgets | Decide which tasks to group and the minimum number for a correlation. No extra models are fitted. |
| 24 · Feature stability | Match feature names across folds. When folds offer different features, the denominator remains open. Predictions can still run. |
| 25 · Reaction comparison | Read the 62 B10 results per task and select the reaction graph views. |
| 26 · Conditional results | Check the generator, zero-shot ranking, MODNet and uncertainty intervals against the outline. |
| 20 · Other feature selection methods | Check the earlier mRMR settings for maximum budget, number of candidate features and number of training samples. The comparison covers 39 tasks. |

[Question 18](PAPERS_LEDGER_QUESTIONS.md#18-prediction-intervals-on-factor-xa-and-mpro) closed on 24 December. Paper 2 keeps the same model for the single view and the hybrid. This removes the settings hold on Factor Xa and Mpro.
For [10](PAPERS_LEDGER_QUESTIONS.md#10-adams-sequence-positions) the ledger checks the explicit position count before fitting. The current files support all 229 positions. Using 228 would require resolving which position differs first.
For [19](PAPERS_LEDGER_QUESTIONS.md#19-training-weights-for-multiclass-her2) the proposed rule counts matching labels among the ten nearest training samples. The rule and the minimum weight both need an answer. The code checks all five comparisons when they are supplied.
For 7 the ledger now accepts either choice per prediction task. It records held-out RMSE with the original view alone and with the added features, plus counts of molecules with identical features. The choice remains open. It does not affect the main search.
For 12 and 13, the initial model sweep on new tasks and the sequence model and importance choices follow the separate dataset review.
Keep all six nucleotide vector tasks, including TATA with LightGBM and DNN. Also compare direct sequences and transformations to vectors.
Use the same samples, labels, groups and folds for that comparison. The sequence task list and sample counts remain open.

## Paper 3 decisions and evidence

The run contains 30 prediction tasks. The earlier preview listed 1,040 calculations followed by 800 later noise calculations.
These counts include work that depends on completed searches. Read the [outline](PAPER_3_OUTLINE.md) before raising each question.
The first four items below were separate reasons for waiting in the settings preview.

| Comparison | What it needs |
|---|---|
| Neighbours on 30 tasks, s05 | The paper keeps the fixed comparison and the one that chooses settings using the other folds. To allow for unequal numbers of choices, either choose using training samples only or compare the same number of options on each side. Two named hybrids can still have different counts if their features allow different distances. See [S05](PAPERS_TONIGHT.md#paper-3-similarity-and-noise). |
| Feature importance on 30 tasks, s10 | Set how strongly importance changes the feature weights and whether to keep them as calculated, scale to mean one or scale to sum one. |
| Four cliff calculations on 14 tasks | Select the calculations and similarity coefficients. Check the actual ARC settings. The earlier suggestion of five coefficients was withdrawn. The comparisons of removing or changing labels also need the detection and label handling methods. |
| Compare similarity measures on four tasks | Specify the folds and repetitions. Recovery needs the original scores and the number of inner folds for recovery. Do not count the original and recovery scores as independent results. |
| 17 · Noise experiments | Review the 31 standard calculations on fold 0 for each of hERG Ki, Caco-2, QM9 HLG and LogD. Review the 124 results before choosing any cuts for later folds. Check cutoff and alternative cleanup comparisons against the corresponding standard results. |
| 8 and 9 · Separate MoleculeACE pair classifier | At a gap of at least 2.000 log units, two conversions changed 15 and 130 labels among 559,447 pairs relative to the recorded decimals. Separately, the 10,000-example SVM limit affects 6,093 of 115,010 fits. Resolve these for the classifier alone. It does not select a similarity coefficient. |

Pretraining still needs verified locations and build records for the ChEMBL and combined ChEMBL and ZINC15 lists. Never use the 979-molecule check file as a corpus.
Keep the agreed matched learning rates 0.001 and 0.0001, 256 samples per batch, patience 20 and all layers trainable.
Calculate the regression label mean and standard deviation using only the samples that update the weights. Average validation loss over every prediction scored.

## Optional handoff for a second chat

The [ARC progress chat](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) has the handoff. Its 24 December report confirmed the local check at `b0ea8b23` and the increase from 31 to 34 completed pretraining searches. It is waiting for fresh ARC output on FXa and queue coverage. One chat is enough for ARC.
The main chat owns augmentation and the decisions for Papers 2 and 3. Use the text below only if the ARC chat needs replacing.

```text
Read CLAUDE.md, VOCABULARY.md, AGENTS.md and PAPERS_LEDGER_BLOCKERS.md. Take over ARC progress reporting for run_2026_12_18_72fe9ec7. Give me one short command block at a time. Start with the queue report fix in b0ea8b23 and check the FXa fold 1 timeout, job 14323472. Track QM9, hERG, FLAb, slow jobs and whether enough jobs are waiting. Leave code, settings, jobs and caches unchanged. Send each short report to the main Codex thread 01a27ea6-ed61-7941-8e52-e7602e6f134d using send_message_to_thread. If unavailable, give me the summary to paste there.
```

Prefer ARC for CPU work and HTC for GPU work. Leave November untouched. Check for changes since the last report before recommending another general ledger submission.

The following reports progress on the server. It saves the time and counts in the December run's progress logs. It submits no jobs. The December report needs the fix in `b0ea8b23` or a later revision containing it. If the checkout is still at `7cf3aa83`, report the revision first.

```bash
cd /data/stat-ecr/scat9264/KIRBy &&
export KIRBY_SKIP_INSTALLS=1 &&
source ./setup.sh &&
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7 &&
git rev-parse --short HEAD &&
python3 -Bu tests/slurm_scripts/queue_ledgers.py status --run "$NEW_RUN" --track --details |
awk '/^(Step |reps |search_|full_check |pretraining|paper[23]|general |Change in completed|Progress |WALL RISK|SLOW|QUIET|CHECK |FAILED FIT|[0-9]+ (eligible|waiting)|qm9|herg |herg_ic50 |flab_)/'
```

Use `python3 -Bu tests/experiments/papers/ledger.py --run "$NEW_RUN" audit --jobs` to check claims against Slurm when a job disappears.
