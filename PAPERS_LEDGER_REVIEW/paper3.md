# Paper 3 · Which results can the ledger supply?

**25 December 2026. Three missing comparisons account for 40 calculations in the Mac plan.** The last confirmed ARC plan lacked these calculations. The missing results inside other planned comparisons need separate checks. The fourth comparison of [selection and training labels](../PAPER_3_OUTLINE.md) is now implemented and tested locally. No ARC result for it has been verified. [ARC recorded zero Paper 3 experiment results at 18:54 UK time](../PAPERS_TONIGHT.md) in `run_2026_12_18_72fe9ec7`. Production still used `b0ea8b23` at 19:13.

The results register (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`) links the original 11 questions to their measurements, checks and captions. It now adds HER2 performance by mutation count. The [implementation record](../PAPER3_IMPLEMENTATION/07_progress.md) separates local checks from server work.

### Only on the Mac

Git listed the following files as untracked at `9b385ca0`. Installing that revision alone leaves them out. Their presence on ARC is unverified.

- **Analysis** · Paper 3 analysis (`tests/analysis/paper3`), the five `tests/analysis/paper3_*.py` scripts, the results register, AC documents, handoff and example workbooks.
- **Activity cliffs** · Coefficient overlap (`tests/experiments/cliffs/coefficient_overlap.py`), substitutions (`tests/experiments/cliffs/substitution_effects.py`), intervals (`tests/experiments/cliffs/prediction_intervals.py`), the support check (`tests/experiments/cliffs/check_substitution_support.py`), f42 calculation (`tests/experiments/framework/f42_cleanup.py`) and job script (`tests/experiments/framework/f42_job.sh`).

The related tests are also untracked. The local plan, ledger, cliff settings, calculations and checks for saved scores have further uncommitted changes. Verify these together before relying on the expanded plan.

## What ARC has confirmed

- **[December run](../PAPERS_TONIGHT.md#arc-progress)** · At 19:11 UK time, 43 of 195 original pruned search folds had verified scores across both papers. The ledger recorded 39 complete. Recover the four checked CDR flexibility H3 results without refitting. All five folds of AC-SINS, HIC and AbCoV KD still need investigation. [Builds](../PAPERS_TONIGHT.md#qm9-and-herg-blocking) remain outstanding for three QM9 properties, hERG blocking and four FLAb tasks.
- **[Separate checks](../PAPERS_TONIGHT.md#current-arc-checks)** · hERG Ki S01 passed. Reading and checking it took 1.7 seconds. MoleculeACE timed out after 600 seconds. Reading the timeout again took 0.7 seconds. The saved target count, retry and production opening remain unconfirmed.
- **[Local plan](../tests/experiments/papers/plan.py)** · 22 experiments cover 180 similarity calculations, 800 standard noise calculations on fold 0, 96 activity cliff calculations and four comparisons across tasks. That makes 1,080, followed by 800 covering folds 1–4. Additional N44 requests change the counts.
- **Compare with ARC (`PAPER3_IMPLEMENTATION/24_paper_3_analysis_handoff.md`)** · The earlier plan had 1,040 initial calculations. Check for 14 coefficient comparisons, 13 substitution comparisons and 13 interval comparisons. Compare task, experiment and fold in the saved plan, `extend --all --dry-run` and `paper3-start`. Check [settings and task overrides](../tests/experiments/papers/paper3_settings.py) against the [open choices](../PAPERS_LEDGER_BLOCKERS.md#paper-3-decisions-and-evidence).

## What could force new fits?

The [Paper 3 chat](codex://threads/01a2aebc-1397-7680-ad04-b1297dd1a60b) compared the calculation code with the outline and Mac analysis code on 25 December. Check these points before opening the affected work.

| Comparison | Problem identified | Evidence and next action |
|---|---|---|
| N47 · separating label damage from feature selection | The original three comparisons could not isolate damage to the labels used in fitting. | [The new fit](../tests/experiments/noise/n47_noise_measurements.py) reuses the original features with damaged training labels. Verify all four combinations on the same held-out molecules. No new hybrid search is needed. |
| Both HER2 tasks · performance by mutation count | The earlier five experiments could finish with only the overall score. | [Check each score by number of mutations](#her2-by-mutation-count) on the first real result from each experiment. Preserve the reason for an undefined score. |
| N43 · model settings | Two comparisons call the tuner directly, even with tuning disabled. | The [preview](../tests/experiments/papers/paper_start.py) identifies the affected tasks. Resolve the conflict with fixed settings before opening N43. The warning leaves eligibility unchanged. |
| N43 to N45 · three-class HER2 | A two-class label flip has no definition for three classes. | The [ledger](../tests/experiments/papers/plan.py) keeps all six calculations visible and holds them without spending attempts. The other HER2 calculations stay independent. Confirm the treatment of this undefined case before reporting. |
| N45 · detector results | Earlier files could omit the molecules a method flagged. | The [writer](../tests/experiments/noise/n45_detector_grading.py) and [checks](../tests/experiments/papers/check_noise.py) now retain each affected detector result and check the counts, precision, recall and chance. Check a restart and a real result on ARC. |
| N44 and N46 · completeness | The cutoff comparison and the clipping and repeat comparisons need checks for missing results. | Compare expected methods, settings and controls to the saved results. Check interruptions with one comparison absent. |
| S05 · which model selected the hybrid | The analysis groups results by kNN, the predictor. The writer also records the model that chose the features. | Report each selecting model separately using existing results. Check whether the requested single representations also exist for each model. |
| S10 · changing feature weights | Screening separately for each weighting can leave different settings on each side. | Identify matching settings and features. Show missing comparisons before using the paired scores. Verify the exponent and scaling. |
| HER2 similarity hybrid | The reason for excluding the binary search uses the earlier folds. All 25 local inner validation folds now have both classes and at least 399 sequence groups. | Check the representation scores on the production folds. Keep the exclusion unchanged pending review. |

## What Paper 2 supplies

The papers share 14 small-molecule and 16 antibody tasks, covering 150 original pruned folds. Check matching molecules and folds, including random splits for both Adams scans and 80% CDRH3 grouping for both trastuzumab–HER2 tasks.

- [C02](../tests/experiments/complexity/c02_complexity_grid.py) provides the reference group sizes and scores by mutation count. Match each Paper 3 fold to the same task, ordered test samples and counts. The binary and three-class tasks use different samples.
- [Only S01 and the independent MoleculeACE comparison](../tests/experiments/papers/paper3_inputs.py) can precede the main searches. Check the task representations for S01 and the 30 private CSV files for MoleculeACE.
- [Trace each hybrid](../PAPERS_TONIGHT.md#where-can-two-questions-share-a-search) to the five clean pruned folds, model, budget, search and augmentation setting. Check full winners where enabled and [reduced searches](../PAPER3_IMPLEMENTATION/clean_cutoffs.md) where inputs change. Separate hERG IC50 individual measurements from molecule means. Refer to Paper 2 for search costs and accuracy.

### HER2 by mutation count

The [outline](../PAPER_3_OUTLINE.md) uses two different groupings. Keep similar CDRH3 sequences together when splitting training and test samples. Within each test fold, report prediction performance separately for each number of mutations.

| Local source check on 25 December | Binary binding | Three binding classes |
|---|---:|---:|
| Samples | 5,000 | 5,000 |
| CDRH3 groups at 80% identity | 3,039 | 3,043 |
| Test samples sharing a group with training, across five folds | 0 | 0 |
| Test groups formed by fold and number of mutations | 43 | 43 |
| Of those, groups with just one class | 6 | 3 |
| Metric | AUROC | Weighted F1 |

[Both checks](../tests/test_papers_her2_groups.py) used cached data on the Mac and scikit-learn 1.6.1. They made no predictions. Each of the six affected binary groups needs its sample count and the reason AUROC is undefined. Report weighted F1 separately for the three-class task. Match the ARC inputs before using the counts in the paper.

The [binary search exclusion](../tests/experiments/dataset_policy.py) assumes folds grouped by mutation count. The [current loader](../tests/antibody_baseline_survey.py) uses sequence identity. Every binary validation fold inside the five training sets had both classes, at least 399 sequence groups and at least 436 potential neighbours for each prediction. This checks the split. A representation could still predict the same value for everyone. Verify the actual scores before considering any change to the earlier exclusion. The three-class similarity objective has a separate limitation.

- **N43 and N44** · At `17c9bbdf`, keep scores for the untreated data, the treatment where available and the clean comparison. [Recovery checks](../tests/test_papers_her2_noise_recovery.py) reject a repeat score, a changed assignment or a missing group before appending to the file. The noise checks passed 223 local tests.
- **S05, S08 and S10** · At `52d81a0f`, [the writer](../tests/experiments/papers/similarity_scores.py) uses the same held-out predictions, including class probabilities for binary AUROC. Training comparisons have no test breakdown. The 182 local checks include [restarts](../tests/test_paper3_similarity_mutations.py) and [score verification](../tests/test_papers_her2_similarity_scores.py). The two test sets overlap.
- **Reading the results on the Mac** · On 25 December, 24 checks with artificial HER2 results passed in `tests/test_paper3_report_her2.py`. The report separates S05, S08, S10, N43 and N44. It keeps the number of test samples for each mutation count and distinguishes undefined AUROC from an unavailable prediction. The checks cover saved scores, missing comparisons, changed sample identities, fold 0 and a later fold, the report and exports. A small preview can now show examples of successful predictions, missing predictions and undefined scores together. A score can be defined for a whole fold while one mutation count contains a single class. The report distinguishes the two reasons for a missing score. The final local analysis check passed 145 tests including these 24. There were 13 warnings about convergence and feature names in example fits. The example workbook and SQLite database contained all five tables. The analysis files are separate from the first ARC installation.
- **Before release** · Match the saved groups in the analysis for each model, representation, budget and treatment. Check all five folds and the first restart on ARC. Files containing just the overall scores cannot establish performance by mutation count. Check for saved predictions first and identify any missing comparison separately. No production fits were started for these checks.

## Distance and prediction

Check [saved scores](../tests/experiments/papers/similarity_scores.py) against the similarity tables (`tests/analysis/paper3/similarity.py`) for all 30 tasks.

- **S01** · Highest mean held-out Spearman correlation between distance and absolute label difference by task and domain. Keep ties and spread across folds. Omit winning names because widths differ. Resolve the [earlier difference](../PAPER_EXPERIMENT_TABLES.md#s01-what-it-scores-and-what-to-settle-before-it-runs-again) before comparing with the thesis. The inventory lists 18 datasets and the thesis lists 17. On hERG Ki, an earlier note suggests about 0.33 Spearman correlation after weighting, compared with 0.03 to 0.09 without it. Match the folds, weighting, distance and representations before attributing a difference to weighting.
- **S02** · Select the single representation by training correlation for each distance and weighting. Match held-out pairs, plain with plain and weighted with weighted. Report both widths and changes across hybrid budgets.
- **[S05](../tests/experiments/similarity/s05_knn_prediction.py)** · Compare Manhattan distance with five neighbors and inverse rank against settings chosen on other folds. Show option counts, eligible binary and count distances, domain and five separate binding free energy scores. The extra comparison using training labels or equal option counts remains open.
  - **Check the report.** `neighbor_summary` labels every result kNN. The result chosen on other folds sits in `neighbor_selection`. Verify the requested breakdown by downstream model before publication.
- **S08** · Compare each model’s best prediction budget with the kNN hybrid’s best distance budget. Verify common budgets, direction, gap and every tie.
- **S10** · Match features with and without importance weighting for kNN, support vector regression and models using four neighbor features. Record exponent and scaling. Count Gaussian process fits at a bound separately and omit their scores. The [q-RASAR reference](../refs.bib) exists.
- **S09** · Run last. Reproduce each hybrid minus single difference from S02, S05 and S08. Keep S10 separate.

### Which hybrid captures similarity?

Use the [five named hybrids](../tests/experiments/papers/metric_source.py) on training molecules from hERG Ki, Caco-2, QM9 gap and LogD. The general search considers seven budgets up to 1,000 features here. The kNN search stops at 500. Check actual features, eligible cliff coefficients and fold counts. Keep single representations separate.

- Evaluation (`tests/analysis/paper3/hybrids.py`) covers nearest-neighbor prediction, MODI, share of violating pairs and BEDROC. Compare their rankings, what each distinguishes and which track other results.
- Diagnostics (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`) cover ECFP4 agreement, cliff AUROC and score recovered after damage, ordinary cleanup and Cliff put-back. Never rank on diagnostics. Match Gaussian noise and outliers at level 1 to the original injection. Verify standard N44, detector, cleanup, folds, repetitions and recovery inner folds.

## Finding and handling noise

Check the [grid](../PAPER_3_NOISE_EXPERIMENTS.md) against [saved files](../tests/experiments/papers/check_noise.py). N43–N45 cover 30 tasks. N46–N47 cover the 24 regression tasks. Verify six noise conditions, seven flip rules, levels by size, the QM9 exception and shared level zero results. Check three repetitions per nonzero level and one under censoring. Check grouped flips on ARC. Antibodies lack scaffolds for grouped conditions.

Use the [fold 0 review](../tests/experiments/papers/review_fold0.py) with `--representative-only` for exactly 124 standard calculations on the four representative tasks. The option passed local checks at `6bac642c`. Installation on ARC is unconfirmed. The default report can also include other completed tasks. The 24 standard N44 calculations have a separate check. Report any gain and refit spread alongside weak or similar methods. The review changes no settings. The [ledger](../tests/experiments/papers/ledger.py) checks later folds against fold 0, including reduced searches, hybrid roles and score files.

- **[N45 first](../tests/experiments/noise/n45_detector_grading.py)** · Show flags of known content at requested and achieved precision from 0% to 100% in quarters. Report the first gain for each cleanup. Compare AUROC, average precision and precision at k with chance. Separate ranking from flag precision and recall. Check residuals and kNN Shapley under clipping. Only `outlier_only_p05` supports the wider-error formula.
- **N43 and N44** · Compare noise-aware training, including the nine methods and weighted hybrid, with deletion, label changes and downweighting. Check the first base representation, both general hybrids and restricted hybrids for finding neighbors. Separate whole methods from recombinations. Check departures from published methods and the corrected confident-learning results.
- **[Additional N44 requests](../tests/experiments/noise/n44_detect_and_clean.py)** · Verify the cutoff sweep on one specified fold, including applicable conditions on hERG blocking. Verify variant cleanups against selected standard results. Keep both put-backs on small molecules separate from formal criterion 4.
- **What helped (`tests/analysis/paper3/noise.py`)** · Compare the best treated and untreated scores across all models and representations on identical damaged labels. Separate gains outside censoring from gains under censoring alone. Report shuffled detector scores, shuffled cleanup results and the best of 20 repetitions retaining 90%. Compare measured labels as delivered with each of the three QM9 properties. Keep controls out of rankings.
- **N46** · Separate recorded and simulated clipping. Report constant lift, truncated-normal mean, censored EM, own lift and deleting clipped labels. Compare source and repeat corrections separately.
- **N47** · [The fourth fit](../tests/experiments/noise/n47_noise_measurements.py) at `faa85991` uses the same corrupted training labels and the original selected features. Check the [evidence](../tests/experiments/noise/measurement_scores.py) for the fold, molecule identities, model and labels, including when a hybrid disappears. Keep this fourth score separate from rankings of untreated models. Earlier files containing only three combinations remain incomplete. The Mac reader (`tests/analysis/paper3/noise.py`) and its tests are local changes. The four scores reached the report, CSV and workbook in the artificial examples. Synchronise the earlier Mac results register. Check [feature identities across folds](../PAPERS_LEDGER_QUESTIONS.md#24-what-should-count-as-the-same-feature-across-folds) before comparing stability with C24.
- **Local sources (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`)** · AbCoV has 141 measurements and 136 recorded sequence identities. Missing article and antigen prevent attribution to particular papers. hERG IC50 has 12,008 measurements for 9,802 recorded SMILES. Match repeats, spread and curator warnings. Report held-out counts beside gains. Compare hybrid and single representations separately for prediction, detection and treatment.

### Which samples stop a neural network from training?

**[The choice is open](../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training).** On QM9, 3,000 of the 3,995 examples used to decide when to stop shared a scaffold with a fitting example. Keeping groups together gave zero of 3,861 across the same five training folds. We have no comparison of the test errors.

**The outer test samples remain separate.** Some [neural networks](../src/kirby/models/dnn.py) split the training samples again to choose when to stop. If the model receives no groups, two molecules from one scaffold can appear on different sides of that split. The same applies to a group of related antibodies. The choice of when to stop can change. Its effect on scores is unmeasured.

The [registered models](../tests/experiments/decided_grid.json) include a DNN on 20 of the 30 tasks, including hERG Ki, Caco-2, QM9 and LogD. N43 also trains a separate network on all 30. Preserve the approved random folds on the two Adams tasks. The [Paper 2 meta-learner correction](paper2.md) does not fix the following fits.

| Where to check | Evidence required before using the scores |
|---|---|
| [N43](../tests/experiments/noise/n43_noise_aware_training.py) | Trace the ordinary network, separate DNN search, reweighting, removals, tuning, seed comparisons and combined predictions. In C-Mixup each synthetic sample has two parents. Its group treatment remains open. |
| [N44](../tests/experiments/noise/n44_detect_and_clean.py) and [N45](../tests/experiments/noise/n45_detector_grading.py) | Match the groups to each retained sample, including restored molecules and shuffled controls. Check the two fits in [two-learner selection](../tests/experiments/noise/n32_iterative_and_dual_selection.py). Their choices can change which samples are flagged. |
| [N46](../tests/experiments/noise/n46_structure_specific_fixes.py) | Check each training subset, censoring direction and repeated measurement. Keep the hERG IC50 SVM check separate. |
| [N47](../tests/experiments/noise/n47_noise_measurements.py) | Verify each of the four comparisons, model error, SIMEX, removal and label changes on the correct ordered groups. |

**What is ready locally.** At `726ac0f0` the shared prediction code can accept the training groups in sample order. It keeps them aligned when a cleanup removes molecules or puts them back. A group change prevents reuse of a prediction that used the earlier groups. [The local checks](../tests/test_paper3_training_groups.py) passed along with the existing noise checks, 123 in all. No experiment started passing groups as a result. The [first ARC installation](../PAPERS_ARC_NEXT.md) uses `b1e0d0b2`. It leaves the new option for a separate review.

**Still to do.** If Adelaide chooses to keep groups together, check the order after each transformation in N43 to N47, supply the groups, and include them in every saved comparison and restart check. An experiment can reuse a saved score before it reads the prediction files. An input with two parent molecules or fewer than two groups after cleanup still needs a rule.

**How to check a restart.** Save the training groups used in each affected fit, in order. Reuse requires matching evidence in [saved predictions](../tests/experiments/noise/noise_cache.py), [comparison records](../tests/experiments/noise/noise_identity.py), and [fold checks](../tests/experiments/papers/check_noise.py). A record of all groups in the dataset cannot prove which groups reached a fit. A split with fewer than two groups needs review. Keep earlier files, scores from unaffected fits and feature selections. Check vector feature selection separately before changing any main search.

### Checks before starting the noise experiments

- **Fixed model settings.** The [brief](../PAPER3_IMPLEMENTATION/09_brief_for_codex.md) rules out tuning. The [N43 writer](../tests/experiments/noise/n43_noise_aware_training.py) still compares tuning on the original training labels with tuning on damaged training labels. A local check reached both calls. Each can try 20 settings and the default with three inner folds. The December task list has 24 regression tasks and 133 planned N43 calculations in each of the two noise steps. Review this conflict and check the separate Gaussian process noise estimate. No setting was selected and neither comparison was removed.
- **Extra DNN searches.** [Check the actual available methods](searches.md#what-can-run-less-often) for tasks that need this separate search. A previous result alone cannot decide which searches are possible now.
- **Local verification.** The three-class HER2 and detector checks passed locally, including a restart, altered counts and missing sample identities. The four-combination N47 checks passed in 80 tests of the writer and related code. The 64 checks of the Mac report and saved comparisons overlap those tests. All are software checks. Match them to the first verified production files before relying on the reports.

## Activity cliffs

Check all seven ledger entries (`PAPER3_IMPLEMENTATION/23_AC_ledger_checks.md`) against the [local settings](../tests/experiments/cliffs/CLIFF_SETTINGS.json) and completion checklist (`PAPER3_IMPLEMENTATION/25_AC_completion.md`). Binary hERG uses the first five entries, including shared definitions. Build training pairs once per definition and fold. Exclude repeats of one molecule and include equality at the gap. Keep the seven representation choices. Compare fixed cutoffs with shares of pairs. Record achieved gaps and counts at twice the median absolute deviation and at 25%, 35% and 45% cliff shares.

The analysis plan (`PAPER3_IMPLEMENTATION/22_AC_results_analysis_plan.md`) and register (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`) specify matching and controls.

1. **Agreement** · Report Matthews correlation separately against three ECFP4 Tanimoto references and MoleculeACE.
2. **Overlap** · Compare Jaccard overlap of molecules and pairs separately at fixed representation and similarity setting. Identify differing numerical gaps and disagreements affecting cleanup.
3. **Error** · Verify `same_as_training` on ARC. Flag with measured held-out activity after prediction. Report counts and RMSE for flagged, remaining and all molecules from one fit. Use AUROC for binary hERG.
4. **Cleanup** · Compare untreated, ordinary cleanup, Cliff put-back and Random put-back. Count changes actually undone. Compare similarity hybrid, ECFP4 Tanimoto and best single representation for the same cleanup. Coefficients, detector and cleanup await review.
5. **Substitutions** · On all 13 continuous tasks compare signed-change MAE using all matches, cliff matches, gap alone and equal-count random matches. Report conflicts, absent recurrence, fallbacks, unchanged predictions and tied errors separately.
6. **Intervals** · On the same 13 tasks fix predictions and rotate calibration and evaluation. Compare coverage and actual widths using ordinary calibration, training-neighbor cliffs, proximity, count and activity variation. Count sparse-group fallbacks. [Paper 2 C08](../PAPERS_LEDGER_QUESTIONS.md#18-prediction-intervals-on-factor-xa-and-mpro) compares representations at 90% coverage separately.

Settings for 5 and 6 remain open. Compare common and task-specific definitions across applications on matched targets and splits. Check individual and joint omissions. Keep exploratory choices separate from independent evaluation.

**Earlier f42 (`PAPER3_IMPLEMENTATION/26_criterion_4_partial_results.md`)** · Three ARC timeouts left 288,735 measurements on fold 0 at level zero. None used hybrid-defined cliffs. Historical identities remain unverified. The new restart check used artificial inputs. Formal criterion 4 needs its own verification.

## Independent comparisons and final checks

- ChEMBL and MoleculeACE (`tests/analysis/paper3/benchmarks.py`) · For D2, Factor Xa and Mpro separate per-fold RMSE from matched-pair Matthews correlation. Check molecule overlap between training and test pairs. The [implementation record](../PAPER3_IMPLEMENTATION/07_progress.md) lacked Dablander and Cuccarese prediction files. Their present availability is unverified.
- For [MoleculeACE](../tests/experiments/opig_moleculeace_cliff_check.py) verify each target’s five training folds against supplied flags. The 0.90 any-of-three rule alone cannot establish the [historical cutoff claim](../PAPER_3_OUTLINE.md#open-questions). The build, hybrid agreement, molecule model and pair classifier have separate isolated checks. [Pair labels and SVM limits](../PAPERS_LEDGER_QUESTIONS.md#moleculeace-pair-classifier) remain separate.
- Check the [worker](../tests/experiments/papers/worker.py), [saved results](../tests/experiments/papers/paper3_results.py) and restart on real inputs with final settings. Follow the ARC handoff (`PAPER3_IMPLEMENTATION/24_paper_3_analysis_handoff.md`). Compare `paper-results 3 --verify` with the report (`tests/analysis/paper3_report.py`), including missing, failed and undefined results. Check one example per question against its measurements. Record timings, sources, folds, settings, output and caption. Base the ordered guidance for a new dataset on verified comparisons and state where selection and evaluation shared molecules.
