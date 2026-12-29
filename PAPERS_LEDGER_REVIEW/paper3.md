# Paper 3 · Which results can the ledger supply?

**29 December 2026.** The last confirmed ARC plan still lacked 40 calculations across three activity cliff comparisons. The [ledger report](../PAPERS_TONIGHT.md#arc-progress) confirms search results shared by Papers 2 and 3. No production Paper 3 experiment result has been verified here. The Mac code includes the fourth comparison of [selection and training labels](../PAPER_3_OUTLINE.md). Its held-out scores on ARC remain unverified.

The results register (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`) links the original 11 questions to their measurements, checks and captions. It now adds HER2 performance by mutation count. The [implementation record](../PAPER3_IMPLEMENTATION/07_progress.md) separates local checks from server work.

## Coefficient review before production

**29 December · all Paper 3 experiments are on hold.** Adelaide identified the [Cliff settings review](codex://threads/01a284de-7051-7123-b6fc-e92c4ce7bcea) of the similarity and distance coefficients used throughout the calculations as a blocker. This includes S01, the independent MoleculeACE comparison and the later noise experiments. Preserve private results and existing jobs.

1. Obtain the reviewed list, the version of each calculation and any changes. Match coefficient names, distance or similarity direction, parameters and handling of undefined values from feature calculation to analysis. Check shared distances used by Paper 2 C04 too.
2. Identify the saved results affected by any change. Check the same inputs and splits before reusing a result. Keep unaffected results and make any proposed rerun explicit.
3. Check the worker revision, the 40 absent calculations (14 coefficient overlap, 13 substitution effects and 13 prediction intervals), required inputs and the open [decisions](../PAPERS_LEDGER_QUESTIONS.md). Verify each experiment’s first saved result. Keep the first 124 noise calculations separate from the following 800.

The review must finish before Paper 3 opens. The ledger still needs the installed worker, matching inputs, any missing comparisons and the approved settings.

**Outline check on 29 December.** The proposed comparison in the [Mac outline](../PAPER_3_OUTLINE.md) follows one representation and coefficient through neighbor prediction, detection and cleanup. Check whether the same examples and settings are available. Return to Cliff put-back where possible. Compare with another coefficient on the same representation, then with the best available pairing when excluding the coefficient. Distinguish a choice made after seeing the scores from one tested on new molecules.

The possible appendix maps the objectives across four uses. The Cliff settings review in `PAPER3_IMPLEMENTATION/33_coefficient_applications.md` on the Mac covers similarity and kNN hybrid searches, noise detection and mitigation, and activity cliff definitions. The proposed comparison and appendix have no approval for new calculations. Check for missing evidence before proposing any additional fits.

### Only on the Mac

On 27 December the following files were still untracked on the Mac at `603e9315`. Installing that revision alone leaves them out. Their presence on ARC is unverified.

- **Analysis** · Paper 3 analysis (`tests/analysis/paper3`), the five `tests/analysis/paper3_*.py` scripts, the results register, AC documents, handoff and example workbooks.
- **Activity cliffs** · Coefficient overlap (`tests/experiments/cliffs/coefficient_overlap.py`), substitutions (`tests/experiments/cliffs/substitution_effects.py`), intervals (`tests/experiments/cliffs/prediction_intervals.py`), the support check (`tests/experiments/cliffs/check_substitution_support.py`), f42 calculation (`tests/experiments/framework/f42_cleanup.py`) and job script (`tests/experiments/framework/f42_job.sh`).

The related tests are also untracked. The local plan, ledger, cliff settings, calculations and checks for saved scores have further uncommitted changes. Verify these together before relying on the expanded plan.

## What ARC has confirmed

- **[December run](../PAPERS_TONIGHT.md#arc-progress)** · By 15:56 UTC on 29 December 62 of 195 original Pruned folds had passed verification across both papers. All five CDR flexibility H3 folds and all five hERG Ki folds count once. [All 16 antibody checks](antibodies.md) matched the exhausted attempts, including AbAgym Ang2 fold 4. The retries remain closed. All three QM9 properties and hERG blocking passed the [representation file checks](../PAPERS_TONIGHT.md#qm9-and-herg-blocking). Verify the order and values during fitting. Adams binding advanced to fold 0. The other three FLAb builds remain.
- **[Separate checks](../PAPERS_TONIGHT.md#current-arc-checks)** · The private hERG Ki S01 calculation took 123.4 seconds. S01 and C04 used matching inputs on all five original Pruned folds. After the first 600 seconds, MoleculeACE had saved all five training folds on 11 targets. The [continuation](#resuming-the-independent-moleculeace-comparison) took 475.0 seconds. All 30 targets passed verification. The production experiments remain closed.
- **[Local plan](../tests/experiments/papers/plan.py)** · 22 experiments cover 180 similarity calculations, 800 standard noise calculations on fold 0, 96 activity cliff calculations and four comparisons across tasks. That makes 1,080, followed by 800 covering folds 1–4. Additional N44 requests change the counts.
- **Compare with ARC (`PAPER3_IMPLEMENTATION/24_paper_3_analysis_handoff.md`)** · The 28 December preview confirmed 1,040 initial calculations. The saved plan lacks 14 coefficient comparisons, 13 substitution comparisons and 13 interval comparisons. Compare task, experiment and fold in the saved plan, `extend --all --dry-run` and `paper3-start`. Check [settings and task overrides](../tests/experiments/papers/paper3_settings.py) against the [open choices](../PAPERS_LEDGER_BLOCKERS.md#paper-3-decisions-and-evidence).

## What could force new fits?

The [Paper 3 chat](codex://threads/01a2aebc-1397-7680-ad04-b1297dd1a60b) compared the calculation code with the outline and Mac analysis code on 25 December. Check these points before opening the affected work.

| Comparison | Problem identified | Evidence and next action |
|---|---|---|
| N47 · separating label damage from feature selection | The original three comparisons could not isolate damage to the labels used in fitting. | [The new fit](../tests/experiments/noise/n47_noise_measurements.py) reuses the original features with damaged training labels. Verify all four combinations on the same held-out molecules. No new hybrid search is needed. |
| Both HER2 tasks · performance by mutation count | The earlier five experiments could finish with only the overall score. | [Check each score by number of mutations](#her2-by-mutation-count) on the first real result from each experiment. Preserve the reason for an undefined score. |
| N43 · model settings | Two comparisons call the tuner directly, even with tuning disabled. | The [preview](../tests/experiments/papers/paper_start.py) identifies the affected tasks. Resolve the conflict with fixed settings before opening N43. The warning leaves eligibility unchanged. |
| N43 to N45 · three-class HER2 | A two-class label flip has no definition for three classes. | The [ledger](../tests/experiments/papers/plan.py) keeps all six calculations visible and holds them without spending attempts. The other HER2 calculations stay independent. Confirm the treatment of this undefined case before reporting. |
| N45 · detector results | Earlier files could omit the molecules a method flagged. | The [writer](../tests/experiments/noise/n45_detector_grading.py) and [checks](../tests/experiments/papers/check_noise.py) now retain each affected detector result and check the counts, precision, recall and chance. Check a restart and a real result on ARC. |
| N44 and N46 · completeness | [Local restarts](#missing-fits-and-scores) recovered one missing fit in each of four comparisons. | Check the actual choices of methods, settings and controls against the first ARC results. |
| S05 · which model selected the hybrid | The summary omitted the scores from choosing settings on other folds. It combined the models that selected features. | The [revised report](../tests/analysis/paper3/similarity.py) keeps the three readings separate. Inspect the option counts on the first ARC result. |
| S10 · changing feature weights | Screening separately for each weighting can leave different settings on each side. | The Mac check now rejects a changed exponent, scaling or feature selection model. The report marks unmatched settings. Check a complete result on ARC. |
| HER2 similarity hybrid | The reason for excluding the binary search uses the earlier folds. All 25 local inner validation folds now have both classes and at least 399 sequence groups. | Check the representation scores on the production folds. Keep the exclusion unchanged pending review. |

## What Paper 2 supplies

The papers share 14 small-molecule and 16 antibody tasks, covering 150 original pruned folds. Check matching molecules and folds, including random splits for both Adams scans and 80% CDRH3 grouping for both trastuzumab–HER2 tasks.

- [C02](../tests/experiments/complexity/c02_complexity_grid.py) provides the reference group sizes and scores by mutation count. Match each Paper 3 fold to the same task, ordered test samples and counts. The binary and three-class tasks use different samples.
- [Only S01 and the independent MoleculeACE comparison](../tests/experiments/papers/paper3_inputs.py) can precede the main searches. Check the task representations for S01 and the 30 private CSV files for MoleculeACE.
- [Trace each hybrid](../PAPERS_TONIGHT.md#which-searches-do-the-experiments-need) to the five clean pruned folds, model, budget, search and augmentation setting. Use the best Pruned hybrid for the original experiment and verify [Reduced searches](../PAPER3_IMPLEMENTATION/clean_cutoffs.md) for experiments that need a new search. Full measures the cost and score difference in Paper 2. Separate hERG IC50 individual measurements from molecule means. Refer to Paper 2 for search costs and accuracy.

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

- **S01** · For each task, report the highest mean held-out Spearman correlation between distance and absolute label difference, with ties and spread across folds. Group by domain. Keep the representation names in the supporting results only. The [earlier difference on hERG Ki](#which-distance-results-can-be-compared) is explained. No hybrid search is required.
- **S02** · Select the single representation by training correlation for each distance and weighting. Match held-out pairs, plain with plain and weighted with weighted. Report both widths and changes across hybrid budgets.
- **[S05](../tests/experiments/similarity/s05_knn_prediction.py)** · Compare Manhattan distance with five neighbors and inverse rank against settings chosen on other folds. Show option counts, eligible binary and count distances, domain and five separate binding free energy scores. The extra comparison using training labels or equal option counts remains open.
  - **27 December · local check.** `neighbor_summary` now shows the fixed setting, selection using the other folds and the extra selection rule separately. The first two are the comparisons requested in the outline. For the comparison using other folds, kNN chooses between unweighted single representations. Both weighting choices are available to the hybrid. Each option needs a score on this fold and at least one other.
  - `neighbor_selection_summary` gives the same paired scores by the model that selected the hybrid features. kNN makes the predictions throughout. Each model contributes only where its hybrid was chosen. The similarity search has no prediction model. Avoid comparing the model means as if every model saw the same held-out samples.
  - In a [five-fold artificial example](../tests/test_paper3_report_neighbors.py) the DNN selected the features on three folds and the SVM on two. Choosing from three hybrid options and one single option gave RMSE 0.516 and 0.464 respectively. The fixed hybrid RMSE stayed 0.472 and the training-based hybrid RMSE stayed 0.454. These are checks on the report. None measures performance on the real dataset. The 75 local checks included missing scores, changed options, models and counts. No new fits are needed to read these values from a complete result.
- **S08** · Compare each model’s best prediction budget with the kNN hybrid’s best distance budget. Verify common budgets, direction, gap and every tie.
- **S10** · Match features with and without importance weighting for kNN, support vector regression and models using four neighbor features. Record exponent and scaling. Count Gaussian process fits at a bound separately and omit their scores. The [q-RASAR reference](../refs.bib) exists.
  - On 27 December the [Mac test](../tests/test_papers_similarity_training.py) kept the same requested settings but changed the recorded exponent, rescaling or model that selected the features. The earlier check accepted all three changes. The [revised check](../tests/experiments/papers/similarity_scores.py) accepted the original and rejected each change separately.
  - The [report](../tests/analysis/paper3/similarity.py) kept 855 paired scores, 171 summaries and 270 comparisons with added neighbor features in the five-fold artificial example. Each shows the saved exponent and rescaling. A setting selected under only one weighting has a reason beside the available score and no gain. A repeat of the same weighting for the same setting fails verification. The paper settings remain open.
- **S09** · Run last. Reproduce each hybrid minus single difference from S02, S05 and S08. Keep S10 separate.

### Can the distances run faster?

**29 December · Mac only.** For fingerprints with every feature exactly zero or one, counting differing bits gives Manhattan distance. Its square gives Minkowski distance at `p=0.5`. Counting shared ones gives the dot product for cosine. The [distance calculation](../tests/experiments/noise/similarity_space.py) checks the values after scaling and weighting. [S01](../tests/experiments/similarity/s01_similarity_baseline.py) packs the bits for just the pairs it needs. Other inputs keep their previous calculations.

**One ECFP4 example on hERG Ki, fold 0.** The 1,129 training and 283 held-out molecules had 2,048 features each. The same five distances, three neighbor counts and two weighting choices gave exactly the same 60 RMSEs, neighbor lists and distances across the two prediction checks. The three S01 distance vectors and correlations matched too.

| Calculation | Earlier Mac time | Revised Mac time |
|---|---:|---:|
| Nearest training molecules for 283 held-out molecules | 5.65 s | 0.25 s |
| Nearest other training molecules for 1,129 training molecules | 22.27 s | 0.58 s |
| Three distances for 39,903 held-out pairs | 2.90 s | 0.13 s |

Times cover one run of each calculation, excluding preparation and hybrid searches. ARC and whole-experiment timings are unknown. Across all five hERG Ki folds, all 45 S01 correlations, undefined distance counts and both summaries of 200 label shuffles agreed exactly with earlier Mac results for Avalon, ECFP4 and atom pair. The [sampling check](results.md#which-files-do-the-first-experiments-need) separates the pairs used from all possible pairs.

**Which hybrids can S05 compare?** The optional comparison with equal numbers of settings requires two named hybrids. The search cannot supply a similarity hybrid on the two Adams tasks, the four Ginkgo tasks, the two HER2 tasks or combined binding free energy. Of 476 possible requests across 30 tasks, [the check](../tests/experiments/papers/similarity_settings.py) now catches all 45 that would need one of those missing hybrids. The 431 other requests still need matching scores and equal option counts. The other possible rule, selecting settings on training samples, passed the name check on all 30 tasks. The choice remains open. No S05 settings were saved.

### Which distance results can be compared?

**29 December · before starting a fit.** The Mac check found that C01, C04 and S01 could accept a changed set of held-out samples while a Pruned search had saved its inputs but had yet to choose a hybrid. The [input check](../tests/experiments/papers/training_views.py) now compares published records before fitting and on readback. These experiments can still start before a search. For tasks with molecule means in the searches and individual measurements in the experiments the samples differ by design.

On an artificial unfinished search all three experiments accepted the matching record and refused a change to the held-out samples on fold 2. The [tests](../tests/test_papers_direct_inputs.py) also cover changes to fixed features and augmented searches. The private Mac copy passed 204 tests. These changes still need checking on ARC. The earlier hERG Ki results already matched the five completed ARC folds.

**29 December · hERG Ki on ARC.** The [30 held-out Spearman correlations](results.md#herg-ki-distances-on-arc) came from the private S01 check in job `14430600`. S01 took 123.4 seconds. C04 and S01 matched all five original Pruned folds on ARC. No production result changed.

All 30 printed means differ from the Mac. For example, the ECFP4 Manhattan mean was 0.0778006 on ARC and 0.0719 on the Mac. The [ARC report](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) in `worker_check_MJ5v4XBw/examples.log` matched the Mac labels and scaffold groups. The records for the training and held-out samples differed on every fold. The records include sample order. Both runs counted 198,669 pairs. The count alone cannot confirm the same pairs.

The records for ECFP4, Avalon and atom pair matched. The records for ChemBERT, GROVER, MHG-GNN, Mordred, PDV and SMI-TED differed. The graph kernel records differed on all five training folds. A changed record alone does not measure how much a representation changed. Keep the ARC and Mac scores separate. A [Mac check of how scaffolds of equal size are ordered](results.md#how-much-did-the-order-of-the-scaffolds-change) reproduced 23 of the 30 printed ARC means. The exact ARC fold records and the cause of the seven remaining differences still need checking.

**Checking all five hERG Ki folds on the Mac.** `realsplit67a.log` checked 1,412 molecules and 769 scaffolds. The three experiments matched the input records before a search, after the first record and after all five records. S01 also matched the graph kernel features learned on each training fold, with 280, 270, 261, 285 and 271 features respectively. Exchanging one training molecule with one held-out molecule in a private copy stopped all three experiments. The check took 16.69 seconds and fitted no prediction model.

**Does the order of samples explain the difference?** I recalculated the 45 individual fold scores for the three matching representations on the Mac. The five folds used every molecule once for testing. Each scaffold stayed together. Reversing the order of the training and held-out samples within every fold changed none of the 45 scores. This check does not establish which samples each ARC fold contained.

Mean held-out Spearman over the five folds, from the ARC report and the Mac check `independent66a.log`. Manhattan and Minkowski with exponent 0.5 agreed to the precision shown on these three representations.

| Representation | Manhattan on ARC | Manhattan on Mac | Cosine on ARC | Cosine on Mac |
|---|---:|---:|---:|---:|
| ECFP4 | 0.0778006 | 0.0718558 | 0.0747540 | 0.0655055 |
| Atom pair | 0.0864272 | 0.0796961 | 0.0603204 | 0.0505260 |
| Avalon | 0.0633166 | 0.0486081 | 0.0398952 | 0.0299360 |

**Comparison with October.** Eight representations matched the October means for all three distances at the precision printed by ARC. The six differences involved the graph kernel and PDV. The October file and the Mac check agree on the label and group records and the sizes of all five folds. The October file lacks the individual split indices. The Mac check reproduced the current fold assignments and all nine fixed representation records. Matching fold sizes alone cannot establish which molecules were held out.

The local checks used `matchArc59b.log`, `cross59a.log` and `order59a.log` under `ledger_checks_20261224_1324/master26.teNTdglP` on Seagate. The Mac used NumPy 1.26.4 and scikit-learn 1.6.1. No result, fold assignment or model changed.

**The thesis considered 17 tasks.** On 28 December the five fold scores in each [Chapter 6](../THESIS_OUTLINE.md) result reproduced its mean and standard deviation. The highest mean Spearman correlation on each task ranged from 0.0155 to 0.3885, with median 0.1351. Six were below 0.10. At least one representation and distance gave a mean at or below zero on **seven of the eleven antibody tasks**. All five small-molecule tasks and the reaction task had positive means for every comparison. The October copy also contains ADME MDR1, outside the 17 tasks in that chapter. Its inclusion brings the number with a nonpositive mean to eight. The [current plan](../tests/experiments/papers/plan.py) has 30 Paper 3 tasks.

**The September hERG Ki comparison used all the labels.** The saved S01 calculation used 50,000 of the 996,166 possible pairs of 1,412 molecules. All seven unweighted Manhattan correlations match the September S02 file exactly, with the same label and scaffold records. On the same ECFP4 features, Spearman was 0.0491 without weighting and 0.3364 with LightGBM gain. The [September table](../SIMILARITY_AUTORESEARCH_STATUS.md) gives 0.2693 for the weighted hybrid and −0.0671 for the hybrid minus the weighted single representation. The code around that run (`3a2c176f` and `e80c8697`) estimates the single representation’s importance from all labels before measuring correlation on the same dataset. Neither file establishes the gain on unseen molecules.

**The October hERG Ki result used held-out pairs.** Unweighted ECFP4 gave mean Spearman 0.0778 over five folds with Manhattan distance. Comparing that mean with 0.3364 changes both the weighting and the evaluation. The Paper 3 test of weighting is S02, using the same held-out pairs in both measurements. S01 measures unweighted distances only.

**The current Mac check used the ten registered representations.** For hERG Ki, S01 used all 198,669 pairs within the five held-out folds. No test molecule shared a scaffold with the training molecules. The highest mean across the 30 comparisons was 0.1076 with standard deviation 0.0535. Independently calculating Manhattan distance and Spearman for ECFP4 reproduced every fold after limiting held-out values to the training range. The mean was 0.0719. The October and current records agree on the label and grouping checks and the ten names. They do not establish that the saved features are identical. Verify each ARC result independently.

After the local time limit, S01 reused 44 saved measurements and calculated the remaining six. The [result check](../tests/experiments/papers/similarity_scores.py) accepted all five training-dependent feature counts and rejected eight damaged copies. The [tests](../tests/test_papers_paper3_inputs.py) cover pair counts, scaling, fixed feature widths and label shuffles. The proposed worker still needs to read the ARC result independently.

The September files are `tests/results_local_sim/s01_similarity_baseline/herg_ki.json` and `/Volumes/seagate/kirby_s02_sweep/lightgbm_gain/s02_hybrid_similarity/herg_ki.json`. The October files are in `/Volumes/seagate/kirby_results_2026-10-10b/similarity/s01_similarity_baseline`. The [experiment tables](../PAPER_EXPERIMENT_TABLES.md#s01-what-it-scores-and-what-to-settle-before-it-runs-again) preserve the original question.

### Can the summary reproduce each score?

**27 December · which metric applies?** The [ledger check](../tests/experiments/papers/similarity_scores.py) now checks the prediction metric and whether higher scores are better. For S02 it also checks Spearman correlation for the distance comparison. All 30 task definitions agreed with the registered metrics in `allMetrics27a.log`. Thirteen use RMSE, eleven Spearman correlation, five AUROC and one weighted F1. Across S02, S05, S08 and S10 the check rejected 240 deliberate changes of metric or direction. These were checks on settings, with no model fitting.

**S08 and S09.** A LogD example exposed nine ways a changed result could pass the ledger check. S08 accepted two repeated ranks and a changed score for one budget. S09 accepted a changed fold difference or mean, a missing or repeated comparison, conflicting inputs and an extra task. The [revised check](../tests/experiments/papers/paper3_results.py) rejected all nine. It also accepted five hERG Ki folds with artificial inputs. The check uses the saved S02, S05 and S08 files and fits no models.

**Checking added features.** In `s09audit27c.log` the artificial LogD search favoured capped at 10 features and uncapped at 25. The ledger and [analysis](../tests/analysis/paper3/similarity.py) agreed on 102 S02, 216 S05 and 104 S08 comparisons. On this one fold, three ledger checks took 0.258, 0.175 and 0.175 seconds. Reading the 422 comparisons took 0.183 seconds. This says nothing about performance on LogD. The first version of the example rewrote keys in sorted order, changing S05 candidate order. Verification stopped as expected. The later examples used the order saved by the worker.

**Can a saved hybrid exceed the cap?** I changed a saved count from 10 to 11 in a copy of each of S02, S05, S08 and S10. The old check accepted all four changes. The test used artificial LogD data. The [revised check](../tests/test_papers_similarity_resume.py) rejected each change. It also rejected an excess when the sum still matched the recorded total. A capped example with ten original features and no added features passed. An uncapped example with ten original features and two donor features passed. Eleven original features and one donor feature failed at the same budget.

For searches with augmentation the worker records the number of features selected from each representation and donor. The ledger matches these counts to the available features on the training fold. S10 can test the same blueprint at other budgets. The check uses the budget being tested.

**Reopening the results.** The later test in `s09audit27d.log` read the files after clearing the worker settings. The same 422 comparisons passed. The example checked 18 common fields. Its artificial inputs omitted the sample and group counts. On ARC check the actual numbers, training samples and first hybrid that uses donor features.

**Local tests.** All 201 checks in `groupCheckSimY.log` passed. An earlier check of the warnings found 462 reports of one class for AUROC, 18 Gaussian process fitting warnings and one constant input for Spearman correlation. See `groupCheckWarningSim.json`. The checks covered missing and undefined scores separately.

### Which hybrid captures similarity?

**28 December · Mac check only.** The ledger supplied the Reduced settings for hERG Ki, Caco-2, QM9 gap and LogD. The [comparison](../tests/experiments/cliffs/hybrid_metric_scores.py) still tried only the original hybrid. The local worker now reads the same ten general representations as the Pruned search on each task and the extra features from five, five, four and three donor representations respectively. When requested, the prediction and kNN searches compare original, capped and uncapped. Keep the binary and binary plus count searches restricted.

**Did the right features reach the comparison?** On 64 artificial training samples, the uncapped SVM hybrid selected 15 features but was rebuilt with 11. The capped kNN hybrid kept ten but changed which ten. Reusing the representation scores from the same training fold restored all 15 SVM features by name and index. Both winners included five added features. These runs used a ten-feature budget and one test setting per model and method. They cannot tell us which method wins on a real task.

| Inner RMSE on artificial data, lower is better | Original | Capped | Uncapped |
|---|---:|---:|---:|
| SVM | 1.02869 | 0.44185 | 0.42374 |
| DNN | 1.02525 | 0.34260 | 0.34512 |
| kNN | 1.00367 | 0.54290 | 0.60501 |

**Before release.** [Check](../tests/experiments/papers/metric_source.py) which methods competed and which one won in the saved scores and in cleanup recovery. The [worker checks](../tests/test_papers_metric_steps.py) cover all four tasks, donor data from the training fold only and restricted inputs. The [rebuild check](../tests/test_papers_metric_candidates.py) catches a changed feature even at the same width. The coefficient choices, the comparison on ARC and the later recovery check remain open.

Use the [five named hybrids](../tests/experiments/papers/metric_source.py) on training molecules from hERG Ki, Caco-2, QM9 gap and LogD. The general search considers seven budgets up to 1,000 features here. The kNN search stops at 500. Check actual features, eligible cliff coefficients and fold counts. Keep single representations separate.

- Evaluation (`tests/analysis/paper3/hybrids.py`) covers nearest-neighbor prediction, MODI, share of violating pairs and BEDROC. Compare their rankings, what each distinguishes and which track other results.
- Diagnostics (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`) cover ECFP4 agreement, cliff AUROC and score recovered after damage, ordinary cleanup and Cliff put-back. Never rank on diagnostics. Match Gaussian noise and outliers at level 1 to the original injection. Verify standard N44, detector, cleanup, folds, repetitions and recovery inner folds.

## Finding and handling noise

### Did the prediction use the features the search selected?

**29 December · When can a search resume?** On 64 artificial training samples, I replaced the training features and kept their names and counts. The original, capped and uncapped searches all returned the old scores. The [search now checks the training features](../tests/experiments/noise/noise_views.py), including the features offered for augmentation. Each search then matched a fresh fit. Changing only the 16 held-out samples’ features kept the training search intact.

A saved prediction depends on the held-out features too. I varied nine inputs, including the training features, held-out features, sample order and which samples each fold held out. The old checks caught 6 of 36 changes across the input record, summary, saved scores and ledger. The [revised checks](../tests/experiments/noise/noise_identity.py) caught all 36 and left the original results intact. These Mac tests used artificial data. The fixes are separate from the worker checked for the first three experiments.

**Repeat measurements on hERG IC50.** The Mac check read 12,008 measurements on 9,802 molecules, of which 1,218 had repeats. It found 301 ChEMBL flags on 215 molecules. N43, N44, N45 and N47 agreed on all five outer folds. Each kept measurements of a molecule and molecules with the same scaffold together. N46 used the mean label for each molecule and held out whole scaffolds too. Its training folds contained 7,841 or 7,842 molecules. The DNN and SVM met the sample limits in all five experiments on every fold.

The check read eight saved representations in the registered order. Mordred, GROVER and the five views for augmentation were unavailable in this Mac cache. For the graph kernel, all 176 features in the saved file matched a fresh build on the complete dataset. For prediction, the [worker learns the feature list on the training samples](../tests/experiments/papers/training_views.py). I checked this separately on both forms of hERG IC50, across ten outer and 50 inner splits. Outer fold 3 on the individual measurements still had 176 features, but four had been replaced. No models were fitted. The [ARC check](../PAPERS_TONIGHT.md#paper-3-similarity-and-noise) still needs the full set of representations.

**Before the later folds start.** Previously the [worker](../tests/experiments/papers/worker.py) could miss a different split for N46 when only the fold assignments for the molecule means changed. All 31 hERG IC50 requests for folds 1 to 4 now carry the identity of the inputs from fold 0. The exploratory test changed just the split for the molecule means. The new check caught it before fitting. The ledger also compares the saved results against the same record.

**Keeping ChEMBL flags with the right measurements.** The original labels and measurements agreed. Seven flagged measurements had exactly the same label as an unflagged measurement on a different molecule. Of 206 such pairs, I exchanged one in memory. Checking only the labels let the exchange pass. [N45 now checks](../tests/experiments/noise/n22_curator_flag.py) the molecules, repeats, documents and assays before grading. The swap failed and all 301 original flags passed.

**Resuming N45.** On artificial data, changing a detector score, name or model could pass unnoticed while the number of scores stayed the same. After the repair the [worker](../tests/experiments/noise/n45_detector_grading.py) reused the unchanged fold without a fit. Each change caused it to repeat that fold and recover the original grades. The [reader](../tests/experiments/noise/detector_grades.py) also refused all five edits to a completed result, including a changed average precision and a missing model input. These checks verify that the saved grades are unchanged. They do not measure performance on hERG IC50.

**On the Mac, 28 December.** The shared prediction code was dividing the feature budget a second time. On the [artificial example above](#which-hybrid-captures-similarity), the SVM lost four of its 15 selected features. Its other hybrid still had ten features, but the identities changed. The [new check](../tests/experiments/noise/noise_cache.py) compares each feature by its representation and index. It reuses the representation scores only for the training samples, labels, groups and representation values that produced them. A different set of labels needs its own search. A transferred blueprint cannot supply the training fold’s representation scores.

**With the repair.** Across 64 artificial training samples and 16 held out, all seven distinct prediction choices retained their exact features. With the original labels, SVM chose uncapped then capped and the DNN chose capped then uncapped. After permuting the training labels, SVM chose uncapped then original. The DNN chose capped. Its two alternatives selected identical features, so it had no second hybrid. The kNN hybrid and the similarity hybrid were each identical for SVM and DNN on training and held-out samples. Across both label sets, 30 requests needed 11 builds and reused 19 saved builds. These checks used one setting per method to expose mismatches. They do not measure the effect on test error.

**A different feature at the same budget.** A prediction built from a saved selection can have the correct width even when a different feature takes the place of one selected in training. The [similarity experiments](../tests/experiments/similarity/similarity_helpers.py) now check the indices when rebuilding a recorded selection at its original budget. At the same budget an exchanged feature failed the local test. A change from ten to 25 features in the S10 check allowed a fresh selection. [The same check in Paper 2](paper2.md#does-c02-use-the-selected-features) covered all three ways of building a hybrid.

**The separate DNN in N43.** The standard search divides the feature budget using the representation scores from the specified internal evaluator. The [separate DNN search](../tests/experiments/noise/n09_lnl_survey.py) used the DNN scores even when LightGBM ranked the representations. In a check with artificial binary labels this changed one of the four feature sets built for comparison. The second selected hybrid used ten features either way. Comparing widths alone missed the change.

The repaired DNN search reproduced all four feature sets from the requested evaluator. The prediction fits reused the two selected builds and the weighted copy reused the first. Changing one training label prevented reuse. The DNN now supplies both class probabilities from one prediction for AUROC. The binary check ran all eight feature budgets with one retained combination of the other settings, under the hERG blocking registration. The best inner AUROC was 0.47190 for original, 0.45540 for capped and 0.45540 for uncapped both before and after the change to feature selection. These artificial labels cannot establish the best hybrid for hERG.

The regression check used the hERG Ki registration on 64 artificial training samples and 16 held out. The DNN selected capped with ten features and uncapped with 15. After permuting the training labels, the uncapped hybrid ranked first and all three methods selected the same ten features. All five feature comparisons agreed with the requested evaluator. No held-out performance claim follows from the checks.

**Coverage.** All 96 planned cliff calculations on 14 tasks now receive their task's requested methods on the Mac. Some read earlier results. This count does not mean 96 new searches. The comparisons restricted to specific feature types still use only those features. The [technical checks](../tests/test_papers_prediction_features.py) include a changed donor feature with no change in width, repeated use of the same training fold, and changing only held-out labels. The revised worker and the saved files still need their ARC check.

**Which labels choose the hybrid?** When training labels change, both the DNN search and the search across models use the changed labels for fitting and validation. Keep the original test answers. The [hERG Ki check](searches.md#what-happens-when-paper-3-changes-training-labels) verified both requests and repeated 40 SVM fits locally. Comparisons that deliberately keep the hybrid fixed still do so. Check augmentation separately before starting the affected searches on ARC.

**Which hybrids can win?** Adelaide confirmed on 26 December that the original, capped and uncapped hybrids all compete where donor features are available. The [local check](searches.md#what-happens-when-paper-3-changes-training-labels) followed an uncapped winner through to the prediction inputs. For the first ARC comparison, check the features that reached the prediction and whether an interrupted fit used the same labels, training samples and augmentation choices.

Check the [grid](../PAPER_3_NOISE_EXPERIMENTS.md) against [saved files](../tests/experiments/papers/check_noise.py). N43–N45 cover 30 tasks. N46–N47 cover the 24 regression tasks. Verify six noise conditions, seven flip rules, levels by size, the QM9 exception and shared level zero results. Check three repetitions per nonzero level and one under censoring. Check grouped flips on ARC. Antibodies lack scaffolds for grouped conditions.

**Which training samples determined the features?** The graph features for hERG Ki and Caco-2 must be chosen again on the training molecules for each fold. These tasks account for 62 of the 124 calculations in the first review. Across the 800 standard fold 0 calculations, 300 use graph features and 148 use ESM-2 features selected by entropy. The remaining 352 use neither.

**Mac checks, 28 December.** The saved scores identified the rule for choosing features. The ledger lost the rule at completion. On artificial hERG Ki scores the ledger reported fold 0 ready in three incorrect cases. The rule was missing, the recorded rule differed or the running code needed a different rule. The [worker and ledger](../tests/experiments/papers/ledger.py), [audit](../tests/experiments/papers/audit.py) and [review](../tests/experiments/papers/review_fold0.py) now check the same record. The unchanged example retained all four scores and allowed the later folds. The three changes stopped the review and the later folds.

The [interactive check](../tests/slurm_scripts/see_every_kind.py) also accepted a replacement noise file and a difference between the training features for C04 and S01. Both examples now fail the same check as the audit. ARC verification remains open. No production noise scores have been supplied.

### Can the fold 0 review miss a gain?

**Mac, 29 December.** The [review](../tests/experiments/papers/review_fold0.py) already showed whether a setting helped in that comparison. When two methods gave identical scores, the recommendation to review one for removal could miss a gain under a different condition. It now shows one measured example, if available, for that exact experiment, method, method setting and neighbor setting. Look for `gain_example_in_review`. The example names the task, condition, level, repetition, model, input and both scores. Each comparison keeps its own scores. Only Adelaide decides what to remove.

On artificial data, the gain came on the last task. All 372 matching comparisons showed it, including 371 reported earlier in the file. The other 1,116 suggestions for review had no such example. A separate test with a level written as `1` and `1.0` now uses the same untreated reference. It previously reported a gain of 0.5 instead of a loss of 0.5. The standard calculations inspected on the Mac already wrote decimal levels.

Previously, a score could change during the last comparison and the review would still print two recommendations. Now a change to the scores, the completed entry, the checkpoint, the Reduced settings or the switch to a crash check stops the report before it prints. An update from an unrelated job leaves both entries available. These checks used artificial results. No ARC noise results were reviewed.

Use the [fold 0 review](../tests/experiments/papers/review_fold0.py) with `--representative-only` for exactly 124 standard calculations on the four representative tasks. The option passed local checks at `6bac642c`. Installation on ARC is unconfirmed. The default report can also include other completed tasks. The 24 standard N44 calculations have a separate check. Report any gain and refit spread alongside weak or similar methods. The review changes no settings. The [ledger](../tests/experiments/papers/ledger.py) checks later folds against fold 0, including reduced searches, hybrid roles and score files.

- **[N45 first](../tests/experiments/noise/n45_detector_grading.py)** · Show flags of known content at requested and achieved precision from 0% to 100% in quarters. Report the first gain for each cleanup. Compare AUROC, average precision and precision at k with chance. Separate ranking from flag precision and recall. Check residuals and kNN Shapley under clipping. Only `outlier_only_p05` supports the wider-error formula.
- **N43 and N44** · Compare noise-aware training, including the nine methods and weighted hybrid, with deletion, label changes and downweighting. Check the first base representation, both general hybrids and restricted hybrids for finding neighbors. Separate whole methods from recombinations. Check departures from published methods and the corrected confident-learning results.
- **[Additional N44 requests](../tests/experiments/noise/n44_detect_and_clean.py)** · Verify the cutoff sweep on one specified fold, including applicable conditions on hERG blocking. Verify variant cleanups against selected standard results. Keep both put-backs on small molecules separate from formal criterion 4.
- **What helped (`tests/analysis/paper3/noise.py`)** · Compare the best treated and untreated scores across all models and representations on identical damaged labels. Separate gains outside censoring from gains under censoring alone. Report shuffled detector scores, shuffled cleanup results and the best of 20 repetitions retaining 90%. Compare measured labels as delivered with each of the three QM9 properties. Keep controls out of rankings.
- **N46** · Separate recorded and simulated clipping. Report constant lift, truncated-normal mean, censored EM, own lift and deleting clipped labels. Compare source and repeat corrections separately.
- **N47** · [The fourth fit](../tests/experiments/noise/n47_noise_measurements.py) at `faa85991` uses the same corrupted training labels and the original selected features. Check the [evidence](../tests/experiments/noise/measurement_scores.py) for the fold, molecule identities, model and labels, including when a hybrid disappears. Keep this fourth score separate from rankings of untreated models. Earlier files containing only three combinations remain incomplete. The Mac reader (`tests/analysis/paper3/noise.py`) and its tests are local changes. The four scores reached the report, CSV and workbook in the artificial examples. Synchronise the earlier Mac results register. Check [feature identities across folds](../PAPERS_LEDGER_QUESTIONS.md#24-what-should-count-as-the-same-feature-across-folds) before comparing stability with C24.
- **Local sources (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`)** · AbCoV has 141 measurements and 136 recorded sequence identities. Missing article and antigen prevent attribution to particular papers. hERG IC50 has 12,008 measurements for 9,802 recorded SMILES. Match repeats, spread and curator warnings. Report held-out counts beside gains. Compare hybrid and single representations separately for prediction, detection and treatment.

### Which samples stop a neural network from training?

**[The choice is open](../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training).** On QM9, 3,000 of the 3,995 examples used to decide when to stop shared a scaffold with a fitting example. Keeping groups together gave zero of 3,861 across the same five training folds. On [one QM9 view](../PAPERS_LEDGER_QUESTIONS.md#qm9-training-check), random splitting gave lower validation error in four of five inner folds. We have no comparison of the test errors.

**The outer test samples remain separate.** Some [neural networks](../src/kirby/models/dnn.py) split the training samples again to choose when to stop. If the model receives no groups, two molecules from one scaffold can appear on different sides of that split. The same applies to a group of related antibodies. The choice of when to stop can change. Its effect on scores is unmeasured.

The [registered models](../tests/experiments/decided_grid.json) include a DNN on 20 of the 30 tasks, including hERG Ki, Caco-2, QM9 and LogD. N43 also trains a separate network on all 30. Preserve the approved random folds on the two Adams tasks. The [Paper 2 meta-learner correction](paper2.md) does not fix the following fits.

| Where to check | Evidence required before using the scores |
|---|---|
| [N43](../tests/experiments/noise/n43_noise_aware_training.py) | Trace the ordinary network, separate DNN search, reweighting, removals, tuning, seed comparisons and combined predictions. In C-Mixup each synthetic sample has two parents. Its group treatment remains open. |
| [N44](../tests/experiments/noise/n44_detect_and_clean.py) and [N45](../tests/experiments/noise/n45_detector_grading.py) | Match the groups to each retained sample, including restored molecules and shuffled controls. Check the two fits in [two-learner selection](../tests/experiments/noise/n32_iterative_and_dual_selection.py). Their choices can change which samples are flagged. |
| [N46](../tests/experiments/noise/n46_structure_specific_fixes.py) | Check each training subset, censoring direction and repeated measurement. Keep the hERG IC50 SVM check separate. |
| [N47](../tests/experiments/noise/n47_noise_measurements.py) | Verify each of the four comparisons, model error, SIMEX, removal and label changes on the correct ordered groups. |

**What is ready locally.** At `726ac0f0` the shared prediction code can accept the training groups in sample order. It keeps them aligned when a cleanup removes molecules or puts them back. A group change prevents reuse of a prediction that used the earlier groups. [The local checks](../tests/test_paper3_training_groups.py) passed along with the existing noise checks, 123 in all. No experiment started passing groups as a result. Check which fits use this option against the [current ARC reading](../PAPERS_ARC_NEXT.md).

**Still to do.** If Adelaide chooses to keep groups together, check the order after each transformation in N43 to N47, supply the groups, and include them in every saved comparison and restart check. An experiment can reuse a saved score before it reads the prediction files. An input with two parent molecules or fewer than two groups after cleanup still needs a rule.

**How to check a restart.** Save the training groups used in each affected fit, in order. Reuse requires matching evidence in [saved predictions](../tests/experiments/noise/noise_cache.py), [comparison records](../tests/experiments/noise/noise_identity.py), and [fold checks](../tests/experiments/papers/check_noise.py). A record of all groups in the dataset cannot prove which groups reached a fit. A split with fewer than two groups needs review. Keep earlier files, scores from unaffected fits and feature selections. Check vector feature selection separately before changing any main search.

### Checks before starting the noise experiments

**Reading what N43 still needs · 27 December.** The [requirements report](../tests/experiments/papers/paper_requirements.py) can now identify a missing importance method for the additional DNN search before opening Paper 3. In a temporary Ang2 example the settings left no method the DNN could use. Previously the report mentioned none of the ten affected calculations with Paper 3 closed. It mentioned five when open. After the correction, `paper-results 3 --needs n43` identified all ten with Paper 3 closed, restricted to S01 or open. It wrote no settings or search results. See `n43NeedsProof27b.log` and `n43NeedsProof27c.log`. This example tests reporting. Check the actual settings on ARC.

**When Full is closed · 27 December.** Three comparisons waited for Full even after their Pruned searches had finished. These were the ChEMBL activity cliffs and the two comparisons of similarity measures. All 800 later noise calculations had the same problem.

I checked the [initial search requirements](../tests/experiments/papers/sections.py) on two temporary plans. One had 195 original searches. The other had 505 searches, including capped and uncapped on the 31 tasks with donors. The test marked the searches complete without fitting any models. Both plans now pass that check with Pruned as the source and Full closed. Withholding QM9’s uncapped search on fold 4 still held the affected comparisons. Choosing Full explicitly still required its results. See `holdPruned27a.log` and `holdPruned27b.log`.

The [tests](../tests/test_papers_paper3_start.py) leave the other requirements in place. The later folds need the 124 verified fold 0 calculations and the matching settings. That check runs automatically. Review the results as they arrive. These checks have yet to run on the live plan.

**When the number of scores is correct · 28 December.** Changing the AUROC of one binary HER2 prediction or the RMSE of one LogD comparison could still pass the review. The [new check](../tests/experiments/noise/training_scores.py) compares the two copies of each main metric, recalculates the gain and requires the reference scores to agree with the saved fit. It also checks the measurements saved during N43 training. I checked 336 artificial N43 scores and 48 artificial N44 scores. All 18 altered copies failed. The original files still passed, including 24 cases where the cleanup declined to make a change. [Test record](../PAPER3_IMPLEMENTATION/07_progress.md#28-december-2026--verifying-n43-and-n44-scores). Check real results on ARC before use.

**Saved score check, 27 December.** The Mac report had accepted a LogD N44 result when the ledger said the original labels selected the hybrid and the saved fits said the changed labels selected it. The [audit](../tests/experiments/papers/audit.py) now checks the fold 0 record as well as the saved measurements. The [test](../tests/test_paper3_report_noise.py) rejected conflicting labels, augmentation choices, hybrid roles and a changed fit file. All 279 checks in the 15 Paper 3 test files passed on local examples. Check the first real ARC result before using it.

- **Fixed model settings.** The [brief](../PAPER3_IMPLEMENTATION/09_brief_for_codex.md) rules out tuning. The [noise experiments](../PAPER_3_NOISE_EXPERIMENTS.md) list two comparisons that tune a model. [N43](../tests/experiments/noise/n43_noise_aware_training.py) still runs both when tuning is disabled. See [what changes](#how-many-fits-do-the-two-model-comparisons-add). Both comparisons remain in the plan pending review.
- **Extra DNN searches.** [Check the actual available methods](searches.md#what-can-run-less-often) for tasks that need this separate search. A previous result alone cannot decide which searches are possible now.
- **Local verification.** The three-class HER2 and detector checks passed locally, including a restart, altered counts and missing sample identities. The four-combination N47 checks passed in 80 tests of the writer and related code. The 64 checks of the Mac report and saved comparisons overlap those tests. All are software checks. Match them to the first verified production files before relying on the reports.

### How many fits do the two model comparisons add?

One comparison selects the model settings using the original training labels. The other selects the model settings using the damaged training labels. Both fit the final model on the damaged training labels. Selecting the hybrid by Pruned or Reduced is a separate question.

On the Mac, `paper-results 3 --needs n43` now shows how many outstanding calculations include the two comparisons. The report works before opening Paper 3, with only S01 open, and with Paper 3 open. It changes no settings. See `modelAlert28a.log` and `modelAlert28b.log`.

The Mac plan includes 24 regression tasks with 133 noise-aware training calculations on fold 0, then 133 calculations covering folds 1–4. Among the 24 tasks, 3 have one model with a list of settings to try, 19 have two and 2 have three. The six classification tasks skip these comparisons.

Each count below covers one model, one feature set and one set of training labels, with three inner folds. The artificial test on 27 December counted calls to fit an SVM replacement. Each comparison also requires one fit for the final prediction.

| How the comparison obtains model settings | Fits to choose settings |
|---|---:|
| Use fixed settings | 0 |
| Select on the original training labels the first time | 63 |
| Reuse the original choice on matching training data | 0 |
| Select on the damaged training labels | 63 |

The two searches try 20 alternatives and the default. Neither the effect on held-out scores nor the ARC hours have been measured. Keep the two comparisons separate from claims about fixed model settings. Resolve the conflict before opening noise-aware training. No live settings changed.

**Separate Gaussian process comparison.** For training folds within the existing 1,000-sample limit, the code also checks seven possible noise terms on up to three inner folds. The signal kernel and candidate noise terms come from the whole outer training fold. The code reuses the matrix decomposition within an inner fold. Counting 21 independent fits would overstate the work. Check whether choosing the noise term on the inner folds belongs in the comparison under the same constraint.

**Mac checks on 27 December.** The earlier calculation reused the original model choice after the original labels or groups changed. The new check required a fresh selection in both cases and still reused the choice after changing only the damaged labels. In an artificial Gaussian process comparison the first setting had an undefined inner score. The earlier code chose that setting. The [selection code](../tests/experiments/noise/n40_model_side_regularisation.py) now compares finite scores and reports an error if none are finite. N43 records the undefined settings. All 24 checks of model selection, noise comparisons and recovery passed locally. The ARC worker still needs checking.

## Activity cliffs

**The [separate activity-cliff comparison](../PAPER3_IMPLEMENTATION/29_f45_cliffs.md) uses saved searches.** On 27 December Slurm accepted array `14413218` in `/data/stat-ecr/scat9264/f45.x01RpDRh`. It covers hERG Ki folds 0, 1, 2 and 4, ADME RLM folds 0, 1 and 2, and ADME HLM folds 1 and 2. Each fold has one main calculation and two more for criterion 4. That gives 27 assignments. The receipt is in `/Volumes/seagate/kirby_f45/f45.seaCVOUD.retry.log`.

The first comparison varies the definition and keeps the detector and cleanup together. Both submissions specify 5% of training molecules flagged, 20 neighbors and inverse square weighting. One removes molecules flagged by `activity_cliff_aware` using cosine with the similarity hybrid. The other smooths labels flagged by `cross_val` using forest proximity. The wider comparison will hold two definitions fixed and vary the combinations. Which two to use remains open.

At the [second interactive check](../PAPER3_IMPLEMENTATION/29_f45_cliffs.md), hERG Ki folds 0, 1 and 2 had completion records for the main calculation. Folds 1 and 2 each reported 38,376 prediction interval measurements. Six other logs showed progress. No results for criterion 4 were listed there. Check the individual results before interpreting differences or using [spare allocations](results.md#how-can-a-spare-allocation-reach-papers).

**Order matters.** The [inventory](../tests/experiments/framework/f45_inventory.py) and [list for submission](../tests/experiments/framework/f45_overnight.py) now require a completed ledger entry, database and winner report for each enabled Pruned method. The worker checks the inputs and scores. On nine artificial folds matching the inventory for hERG Ki, ADME RLM and ADME HLM, all nine were available with the original searches. Enabling augmentation made those folds wait for 18 additional searches. With all three methods complete, nine were available. With a capped database removed, both the list and worker accepted eight. The earlier list still included nine in that last check. The [Mac checks](../tests/test_papers_f45_inventory.py) passed. Check the installed code and current files before relying on a count on ARC. Keep the exact search methods with the comparison. F45 makes no new searches and supplies no production scores.

Check all seven ledger entries (`PAPER3_IMPLEMENTATION/23_AC_ledger_checks.md`) against the [local settings](../tests/experiments/cliffs/CLIFF_SETTINGS.json) and completion checklist (`PAPER3_IMPLEMENTATION/25_AC_completion.md`). Binary hERG uses the first five entries, including shared definitions. Build training pairs once per definition and fold. Exclude repeats of one molecule and include equality at the gap. Keep the seven representation choices. Compare fixed cutoffs with shares of pairs. Record achieved gaps and counts at twice the median absolute deviation and at 25%, 35% and 45% cliff shares.

The analysis plan (`PAPER3_IMPLEMENTATION/22_AC_results_analysis_plan.md`) and register (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`) specify matching and controls.

1. **Agreement** · Report Matthews correlation separately against three ECFP4 Tanimoto references and MoleculeACE.
2. **Overlap** · Compare Jaccard overlap of molecules and pairs separately at fixed representation and similarity setting. Identify differing numerical gaps and disagreements affecting cleanup.
3. **Error** · Verify `same_as_training` on ARC. Flag with measured held-out activity after prediction. Report counts and RMSE for flagged, remaining and all molecules from one fit. Use AUROC for binary hERG.
4. **Cleanup** · Compare untreated, ordinary cleanup, Cliff put-back and Random put-back. Count changes actually undone. Compare similarity hybrid, ECFP4 Tanimoto and best single representation for the same cleanup. Coefficients, detector and cleanup await review.
5. **Substitutions** · On all 13 continuous tasks compare signed-change MAE using all matches, cliff matches, gap alone and equal-count random matches. Report conflicts, absent recurrence, fallbacks, unchanged predictions and tied errors separately.
6. **Intervals** · On the same 13 tasks fix predictions and rotate calibration and evaluation. Compare coverage and actual widths using ordinary calibration, training-neighbor cliffs, proximity, count and activity variation. Count withheld intervals and compare width and coverage on the same molecules. [Paper 2 C08](../PAPERS_LEDGER_QUESTIONS.md#18-prediction-intervals-on-factor-xa-and-mpro) compares representations at 90% coverage separately.

The [26 December record](../PAPER3_IMPLEMENTATION/25_AC_completion.md) lists the choices for criteria 5 and 6. Verify the [local settings](../tests/experiments/cliffs/CLIFF_SETTINGS.json) on ARC. Check the ten calibration folds, two groups per measure, seed 42 and three input choices. Confirm that unsupported estimates are withheld. Compare common and task-specific definitions across applications on matched targets and splits. Check individual and joint omissions. Keep exploratory choices separate from independent evaluation.

**Earlier f42 (`PAPER3_IMPLEMENTATION/26_criterion_4_partial_results.md`)** · Three ARC timeouts left 288,735 measurements on fold 0 at level zero. None used hybrid-defined cliffs. Historical identities remain unverified. The new restart check used artificial inputs. Formal criterion 4 needs its own verification.

## Independent comparisons and final checks

- ChEMBL and MoleculeACE (`tests/analysis/paper3/benchmarks.py`) · For D2, Factor Xa and Mpro separate per-fold RMSE from matched-pair Matthews correlation. Check molecule overlap between training and test pairs. The [implementation record](../PAPER3_IMPLEMENTATION/07_progress.md) lacked Dablander and Cuccarese prediction files. Their present availability is unverified.
- For [MoleculeACE](../tests/experiments/opig_moleculeace_cliff_check.py) verify each target’s five training folds against supplied flags. The 0.90 any-of-three rule alone cannot establish the [historical cutoff claim](../PAPER_3_OUTLINE.md#open-questions). The build, hybrid agreement, molecule model and pair classifier have separate isolated checks. [Pair labels and SVM limits](../PAPERS_LEDGER_QUESTIONS.md#moleculeace-pair-classifier) remain separate.
- Check the [worker](../tests/experiments/papers/worker.py), [saved results](../tests/experiments/papers/paper3_results.py) and restart on real inputs with final settings. Follow the ARC handoff (`PAPER3_IMPLEMENTATION/24_paper_3_analysis_handoff.md`). Compare `paper-results 3 --verify` with the report (`tests/analysis/paper3_report.py`), including missing, failed and undefined results. Check one example per question against its measurements. Record timings, sources, folds, settings, output and caption. Base the ordered guidance for a new dataset on verified comparisons and state where selection and evaluation shared molecules.

### Which S01 results can a retry keep?

**29 December · real hERG Ki data on the Mac.** With the [replacement distance file](../PAPERS_ARC_NEXT.md#check-distances-in-parallel-on-arc), the worker called `run_dataset.py` and reached 44 of 50 measurements before the 158 second limit. Running the same experiment command again in the same folder read all 44 and calculated six in 27.9 seconds. All 50 values agreed exactly with an independent local run which had restarted from 36. The [highest mean Spearman correlation](#which-distance-results-can-be-compared) across the 30 comparisons was 0.1076 for SMI-TED with Manhattan distance. The five folds covered 198,669 held-out pairs. Moving unfinished work into a different run had previously made the saved measurements ineligible for reuse. Both runs were checks only. Neither added a result to the production ledger.

**28 December · partial results on hERG Ki.** S01 saved the first 24 results before the Mac check ended. On restart the [same calculation](antibodies.md#checking-the-changes-together) read both complete folds in 0.7 seconds each, kept the first four results on the next fold, then added another ten. It preserved the earlier results byte for byte. The Mac now also repeats only the affected representation and fold when a saved result cannot be decoded. An explicit request to rerun recomputes every representation on every fold. The [237 related checks](paper2.md#c04-before-the-hybrid-searches) passed. No ARC result follows from this test.

The [Mac check](results.md#what-can-the-command-open) can verify S01 alone or together with C04 before making either available. Its comparison against original hERG Ki folds checks the features learned from the training molecules. Testing the command on ARC is outstanding.

**28 December · Mac.** On 64 artificial samples I reversed the order of the values in one representation and kept the labels, groups and the other representation unchanged. S01 kept the old mean Spearman correlation with Manhattan distance, 0.0354. A fresh calculation gave −0.0262. After the change the [worker](../tests/experiments/similarity/s01_similarity_baseline.py) repeated five of ten measurements, kept all five for the unchanged representation and reproduced the fresh result exactly. It repeated none on an unchanged input. Changing test order on just one fold in [another check](../tests/test_papers_paper3_inputs.py) repeated its three measurements. All 141 related tests passed.

**hERG Ki.** With the 1,412 local molecules in 769 scaffold groups, both papers and the main search used the same training and test indices on all five folds. The counts held out were 283, 283, 282, 282 and 282. The nine fixed representations and the graph kernel learned in each fold agreed with the main search inputs. The earlier local S01 comparison remained readable and unchanged. It lacks the values and split records needed to skip the next run. No predictions were made in this check, which took 50.41 seconds. See `realViewInputs28a.log`. Check the ARC files before opening the experiments. The antibody worker check is separate.

A separate [check of saved results](results.md#checking-saved-results-when-a-pruned-fold-finishes-later) rejected all 26 altered hERG Ki examples and accepted the restored copy. S01 can still start from the representations alone.

### Resuming the independent MoleculeACE comparison

**28 December · Mac check.** The ledger used to keep six damaged versions of an artificial target that the analysis rejected. A retry could then skip the target again. The [restart and ledger check](../tests/experiments/papers/paper3_results.py) and [analysis](../tests/analysis/paper3_review.py) now require the same training counts, pair counts, gap cutoffs and label dispersion. The number of similar pairs must agree across gap criteria for each similarity rule on a fold. The analysis also reconstructs the training folds from the supplied file.

On `CHEMBL1862_Ki` the local check retained all five folds for 794 molecules in 39.77 seconds. Each fold compared 130 definitions with the supplied flags. Of 650 Matthews correlations, 470 were defined and 180 were undefined because one or both sets of flags were constant. The supplied file stayed unchanged. The [retry tests](../tests/test_papers_moleculeace_csv.py) repeated only the affected target in 15 cases. Two overlapping test runs passed 85 and 51 checks. The later ARC check covered all 30 targets. The worker prepared for the antibody retries excludes this later change.

**29 December · preserving individual folds.** The [independent comparison](../tests/experiments/opig_moleculeace_cliff_check.py) saves each completed training fold. A retry checks the target file, the molecules assigned to training and testing, the definitions and the recorded comparisons. The calculation builds fingerprints once per target. The calculation still checks each training fold separately. Completed targets in the earlier file remain usable after verification.

On `CHEMBL1862_Ki` the Mac check stopped after two folds and kept both. The final 650 comparisons matched the earlier calculation, including 180 undefined Matthews correlations. The interrupted run with restart took 20.39 seconds for 794 molecules. Full ARC time remains unmeasured.

In the [private ARC copy](../PAPERS_ARC_NEXT.md#check-distances-in-parallel-on-arc) a Mac test used ten artificial molecules under each of the 30 target names. An interruption after seven folds kept one complete target and two folds on another. The restart completed 150 folds in total. The 19,500 comparisons and 650 combined measurements matched the repeat read. The repeated read calculated no new folds. The Mac test took 13.69 seconds. These are restart checks only.

**29 December · ARC complete.** Job `14430600` found 11 targets saved on all five training folds in `check_early_moleculeace_146f779549db216b`. The 475.0-second continuation completed the comparison and all 30 targets passed verification. That covers 150 training folds. This time excludes the first attempt. See `interactive_papers_t0CtjGiL/report.log`. The result checks agreement with the supplied MoleculeACE flags. It does not test the separate hybrids or prediction models. Only the checked source files can be carried over to production.

**Verifying the numbers before use.** On the Mac, an earlier check accepted 14 deliberate changes to artificial examples. The [result check](../tests/experiments/papers/paper3_results.py) now checks the fixed cutoffs, multiples of the median absolute deviation, consistency of label differences across similarity measures and the percentages reported alongside counts. Each named comparison, if present, must reproduce the corresponding result. The cutoff that targets a given percentage of molecules can depend on similarity. The new check refused all 14 changes, and all 30 unchanged artificial targets passed. This test gives no evidence of errors on ARC.

**29 December · agreement with the supplied MoleculeACE flags.** For `moleculeace_any_090` with `absolute_1`, the Matthews correlations in training folds 0 to 4 were **0.940739, 0.940153, 0.936717, 0.934817 and 0.936251**. The [saved results check](../PAPERS_ARC_NEXT.md#check-added-features-on-herg-ki) summed the four agreement counts across the 30 targets within each fold and reproduced all five values. The supplied flags can depend on a partner outside the training fold. This comparison alone cannot choose the settings for Paper 3. The private result has SHA256 `7ba3c77d202ef1a0214e4ff0c10db8e33e86cdf50f533608d5ee6454d96847e5`. The five folds overlap in their training samples. Keep the five correlations separate.

**Reading ties and undefined scores.** Three summaries treated a Matthews correlation of zero as missing when ordering the results. A Mac test reproduced the error in all three. The summaries now put zero above negative scores and put undefined scores last. This changes only the display order. The saved measurements, flags and settings are unchanged. See `zero68a.log` and `zero68b.log`. The latter passed 102 tests.

### Which molecules were in each training fold?

**29 December · Mac only.** The earlier [reader](../tests/analysis/paper3_review.py) reconstructed each fold from the CSV. In a test with five equally sized scaffolds, exchanging two folds preserved the counts of training molecules, unique SMILES and published flags, and the median absolute deviation of the labels. The reader accepted all 650 measurements but named the wrong molecules in two folds. See `foldproof83a.log`.

The [comparison](../tests/experiments/opig_moleculeace_cliff_check.py) now saves the exact ordered training and held-out indices with the target scores and input file digest. The [ledger](../tests/experiments/papers/paper3_results.py) checks the saved record, the sample counts, the separation of training and held-out molecules and coverage across folds. The [report](../tests/analysis/paper3/benchmarks.py) checks the scaffolds and labels. It distinguishes stored indices from those reconstructed for older results. The existing private ARC measurements and the calculation of agreement are unchanged.

- **Real inputs.** On the Mac I reassigned equal-sized scaffolds using the [alternative ordering](results.md#how-much-did-the-order-of-the-scaffolds-change). Across 30 targets, 31,354 of 48,714 entries changed fold in this simulation. All 150 training summaries differed on at least one earlier check. The earlier reader would have stopped on these inputs. This simulation does not establish how ARC ordered the scaffolds.
- **One real example.** For `CHEMBL2835_Ki`, 270 of 615 molecules changed fold in the simulation. The earlier format stopped at fold 0. With the saved indices all five measured folds and 650 results read back unchanged. Restarting repeated no calculation. See `molorders83a.log` and `molreal83a.log`.
- **Interruption.** A separate run with ten artificial molecules per target stopped at 11 complete targets and two more folds. It kept all 57 folds and ran the remaining 93. The analysis reproduced all 150 splits in order, 19,500 individual scores and 3,900 summaries across folds. I then changed one target’s saved indices. The restart restored that target from its five intact fold records without scoring it again. See `molscenario83a.log`.
- **Compatibility.** The report read a mixture of 29 earlier targets and one new target, identifying the origin of all 150 splits. The test needed the renamed CSV fixture. See `moleculereport83b.log`. The isolated copy passed 239 tests. See `isol83a.log`. Both changes still need review before inclusion in a worker.

### Missing fits and scores

**27 December · artificial samples on the Mac.** The [cutoff sweep](../tests/test_papers_n44_recovery.py) accepted a LogD result with a missing fit. The worker saw the summary and skipped it again. After the change the [reader](../tests/experiments/noise/saved_fits.py) and [worker](../tests/experiments/noise/noise_identity.py) both required the missing fit. No additional scores were written on recovery.

The [N46 test](../tests/test_papers_structure_recovery.py) uses the experiment’s splits and files with artificial measurements and simplified fits. The [reader](../tests/experiments/noise/structure_fits.py) matches each score to its fold, repetition, prediction model and representation. The test also checks which training labels were used for repeated measurements.

| Interruption in the example | Saved fits reused | Fits recovered |
|---|---:|---:|
| N44 · one cutoff comparison, LogD fold 3 | 5 of 6 | 1 |
| N46 · measured lower limit, HLM fold 0 | 5 of 6 | 1 |
| N46 · simulated upper limit, HLM fold 0 | 23 of 24 | 1 |
| N46 · repeated measurements, hERG IC50 fold 0 | 41 of 42 | 1 |

The lower-limit check rejected a missing score even after the total was reduced to match. It also rejected a fit error and an upper limit in place of the lower one. All 18 scores were restored byte for byte. The repeat example covered 120 artificial molecules measured three times each. Without document labels the six comparisons of errors by measurement count still had to be present. A separate test removed a second hybrid on four passes and required a reason for each omission.

These checks leave the ARC results unverified. Check the first real scores, document labels where available, errors by measurement count, level 0 and controls separately. Check that each method that did not run has a reason. Local logs in `master26.teNTdglP` on Seagate include `n44cutFails27a.log`, `n44cutFails27b.log`, `n46Replay27a.log`, `n46Injected27a.log` and `n46Repeats27a.log`.


### What can go wrong even when the total matches?

**27 December · additional Mac tests.** I changed copies of the saved results from small artificial examples. Each check read the files twice, once as a completed result and once before reusing it. These checks used the same prediction tasks and file formats as the ledger. The scores do not measure the accuracy of the models on ARC.

| What changed | Earlier checks accepted | Revised checks accepted |
|---|---:|---:|
| N44 cutoff comparisons, including two models exchanging scores | 5 of 5 damaged examples | 0 of 5 |
| N46 repeated measurements, including missing corrections and changed errors | 9 of 10 | 0 of 10 |
| N46 assay limit, including a missing correction and its entry in the list of scores | 10 of 10 | 0 of 10 |

- [N44](../tests/experiments/noise/saved_fits.py) checks the model, representation, cleanup, original score and settings against the actual requested comparison. The LogD example had six fits on fold 3.
- [N46 repeated measurements](../tests/experiments/noise/repeat_scores.py) checks the requested comparisons and recalculates errors by measurement count. With 360 measurements on 120 molecules, the example saved 408 scores with document identifiers and 378 without. Both had 42 fits. The [five noise experiments](../tests/test_papers_noise_identity.py) also refused saved results after changes to molecule groups, documents or assays in all 15 checks.
- [N46 assay limits](../tests/experiments/noise/limit_scores.py) checks the training limit and which comparisons apply. For the measured limit it verifies the three reported metrics and how many held-out molecules and pairs they cover. A second HLM example had 25 of 80 training molecules at the lower limit. It saved 84 scores from six fits. Removing each of six different comparisons in turn required one fit to be restored. With simulated clipping, 19 of 20 available fits survived a restart. Four more had reasons recorded for an unavailable second hybrid.

The originals and restored examples passed. The tests deliberately used a model that always predicted the mean. Its constant predictions explain the warnings for undefined correlations. The eight [recovery tests](../tests/test_papers_structure_recovery.py) passed. Evidence on Seagate includes `cutProof27b.log`, `n46RepeatProof27b.log`, `n46FloorProof27b.log` and `warn46a.log`. Recheck real results, control comparisons and restarts on ARC before counting these experiments complete.
