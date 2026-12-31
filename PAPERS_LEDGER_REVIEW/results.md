# What each paper needs from the ledger

[Master list](../PAPERS_TONIGHT.md) · [Paper 2](#paper-2) · [Paper 3](#paper-3) · [Activity cliffs](#activity-cliffs) · [Pretraining](#pretraining) · [New inputs](#intake-by-dataset)

**29 December · release checks.** [Paper 3](paper3.md#coefficient-review-before-production) waits for the Cliff settings review of all similarity and distance coefficients. Check shared calculations in C04 before opening it. [New initial sweeps](inputs.md) are S only after review. T waits for the defaults. The [5,000-feature review](budgets.md) covers all 39 current tasks.

**How to read this list.** Each line identifies one result, the number of planned calculations and what must be checked before using it. A calculation can contain several models, folds and fits. A planned number is neither a completion count nor a request for that many jobs. Details of the checks are in the linked experiment reviews.

**Where the numbers come from.** On 26 December I compared the two outlines with [the result report](../tests/experiments/papers/paper_results.py) and checked the [plan](../tests/experiments/papers/plan.py) for the 39 existing tasks. The two counts are the plan generated locally using the code at `1e8bd145` and the plan generated from the Mac working files. These checks use the built-in task lists, without selecting optional work. Only an ARC report can establish the current live selections, results or claims.

**What closes an entry.** Confirm its tasks, inputs, settings, model, metric, folds, controls and any required earlier results. Check a first fit and a restart against saved evidence. Verify the real results and reproduce the intended figure, table or sentence with the analysis code. Document exceptions and preserve failed attempts. If a decision changes the comparison, record Adelaide’s words and which earlier results remain comparable before releasing affected work.

## Paper 2

[Outline](../PAPER_2_OUTLINE.md#experiments-to-run) · [Experiment review](paper2.md) · [Folds, metrics, figures and tables](../tests/analysis/paper2_figure_and_table_register.md) · [Report](../tests/analysis/PAPER2_REPORT.md)

**21 of 25 comparison types have entries in both versions.** Each has the same count in both plans. The 877 entries include 195 possible fits for the study combining five models. Two tentative studies sit outside the 25. Check all decisions that affect training or selection before using the results. The first prediction table needs matching C01 and C02 results.

**Can the four absent comparisons be added later?** All four appeared in a [private example](paper2.md#which-comparisons-need-their-own-inputs). The analysis found them and the worker kept them waiting for inputs. The example chose no production settings.

### What should someone use and how well will it predict?

| Result | Planned | Outstanding evidence |
|---|---:|---|
| `c01` · Each view alone | 39 | [Six Mac tasks matched Pruned on all five folds](#which-files-do-the-first-experiments-need). Check samples, groups, features, models, stopping rule and held-out scores for each view on ARC. Verify HER2 by mutation count and the humanness comparison. Recompute the summary of which views win when the final task list is known. |
| `c02` · Hybrid against alternatives | 39 | Check the five untouched test folds, each budget, training-selected and retrospectively best single views, actual widths, principal components and controls. Read winners from the agreed search. Use the same predictions for RMSE and MAE on the three ChEMBL targets. Name losses too. |
| `c04` · Importance as distance weighting | 26 | Regression tasks only. [C04 on the Mac](paper2.md#c04-before-the-hybrid-searches) kept every permutation and avoided repeating the unweighted prediction. [Six Mac tasks matched Pruned](#which-files-do-the-first-experiments-need). The [private hERG Ki check](#herg-ki-distances-on-arc) passed on ARC in 535.9 seconds. Production scores still need verification by fold and method. |
| `c08` · Prediction intervals and sets | 39 | Match the downstream model for the hybrid and the single view. Check calibration and test separation, relative width, actual coverage and the antibody exceptions. Separate sets for classification. No extra mismatched-model fits. |
| `c11` · Combine features or predictions | 39 | Verify membership of training and test folds, ensemble selection on training data, all contributing views including donors, storage and separately measured fitting and prediction times. Check supplied splits before extending to new tasks. |
| `meta` · Combine models with their own hybrids | 195 | Wait for C02 scores and times, eligible tasks, chosen candidate models and combining methods, and the DNN stopping decision. Verify inner predictions, selection of five models, their own searches as needed, averaging, C11 and the best single and hybrid comparisons. Check the installed change before use. |

### Why did the hybrid help?

| Result | Planned | Outstanding evidence |
|---|---:|---|
| `c03` · Budgets across groups of datasets | 0 | **Absent.** Agree on groups and minimum counts. Verify C02 budgets and task descriptors, then correlations and variation between tasks and between models. The local scheduling check accepts the selected tasks’ complete C02 and Pruned results with Full closed. Verify the first group on ARC. |
| `c06` · Model capacity | 39 | Check each capacity setting’s search, budget, validation and test score. Show undefined Gaussian process fits. Check the requested folds for each task. |
| `c09` · What changes across budgets | 39 | Read C02 and C06, check curves, stability and how well selected features recover the leading components. Match C17 controls and document which features can be compared across folds. |
| `c16` · Regularization | 39 | Resolve the DNN, Gaussian process, LightGBM and XGBoost settings. Keep the two distinct hybrids and two full single views fixed where available, including added features. Compare sensitivity by budget. |
| `c17` · Simpler feature selection | 39 | Check recursive elimination, random features and mRMR at the matched budgets. Decide the mRMR budget, feature and sample limits. Record actual feature counts and missing comparisons explicitly. |
| `c18` · Diversity of views | 39 | Check one, two, three, five and all views at matched budgets with the same importance method. Record the views that actually contributed. Earlier results used a different design. |
| `c19` · Importance used during training | 39 | Verify all five training methods at the intended budgets. Resolve sample weights for three-class HER2. Identify model limits on sample weights. |
| `c21` · Adding features to a fixed view or hybrid | 39 | Check engineered features, top features from other views, both together and both decoy donors. The Mac supports all three sources where available. Choose which views may supply unused features and how to select them. The ARC comparison is outstanding. Verify the starting features, zero additions, actual replacements and scores. |
| `c22` · Each view’s contribution | 39 | All 39 original view lists are disjoint from their respective donor lists. Verify a real hybrid with added features through all five shuffles per contributing view on the held-out samples without refitting. |
| `c23` · Internal evaluator | 39 | Check the five evaluator comparisons and their own searches. Report selected budgets alongside scores and spread across folds. |
| `c24` · Carry a blueprint to another fold | 39 | Account for all 20 directions. Exclude both folds when selecting the shared source. Check the target’s own result, reselected and fixed features, training-size comparison and the deliberately exposed example separately. |
| `c33` · Overfitting | 39 | [Plan C33 with Pruned per dataset](budgets.md#which-datasets-should-run-c33-upfront). The [proposed worker](budgets.md#can-the-exact-winning-hybrid-be-recovered) compares every eligible budget using inner validation before prediction. Await task decisions and private ARC verification. Check training and held-out scores came from the same fit, with matched random features on the same test samples. Check the inner scores separately. Verify [the budgets of 4,000 and 8,000 features and those based on the training sample count](paper2.md#which-budgets-did-c33-actually-test) against the number of features built. |
| `s03` · Information in the selected features | 33 | The plan omits six nucleotide vector tasks. Resolve applicability. Compare each contributing view including donors on held-out samples against the same number of random features and principal components. Keep the shuffled-label correction. |

Folds differ by experiment. In particular, C06, C23 and C33 can use three folds where C02 uses five. Check the [registered fold list](../tests/analysis/paper2_figure_and_table_register.md) before calling these complete. Also read the chosen allocation method and best score by allocation from the searches, and compare Fast, Pruned and Reduced with Full on like-for-like evidence.

### Comparisons that need their own inputs

| Result | Planned | Outstanding evidence |
|---|---:|---|
| `opig_blueprint_transfer` · Between tasks | 0 | **Absent.** The [local check of 105 directions](transfer.tsv) found 21 with shared samples, 12 with a smaller source and 36 more needing another QM9 property. The [Mac check](paper2.md#how-to-check-the-proposed-transfers-before-choosing-them) reproduced 18 shared views across nine of the remaining 36 directions. Verify all inputs on ARC before selecting directions. Match the source’s two distinct blueprints and the target’s own search, single view, reselected and unchanged features. |
| `opig_cgr_comparison` · Reaction fingerprints | 0 | **Absent.** Check the [B10 test predictions and overlap on all five folds](paper2.md#reaction-yields) on both tasks. Select the views. Check bond-change features, individual scores, overlap, retained features and comparable searches with and without the new views. |
| `opig_modnet_feature_scores` · MODNet | 0 | **Absent.** Wait for the relevant Matbench tasks and C02. Check published folds, reference and network settings. Cover both ranking features and using the hybrid’s features, each measure and the self-information filter. |
| `opig_scaffold_hybrid` · Antibody mutation features | 4 | Check the five features and the position-specific view. Resolve 229 observed positions versus 228 implied by 1,140 features on Adams. Keep Koenig binding conditional on its results. Verify how many selected features come from each new view. |
| `opig_shared_vectors_census` · Identical samples | 31 | Reconcile the eight earlier tasks and the two known faults with the list to finish. Separate repeated structures, failed features, stereochemistry and different structures. Check identical samples in individual views, joined views and the actual selected hybrid. Verify the hERG Ki figure. |
| `opig_shared_vectors_remedy` · Do the differences explain a gain? | 3 | On LogD, Caco-2 and hERG Ki retain every starting feature. Resolve which partner features to use. Compare partners that can and cannot distinguish the samples. Compare [held-out RMSE on the same molecules](paper2.md#does-the-prediction-improve-for-the-molecules-the-hybrid-tells-apart) for those now distinguished, still identical and already distinct. Check the ordinary hybrid separately. Local checks only. |

### Conditional and existing results

- **Generator.** The outline makes `opig_generator_scoring_swap` conditional. Resolve the random comparison, check distinguishable feature sets and disjoint steering and evaluation molecules before considering a production calculation.
- **HER2 ranking without training.** The tentative `opig_trastuzumab_enrichment` needs the two per-residue scores and matching held-out variants. Keep its ranking separate from trained-model scores.
- **Existing evidence.** Check the records for the group limitation, subpopulations and shuffled labels referenced by C05, C07 and C15. Keep historical results and held-out results distinct. Revisit the optional group bootstrap only when reporting. Pretraining has its own [conditional comparison](#pretraining).
- **Analysis.** The October hERG Ki example checks the reporting code. Verify the [first December tables](../PAPER_2_ANALYSIS_HANDOFF.md) against actual predictions. Reconcile the final task list, sample counts, metrics, excluded comparisons, folds and uncertainty before writing the takeaways.

## Paper 3

[Outline](../PAPER_3_OUTLINE.md) · [Noise experiments](../PAPER_3_NOISE_EXPERIMENTS.md) · [Detailed checks](paper3.md) · [Figures, tables and evidence](../PAPER3_IMPLEMENTATION/26_paper_3_results_register.md)

**19 of 22 types have entries at `1e8bd145`. All 22 have entries on the Mac.** For the 30 existing tasks, both plans have 180 similarity calculations, 800 noise calculations on fold 0 and four comparisons across tasks. Activity cliffs account for 56 calculations at the ARC revision and 96 on the Mac. That makes 1,040 and 1,080 respectively. Both plans also have 800 later noise calculations. Individual N44 requests can change the totals.

### Which representations capture similarity?

| Result | Planned in each version | Outstanding evidence |
|---|---:|---|
| `s01` · Single representations | 30 | Check held-out Spearman correlation between distance and absolute label difference. The [historical comparison](paper3.md#which-distance-results-can-be-compared) and [input checks on six Mac tasks](#which-files-do-the-first-experiments-need) passed. The [private ARC check](#herg-ki-distances-on-arc) passed in 123.4 seconds. Compare the inputs before interpreting the differences from the Mac. |
| `s02` · Hybrids against single representations | 30 | Choose the single representation on training samples. Match the held-out pairs, distance and weighting. Show correlation and actual feature counts at each budget. |
| `s05` · Predict from neighbors | 30 | Check the fixed Manhattan distance, five neighbors and inverse rank against selection on other folds. Show how many options were available, eligible binary and count distances and five binding free energy results. Resolve the extra selection rule. The [Mac report](paper3.md#distance-and-prediction) now separates the features chosen by each model and the scores chosen on other folds. Check them on ARC. |
| `s08` · Which budget works best? | 30 | Compare prediction, nearest-neighbor prediction and distance on the same eight budgets. The [extra Reduced kNN search](searches.md#the-extra-knn-search-in-s08) runs within S08. Verify the selected methods, ties, differences and direction on ARC. |
| `s10` · Weight by importance | 30 | The [local check](paper3.md#distance-and-prediction) compares the saved exponent and scaling with the request. Check the first result on ARC. Match identical features for kNN, support vector regression and models with the four neighbor features. Count Gaussian process fits at a bound separately. Check the q-RASAR implementation against its reference. |
| `s09` · Compare across tasks | 30 | Read last. Recompute the differences from S02, S05 and S08 for each matched fold. Keep S10 separate. Repeated values in this summary add no observations. |
| `hybrid_metric_scores` · Which hybrid captures similarity? | 1 | On hERG Ki, Caco-2, QM9 gap and LogD, match the five hybrids, actual budgets, measures, coefficients, folds and repetitions. Rank only on nearest-neighbor prediction, MODI, share of violating pairs and BEDROC. |
| `hybrid_metric_recovery` · Recovery after changing labels | 1 | Read the preceding scores. Match the exact Gaussian noise and outlier examples, detector, ordinary cleanup, Cliff put-back and inner folds. Keep agreement with ECFP4, cliff AUROC and recovery separate from ranking. |

**Across experiments.** Check the prediction and similarity searches independently. Verify which hybrid supplies neighbors and which supplies prediction features. Recheck the group assumptions behind the binary HER2 similarity exclusion on real training scores. The three-class task has a separate limitation. Confirm sample identities, splits and weights, including both Adams random splits and repeated measurements. Keep S04 and S06 out of the count of the six similarity experiments.

### Can we detect and correct noisy labels?

Each count below applies once to fold 0 and once to the later work. Each later calculation covers folds 1–4 together. Preserve fold 0 results separately. Compare untreated, treated and original labels on the same test samples. Keep known label changes, clean controls and shuffled controls identifiable.

| Result | Planned per set of folds | Outstanding evidence |
|---|---:|---|
| `n43` · Train with noisy labels | 170 | Verify the nine methods and weighted hybrid. For 24 regression tasks, reconcile fixed model settings with [two comparisons](paper3.md#how-many-fits-do-the-two-model-comparisons-add) that each used 63 fits to select settings in a local example. Check the Gaussian process noise estimate and missing importance methods for the additional Fast DNN search on Ang2 and Koenig binding. |
| `n44` · Detect and clean | 170 | Verify each detector, cleanup, pairing, cutoff, shuffled comparison and how many labels changed. Keep the separate cutoff sweep and selected variants visible. Check both put-backs separately from formal activity cliff criterion 4. |
| `n45` · How well do detectors work? | 170 | Check known flag content, requested and achieved precision, recall, AUROC, average precision and precision at k against chance. Locate the first gain for each cleanup and check clipping and the wider-error formula. |
| `n46` · Match the correction to the source | 157 | Distinguish measured from simulated clipping. [Check the individual scores before reuse](paper3.md#what-can-go-wrong-even-when-the-total-matches). Check constant lift, truncated-normal mean, censored EM, own lift and deletion, plus source and repeat corrections. Include the separate task-level results. |
| `n47` · What does noise change? | 133 | Check all four combinations of original and altered labels for feature selection and training. Verify selected features, stability, model, samples and SIMEX results. A file with only three combinations is incomplete. |

- **Missing fits and scores, 27 December.** [Four local interruption checks](paper3.md#missing-fits-and-scores) recovered one fit apiece. Check those results against the first ARC files for N44 and N46. The cutoff examples used temporary choices.
- **The first 124.** There are 31 standard calculations each on hERG Ki, Caco-2, QM9 gap and LogD, already included in the 800. The [fold 0 report](../tests/experiments/papers/review_fold0.py) can isolate these four tasks. Only [24 standard N44 results](../PAPER3_IMPLEMENTATION/23_AC_ledger_checks.md#standard-cleanup-review-for-criterion-4--26-december-2026) are needed for the separate cleanup check. The 26 December ARC record listed all 24 as pending. Verify matched controls, weak or indistinguishable methods and variation between refits.
- **Checking the review on 26 December.** In a synthetic LogD example, a stale completion marker let the report print four scores when the ledger lacked the record of which labels the search used or how the hybrids were used. The worker refused to start later folds. The [updated review](../tests/experiments/papers/review_fold0.py) now withholds the scores in both cases, as it already did for missing augmentation choices. All four scores were available with matching records. The [tests](../tests/test_papers_fold0_integrity.py) also change each record and check that the terminal prints no partial results. The 153 local checks of the reviews, saved results and activity cliff comparisons passed in 48.94 seconds with 17 warnings. The logs beside the interactive master list are `reviewDifference26a.log`, `reviewDifference26b.log` and `latestReview26b.log`.
- **When to review.** The [ledger](../tests/experiments/papers/ledger.py) verifies the four tasks, then checks each later calculation against its own fold 0 files, training records, Reduced search and hybrid roles. Later folds have lower priority. There is no separate approval switch for them. Report the 124 as soon as they are verified. Do not assume a pause for discussion. If a pause is needed, settle it before the later folds can become eligible.
- **Selection under noise.** Adelaide confirmed on 26 December that both searches should compare hybrids using the changed training labels. [Checked on the Mac](searches.md#what-happens-when-paper-3-changes-training-labels) with hERG Ki. Confirm on ARC that the earlier validation scores cannot be mistaken for the new ones. The final test keeps its original labels.
- **Coverage.** N43–N45 cover all 30 tasks. N46 and N47 cover 24 regression tasks. Check all applicable conditions, levels, repetitions and flip rules. Resolve the three entries per set of folds for asymmetric binary flips on three-class HER2. Preserve the reason any score is undefined. Check the original labels for all three computed QM9 properties as a control and their special treatment under added noise.
- **Groups and measurements.** Check repeated measurements separately from distinct inputs, including AbCoV KD and hERG IC50. Verify groups after every cleanup and when training resumes. Report [HER2 performance by mutation count](paper3.md#her2-by-mutation-count) for S05, S08, S10, N43 and N44 alongside each complete held-out fold. Keep undefined AUROC, missing predictions and a score of zero distinct.

### Activity cliffs

[Six criteria and decisions](../PAPER3_IMPLEMENTATION/25_AC_completion.md) · [Analysis](../PAPER3_IMPLEMENTATION/22_AC_results_analysis_plan.md) · [Checks on saved results](../PAPER3_IMPLEMENTATION/23_AC_ledger_checks.md) · [Local settings](../tests/experiments/cliffs/CLIFF_SETTINGS.json)

**One shared set of training definitions feeds six questions.** Compare the seven representations, coefficients, fixed cutoffs and shares of pairs on matching folds. Check the actual gaps and counts, equality at the cutoff, repeated molecules and how often definitions disagree. Reconcile the coefficients with the four-task similarity comparison. Keep the exploratory settings work separate from the evidence for each criterion.

| Result | `1e8bd145` | Mac | Outstanding evidence |
|---|---:|---:|---|
| `cliff_sets` · Training definitions | 14 | 14 | Build the pairs once for each fold and definition. Keep both molecule and pair identities, achieved gaps, similarity and cliff shares. Verify the chosen coefficients and representations. |
| `definition_agreement` · 1. Agreement | 14 | 14 | Check Matthews correlation against each of the three ECFP4 Tanimoto references and MoleculeACE. Keep comparisons with different references separate. |
| `coefficient_overlap` · 2. Do coefficients find the same cliffs? | 0 | 14 | Match the representation and similarity setting. Compare Jaccard overlap for molecules and pairs separately. Identify disagreements that change a cleanup. |
| `error_by_cliff_status` · 3. Does prediction error increase? | 14 | 14 | Verify Adelaide’s “option 1” on ARC. Apply the training rule to measured test activities after prediction. Compare flagged, remaining and all molecules from one fit. Show sample counts and RMSE, or AUROC for binary hERG. |
| `cliff_aware_cleanup` · 4. Does keeping cliffs help? | 14 | 14 | Wait for verified standard N44 results and the detector and cleanup choices. Compare untreated, ordinary cleanup, Cliff put-back and Random put-back. Match counts actually restored, training molecules and definitions. |
| `substitution_effects` · 5. Predict the effect of a substitution | 0 | 13 | Follow the [recorded choices](../PAPER3_IMPLEMENTATION/27_substitution_conflicts.md) for all continuous tasks. Verify RDKit single cuts, smallest eligible change, three radii, scaffold folds, signed change and MAE. Match common support, all predictable pairs, fallbacks, conflicts and 100 random controls. |
| `prediction_intervals` · 6. Are intervals more reliable? | 0 | 13 | Verify 80%, 90% and 95% target coverage against actual coverage and width at fixed predictions. Check [scaffold separation](../PAPER3_IMPLEMENTATION/23_AC_ledger_checks.md#calibration-evidence--26-december-2026) in training, calibration and evaluation. Verify the [recorded interval settings](../PAPER3_IMPLEMENTATION/07_progress.md#26-december-2026--criterion-6-local-settings-complete) on ARC, including ten calibration folds and intervals withheld for insufficient support. Count availability before comparing common support. Keep Paper 2 C08 separate. |
| `opig_activity_cliff_qsar` · Three ChEMBL targets | 1 | 1 | Match D2, Factor Xa and Mpro to the reference results. Check molecule overlap, measured activities, per-fold RMSE and matched-pair Matthews correlation separately. Verify availability of the external predictions. |
| `opig_moleculeace_cliff_check` · Independent benchmark | 1 | 1 | The [private ARC check](paper3.md#resuming-the-independent-moleculeace-comparison) verified all five training folds for all 30 targets after resuming 11 saved targets. Check the 30 source files, 29 identifiers and supplied flags against the production record before reporting agreement. Track the other framework checks for construction, agreement, molecule prediction and pair classification separately. |

**[Array `14413218`](paper3.md#activity-cliffs) has its own work.** Nine main calculations and 18 comparisons of how to handle training labels use saved Pruned searches. The 28 December report lists the first three completed main calculations on hERG Ki. Check their outputs separately from Papers. [Spare time can serve Papers](#how-can-a-spare-allocation-reach-papers) after verifying the original work.

**Evidence still needed.** Three exploratory f42 timeouts left [288,735 measurements](../PAPER3_IMPLEMENTATION/26_criterion_4_partial_results.md). None used cliffs defined by a hybrid. Match the attempts, files and settings before using any. Check criteria 1, 3 and 4 before interpreting overlap for the remaining choices. Report what each omission would lose, including joint omissions. No exploratory selection supplies a final setting.

**Reading the results.** Match the [Paper 3 analysis](../PAPER3_IMPLEMENTATION/24_paper_3_analysis_handoff.md) to real ARC files. Verify the scores, missing comparisons, controlled changes, uncertainty and figures for each question. A successful example workbook checks the analysis code only.

## Pretraining

[Inputs and checks](inputs.md#what-remains-before-pretraining) · [ARC evidence](../PRETRAINING_CHECKS_2026-12-23.md) · [Fit requirements](../tests/experiments/papers/pretraining_ready.py) · [Mac and ARC pretraining review](codex://threads/01a29807-23ba-7ca0-94ae-4a83d9156b3a)

**Searches and training are separate.** Each of 11 prediction tasks needs five comparisons. The audit verified 41 of 55. The other 14 are accounted for below. The 220 planned calculations train the networks. None of the reports reviewed establishes a completed production training result. The 55 earlier searches with views left out are separate records. Check their purpose and saved evidence before counting any additional work.

| Task | Verified comparisons | What still needs checking |
|---|---:|---|
| hERG Ki, Caco-2, ADME HLM, RLM and MDR1, Mpro | 30/30 | Match the five saved comparisons per task to the current inputs and check all four training objectives. |
| hERG IC50 | 0/5 | All five hit time limits. The 29 December check counted 10,430 general scores. Fold 1 also had 50 of 180 Full DNN scores. The other four had no comparison file yet. |
| LogD | 3/5 | Folds 2 and 3 timed out. The earlier fold 3 report found 3,360 Pruned and 180 Full DNN scores. Verify what can resume in both folds. |
| D2 | 4/5 | Fold 4 had 3,312 general scores. DNN had all 180 Full and 128 Reduced. SVM had 75 of 240 Full and none of 128 Reduced. 293 scores remain in the comparisons. |
| Factor Xa | 4/5 | Fold 1 timed out under `14323472`. Of 2,040 comparison scores, 735 passed and 1,305 remain. Both DNN comparisons passed. LightGBM had 75 of 180 Full. Reduced LightGBM and both SVM comparisons remain. |
| QM9 gap | 0/5 | Recheck the shared build, QM9 exclusions and identities before five comparisons. Keep dipole moment and polarizability in the main papers. |

**29 December · `worker_check_MJ5v4XBw/saved.log` at 03:58:56 UTC.** Factor Xa pretraining fold 1 had 4,740 of 4,800 pruning scores and 3,200 general scores. Its separate original searches on folds 1–4 had 3,925, 4,075, 2,800 and 2,680 recorded scores. The hERG IC50 pretraining general counts on folds 0–4 were 2,300, 1,680, 2,125, 2,175 and 2,150. Checkpoint counts and general scores belong to different parts of each search. Reuse remains unverified.

At 04:15 UTC all 14 unfinished comparisons were eligible, including the nine timeouts and five QM9 first attempts. The 72-hour job can take D2 fold 4. Check the actual assignment before counting that comparison as running.

### What has to work before training?

1. **Select the same features for all four objectives.** Adelaide’s “Sure use full” applies here. Read the Full DNN at the best pruned budget for the task and outer fold. Confirm ties, all eight budgets and how Reduced was derived from training molecules. Match ordered feature indices. The comparisons omit augmentation, Mordred, graph kernel and DimeNet++.
2. **Match the two molecule lists to the tasks.** Recheck 35,734 exclusions, the corrected QM9 order and the activity rule, including repeated measurements. Verify both fixed lists, encoder inputs, versions, memory and disk space. Preserve existing task files when a code change gives pretraining a different feature directory.
3. **Check actual feature builds.** ARC verified four objectives on 512 molecules per list. On 26 December the separate SELFormer check verified 15 and 38 examples from the two lists, each with 768 features and no unknown tokens. The earlier 8,192-molecule functional group check covers targets only. Check a full GROVER calculation, all remaining representations, missing inputs and restart before relying on the shared files.
4. **Verify the first result and restart.** Check saved progress within a training fraction and during fine-tuning. Verify unchanged inputs can resume and changed ones cannot reuse previous predictions. Match validation loss, scaling on the samples used to update weights, stopping samples, model widths, matched folds, labels and results from scratch. Independently reproduce the held-out scores. The [new Mac output](inputs.md#can-the-saved-predictions-reproduce-each-score) reproduced all 35 RMSE scores in four artificial examples. Check this on the first real ARC result.
5. **Recount jobs for training itself.** Verify the first eligible task after all five comparisons, hardware, time and disk needs, then check coverage of additional work when released. Keep the existing results available while the remaining tasks catch up.

| Input list | Training objective | Calculations |
|---|---|---:|
| 1,059,058 ChEMBL 37 molecules | Predict activity with mean squared error | 55 |
| Same ChEMBL list | Reconstruct hidden features with mean squared error on hidden features only. Check the three masking levels and indicators. | 55 |
| 11,000,000 ChEMBL and ZINC15 molecules | Predict standardised RDKit descriptors excluding Ipc, with mean squared error | 55 |
| Same combined list | Predict functional groups with binary cross-entropy | 55 |

**What goes into the paper.** Verify the [recorded training choices](../PRETRAINING_ANSWERS_FOR_LEDGER.md) and comparisons with training from scratch and the released models on matching folds. Only the activity model supplies an activity score before fine-tuning. [Paper 2 inclusion](../PAPER_2_OUTLINE.md#if-the-hybrid-pretraining-works--conditional-nothing-assumed) remains conditional. A comparison with a released model trained on a different set of molecules cannot isolate the effect of the objective. Keep matched retraining and the November plan separate.

## Intake by dataset

[What each dataset needs](../PAPER2_DATASETS/before_the_sweep.md#record-for-each-prediction-task) · [All 18 Step 2 briefs](../PAPER2_DATASETS/step2.md) · [Technical checks](inputs.md) · [Model lists](../PAPERS_TONIGHT.md#sequence-models-and-importance-methods)

**[Interactive review](../PAPER2_DATASETS/interactive.md).** The interactive chat sends only the exact inputs and comparisons verified on ARC and, where required, HTC. [Crop, RoBo6 and BEANS bats](inputs.md#crop-robo6-and-beans-bats-on-arc), [DroneRF](inputs.md#dronerf-on-arc), [RML22 and the six nucleotide tasks](inputs.md#rml22-and-promoter-tata-on-arc) have reached Step 4 review for the tested inputs. No new sweep has opened.

**[Per-series checks are in progress](inputs.md#per-series-work-on-28-december).** These are 18 briefs. One can cover several prediction tasks and several ways to supply the inputs. Keep the current 39 vector tasks intact. A new dataset can require substantial input from Adelaide. It does not hold up the parts of either paper that use only the existing tasks. Keep new sweeps and entry into the papers on hold, including LSST.

**What the ledger can prepare.** Check each source’s data, split, metric and published comparison. Identify complementary views and models from that problem, including custom features, learned features and possible augmentation donors. Check what information is available at prediction time. Verify sample order, groups or dates, direct sequences and transformed vectors, folds, settings, the actual fitting code and the planned fit names. Test the worker, saved result, failed fit and restart in isolation. Preserve earlier registrations and results.

**What needs Adelaide.** Bring back one task with its evidence, time and quality, including the comparisons that failed. Identify anything needed from her to obtain or define the data. Resolve what to try, which views and donors to use, the top two models where applicable, exceptions and whether the task belongs in the paper. Compare new tasks to the published split separately from the papers’ folds. A missing number stays missing until investigated.

**Skipped checks on 27 December.** The report recorded 162 skips for four datasets. Crop has 135, FI-2010 has 24, RoBo6 has two and LSST has one. Revisit them with each intake. A skipped local check says nothing about the score of a model.

### Initial sweep status

- 31 Dec · [Crop](crop.md#first-10800-second-key-on-arc) passed one 200-tree QUANT check. ARC verified 660 CPU fit keys and five training-only splits. No initial fit released.

- 29 Dec · Initial sweeps held. Review S (per-series) only. LSST held. T waits for the default models, including per-time-step tasks converted to vectors.
- [ARC 14433229](../PAPER2_DATASETS/interactive.md#passed-on-server) · all 9 CPU checks passed after retry for Crop, RoBo6 and BEANS bats. Step 4 review starts with the Crop sequences. The Crop vector score is diagnostic. BEANS bats used temporary registration.
- Two further RoBo6 fits with additions passed. A 21-feature starting score is missing.
- [DroneRF](inputs.md#dronerf-on-arc) · 14 diagnostic fits and 2 saved-result checks passed. Step 4 review only.
- [RML22 and six nucleotide tasks](inputs.md#rml22-and-promoter-tata-on-arc) · 3 and 12 diagnostic CPU fits passed. Temporary registration. Step 4 review only.

### Work with isolated checks

| Brief | Next evidence needed |
|---|---|
| [LSST](../PAPER2_DATASETS/lsst.md) | S · [Step 4 preparation](lsst.md). Both tasks held. Nine Mac checks on 14 objects. Correct predictions with context 5 → 8, with excursions 3 → 3, with visit spacing 5 → 5. One view gave 12,102 and 12,152 features on two training splits. Full encoder files verified. Review inputs and settings, then verify predictions, memory and time on the server. Preserve the original forest and archive comparisons separately. |
| [Crop](../PAPER2_DATASETS/crop.md) | S · [Step 4 review received](inputs.md#crop-robo6-and-beans-bats-on-arc). The Mac checked a [closed list](crop.md#closed-ledger-for-the-training-only-check) of 660 standalone sequence fits on the 7,200 archive training samples. A separate private Mac check of raw QUANT passed with 34 seconds of fitting. [ARC 14441923](crop.md#first-10800-second-key-on-arc) matched all five training-only splits. The 200-tree QUANT check on raw fold 0 gave 1,046 correct of 1,439 in 25.84 seconds. Only one of 660 specifications ran privately. No release. The 330 additions need starting views. The earlier checks used the full archive. On those 4,899 validation samples, first differences with validity changed 3,013 correct predictions to 2,893. On ARC `14433229` both standalone views and the additions of first differences and recovery each passed. The vector test had 1,227 repeats among 4,800 held-out samples. Exclude the vector diagnostic from selection. Confirm validation groups, inputs, settings, measured widths, missing weights and paired additions before release. The archive has 2,753 test samples matching training samples. Report grouped and archive results separately. |
| [RoBo6](../PAPER2_DATASETS/robo6.md) | S · [Step 4 review received](inputs.md#crop-robo6-and-beans-bats-on-arc) for `83f9041e`. Hold both tasks. ARC `14433229` passed both standalone checks and two checks with additions. The vector comparison needs a starting fit on 21 features. The earlier fit used 42. Confirm whether the whole telescope pass is available at prediction. Check converted widths and compatible additions by fold. Verify groups, weights, source macro F1, the 16-bit CUDA comparison and accuracy separately. |
| [FI-2010](../PAPER2_DATASETS/fi2010.md) | T · [Step 3 received](../PAPER2_DATASETS/fi2010_step3.md). Hold all ten tasks for T defaults and approval, including vectors. Only the 10-event sequence and vector have all three matched checks. Verify stock boundaries, times, memory and label separation before any release. |
| [BEANS bats](../PAPER2_DATASETS/beans.md) | S · [Step 4 review received](inputs.md#crop-robo6-and-beans-bats-on-arc). Both tasks held. ARC `14433229` passed three checks using temporary registration. Preserve the released and grouped splits separately. Check audio timing, whole calls, fitted widths, additions and exact encoder weights. Both matched input checks passed. Shared registration remains unverified. Keep original windows and whole calls separate. |
| [DroneRF](../PAPER2_DATASETS/dronerf.md) | S · [Step 4 review](inputs.md#dronerf-on-arc) only. ARC 14433229 passed 14 diagnostic fits and 2 saved-result checks in 105.75 seconds with temporary registration. Detection tested separate and combined views, converted features, indicators and recovery. Type, mode and AR versus Bebop tested combined views only. Hold the full sweep for data, settings, metrics, shared registration and matching standalone fits. Receiver timing is unverified. The departure example gave zero tsfresh features. R-STSF needed 7 coefficients and had 6 at ten positions. |

### Work that still needs inputs or comparisons

| Brief | Next evidence needed |
|---|---|
| [WiSig](../PAPER2_DATASETS/wisig.md) | Check receiver membership, transmitters, recording conditions and data loading against the chosen comparison. |
| [RML22](../PAPER2_DATASETS/rml22.md) | S · Step 4 review only. ARC 14433229 passed 3 diagnostic fits in 26.97 seconds. Temporary registration covered additions to sequences and vectors and a separate conversion at `6dc812d5`. Revision `8bb35dec` still needs ARC verification. Confirm the release, class count, signal inputs and matching starting fits before reproducing scores. |
| [LOBench](../PAPER2_DATASETS/lobench.md) | Verify stock-specific fits, time boundaries, available inner dates and input history. |
| [Qlib CSI300](../PAPER2_DATASETS/qlib.md) | Reconcile history lengths, dates, membership and evaluation of each day’s ranking. |
| [MASTER](../PAPER2_DATASETS/master.md) | Check universes, dates and horizons. Preserve stocks without labels where attention uses them. Match daily rank correlations by date. |
| [Corporate bonds](../PAPER2_DATASETS/bonds.md) | Check bond order, weights, dates and the published comparison. |
| [Option returns](../PAPER2_DATASETS/options.md) | Verify all ten targets and the monthly refits, including when each input becomes available. |
| [VOLARE](../PAPER2_DATASETS/volare.md) | Obtain the panel and distinguish forecasts at a point in time from averages across a period. |
| [Daily yfinance](../PAPER2_DATASETS/yfinance.md) | The stock list, dates, adjustments and target need choices. Compare stock and ETF histories, conventional forecasts and learned views using only earlier inputs. |
| [Six nucleotide tasks](../PAPER2_DATASETS/nucleotide.md) | S · All 12 diagnostic CPU fits reached Step 4 review on ARC 14433229. TATA passed 2 diagnostic fits in 14.47 seconds. The other 10 passed in 73.05 seconds. Each used 16 training samples with temporary registration at `97896d2a`. Direct QUANT with GC and tabular RF with global GC only. Later fit keys remain unverified. Keep current vectors, including TATA LightGBM and DNN. Separately register `_per_series` and `_per_series_tabular` with separate searches and caches. Match samples, labels, groups and folds. Check held-out chromosomes 20 and 21. Cohn has [47 test samples sharing bases with training](inputs.md#rml22-and-promoter-tata-on-arc). Resolve grouping. Resolve subset, size, models and settings for sequences. |
| [Matbench](../PAPER2_DATASETS/matbench.md) | Match the six regression tasks to supplied folds and MAE. Check structure requirements. MODNet needs the selected tasks and their C02 results. |
| [ProteinGym](../PAPER2_DATASETS/proteingym.md) | Match assays, mutation identifiers and position splits. Verify residue features before convolution and compare the source models. |

**Before entry.** The [local registration](../tests/experiments/papers/model_sweep.py) covers six new inputs. The earlier explicit LSST fits retain their original implementation. Registration leaves the saved December plan unchanged. Follow the [five handoff checks](../PAPER2_DATASETS/before_the_sweep.md#what-to-send-to-the-ledger-chat) for each task. Compare the exact models, settings, views and donors from the reviewed initial fits with the actual search inputs, including whether the models can use those views together. Reject changed inputs on restart. Preserve unresolved fits and decisions on cuts. Check that a task has no hybrid search until its review is complete.

**Unresolved initial fits.** Once a task has an approved plan, `sweep-report TASK --needs` shows which measurements or ledger records need checking. An example on the Mac had six scheduled fits. Three matched the ledger. One failed attempt still had a valid score file, one file was unreadable and one was absent. The report showed all three discrepancies. Six matching files still left the model and view choices with Adelaide. No new task has been admitted.

**After entry.** Check the task’s own searches, C01 and C02, applicable comparisons and any changed group or transfer analysis. Reconcile figures, denominators and the final list of tasks. Recheck job coverage at each opening. Leave results with unchanged inputs intact.

## What is each calculation waiting for?

Revision `fe026d6c` adds a read-only report. `paper-results 2 --needs` lists the first unmet requirements for each comparison in the saved plan. For one comparison use `paper-results 2 --needs c21` or `paper-results 3 --needs n43`. The detailed report names the prediction tasks. It separates a closed paper from other missing inputs. It neither starts work nor checks Slurm. Run this on the server only once the [command](../tests/experiments/papers/paper_requirements.py) is installed there.

On 29 December the report found four missing Paper 2 comparisons and 40 missing calculations across three Paper 3 comparisons in a separate copy of the earlier plan. The report distinguishes work absent from the plan from work waiting for settings or inputs. Both saved files kept the same contents and modification times.

On 27 December the report found the four Paper 2 and three Paper 3 omissions on a local copy of the December plan. Adding 14 coefficient comparisons, 13 substitution comparisons and 13 prediction interval comparisons filled the three Paper 3 gaps. The settings and data for those comparisons still need checking. A single incompatible noise condition, `binary_asymmetric` on three-class Trastuzumab–HER2, was visible even when the other 169 N43 calculations were waiting for fold 0.

A separate planning test gave C03 one example group, proposed all 105 transfer directions, named both reaction tasks and named one Matbench task. All four missing Paper 2 headings could then appear in the report. Those 109 entries show how a list can look complete with unresolved inputs. None of the choices was made for the run. The six reports left all example records unchanged. The [requirement checks](../tests/test_papers_requirements.py) and related checks passed, 109 tests in that run.

### Can the independent experiments start before the new Pruned searches?

**29 December · local tests with artificial samples.** I ran C04 on all 26 tasks in the plan and S01 on all 30. Each used the task’s registered names and 60 artificial samples over five folds. All 56 saved results passed the ledger checks and stayed unchanged on restart. On the 24 tasks with both experiments, I checked 12 in each order. Both orders accepted matching folds. Changing one training fold in either experiment stopped the comparison in all 48 tests. This exercises the experiment code. The ARC examples on [hERG Ki](#herg-ki-distances-on-arc) used the real molecules.

All 78 C04 comparisons had a score with and without feature importance. For S01 I checked each of the 4,470 held-out correlations with SciPy, including the two- and three-class cases. The 894 means and standard deviations across folds matched to within `1e-12`. The check also reproduced the spread and the largest absolute correlation across the 200 label shuffles. See `simb81a`, `simb81b`, `simb81ca` through `simb81cf`, `integrate81b` and `spearman81a` on Seagate. The timings and individual scores are in `ledger_checks_20261224_1324/master26.teNTdglP/ac28/trial81.ngx7rlqs`. Keep them separate from the papers.

**Can the papers read all 56 results?** On a copy of the 39-task plan, both analysis programs read the artificial results. Paper 2 recovered 390 C04 comparisons across folds, 225 measured by RMSE and 165 by Spearman correlation. The 1,170 scores for the controls and the direction of every comparison matched. Paper 3 recovered 4,470 S01 correlations and all 894 summaries. The checks left the results, settings and attempts unchanged. See `analysis83a.log` and the [independent MoleculeACE check](paper3.md#which-molecules-were-in-each-training-fold).

**What happens after a time limit in S01?** In a private LogD test I changed one saved correlation to another number in its permitted range. The earlier restart accepted it and the five-fold mean changed from 0.014608 to 0.134125. The [Mac change](../tests/experiments/similarity/s01_similarity_baseline.py) checks a partial score against the representation, feature values, labels, groups, fold and ordered pairs. An altered, incomplete or older partial score without this check needs recalculating once. The finished result files are unchanged.

**Real hERG Ki check on the Mac.** I used outer fold 0 with 1,129 training molecules, 283 held out and all 39,903 held-out pairs. All 30 correlations and the full fold record matched the earlier Mac file. The calculation took 39.62 seconds. A restart using all ten saved representations took 5.41 seconds and repeated no label shuffles. Changing the Avalon cosine score in a private copy prompted just one representation to run again. It restored 0.0201017 in 9.25 seconds. The next restart took 5.39 seconds and repeated no scores.

The five new tests first exposed the problem. They passed after the change. I checked changed numbers, copied scores, missing checksums, missing distances and interrupted writes. Across the 30 artificial S01 tasks every result field apart from time remained identical. The two earlier worker proposals are unchanged. Verify the later [S01 change](../tests/experiments/similarity/s01_similarity_baseline.py) before use on ARC. See `resume81c`, `recheck82a`, `repeat82a`, `isol82a` and `herg82a`.

**The two versions read each other’s results.** On 28 December I ran C04 and S01 on the same 64 artificial samples with two views. All five main searches remained pending. I used the proposed worker and, separately, a copy of the newer Mac code. Every saved value agreed apart from the time of the run. C04 calculated feature importance on the training samples 15 times across three methods and five folds. It did no additional fits on restart. S01 also resumed. Each version accepted both files written by the other. See `pairEarly41a.log` through `pairEarly41d.log`. The next check needs the actual inputs on ARC.

**What the earlier ARC check could verify.** I used the 25 December version (`7359cb53`) to recreate C04 and S01 on those same samples. It accepted and resumed both files. It did not record which feature values and folds the experiments used. The newer worker correctly refused both. The earlier private progress report still called them complete. It also accepted a damaged S01 file in a local check.

The [revised check](../tests/slurm_scripts/papers_early_checks.py) recognises earlier files and keeps them unchanged. It checks both new files together, then checks the inputs against each completed original Pruned fold. Both experiments could agree with each other and still differ from the search. Tests caught that case for labels, features, held-out molecules and the graph features fitted on each training set. The new copies had the same scores as the older ones in this example. All 24 files were unchanged on verification. See `earlyOld41a.log`, `earlyFit41b.log` and `upgradeFiles41a.log`. The new [ARC command](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) passed 18 local report checks including timeouts and incomplete comparisons. The real ARC inputs still need checking.

The two distance experiments use the original inputs. C04 compares distances with and without feature importance weighting in Paper 2. S01 compares distances between held-out molecules with differences in their labels in Paper 3. Neither experiment has to wait for capped and uncapped Pruned searches.

On 28 December the first combined worker let the whole of Paper 2 open with only the original Pruned searches. The separate Mac checkout already prevented that. The revised copy now checks the required methods before opening either whole paper. Earlier searches and their saved results remain readable.

I used a temporary plan for all 39 tasks and supplied views for hERG Ki. The [test](../tests/test_papers_update_check.py) tried to open each paper before and after opening C04 and S01. The four requests to open a whole paper left the settings unchanged. The queue preview for C04 and S01 matched the work available in that plan, both before and after adding the 310 Pruned searches. With all three methods planned, the test could open both papers. Each prediction still needs its own inputs and verified scores. See `testIndependent29before.log`, `testIndependent29currentb.log` and `trialRoll29ang2.log`. No changes were applied on ARC.

## Checks on the list

### What the Mac checks covered

**29 December · [C01 and C04 recovery](paper2.md#can-a-restart-detect-a-changed-score).** Both retained seven completed calculations after an interruption. Their results and S01 agreed on the same 60 artificial samples. The checks cover saved values and their inputs. These changes are local and separate from the earlier worker reviews.

**29 December · pretraining in Terminal.** `python3 -B tests/experiments/papers/master_list.py --folds pretraining` reads the [55 dated comparisons](pretraining_folds.tsv). It keeps them separate from the [195 original Pruned folds](original_folds.tsv) and the 220 training calculations. `--task chembl_qsar_fxa` shows both sets of searches on Factor Xa. The 134 tests in `master84a` covered the 39 individual task reports, the dated copy, the nine exact [timeouts](timeouts_28_dec.tsv) and the five first attempts on QM9 gap. A change to the date, task list, a status total or eligibility stopped the report.

**28 December · prediction after selection.** [C02](paper2.md#does-c02-use-the-selected-features) and the [similarity checks](paper3.md#did-the-prediction-use-the-features-the-search-selected) now test the selected features as well as their number. `c02pred42a.log` and `c02pred42b.log` show the changed feature before and after the correction. `tri43a.log` and `first43a.log` record all four artificial examples. `c02suite42a.log` has 380 passing tests, `sigtests42a.log` has 101 and `further42b.log` has 389. These checks overlap. The last group gave 505 warnings including undefined correlations, fitting and convergence warnings, default or unfilled budgets and equal division when all scores were zero. These checks did not change any search or restart a production fit.

**28 December · initial fits.** The [input review](inputs.md#per-series-work-on-28-december) lists the seven saved example scores, splits and times after the device changes. The [preview checks](../tests/test_papers_sweep_preview.py) compared the proposed shared release with supplied lists, including changed fit limits, unplanned tasks, duplicate names and edited settings. The [routing checks](../tests/test_papers_sweep_resources.py) include CUDA feature calculations for a CPU model. The Mac queue and the preview agreed for the six new example tasks and for a separate mixture of CPU and CUDA requests. The proposed antibody worker contains none of the new per-series changes. No initial sweep has been released.

**27 December.** I matched test names to their last recorded outcome across separate short runs. Each test counts once. The scripts ran at different points during the work. A change to a shared file still requires checking its users again before deployment.

| Local checks | Passed | Skipped | What remains |
|---|---:|---:|---|
| Papers ledger and experiments | 4,400 | 162 | Check the live plan, inputs, worker and saved results on ARC. |
| Reading Paper 2 and Paper 3 results | 441 | 0 | Check the results as they arrive on ARC. |
| Pretraining | 352 | 0 | Check the seven ARC edits and the production inputs. |
| Queue | 45 | 0 | Recheck the actual jobs after opening each set of calculations. The local checks used example Slurm responses. |

The [ledger](../tests/experiments/papers/ledger.py) checks covered 212 test files. I excluded one test that invokes the command which rewrites the settings. A separate run covered 155 Paper 2 and 286 Paper 3 checks in 26 files (`groupReadersAfter.log`, 114.00 seconds). The 162 skipped checks cover Crop (135), FI-2010 (24), RoBo6 (2) and LSST (1). They require files, software or a separately requested run. None of these checks authorises a new dataset, worker update or experiment. The records in `ac27/evidence.json` and `ac27/ptnames.json` beside the Mac reader link individual checks to their logs.

### Where each result goes

**Mac check on 27 December.** I loaded the programs named by the two paper plans in a separate copy and checked the result locations against the ledger. I used empty files for each calculation, including the later noise folds. All 877 Paper 2 paths, 1,080 initial Paper 3 paths and 800 later paths matched. No two calculations shared a file. The check used the Paper 2 worker’s own task setting for hERG IC50. No data were fitted. The four Paper 2 comparisons still awaiting a plan cannot be counted here.

I repeated this check after the change below. All 2,757 paths still matched. I then put a second file in a different directory for every result located by its experiment prefix. The ledger caught all 644 Paper 2 and 1,780 Paper 3 conflicts. The other 333 locations were unchanged. See `isolatedEntries27c.log` and `entriesRelease27a.log`.

**Two copies of a result.** A test run with a valid hERG Ki C02 backup and an incomplete current file passed verification because the backup folder came first alphabetically. The [Mac ledger](../tests/experiments/papers/plan.py) now reports both folders when they contain the same task, experiment and condition. A worker checks before fitting and again on completion. A restart cannot accept the first copy. Different tasks, different conditions and the later noise calculations remain separate.

The hERG Ki example passed with the intact result alone. The audit checks covered C02, S01 and N44 before and after the fold 0 review. The worker checks for copies once it has identified a dataset. The separate MoleculeACE check still rejects a stale input report before fitting. See `dup27a.log`, `dupAfter27a.log`, `groupCheckDuplicate.log` and `groupCheckAfterInputsB.log` beside the Mac reader. This was a local test. No duplicate was reported on ARC. Check the wider update separately from the [antibody preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc).

### Which changes need checking on ARC?

**28 December.** All 2,757 locations still match the files the programs would write. That covers 877 Paper 2 calculations, 1,080 Paper 3 calculations and 800 later noise calculations in the proposed plan. The test also detected 2,424 duplicate files. The check used a separate copy of the code. It verifies where the programs would save their results and how they check for copies. The scientific results still need checking as they arrive.

Keep the proposed worker separate from the wider changes. The tests of the list and analyses loaded 128 project files and the experiment programs loaded 180. The two checks overlapped, giving 237 distinct files. Compared with `1e8bd145`, 119 were identical. Fifteen matched the [proposed worker](antibodies.md#checking-the-changes-together) exactly. Ten of the files the update touches had further changes on the Mac. Another 93 differed outside the update, including 35 new files. This comparison uses the checked-in ARC revision. Preserve the eight local ARC edits and check the actual imports there before use. See `sourceSmoke40a.log`, `entries40a.log`, `release40a.log` and `ac28/source_check_te2_1x0h/loaded.tsv` beside the Mac reader.

**Earlier check on 27 December.** The Mac test of the list, searches and analyses loaded 120 project files. Importing the experiment programs used 171. The two checks overlapped, giving 228 distinct files.

Compared with `1e8bd145`, 137 were identical and ten matched changes in the [limited worker update](antibodies.md#checking-the-changes-together). Three also had other changes on the Mac. These are `_shared.py`, `papers/audit.py` and `papers/worker.py` under `tests/experiments`. The duplicate check is one of those additional changes. Another 78 files differed outside that update, including 26 new files. The seven local pretraining edits on ARC need comparing separately.

The calculation names, result locations and lists of imports matched the earlier check (`releaseUnion27a.log`). The two lists and file digests are in `ac27/source_check_mp5txqb1/review.tsv` and `experiment_review.tsv` beside the Mac reader. The tests used a copy of local source files without project data. They loaded no code from the original checkout. They do not identify every file a production fit will need. The [C21 restart check](paper2.md#what-do-extra-features-add-to-the-same-starting-point) ran separately after this comparison. The wider update still needs its own ARC checks.

### How can a spare allocation reach Papers?

Keep [spare jobs](../AGENTS.md) queued. A waiting job for a different study still owes that study its original calculation. Check the assignment, lock, inputs and results first. For [array `14413218`](paper3.md#activity-cliffs), the [original worker](../tests/experiments/framework/f45_workers.py) checks its own work before the [Papers worker](../tests/experiments/papers/worker.py) can use the time left. Keep both sets of results. Only count the work that each worker actually takes. No transfer from that array has been confirmed on ARC.

[Slurm](https://slurm.schedmd.com/squeue.html) can show the same job as an array number and index or as a single allocation number. The Mac code uses the allocation number when matching the running calculation and the array number and index when asking for its time. Otherwise one job could be mistaken for another. In a local example, a job with 45 seconds left read 12 hours from another one.

The corrected worker used the 45 seconds and took no attempt. An unknown time with no earlier deadline or a conflicting record of the worker version prevented a claim. With one hour remaining, the standard worker completed one artificial calculation after the original calculation finished, including when the original result was already saved. Both original files and the Papers settings stayed unchanged. All 147 local tests passed, including three simulations of the transfer. See `clock45a.log`, `conflict45a.log` and `conflict45b.log`. These changes came after the first private ARC preview. Verify an actual transfer before relying on the extra time.

**The current [worker check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) includes the corrections.** The [five transfer tests](../tests/test_papers_array_transfer.py) exercise the same worker with saved or newly completed original work. The version and time checks also cover the other allocation, conflicting times and missing information. The test used simulated Slurm reports. No running array on ARC has been changed.

The [combined version](../PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes) passed 924 distinct tests in 34 files. All 169 imports were accounted for. The 29 tests of job arrays and transfers include the separate activity cliff helper. The 98 checks of the Mac instructions are separate. No calculation from a spare allocation has been counted as finished on ARC.

### Comparing the saved plan

**30 December, 01:28 UTC · [live ARC count](../PAPERS_TONIGHT.md#are-enough-jobs-waiting).** The 310 additional searches bring the total to 505 Pruned searches. Of the 383 calculations ready across all open work, 366 were Pruned searches, 14 were pretraining comparisons and three were builds. There were 135 waiting jobs. The preview requested 248 additional 48-hour jobs and no additional long job. There is no receipt for those 248 in this report.

**If only part of a request goes through.** In a [private check of the ARC queue program](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/capacity312a.log) I used the reported counts with artificial jobs and durations. After 100 confirmations and one missing reply the program stopped. When the 101st job appeared, a new preview asked for 147. The older requests were refused. With all 248 present it requested zero. Removing the only 72-hour job produced a request for one long job. An unconfirmed reply can still mean a job was accepted. Check Slurm before resubmitting.

**28 December · can D2 actually start?** The [Mac queue summary](../tests/experiments/papers/worker_queue.py) now names the longest known time requirement in each memory class. If only one pending job has enough time, the report names that job. Such a match does not reserve the job. A fresh start with no measured time can still take longer. The report uses the current time limit from Slurm where available and compares it with the worker requirement plus the 300 seconds for setup and verification.

With a simulated requirement of 205,091 seconds, a job with 205,391 seconds available did not qualify. One extra second was enough. A held job and an already running job were both excluded. The tests also cover duplicate listings, changed limits, different runs and larger memory requests. All 63 [queue checks](../tests/test_papers_worker_queue.py) passed in `limit33a.log`. The example uses the rounded D2 requirement from the submission preview. The actual match depends on the measured time in the ledger.

**28 December · slow checks of eligibility.** The [queue command](../tests/slurm_scripts/queue_ledgers.py) and [progress report](../tests/experiments/papers/job_progress.py) compare the saved job update with the time the ledger was read. A 601-second delay checking eligibility did not turn a recent update into a warning. Without a further update, the next report flagged the stale job. A changed attempt required a new count. All 108 local checks of job progress, queue commands and the worker preview passed in `age33b.log`. These two changes are in the Mac checkout. The submitted jobs, the earlier queue copy on ARC and the separate 41-file worker check have not changed.

**A slow score check could cause a false job warning.** The report read a job update, checked the scores and only then measured the age of the update. A simulated score check lasting 601 seconds turned an update 10 seconds old into a `CHECK JOB` warning in all three reports. [The proposed report](../tests/slurm_scripts/papers_tonight.py) checks the time when it reads the jobs. A later update on the same job no longer counts as a change to the work. A different job, attempt or result still requires a new count. The clock tests passed. See `beforeSlow30b.log`, `beforeBeat30.log` and `trial30advancea.log`. On ARC both warnings cleared at 16:28:10 UTC. The cause of those two warnings remains unconfirmed.

The [comparison](../tests/experiments/papers/master_run.py) checks each calculation by prediction task, step and name. The 4,626 entries include both kinds of augmentation where available. The comparison also counts C03, blueprint transfer, reaction fingerprints and MODNet separately. It reads the ledger and settings again before reporting. It does not verify scores or decide what to open.

On a Mac copy of the earlier plan, the ARC preview found all 750 differences. These were 400 Reduced comparisons, 310 Pruned searches with augmentation and 40 Paper 3 calculations. I replaced one hERG Ki fold with an unexpected fold. The report found both differences despite the unchanged total. It also rejected an isolated run. The run files stayed unchanged. See `guardedPlan27a.log`, 6.57 seconds. The 28 December ARC report `worker_check_FiKJVCUD/plan.log` then confirmed the 750 differences. The four separate Paper 2 counts were zero. Both paper switches were closed and no individual experiments were open.

**29 December, 15:55–15:56 UTC.** The [original Pruned report](budgets.md) has 62 verified folds. [Adams binding](../PAPERS_TONIGHT.md#arc-progress) reached its first search. Three FLAb builds remain. All 16 exhausted antibody searches matched the diagnostic checks. The latest count was 105 ready, 135 waiting. Earlier estimates below include work now on hold, and describe the files and queue at the time of each check.

**29 December · earlier check before Ang2.** The ARC check `worker_check_MJ5v4XBw/report.log` counted 117 ready calculations and 135 waiting jobs. The first 15 reviewed retries brought demand to 132. With C04 and S01 the same report counted 181 ready, 46 beyond the waiting jobs. The later Ang2 check matched one more failed fold. No retries were released.

**04:15:36 UTC · 115 ready and 135 waiting.** The [Mac simulation](../PAPERS_TONIGHT.md#are-enough-jobs-waiting) now uses the later count of 97 original searches, four FLAb builds and 14 pretraining searches. With all 16 retries including Ang2, 131 calculations could start. Opening C04 alone after the retries would give 154 ready, or 19 beyond the waiting jobs. S01 alone would give 157 ready, or 22 beyond. Both together would give 180 ready, or 45 beyond.

The estimates below count calculations beyond those 135 jobs. Reading across gives the effect of opening the two distance experiments (C04 and S01), then the single-view predictions (C01) as well. C01 still needs the training decision.

| What opens | Without the three experiments | With C04 and S01 | With C04, S01 and C01 |
|---|---:|---:|---:|
| Current work alone | 0 | 29 | 64 |
| Current work and 16 reviewed retries | 0 | 45 | 80 |
| Current work, 16 retries and capped and uncapped Pruned searches | 266 | 315 | 350 |

The four missing FLAb builds held 40 of the 310 additional searches. C04 added 23 calculations, S01 added 26 and C01 added 35. The simulation used the supplied job counts and queue order. Only D2 fold 4 was assigned a measured time requirement. Some completed fold identities were examples. The proposed worker and a copy with the additional input checks agreed on all 15 estimates. See `demand66a.log` and `demand66b.log`. Recheck eligibility and wall time on ARC before adding jobs.

**29 December · checking all three together.** The [new preview](../tests/slurm_scripts/papers_first_experiments.py) checks the completed hERG Ki C04 and S01 examples and the independent MoleculeACE result. It can use the 30 private source files to count what would become ready without copying anything. A release rechecks the installed worker and the input files. Only the 30 CSV files can carry over. Production still needs its own result.

**29 December · ARC results received at 05:51 UTC.** The [combined check](../PAPERS_ARC_NEXT.md#check-added-features-on-herg-ki) verified the saved examples, the three reports of 16 failed searches including Ang2 and the actual queue. For 135 waiting jobs there were 115 ready calculations, 131 with retries, and 181 with retries and the three experiments. Matching times were unavailable for 102, 117 and 167 respectively. The last alternative leaves 46 beyond the waiting jobs. No retry or experiment opened.

These totals match the separate Mac test `dem73a.log`. The [queue command](../PAPERS_ARC_NEXT.md#queue-ahead-on-arc) counts spare jobs towards the 66 needed for the proposed work. The Mac check `ahead74a.log` gave 46 more jobs with 135 waiting and zero with 181 waiting.

**What does opening MoleculeACE add?** One calculation covers the 30 targets. The table above excludes it. With this comparison open, the 04:15 counts would rise from 115 to 116 ready, or 132 with all 16 retries. Adding C04 and S01 to those 132 gives 181 ready, 46 beyond the 135 waiting jobs. Adding the two extra Pruned searches as well gives 451 ready, 316 beyond. Including C01 gives 486 ready, 351 beyond. These are alternative totals.

On the Mac, the proposed worker accepted an artificial example with ten molecules per target. The preview left all files alone. Opening the comparison copied only the 30 checked input files and kept all private scores separate. Repeating the command changed nothing. See `withFiles68c.log`. The [private ARC comparison](paper3.md#resuming-the-independent-moleculeace-comparison) has finished. The production comparison remains closed.

**How many more jobs would the next experiments need?** On 28 December, ARC accepted the [16 jobs](../PAPERS_TONIGHT.md#are-enough-jobs-waiting) including one for 72 hours. The last reading before submission had 124 waiting jobs and 125 ready calculations. All 15 advance jobs would have work if the 15 reviewed retries opened and the other counts held.

A local check used the 16 job numbers, the last 124 waiting jobs by count, the two active searches and the 47 remaining timeout retries. It tested all 512 combinations of zero to 15 accepted medium jobs, zero or one accepted long job and zero to 15 released retries. As each retry opened, the advance count fell by one. The preview counted each job once. See `aheadDemand30a.log`.

The following estimates assume all 140 jobs remain waiting. Each line includes the 15 reviewed retries. Each calculation is matched to a different waiting job. A job can finish several calculations. The test used the measured requirement for D2 alone and examples for the identities of some completed folds. ARC lacked matching times for 113 of the 125 ready calculations. Use the [live report](../PAPERS_ARC_NEXT.md#check-the-queue-after-submission) before requesting more.

| Work allowed to start | Ready calculations in the example | Beyond 140 jobs |
|---|---:|---:|
| Current work and the 15 retries | 140 | 0 |
| Also C04 and S01 | 189 | 49 |
| Also C04, S01 and C01 | 224 | 84 |
| Both Pruned additions, no paper experiments | 410 | 270 |
| Both Pruned additions and C04, S01 and C01 | 494 | 354 |

The 49 distance calculations include 23 C04 and 26 S01. C01 adds 35 tasks. Of the 310 additional Pruned searches, 270 could start in the example and 40 needed the four FLAb builds. This example predates the 310 additional Pruned searches. The paper experiments were still closed in the 30 December report.

**Which calculation gets the longer job?** At 15:40 UTC on 28 December, D2 pretraining fold 4 needed more than 205,391 seconds including setup. A 48-hour job cannot take it. Asking for a 72-hour job alone leaves a risk. On the Mac, when that job started first, the ARC worker code took Factor Xa and left D2 waiting. When it started last, all 126 calculations got a job.

With the proposed worker, the longer job took D2 when it started first, 63rd and last. All 126 assignments were distinct each time. When a shorter request for this run is visible, a general long ARC CPU job looks first for eligible calculations needing more time. If none fit, it follows the usual order. This gives D2 priority in that example. It does not reserve a job or guarantee completion. The separate queue command leaves the worker unchanged.

The Mac example used 125 requests for 48 hours and one for 72 hours. It reproduced the local change to `plan.py` on `1e8bd145`, 48 recorded timeout claims and the reported D2 time requirement. The other timings and Slurm responses were examples. The seven private ARC pretraining files were unavailable. See `longMatch28a.log`, `longCheck28a.log` and `longTests28b.log`. All 84 checks passed. The queue command separately passed 62 checks and two sets of 11 and 34 checks. No live job was started by these tests.

**A job started between the two checks.** On ARC at 15:40:39 UTC, 125 jobs were waiting for 126 ready calculations. Mpro fold 1 was running on `14428431`. The second preview stopped during the start estimates. The [queue command](../PAPERS_ARC_NEXT.md#queue-ahead-on-arc) now matches each started ARC job to its attempt and time. A new job without a matching claim, a different calculation, changed settings or a different number or size of jobs invalidates the preview. The matching checks never change a claim.

**Mac rehearsal.** The earlier command reproduced both refusals. With the same artificial plan and the reported queue edit, 126 jobs waited for 127 calculations. After two jobs started, 124 waited for 125. The revised command requested the same one long job and 15 medium jobs from a simulated scheduler. Repeating it requested zero. Treating all 16 as newly running without matching attempts also stopped a repeat. All 62 worker queue checks passed. Logs `movingQueue28a.log`, `proofMoves28d.log` and `queueTransition28b.log`. The Mac did not have the seven local pretraining changes on ARC. No ARC submission confirmed.

**28 December · queue check before submission.** With 126 jobs waiting for 127 calculations, preview `473c7a6f555263ac` proposed one 72-hour job and 15 advance jobs of 48 hours. ARC estimated starts on 4 February 2027 at 22:48:30 and 5 January at 10:21:31 respectively. At submission only 125 were waiting. The check stopped and submitted nothing. Of 127 calculations 114 lacked matching times. The D2 pretraining comparison on fold 4 needed longer than 205,391 seconds under the matching rule.

**ARC on 28 December at 04:27:11 UTC.** Rematching the [48 different timeout attempts](timeouts_28_dec.tsv) to the plan gave 35 original folds, four builds and nine pretraining comparisons. The 39 first, eight second and one third attempts used 3,318,145 seconds in total. Earlier attempts and time left to finish are excluded. Factor Xa main fold 0 is the third attempt. See `receiptReview28a.log`. ARC confirmed 127 calculations eligible with the changed order. Of the 127, 114 lacked matching times. All 119 waiting jobs had work. Seven more calculations fit 48 hours. One needed longer. A follow-up received at 14:18 UTC agreed.

**Queuing ahead.** Once 127 simulated jobs covered the work, the old request for 15 more 48-hour jobs failed because a single calculation needed longer. That calculation already had a longer job. The new [preview](../PAPERS_ARC_NEXT.md#queue-ahead-on-arc) first covers ready work and then counts suitable jobs already waiting beyond the work. The advance count is a target. Repeating an unchanged request adds nothing.

The [Mac command](../tests/slurm_scripts/queue_ledgers.py) and [job matching](../tests/experiments/papers/worker_queue.py) passed 87 queue and progress checks and 45 command checks. On the 3,876-entry artificial plan, the transferred program matched 79 project imports against `1e8bd145`, the supplied priority edit and the archive. The seven private pretraining edits were unavailable. With one invented long duration and 114 unknown, 119 jobs covered 119 of 127 calculations. Asking for 15 ahead gave 22 regular jobs and one longer job. The exact printed submission command produced 23 simulated receipts. An unchanged repeat added zero. A preview with no advance allowance listed only the 15 surplus jobs. The actual longer task, measured time, starts and submissions require ARC output. See `mixedPreview28b.log`, `aheadTests28b.log`, `queueCliAfter28a.log` and `packLive28b.log`.

**Comparing queue readings.** A private LogD check lost two waiting jobs without a completion. The Mac report with `--track` now shows waiting jobs falling from three to one and uncovered calculations rising from zero to one. It also keeps the first valid reading after an interrupted write. Forecasts stay separate. All 81 tests passed locally and again in an isolated copy with the supplied queue edit. See `disconnectTests28d.log` and `queueIsoLate28a.log`. The installed ARC worker has not been updated by these checks.

**Checking job coverage.** The earlier ARC report counted 109 original searches and four FLAb builds ready. The queue order changed during verification. The [new preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) uses that change when counting pretraining comparisons. On a separate 3,876-entry test, the earlier priority order gave 113 ready calculations before the 15 retries and 128 with them. The new order gave 127 and 142 with all 14 remaining pretraining comparisons available. The [larger estimates](../PAPERS_TONIGHT.md#are-enough-jobs-waiting) include the first experiments or extra searches. The check used synthetic statuses, assumed valid input files and retry permissions, and used 119 waiting jobs with no measured durations. No run files changed. See `queuePlan28c.log`, 13.43 seconds. Actual job coverage requires a fresh ARC check.

**What happens as the four FLAb builds finish?** I checked all 16 combinations of finished builds on the same artificial plan, before and after the 15 reviewed retries and with or without the extra searches. Each finished build replaced one calculation with five original searches, or 15 with both additional searches open. With all four done and other work fixed, the original plan went from 127 to 143 ready, or from 142 to 158 with the retries. Including both extra searches gave 397 to 453, or 412 to 468 with the retries. These 64 checks in `afterFlab28a.log` measure what becomes eligible. They do not predict how many workers will still be available on ARC.

**Can we check this against the ARC version?** A separate Mac copy used `1e8bd145`, the proposed worker changes and the reported queue edit. Its `plan.py` matched the supplied checksum starting `a572004b05`. I applied the queue and FLAb reporting changes in this copy. The 77 queue and progress tests, 45 command tests and 38 early checks passed. All 118 imported project files matched the intended versions. See `queuePatch28a.log` and `queueIso28a.log` through `queueIso28c.log`. The earlier [ARC preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) is unchanged. The actual seven ARC pretraining edits and waiting jobs still need checking together.

**What happened when jobs took the work?** I assigned the artificial calculations to separate jobs using the ledger, without recording any new results. With the earlier order, the first 113 jobs took 109 searches and four builds. At that point the 14 pretraining comparisons could start. The next six took comparisons, leaving eight comparisons without jobs. With the edited order, the first 119 jobs took 101 searches, all 14 comparisons and the same four builds, leaving eight searches. With the 15 reviewed retries, both additional Pruned searches and C01, C04 and S01, jobs took 496 different calculations. The check used artificial timeouts and file checks and 48 hours per job. See `claims28a.log` and `claims28c.log`. No ARC work was started.

**Short terminal report on the Mac.** On the same artificial December plan, `queue_ledgers.py status --summary` reproduced 126 of 3,876 recorded complete and 3,750 remaining. It showed 113 ready under the earlier order and 14 more once jobs had taken that work. With the new order it counted the 48 simulated timeouts once each, giving 127 ready. Adding the 15 reviewed retries gave 142. The files stayed unchanged. See `capExample28b.log`, 12.26 seconds. The worker preview and installed revision `1e8bd145` use the earlier status command.

**Which calculations cannot start?** The Mac report now names each failed fold and groups folds with the same number of attempts. It counts every unavailable calculation once. In the earlier example, 3,587 were closed, 20 waited for views, 16 had failed and 14 waited behind earlier work. The 14 moved to ready after the priority change. The previous report had combined one and two failed attempts on the same task. See `waiting28a.log`, `waiting28b.log` and `capacityBreakdown28a.log`. All 35 [worker queue checks](../tests/test_papers_worker_queue.py) passed in `queueCounts28a.log`. The example used artificial failures. The name of the sixteenth on ARC still needs checking.

**Waiting job limits.** On 28 December a Mac check matched 103,950 combinations of time limits and required times against an exhaustive assignment. Changing one simulated limit from 48 hours to 12 left one of two calculations without a job. The earlier report still counted both from the original job names. The [revised check](../tests/experiments/papers/worker_queue.py) uses time remaining from Slurm when available. The reverse change also matched. A change during the final check stopped the submission. This test found no evidence about the actual time limits on ARC. See `queuesWall28a.log` and `queuesWall28b.log`.

**How much time is measured?** The ARC preview had matching times for nine of 113 ready calculations. On the Mac the [hours estimate](../tests/slurm_scripts/queue_ledgers.py) now separates the original, capped and uncapped searches and keeps the timing for each prediction task, experiment and pretraining objective separate. A two-task test gave hERG Ki three artificial one-hour timings and LogD none. The earlier report assigned 70 hours, including 47 for other Paper 2 calculations. Only eight pending calculations had a matching time. The revised report gives eight hours for those eight and leaves the others unmeasured. See `timeIssue28a.log` and `timeIssue28b.log`. A successful restart can take much less time than a fresh search.

**Local checks of the estimates.** All eight [examples](../PAPERS_TONIGHT.md#are-enough-jobs-waiting) also gave the same counts through the submission preview with simulated jobs in `coverageEndpoints28a.log`. All 175 queue and build checks passed in separate groups after a combined check reached its time limit. See `groupQueueTime28A.log`, `groupQueueTime28B.log`, `wallEstimator28b.log` and `fullQueue28A.log` through `fullQueue28C.log`. The waiting time and hours changes are on the Mac. The earlier ARC worker preview is unchanged.

**Time limits and earlier attempts.** The [Mac report](../tests/experiments/papers/worker_queue.py) adds the limits for distinct waiting jobs once, separating the two memory requests. It counts time spent on the latest confirmed timeouts eligible to retry. Time starts when the job took that calculation. A calculation approaching its final automatic attempt is identified. Neither total estimates the time remaining. In an artificial test, 119 jobs of 48 hours gave 5,712 hours. The count excluded a duplicate, a held job and a running job. With two simulated hours per timeout, 39 eligible timeouts gave 78 hours and 48 gave 96 hours after the priority change. Those hours and the artificial last attempt are test inputs only. All 40 worker queue tests passed. See `wallLimits28a.log`, `wallLimits28b.log` and `wallLimitsTests28a.log`. This reporting change is separate from the earlier worker preview.

**Why the queue can look full while no jobs run.** At 01:55 UTC on 28 December, 119 jobs were waiting for priority. No active job was confirmed. The [Mac summary](../tests/experiments/papers/worker_queue.py) separates the reasons for waiting and shows the earliest future time Slurm supplied. It counts jobs without estimates and jobs waiting beyond the time shown. In a simulated list of 119 jobs, one was being configured and 118 were pending. Two pending jobs had future estimates, one was past the time shown and 115 had no usable estimate. Duplicate, held, running and unrelated jobs did not add capacity. See `queueWhy28b.log`. All 77 queue and progress checks passed. Both the status and submission previews reproduced the gaps of zero, eight and 23 on the 3,876-entry example in `postQueueS28a.log` and `postQueue28a.log`. The submission preview stopped when the queue changed.

**What a retry tells us about a fresh start.** The 28 December audit confirmed that hERG Ki fold 3 reused all 4,868 scores in 215.7 seconds. In an artificial plan with only that duration, the old hours report estimated 862.8 seconds for four fresh starts. The Mac report now leaves these four durations unknown. Adding the 26,364.5 seconds from fold 4's first attempt changed the old estimate to 11.1 hours for three fresh folds. Using only that first attempt gives 22.0 hours. These are examples of the calculation. All five actual hERG Ki folds have already passed.

The [matching report](../tests/experiments/papers/worker_queue.py) warns when the worker's only time for a fresh start comes from a retry. The [progress report](../tests/experiments/papers/job_progress.py) no longer calls a job slow on that evidence alone. It still checks the pace of the current work, time left and log activity. The worker's priorities, assignment rules and attempt limits are unchanged. See `retryTimings28a.log`, `retryTimings28b.log`, `shortRetry28a.log` and `shortRetry28b.log`. All 87 queue checks and 34 progress checks passed in `retryChecks28a.log` and `slowChecks28a.log`. These changes are on the Mac, separate from the worker preview.

### How often did the search add features?

**29 December · hERG Ki, one SVM setting on fold 0, budget 10.** The five training comparisons each choose their own features. The final rebuild repeats the choice using all 1,129 training molecules. Those choices can differ.

| Where | Method | Added features in inner folds 0 to 4 | Added on the final rebuild | Mean inner RMSE |
|---|---|---|---:|---:|
| Mac | Capped | 5, 0, 0, 0, 0 | 5 | 0.74090821 |
| Mac | Uncapped | 20, 20, 40, 40, 40 | 20 | 0.66127171 |
| ARC | Capped | 5, 0, 0, 0, 0 | 0 | 0.71710814 |
| ARC | Uncapped | 5, 20, 10, 40, 40 | 10 | 0.65674751 |

**Capped kept the original features in four of five inner folds on both machines.** On the final rebuild it added five on the Mac and zero on ARC. On ARC the 29 December report `saved_check_M3LownU3/report.log` confirmed all ten inner counts. [ARC and the Mac used different folds](#herg-ki-distances-on-arc). The numbers cannot establish which method performs better on a dataset.

The [private worker check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) now reads the [saved settings, feature counts and donor indices](../tests/experiments/papers/augmentation_folds.py) from both checked databases. No new fit. The readback left the 47 Mac files unchanged and refused all six changes tested. With artificial data, changing the held-out labels left all ten inner feature counts unchanged. All 177 related tests passed. This reader is separate from the proposed worker. The first ARC inner fold selected five added features. The final capped rebuild with a positive number of additions still needs checking on ARC.

### Which files do the first experiments need?

**C01, C04 and S01 use the general views.** C01 measures prediction from each view. C04 tests the effect of weighting features by their importance. S01 relates distances in each representation to differences in labels. None of the three uses added features. The main hybrid searches still need every registered donor.

**29 December · Mac.** On the 35 tasks with builds on ARC, the previous code would also request 107 donor files for C01, 74 for C04 and 69 for S01. In a test with artificial inputs, an unavailable donor stopped 66 of these 84 calculations before they could start. The [Paper 2](../tests/experiments/complexity/complexity_helpers.py) and [Paper 3](../tests/experiments/similarity/similarity_helpers.py) helpers now request just the views these three experiments use. All 95 planned requests, including FLAb, kept the same general views in the same order. Requests that also run a hybrid comparison still read the donors.

All three examples with 60 artificial samples gave identical results after excluding times. The new code read all three earlier results without repeating a fit. S01 now writes its own check of the representations, so it cannot overwrite another experiment’s check of the donors. The Mac passed 267 tests. This change is separate from the proposed worker. The requirements for a complete build and the ARC plan have stayed the same. The difference in ARC time is unmeasured.

**Which samples did the experiments use?** In a separate test on real Mac data, the C01, C04 and S01 input checks agreed with Pruned on every fold below. I checked the labels, scaffold groups, fixed feature values, training and held-out samples, and features learned from the training fold where applicable. No prediction model was fitted.

| Prediction task | Molecules | Scaffold groups | Matching folds | Available held-out pairs | Pairs selected by S01 |
|---|---:|---:|---:|---:|---:|
| hERG Ki | 1,412 | 769 | 5 | 198,669 | 198,669 |
| Caco-2 | 2,158 | 1,086 | 5 | 464,618 | 250,000 |
| LogD | 5,028 | 2,413 | 5 | 2,525,565 | 250,000 |
| Rat liver clearance | 3,053 | 2,625 | 5 | 930,555 | 250,000 |
| Human liver clearance | 3,086 | 2,657 | 5 | 950,797 | 250,000 |
| MDR1 | 2,641 | 2,318 | 5 | 696,168 | 250,000 |

The [current worker](../tests/experiments/similarity/similarity_helpers.py) requests up to 50,000 held-out pairs per fold. I ran the sampling function on the 30 fold sizes above. All pairs were distinct within each fold. hERG Ki used every pair. For the other five datasets the last figure counts selected pairs only. It does not establish how many have a defined distance or a finished score.

The 49 C04 and S01 calculations in the ARC preview cover 28 tasks. The other 22 lacked a complete set of verified local files for this check. The Mac check uses its own sample order and shared files. The [hERG Ki comparison across machines](#herg-ki-distances-on-arc) shows why the ARC worker must check its own files. On Caco-2, nine of the ten general views matched exactly between the two Mac copies. PDV differed by at most 0.00000191. A new run already rebuilds PDV privately.

### Can C04 and S01 proceed while the main searches are changing?

**Yes in a local rehearsal.** C04 tests whether weighting features by importance improves prediction from the nearest training samples. S01 compares similarity in individual views. Both use the saved views directly. Neither needs the feature budget from Pruned or the neural network stopping choice for C01. Confirm the production worker and the first results on ARC.

On 28 December I used six separate copies of the 3,876-calculation plan. I tried each possible order of the three changes below. I tested each preview before making the change on the local copy.

| Change | Added to the plan | Additional calculations ready in this example |
|---|---:|---:|
| Open C04 and S01 individually | 0 | 49 |
| Include capped and uncapped Pruned | 310 | 270 |
| Extend with 400 Reduced comparisons and 40 Paper 3 calculations, still closed | 440 | 0 |

Every order produced the same 4,626 names. Each original entry retained its earlier attempts. All 190 artificial records for completions, failures and timeouts stayed unchanged. Two early example results survived the later changes. Repeating all three operations left the same settings and work. Neither paper was opened as a whole. See `sequence28a.log`, `sequence28b.log` and `sequenceRest28c.log`. These tests simulated available files and timeouts. They did not verify experimental results.

Starting with 127 ready, the example gave 446 if the two experiments and augmentation were added before any results arrived. With two completed examples, 444 remained ready. The 15 reviewed retries were still held. Including those retries before any results arrived would increase the count from 446 to 461. Do not add together the differences from separate previews.

**Which report shows this?** The Mac version of [the report](../tests/slurm_scripts/papers_tonight.py) shows C04 and S01 separately from the wider choice including C01. It recalculates which work can start and preserves previously opened experiments. With 119 waiting jobs, the three C04 and S01 examples gave 57, 72 and 342 beyond waiting jobs. The respective figures with C01 too were 92, 107 and 377. The simulated plan had no checked MoleculeACE files. All 33 tests passed. See `forecast28a.log`, `forecast28b.log` and `forecastTests28a.log`. The [worker check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) includes the separate estimate. The [hERG Ki checks](../PAPERS_ARC_NEXT.md#check-distances-in-parallel-on-arc) matched both results with the five original hERG Ki folds on ARC.

### Can the first experiments start while searches are running?

**Yes in the 29 December Mac rehearsal.** The ledger read separate C04, S01 and MoleculeACE results, using artificial samples and all five training folds. Both hERG Ki examples matched the five artificial Pruned input records. The three antibody reports matched all 16 failed folds. The preview and release commands used the same 3,876 calculation names as the saved plan.

| Work in the test copy | Available | Left after 135 jobs, one calculation each |
|---|---:|---:|
| Current work | 115 | 0 |
| Also allow the 16 retries | 131 | 0 |
| Also allow C04, S01 and MoleculeACE | 181 | 46 |

Only the 30 MoleculeACE inputs and their file record were copied. No example scores entered the experiment results. Repeating the commands left the same files and settings. C01 and both whole papers stayed closed.

**Which calculations did the jobs actually take in the test?** I used the [195 Pruned](original_folds.tsv) and [55 pretraining](pretraining_folds.tsv) fold statuses at 05:37 UTC. The seven running searches stayed in place. The first 135 jobs took 21 C04, 21 S01, MoleculeACE, 81 Pruned including all 16 reviewed retries, seven pretraining searches and four builds. That left two C04, five S01, 32 Pruned and seven pretraining searches. In a separate test with 181 jobs, every eligible calculation started once.

The proposed worker gave D2 pretraining fold 4 to the 72-hour job whether it arrived first or last. The Mac used local priorities, the D2 time requirement, simulated file availability and Slurm replies. Jobs could start once each. None finished during the simulation. Actual jobs can take additional work and their order can differ. No production experiments or retries opened. See `trio91b.log` and `start92b.log` in the local check directory.

### What can the command open?

**29 December.** The [first experiments](../tests/slurm_scripts/papers_first_experiments.py) and [reviewed retries](../tests/experiments/papers/retry_failed_searches.py) now use the same check of the installed and active workers. A private report can estimate the work with changed code. Releasing a retry also requires a verified production checkout. See the [four failures deliberately tested on the Mac](antibodies.md#what-the-latest-arc-check-found).

The earlier command could open C01, C04 and S01 before checking the separate results. I reproduced the order of the calls using substitutes for the two ledger commands and the final report. Both requests ran even when the private directory had an empty settings record and no ledger. See `repro43a.log`. This test used a temporary directory. It gives no evidence that this happened in production.

The [Mac command](../tests/slurm_scripts/runbook/PAPERS.md#check-the-selected-experiments) checks only the requested experiments. It reads the results, feature values, training splits, worker versions and the job estimate before making a change. Requesting both together changes one settings file once. On a repeat it keeps the existing choices. A repeated run path or repeated experiment list now stops before the command takes a lock. The old two-directory command only prints a report.

I checked the command on a copy of the 3,876-name plan with 64 artificial samples for hERG Ki, five pending Pruned folds and a simulated queue. The first input check correctly left both calculations waiting for their files. After supplying the matching files, 46 ready became 48, one C04 and one S01. C01 stayed closed. A separate request for C01 without its private result stopped. Repeating the selection kept the same 48 ready calculations. The earlier private checks reused all 15 saved feature importance results. See `simulate43a.log`, `reason43b.log` and `simulate43b.log`. These are checks of the procedure only. No production results or job counts follow from this example.

The tests for the reports, inputs and commands passed 218 checks. After adding the repeated option cases, all 74 checks in the narrower selection passed. See `selected43b.log` and `selected44a.log`. The [ARC check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) remains separate. It does not install this command, open the papers or release any retries.

**Which work changed with the ARC queue edit?** On an isolated copy with artificial inputs and 124 local imports checked, C04 and S01 took the count from 41 to 43. Repeating the command kept the same files. Reproducing the one change in ARC `plan.py` made the five hERG Ki pretraining comparisons eligible as well, bringing 43 to 48. No calculation disappeared and all 33 checked files stayed unchanged. The seven local ARC pretraining edits were outside this test. See `verifySelect44a.log` and `matchArc44a.log`.

### hERG Ki distances on ARC

**Both checks passed on 29 December.** Interactive job `14430600` ran C04 and S01 in succession using the same inputs. The verified inputs matched all five original Pruned folds. The two attempts are private checks. Neither contributes to the production totals.

The [S01 result](paper3.md#which-distance-results-can-be-compared) took 123.4 seconds. The values below are mean held-out Spearman correlations between distance and absolute difference in activity. Each line covers one representation. All 30 printed scores differ from the Mac at the displayed precision. The [input check](paper3.md#which-distance-results-can-be-compared) confirmed that labels, groups and three fixed representations matched. All five splits differed. Keep the two sets of means separate.

| Representation | Manhattan | Cosine | Minkowski p = 0.5 |
|---|---:|---:|---:|
| mhg_gnn | 0.0933235 | 0.0842564 | 0.0913443 |
| mordred | 0.0966619 | 0.066736 | 0.0989197 |
| graph_kernel | 0.0764685 | 0.0687298 | 0.0691105 |
| avalon | 0.0633166 | 0.0398952 | 0.0633166 |
| grover | 0.0661498 | 0.0646555 | 0.0654434 |
| pdv | 0.10665 | 0.0753305 | 0.105795 |
| ecfp4 | 0.0778006 | 0.074754 | 0.0778006 |
| atom_pair | 0.0864272 | 0.0603204 | 0.0864272 |
| chembert | 0.087777 | 0.087696 | 0.0883041 |
| smited | 0.116955 | 0.092471 | 0.116437 |

The [C04 result](paper2.md#c04-before-the-hybrid-searches) took 535.9 seconds. Each line compares one importance method with the unweighted mean held-out RMSE of 0.619965. A negative change means lower error.

| Importance method | Weighted RMSE | Change in RMSE |
|---|---:|---:|
| DeepLIFT | 0.620763 | +0.000798 |
| LightGBM gain | 0.600003 | −0.019962 |
| TreeSHAP | 0.604532 | −0.015433 |

The inputs took 23.0 seconds to check. ARC kept `check_early_herg_ki_9c1f8ced1d448aab` and used `check_early_herg_ki_2c51e36c9b478bde` for the new checks. The reports are `interactive_papers_ARFbvteu/report.log` and `interactive_papers_HQJWdK3V/report.log` under `/data/stat-ecr/scat9264/papers/`. The second invocation read the first result without recalculating C04. The transfer `check_parallel_559d7ded40.sh` verified 241 files and 93 private imports.

### How much did the order of the scaffolds change?

**29 December · check on the Mac.** Of the 769 scaffolds, 572 each had one molecule. I tested a different order for scaffolds with the same number of molecules. Each scaffold still stayed together. Both orders gave 283, 283, 282, 282 and 282 held-out molecules. Only 390 of the 1,412 molecules stayed in the same numbered fold. In a second test I kept the outer training samples fixed. The order alone changed the inner fold for 739 to 854 samples per training set.

I repeated S01 on the Mac with these alternative folds. All nine printed ARC means for ECFP4, Avalon and atom pair matched to the printed precision. Across all ten representations, 23 of 30 matched. I fitted the graph kernel separately on each training set. These seven means differed.

| Representation | Distance | ARC | Mac with alternative folds |
|---|---|---:|---:|
| Mordred | Manhattan | 0.0966619 | 0.0962472 |
| Mordred | Cosine | 0.066736 | 0.0668817 |
| Mordred | Minkowski p = 0.5 | 0.0989197 | 0.0984778 |
| PDV | Manhattan | 0.10665 | 0.106651 |
| PDV | Cosine | 0.0753305 | 0.0756761 |
| PDV | Minkowski p = 0.5 | 0.105795 | 0.105972 |
| SMI-TED | Cosine | 0.092471 | 0.0924709 |

**What remains to check.** Compare the ordered training and held-out samples and the 25 inner splits against the five saved ARC searches. Matching printed means alone cannot establish which samples ARC used or why representations differ. Keep the original results on each machine. No split or experiment setting changed.

I used the 64-bit integer sort from [NumPy 1.26.4](https://pypi.org/project/numpy/1.26.4/) and [SIMDe 0.8.2](https://github.com/simd-everywhere/simde/releases/tag/v0.8.2) to test an alternative order locally. [NumPy's implementation](https://github.com/numpy/numpy/blob/v1.26.4/numpy/core/src/npysort/simd_qsort.dispatch.cpp) supplied the code for this check. Which instructions ran on each ARC node remains unknown. See `testsort78b`, `checkinner78b`, `direct78a` and `remaining78a` under `ledger_checks_20261224_1324/master26.teNTdglP` on Seagate.

### Which calculation checks the folds first?

**29 December · Mac.** I started C01, C04 or S01 first on an artificial LogD example. When I exchanged folds 0 and 3, the next experiment and a new or resumed Pruned search on fold 1 all accepted the change. The samples on fold 1 had stayed the same. The earlier checks found the difference only later.

The [experiment](../tests/experiments/papers/training_views.py) and [Pruned search](../tests/experiments/papers/search_inputs.py) now compare all the available training and held-out samples, labels, groups and fixed features before fitting. They share one small file in `experiment_inputs` inside the run. Only a running calculation can write it. An earlier completed experiment can supply the evidence. A one-fold S01 check can confirm only fold 0. Keep hERG IC50 measurements separate from the molecule means used in Pruned.

The same LogD check then stopped all nine mismatches before a fit. Two simultaneous starts accepted matching inputs and refused different splits, including a capped search. On hERG Ki the Mac accepted all five original Mac folds. The [other order of equally sized scaffolds](#how-much-did-the-order-of-the-scaffolds-change) was refused for all five searches before saving any new search input. The selected settings, results and attempts did not change.

See `cross79a`, `cross79b`, `lockherg79a` and `dem79b` in `ledger_checks_20261224_1324/master26.teNTdglP` on Seagate. The [private worker check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) can test both orders on copies of the ARC input records. ARC has yet to check this change.

The first proposal remains in `/Volumes/seagate/papers_ledger_20261216/papers_worker_review_fcd6f13ff4d5`. The revision with this comparison is in `papers_worker_review_c609d9d21548` beside it. Its 1,239 tests include all 1,219 from the first proposal. Both versions preserve the nine local ARC files. Confirm the exact installed version and active jobs before opening work.

### What is in the proposed worker?

**29 December · Mac only.** `/Volumes/seagate/papers_ledger_20261216/papers_worker_review_45cb90cc6f4b` retains the 74 paths in the earlier reviews. Six files changed since `c609d9d21548`. These cover [C01 and C04](paper2.md#can-a-restart-detect-a-changed-score), [S01](#can-the-independent-experiments-start-before-the-new-pruned-searches) and [MoleculeACE](paper3.md#which-molecules-were-in-each-training-fold) after an interruption. The earlier copies are intact. No version has been committed or installed as part of these checks.

- The separate Mac copy passed 1,265 tests in 47 files. Compared with the 1,239 before, one test changed and 27 names were added. `checks.txt` lists them. `imports86.json` identifies the sources of 198 imports. Tests that create commits were excluded. The Mac used the reviewed queue change and SELFormer. The other seven pretraining edits still need checking with the proposal on ARC.
- `worker.patch` has SHA256 `45cb90cc6f4bf765b427121d4a27599c06c5cf05e567d4f6d748acd5d0cd0588`. The files applied in separate copies of `1e8bd145` and `603e9315`. The earlier private preview checked 576 files, including the [inner features](#how-often-did-the-search-add-features) and the separate [pretraining comparison](inputs.md#did-both-searches-use-the-same-molecules).
- The Mac preview used artificial ledger entries and job times. It reproduced the counts of 115, 131 and 181 ready calculations for the three cases and preserved the saved files. This was a test of the calculation. For the latest actual queue reading see [ARC progress](../PAPERS_TONIGHT.md#arc-progress).

- The Mac installation check used two existing revisions and simulated ARC files and jobs. Nine cases passed, including a job starting during the check and repeating a completed installation. It refused 33 changes to the expected files, jobs or request. No installation file was issued. The [16-fold retry check](antibodies.md#can-the-same-folds-start-twice) also passed.

**Testing four-hour sessions together with the proposal.** A separate Mac copy combined `45cb90cc6f4b` with the changes for [four-hour sessions](../PAPERS_ARC_NEXT.md) and reporting the actual exception after a warning. All 75 files matched the changes applied to `1e8bd145` and `603e9315`. The nine ARC edits were excluded from the change. The checks used local copies of the inputs they needed. They could not verify live ARC edits.

- `prune120a.log` and `race120a.log`. Two sudden stops reused all 103 pruning scores and 28 later scores. All 156 final scores and blueprints matched. Three local workers took three different outer folds and left no claim. These tests used synthetic data.
- `c33worker120b.log`. Using the existing C33 and Reduced code from `1e8bd145`, all 39 tasks kept the separate C33 budgets up to 8,000 and the original Pruned budgets through 2,000. This check stopped before fitting. The selected model counts were two on 37 tasks and three on two.
- The [four-hour session changes](../PAPERS_ARC_NEXT.md#concurrent-interactive-work) and the earlier worker together passed 1,344 distinct tests in 51 files. These include the earlier 1,265 tests. I checked all 198 imported project files against their sources. The Mac copy used the ARC queue order, the recorded SELFormer file and the base revision for the seven remaining pretraining edits. The live combination still needs checking on ARC.
- `/Volumes/seagate/papers_ledger_20261216/papers_worker_review_13d6cb8ce913` contains the changes, test names and checksums. All eight files in `SHA256SUMS` and all 24 records in `evidence.json` matched on readback. The separate copy has SHA256 `13d6cb8ce9139ca1b48c5386c45e919ba82d69f24702fd3fdb28b57d878dbdc2` for `worker.patch`. The earlier worker and its preview are preserved.

**Private check prepared on the Mac.** The [updated ARC preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) reads the [original Pruned scores](paper2.md#how-often-did-2000-win) and includes the four-hour session changes. All 577 file contents matched after applying the changes in isolation. The simulated queue reproduced the earlier counts of 115, 131 and 181. The separate hERG Ki example verified both choices of added features and rejected six changes. See `archive126a.log`, `dem126a.log`, `audit126a.log` and `checked126a.log`. ARC verification remains outstanding.

### What did two sessions finish?

**29 December · local test.** One session took Paper 2 C04 and one took Paper 3 S01. A third session had no calculation left to take. Both files passed the five-fold checks. Repeating the command left the finished results, the settings and the Pruned searches unchanged. The [ARC results](#herg-ki-distances-on-arc) came from two successive commands in one allocation. Production still needs the [combined worker](../PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes).

I first ran both experiments in succession with 64 artificial samples. The two simultaneous processes then used those saved measurements to test how the ledger gives each job different work. This tested concurrent access to the ledger. It gives no estimate of ARC runtimes.

I checked the inputs against all five synthetic Pruned folds. Changing the held-out samples in the last fold stopped both checks. The earlier test called the experiment functions directly. The earlier transfer ending in `0408d20369.sh` omitted `tests/experiments/run_dataset.py` and could not launch either experiment through the worker. It opened just C04 and S01 in the test copy of the December plan. A request to open C01 without its own result failed. An active job with unknown code also blocked the change.

**29 December · checking the revised worker.** The [new private check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) reads all 16 failed searches and the three saved experiments. The Mac copy recognised all 574 files before copying the local edits. The test ledger reproduced the three estimates of 115, 131 and 181 ready calculations with the same 135 waiting jobs. The test refused to report a clear checkout with an active worker. ARC verification of this later revision remains open.

**Earlier worker check.** The Mac tested `check_worker_70c9f25a8f.sh` with a test copy of the December ledger. Reading the saved checks left all 69 files unchanged. The private examples used artificial inputs. A separate check changed the recorded hashes for one fold, the groups, ChemBERT and one graph kernel in memory. The report identified all four differences. [Check the real inputs on ARC](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) without repeating C04 or S01. The [worker review](../PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes) records the full list of tests.

**Earlier check.** The Mac preview of `check_worker_790b3a90d0.sh` verified every file it expected and matched both private examples to five artificial folds. The `--examples-only` command left all 74 files in the test run unchanged. The use of saved examples lets an earlier worker check finish without waiting for either experiment. Both examples subsequently passed on ARC. The updated worker still needs to read the ARC files.

**Replacement checked on 29 December.** The [current transfer](../PAPERS_ARC_NEXT.md#check-distances-in-parallel-on-arc) contains 241 files. The 240 earlier files match byte for byte. The extra file starts both experiments. On real hERG Ki data the worker started both calculations. [S01](paper3.md#which-s01-results-can-a-retry-keep) matched all 50 measurements of an independent run. [C04](paper2.md#c04-before-the-hybrid-searches) saved two importance calculations before the local time limit. The separate worker accepted the S01 file and verified both importance arrays.

On 64 artificial samples I also ran both generated experiment commands through `run_dataset.py`. Both finished. Repeating S01 with changed settings made S01 recalculate. Repeating the same command left the result file unchanged. The independent worker verified the two results against all five artificial Pruned folds and left the 69 files in the test run unchanged. The master list checks the distance file before printing the command and refuses the earlier copy.

### Checking saved results when a Pruned fold finishes later

**29 December · two jobs could use different outer folds.** Two artificial assignments each held out all 60 samples exactly once. Mixing the first fold of one assignment with the other four folds of the second would omit two samples and repeat two. The same problem occurred in pretraining comparisons. Neither test fitted a model. No such mix has been shown on ARC.

The Mac now checks earlier folds against their own training and held-out samples before saving a new fold or reusing scores. The pretraining comparison checks its own records separately. Both the main and pretraining tests rejected the mismatch and accepted the original assignment on restart. All 48 input tests passed in a separate copy. The change is separate from the worker checked on ARC. See `mixed60a.log`, `mixed60b.log`, `mixpt61a.log`, `mixptnew61a.log` and `isol63a.log`.

**Before the first Pruned result.** C01, C04 and S01 could finish on different inputs and still pass separately. The first four examples with different label records all passed before the repair. The [ledger](../tests/experiments/papers/audit.py) now compares each finished experiment against the others on the same prediction task. A missing result does not delay another experiment. C01, C04 and S01 use individual measurements on hERG IC50. The ledger compares the three with each other and keeps the molecule means in Pruned separate.

All 24 comparisons passed on artificial hERG Ki and IC50 data. The checks covered all six orders of reading two experiments, including the shorter Paper 3 check on fold 0. The wider read and restart checks passed 255 tests. See `beforePeer30.log`, `peerAndBeforeSlow30.log` and `readers30.log`. The three failures in the second log concerned the job report described [here](#comparing-the-saved-plan).

**hERG Ki, five training folds on the Mac.** The original S01 file had no record of the inputs. The check used a private copy with a new record and records of C01 and C04 inputs only. All three agreed on the order of 1,412 molecules, labels, 769 scaffold groups and nine fixed views. The graph kernel had 280, 270, 261, 285 and 271 features in fold order. All 12 altered copies failed, including a change in just one fold. Both restored records passed. The check left the S01 file unchanged and measured no new scores. See `realPeer30a.log`, 21.47 seconds.

**The restart and the ledger used to check different things.** A restart checked which features and samples produced each result. The ledger accepted 21 altered results across C01, C04 and S01. The [ledger check](../tests/experiments/papers/training_views.py) now refuses all 21 and accepts the three unchanged examples. See `directCases28a.log`, `directCases28b.log` and the [tests](../tests/test_papers_direct_inputs.py).

An early result must identify the fixed features and the training and held-out samples for every fold. Each completed original Pruned fold provides an independent comparison. A missing Pruned fold causes no delay. For hERG IC50, individual measurements and molecule means have different samples. The ledger checks the record for completeness and keeps the two comparisons separate.

**hERG Ki, Mac, 28 December.** The private check used the saved S01 measurements for 1,412 molecules in 769 scaffold groups. The old file lacked the new record. A separate copy with the input record matched the five folds and their graph kernels. Pruned scores were artificial. The checks also matched the fixed features and sample indices for C01 and C04. The original files stayed unchanged.

The ledger rejected all 24 changed copies of S01. Nine changes affected the fixed representations. The other 15 changed the training indices, held-out indices or graph kernel on one of five folds. The restored copy passed. See `realEvidenceAll28a.log`, 30.80 seconds.

**Labels and groups.** C01, C04 and S01 still accepted a changed record of the labels or sample groups when the sample counts matched. The updated check refused all six changes. Each experiment now records the labels and groups in sample order. The ledger compares the record with both the result and any matching original Pruned fold. The comparison uses all samples on both sides. See `labelCases28a.log` and `labelCasesAfter28a.log`.

Changing one hERG Ki label or one scaffold group also failed verification with the same features and folds, even after updating the result’s input record. All 26 altered copies were refused. The restored copy passed. This check used real inputs and artificial Pruned scores, took 33.13 seconds and left the saved measurements intact. See `realLabel28a.log`. Check the first production results on ARC after installation.

### Terminal commands

**29 December · in Terminal on the Mac, from any folder.** Run `python3 -B /Users/apunt/repos/KIRBy/tests/experiments/papers/master_list.py` for the latest dated report. Add one option to the command.

**Reading the list on ARC.** The installed revision `1e8bd145` has no `master_list.py`. On the Mac, `--next sessions` prints one transfer and an ARC login command with the full path of the dated copy. This copy can read both papers, tasks, intake and choices independently of the checkout in use by jobs. Its date is the time of the ARC report. For current queue coverage use `--next status`. Use the Mac for transfers and plan checks.

- `--next` prints the [ARC login command](../PAPERS_ARC_NEXT.md#run-without-the-chat). The reader checks current coverage and previews missing jobs on ARC login. `--next ahead` includes the transfer for a separate advance request. Reduce the advance count as work opens.
- `--next crop` prints one [private check](../PAPERS_ARC_NEXT.md#first-crop-check-on-arc) to run in a free interactive session. It compares saved inputs and checks the first proposed sequence fit.
- `--next additions` keeps the saved results check available if the files change. The two hERG Ki fits, C04, S01 and all 30 MoleculeACE targets passed.
- `--next worker` prints the same current ARC command as `--next`. Use `--next crop` for the first ordinary fit or `--next crop-status` to read the ledger and check imports without training.
- `--next saved` repeats the 29 December check of the proposed worker against the saved results, all 16 failures and the current jobs. Use `--next mac`, `--next login` or `--next node` for one command at a time. The check leaves the live worker unchanged.
- `--next status` prints the [ARC status command](../PAPERS_ARC_NEXT.md#check-the-queue-after-submission) for the copy already used on ARC. Use this command after submission.
- `--next queue` prints one [ARC login command](../PAPERS_ARC_NEXT.md#check-how-many-jobs-are-needed-now) to count missing jobs across both time limits. It uses the reviewed reader outside the active checkout and leaves submission to the printed command.
- `--topic queue` explains the waiting jobs and which estimates still need checking on ARC.
- `--topic remaining` shows the checks still needed before monitoring. Other topics include `cliffs`, `noise`, `searches`, `pretraining` and `sequence`.
- `--task qm9` shows the models for Full and Reduced, the donors, the planned comparisons and the noise conditions. Use a name from [the 39 tasks](tasks.tsv).
- `--paper 2` or `--paper 3` shows the calculations by comparison. Use `--result c21` or another name from the list for the evidence still needed.
- `--choices` lists six topics. Use `--choices paper2` or `--choices paper3` for a list of questions. Use `--choices reduced`, `--choices c21` or `--choices stopping` to read one example. The [index](../PAPERS_LEDGER_QUESTIONS.md#what-still-needs-a-decision) includes separate choices for activity cliffs, pretraining, the four sequence model lists and new tasks.
- `--topic folds` shows the 195 original folds by status, including which failures can retry.
- `--intake` lists the 18 briefs. Use `--intake LSST` for a single brief.
- `--run` followed by the December run directory compares the saved plan to the reference. Add `--details` to see every difference. The [private ARC preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) includes both options.
- `--check` uses the project environment to compare the outlines, checklist and reference tasks with the current Mac plan and both analysis plans. The other commands read text only.

I checked 174 Terminal calls outside the repository with no project environment (`entryTerm27c.log`). These included every task, result, intake and discussion topic. The command also ran successfully without a separate `PYTHONPATH`. All 77 [Terminal checks](../tests/test_papers_master_list.py) passed in `groupCheckAfterPaths.log`. They include a missing or damaged Mac preview, a different destination folder and an unexpected extra command. The [comparison](../tests/experiments/papers/master_check.py) checks task names, experiment names, folds, models, donor order, noise conditions, tasks compared together, pretraining, the dataset briefs and 105 transfer directions. The check matches the directions and their shared models to the dated sample evidence. Recheck the sample files themselves on ARC. The check found the same four Paper 2 omissions. The reference records the plan as reviewed. No settings are chosen by these files. The comparison does not establish that every fit inside a calculation is correct. Check the live plan and results separately on ARC.

**27 December · will the analysis find each result?** The [Paper 2 reader](../tests/analysis/paper2/run.py) expects all 877 calculations in the current Mac plan. The [Paper 3 reader](../tests/analysis/paper3/run.py) expects 1,080 and the later 800. The Terminal check matched all 2,757 by task, step and calculation. It also found the four comparisons still awaiting a Paper 2 plan.

Six separate changes went undetected in `groupBeforeReaders.log`. Two removed the C02 reader or the comparison with C01. Two removed S01 or the N44 cutoff sweep from the analysis. The others changed a QM9 fold number or repeated fold 0 in place of later noise results. The updated `--check` rejected all six. An empty test directory also gave 2,757 distinct result paths and the expected analysis functions. This checks the planned inputs to the analyses. The scores and output tables still require actual results.

**27 December · checking all the searches.** A local example first changed the capped search on QM9 gap from fold 4 to fold 9. A second example made the worker read uncapped as capped. The earlier check accepted both errors because it only generated the intended list. The [revised check](../tests/experiments/papers/master_check.py) builds the plan with all three methods and compares the actual calculations with the task list. It also checks how the worker reads each fold and method. Both errors now stop the check. Removing uncapped from the Reduced request for either paper or its separate comparison also stops it. All 37 checks in `masterAug27a.log` passed.

A [worker](../tests/experiments/papers/worker.py) check in `allDispatch27a.log` prepared 505 Pruned commands. All 195 original, 155 capped and 155 uncapped searches used the expected folds, methods, settings and separate files. I also checked two possible Fast comparisons. One used the original method on all 195 folds. The other used uncapped on 155 and original on 40. These were alternative previews on the Mac. Fast remains open for discussion. No models were fitted.

**27 December · reading one question at a time.** The [Terminal list](../tests/experiments/papers/master_list.py) and the [questions file](../PAPERS_LEDGER_QUESTIONS.md) use the same 32 discussion topics across six sections. Some depend on later results. A topic can contain several settings. The number of topics is not a count of decisions needed before starting. All 57 [checks](../tests/test_papers_master_list.py) in `groupCheckTopics.log` passed. Removing one question from an otherwise complete section now fails the check. The separate MoleculeACE classifier has to be present in its own plan. It does not add another activity cliff criterion.

**26 December · local verification.** I generated both plans for the same 39 tasks and matched the task name and calculation name for each entry. All 47 names in the two result lists appear once above. The 40 extra Paper 3 entries account for the entire difference in planned names. All 18 Step 2 briefs have an entry. The four representative tasks each have 31 fold 0 calculations, six of them standard N44. The 800 later calculations have corresponding names in fold 0. The six nucleotide tasks account for the full difference between C01 and S03 task coverage.

- **78 checks passed** on [names and coverage](../tests/test_papers_partial_plan.py), [Paper 2 output requirements](../tests/test_paper2_outline_coverage.py), [Paper 2 eligibility](../tests/test_papers_paper2_start.py), [Paper 3 eligibility](../tests/test_papers_paper3_start.py) and [original folds](../tests/test_papers_original_folds.py).
- **35 further checks passed** on [noise review and recovery](../tests/test_papers_noise_review.py) and the applicable [ledger checks](../tests/test_papers_ledger.py) for fold 0, later folds and changed inputs. The [scheduling comparison](../PAPERS_TONIGHT.md#initial-searches) used separate artificial ledgers.
- **41 [augmentation checks](../tests/test_papers_main_augmentation.py) passed.** The artificial example supplied the signal only in added features. The capped and uncapped searches selected extras and kept them when rebuilt. This checks the mechanism. It gives no estimate of a gain on a real task. The tests raised 61 warnings covering feature names, constant inputs, equal allocation after zero weights, unused features and default budgets in a model-limit check. Verify actual allocations, budgets and scores in the ARC examples. Repeating these checks to inspect warnings counts only once.
- **189 checks passed** on [job progress](../tests/test_papers_job_progress.py), [worker versions](../tests/test_papers_job_revisions.py), [Slurm accounting](../tests/test_papers_job_status.py), [summary recovery](../tests/test_papers_recover_search_summary.py), [search retries](../tests/test_papers_retry_failed_searches.py), [build retries](../tests/test_papers_retry_failed_views.py), [shared builds](../tests/test_papers_shared_view_jobs.py), [input order](../tests/test_papers_view_order_retry.py) and [job coverage](../tests/test_papers_worker_queue.py). These use local examples, including simulated Slurm replies. They cannot establish that a particular failed fit has been fixed.
- **Limits.** This comparison used the task lists in code and local example records. Both versions can generate 400 Reduced comparisons. The earlier saved December plan lacked them. The presence of a calculation in code does not establish its live settings, eligibility, completion or scientific validity. Match the deployed plan and actual results to this list before claiming coverage. The [ARC record](../PAPERS_ARC_NEXT.md) gives the latest evidence reviewed here.
