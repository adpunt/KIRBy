# Paper 2 · Which results can the ledger supply?

Paths in backticks refer to the Mac checkout. Several of these files have yet to reach Git and ARC.

**No held-out Paper 2 result from the December production run has been verified in the supplied reports.** The first prediction table needs C01 and C02 on matching folds.

[Outline](../PAPER_2_OUTLINE.md) · [ARC progress](../PAPERS_TONIGHT.md#arc-progress) · [Decisions still open](../PAPERS_LEDGER_QUESTIONS.md#additional-paper-2-requirements) · Local figure and table register (`tests/analysis/paper2_figure_and_table_register.md`)

## Which tasks have enough Pruned results for Paper 2?

**2 January 2027 · ARC.** The saved setting had Paper 2 closed with no individual experiments open. No calculation was eligible, marked running, recorded complete or failed. All four tasks with complete Pruned searches offered C02 and C33 together in the preview. No task had been selected for C33 before prediction. Work changed during the preview.

**[Open C01 and C04 on ARC](../PAPERS_ARC_NEXT.md#open-the-checked-paper-2-experiments).** The current general workers can take both comparisons after the checked update. The individual settings leave the overall Paper 2 switch off. [Check the live counts](../PAPERS_ARC_NEXT.md#check-paper-2-progress) before reporting either experiment as open.

**2 January · 19:57 UTC.** Slurm confirmed six failed jobs after the ARC outage. The ledger still marked six claims running. The [updated command](../PAPERS_ARC_NEXT.md#inside-the-arc-session-for-paper-2) accepts a complete count of ended jobs and stops for active or unconfirmed workers. The installer checks Slurm again. Opening C01 and C04 leaves the six attempts unchanged.

**Opening after the outage · Mac check.** The [private test](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx388a.log) used the queue order from ARC, with the same `plan.py` checksum. The test simulated six FAILED allocations and 70 timeouts. The 70 example searches reproduce the count only. General 64G workers took C01 and C04. A second opening preserved every attempt and the settings file. The test took 17.55 seconds. The live opening still needs confirmation.

**Private ledger check.** On the Mac the [two saved examples](../tests/test_papers_open_both.py) used artificial results, 36 completed builds, both additional Pruned methods and all four Ginkgo pauses. The combined check offered C01 on 12 tasks and C04 on 23. General 64G workers claimed one of each without naming a task or experiment. No other Paper 2 calculation was available. The opening preserved every attempt. The ARC preview agreed on both counts before time and memory checks.

**1 January · Paper 2 still appeared closed.** The [ARC summary](../PAPERS_TONIGHT.md#what-did-the-earlier-arc-reports-show) reported 3,587 closed calculations. On the unchanged December plan, the three steps offering ready work contain 39 builds, 505 Pruned searches and 55 pretraining comparisons. The other 3,587 calculations include all 877 Paper 2 entries.

On a temporary copy of the plan I checked the counting rule from `papers_queue_9438890b11b8.pyz`. Marking one C02 result complete reduced the closed count to 3,586. Opening C04 alone reduced the count to 3,561. Neither matches the supplied summary. The [live preview](../PAPERS_ARC_NEXT.md#preview-paper-2-on-arc) checks the switches directly.

**31 December · four tasks passed all five folds.** AbAgym EGFR, CDR H3, CDR L3 and therapeutic humanness passed every Pruned method required on each fold. [The 25 complete folds](../PAPERS_TONIGHT.md#where-are-all-195-folds) also include four on AbAgym Ang2 and one on DDG combined. C02 needs all five on the same task. Five original searches meet the search requirement only where the plan requires no other method.

**What can run early?** C01 uses individual views. C04 compares importance weighting on regression tasks. Both can use verified views before Pruned finishes. [The ARC checks](#what-has-arc-verified) were private. Opening C01 on a task uses every selected model. AbAgym EGFR includes a DNN. The CDR tasks and therapeutic humanness do not.

**1 January · local check of the [ARC code](https://github.com/adpunt/KIRBy/blob/1e8bd14559717c4e88b7d63679e9d6ff23ed1131/tests/experiments/papers/ledger.py#L824-L861).** On a temporary ledger with artificial scores, the worker offered C02 and C33 together on all four tasks. The same preview offered C06, C08, C11, C18, C19, C22, C23, C24 and S03 on each. Eligibility alone cannot establish whether a fit will pass or which settings are agreed. [The live preview](../PAPERS_ARC_NEXT.md#preview-paper-2-on-arc) reads the current plan without opening work.

**C33 before prediction.** At `1e8bd145` C02 can finish before C33. For any dataset where the larger budgets can win, [select C33 before prediction](../PAPERS_ARC_NEXT.md#after-a-dataset-decision) on the updated worker. CDR H3, CDR L3 and AbAgym EGFR have five C33 folds planned. Therapeutic humanness has three. Using C33 for all five predictions on therapeutic humanness would also need folds 3 and 4. No dataset was selected by the preview.

## Which C01 tasks can start before the DNN choice?

**30 December · 13 of 39 tasks.** C01 fits each selected downstream model to each view separately. [The worker](../tests/experiments/papers/early_experiments.py) checks the full list of models for each task. The other 26 tasks include a DNN and wait for the early stopping choice.

The [Mac check](../tests/test_papers_c01_tasks.py) used the last 36 completed builds. Twelve tasks could start with their inputs. FLAb Koenig binding still needed its views. The [ARC review](../PAPERS_ARC_NEXT.md#run-without-the-chat) checks the current count before opening work.

- hERG blocking, FLAb Adams binding and FLAb Koenig binding
- AbAgym Ang2, Ginkgo AC-SINS and AbCoV KD
- CDR flexibility H3 and L3, therapeutic humanness, `tz_her2_binary` and `tz_her2_multiclass`
- Buchwald–Hartwig and Doyle plates

The private CDR L3 check fits LightGBM and XGBoost on five folds and verifies the inputs against original Pruned. The check can run alongside earlier workers. Wait for the updated production worker before opening C01. A successful check leaves all production calculations unchanged. C04 has a separate check. Paper 3 stays closed.

## What has ARC verified?

**31 December · CDR L3.** The private C01 check verified ten individual views on five folds. Mean held-out AUROC across folds ranged from 0.683752 to 0.816013 for XGBoost and 0.695022 to 0.787893 for LightGBM. The [combined report](../PAPERS_ARC_NEXT.md#check-crop-c01-and-pruned-scores-together) left the production settings unchanged.

**29 December.** The [private ARC check](../PAPERS_ARC_NEXT.md) read the December plan from `1e8bd145`. The open steps were building views, original Pruned searches and pretraining comparisons. No Paper 2 experiment was open. The [local list](../PAPER_2_ANALYSIS_HANDOFF.md) includes 195 possible meta-learner fits. No tasks had been selected for the meta-learner at the previous check.

- **Separate hERG Ki check.** [C01 and C04 passed](../PAPERS_TONIGHT.md#herg-ki-checks-on-25-december). Both read verified views. C01 trains individual prediction models, so [the training split](../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) needs settling first. The new C04 calculation took 535.9 seconds. C04 and S01 matched all five original Pruned folds. Both production experiments remain closed.
- **[Added features](searches.md#added-features-on-herg-ki).** Four earlier examples selected zero added features. With SVM and a budget of ten, capped kept the original ten and uncapped added ten. The inner validation RMSEs were 0.71710814 and 0.65674751. These are two example fits on one fold.
- **Searches.** [62 of 195 original folds passed verification](../PAPERS_TONIGHT.md#where-are-all-195-folds). All five CDR H3 folds and all five hERG Ki folds are recorded. The [diagnostic checks](antibodies.md) matched all 16 exhausted searches across Ginkgo AC-SINS, Ginkgo HIC, AbCoV KD and AbAgym Ang2. The retries remain closed.
- **Plan gaps.** [Four comparisons were absent](../PAPERS_TONIGHT.md#which-results-are-missing). [The worker needs separate settings](../tests/experiments/papers/paper2_comparisons.py) for C03, transfer between tasks, reaction fingerprints and MODNet. Two tentative studies have input checks only.

## What could force new fits?

The [Paper 2 chat](codex://threads/01a2aeb6-1bca-7171-a3eb-ecd13c08dc2c) checked earlier results against the writers and the outline on 25 December. The older results below diagnose problems. The publication needs the December results.

| Check before the first affected fit | Why the check matters | Evidence needed |
|---|---|---|
| C21 · retain the starting features | On Ginkgo colloidal fold 1, SVM Spearman correlation went from 0.337 to 0.391 with **zero** features added. Only 162 of 2,048 ProtT5 features remained. | In a comparison that keeps all original features, identical seeds and zero additions must reproduce the original matrix and prediction. Record replacements separately when a cap applies. |
| C22 · contributions from added features | Shuffling only the original views leaves out the effect of added features. The saved scores alone cannot recover the effect. | Each fitted feature belongs to exactly one contributing view. Check the shuffle scores use the fitted feature order. Preserve earlier fits without added features. |
| Counting identical samples | The earlier census omitted the training scores C02 uses to divide the feature budget. The two calculations could select different features. | Rebuild the exact same hybrid from the same training scores. Match selected features including additions before comparing identical samples. |
| Transfer | The task lists include overlapping samples and extra QM9 properties. Equal feature counts can hide different meanings. | Verify disjoint samples, allowed prediction direction, training transformations and feature identities. Reuse a matching search when only the other task changes. |

**Local fixes, 25 December.** The [single-view comparison](../tests/experiments/complexity/c21_single_rep_augmentation.py) now preserves the original features, verifies the score with zero additions and records displacement when a cap applies. It passed 24 local checks. The [census](../tests/experiments/opig_shared_vectors_census.py) now uses the training scores and [checks feature identities](../tests/experiments/papers/census_results.py) against the hybrid selection. These changes passed 52 local checks. Counts alone in earlier files cannot prove that the same features were selected. Verify a matching C02 fold on ARC before using the result.

### What do extra features add to the same starting point?

**C21 is a separate experiment.** Start with a single view or a hybrid whose features have already been selected on the training samples. Compare its predictions with what happens when KIRBy can add engineered features, top features from other views or both. The main search already allows original, capped and uncapped hybrids to compete where donors exist. It answers a different question, which hybrid to use for prediction.

**Still open.** If the hybrid already uses two features from a view, can the same view supply others? [One choice](../PAPERS_LEDGER_QUESTIONS.md#16-which-comparisons-belong-in-the-separate-paper-2-augmentation-experiment) excludes the entire view. The other removes the two features first, then ranks the ones left. Both choices now work on the Mac through [the C21 settings](../AUGMENTATION.md#paper-2-augmentation-comparison). Neither has been chosen. The ledger also needs the starting view and hybrid, how to select features, how many to offer, how to treat replacements under a cap and which tasks take part. No test score or ARC cost is available for these choices.

**27 December · hERG Ki on the Mac.** One saved fold 0 SVM hybrid used one feature from each of ten views. Its inner RMSE was 0.743061. This was a [software check](searches.md#added-features-on-herg-ki). Each choice below starts with those same ten features.

| Which features can the ten views offer? | Features available | Features offered |
|---|---:|---:|
| Exclude every contributing view | 0 | 0 |
| Remove only the features already selected | 15,075 | 90 |

Excluding whole views made this comparison impossible. Removing only the selected features let all ten views contribute candidates. All 90 had positive importance. The example used nine offers per view from an October comparison. It sets no budget. Whether these features would enter the final hybrid or improve test RMSE remains unmeasured.

The check used 903 of the 1,129 training molecules for ranking and set aside 226 for validation. All 283 outer test molecules remained separate. The five engineered views offer another 338 features separately. A random offer of 338 from the other views was possible for each starting view.

**Time and recovery.** Excluding whole views took under 0.001 seconds. Ranking the remaining features took 131.65 seconds on the Mac with eight CPUs, including 82.03 seconds for GROVER. The [updated code](../tests/experiments/papers/c21_hybrid.py) saves each view’s ranking when it finishes. A new process verified and reused all ten in 0.34 seconds after loading the data. It refused a changed order in a private copy. No ARC timing is available.

<details>
<summary>What failed, what was repeated and where to check it</summary>

Two earlier checks reached their limits at 147 and 172 seconds (`realC21Inputs27a.log` and `rankC21Reuse27a.log`). The first verified the starting features. The second reached GROVER and recorded 36 candidates across the first four views. All 36 matched the completed check (`rankLive27a.log`). The restart (`rankRead27a.log`) read `ac27/c21_resume_qz05nw0y` beside the Mac reader using a separate copy.

An interrupted example with artificial data made 14 calls to rank features across the initial attempt, restart and second read. After the fix it made seven. Six rankings finished and only the interrupted one needed another attempt. The saved hybrid results matched exactly (`rankBefore27a.log` and `rankAfter27a.log`). All 52 [related checks](../tests/test_papers_c21_hybrid.py) passed (`groupCheckC21Rank.log`). Ten warnings concerned unused features with zero importance. This change still needs its own ARC check.

</details>

**Coverage.** The 27 December check matched the extra views in C21 to the main searches on all 39 tasks. The 31 tasks with engineered features support all three comparisons. The other eight can still test other views if requested. An absent file for a registered view needs repair.

**How to read the [report](../tests/experiments/papers/paper_results.py).** If the hybrid has already used every eligible view, the report names the model, budget and affected folds. A comparison that offered features and kept none is different. It must give the original score. The [checks](../tests/experiments/papers/c21_checks.py) compare the feature indices and order, the number added or replaced and both decoy counts. A cap can displace original features, so a gain can reflect both changes. On the single view, the report identifies any shortage of features for the random comparison.

**Analysis check on 27 December.** The [Mac reader](../tests/analysis/paper2/importance.py) previously tried to read an unavailable comparison as a number. It could also give the same description to three different sources of added features. With the fix, a two-fold example retained eight scores and the reasons for all 12 unavailable comparisons. In a second example, all 18 offers could be distinguished by the fold, method and source. A starting view with no offer has no count of added features. An offer that kept none has a measured zero. The [checks](../tests/test_paper2_model_reports.py) also found the five-feature shortage when a random comparison could offer only six of 11 features. These examples used artificial features.

**Restart.** With the new choice specified, the [writer](../tests/experiments/papers/c21_hybrid.py) saves the single-view comparisons together and the hybrid comparisons separately by model, original features, source and method. The saved scores require matching inputs, folds, labels, settings and starting features. Older results without the additional comparisons cannot establish coverage. The live worker has not been updated.

**Local checks, 27 December.** The [tests](../tests/test_papers_c21_hybrid.py) used artificial data. Changing every held-out feature and label changed the scores but left the selected features, replacements and decoy counts unchanged. After five completed hybrid comparisons an interruption left 13 to fit. A random offer filled 11 requested places from two views with 12 and one available features. With only six available it reported the shortfall. All 65 C21 and related ledger checks passed in `c21Final27a.log`. Ten warnings concerned budgets left partly unused when remaining features had zero importance.

**C21 evidence.** In the earlier Ginkgo colloidal and HIC files all 500 comparisons offering augmentation features per task dropped original features. With zero additions, 138 comparisons changed score on colloidal and 86 on HIC. In the same files 326 colloidal and 314 HIC comparisons accepted a decoy. Check the decoy against the actual selected hybrid, and match the number of offered features in each random control.

**Identical samples.** The earlier hERG Ki SVM result with graph kernel alone had RMSE 0.611 pKi and 105 identical samples. With ECFP4 and PDV the result was 0.575 and 56. With ECFP4 and MHG-GNN the result was 0.571 and zero. Those hybrids kept only 72 to 252 of 276 graph kernel features. This cannot measure the effect of adding features to an unchanged graph kernel. Retain both questions and check whether resolving an identical group improves held-out prediction on that group.

### Does the prediction improve for the molecules the hybrid tells apart?

For each of hERG Ki, Caco-2 and LogD, first identify the molecules that look identical to another molecule anywhere in the dataset. Learn the graph kernel on the training fold alone where required. Among the held-out molecules that originally looked identical, report the count and the original and new RMSE for **the same molecules** in each of two groups. Which can now be told apart? Which still look identical? Check the originally distinct molecules as well. For the ordinary hybrid, some of the last group can become identical when the hybrid drops features.

A lower overall RMSE can come entirely from molecules that were already distinct. Improvement among those now told apart would locate the gain. These comparisons alone cannot show that separation caused it.

The [prediction check](../tests/experiments/papers/remedy_predictions.py) reads sample indices, identical groups, held-out labels and predictions from each fold. The [Paper 2 report](../tests/analysis/paper2/cases.py) gives the paired errors in `distinguished`. Empty groups have no RMSE. This uses the predictions already made for both options under [question 7](../PAPERS_LEDGER_QUESTIONS.md#7-paper-2-comparison-for-molecules-with-identical-feature-values). The choice of partner features is open.

**Mac checks on 28 December.** On a 20-sample artificial example with eight originally identical samples, the two complete views distinguished all eight. Selected features distinguished six. The ordinary hybrid also made two previously distinct samples identical. The [tests](../tests/test_papers_remedy_results.py) checked that both options used the expected 120 fits and that a second reading added no fits. In a separate check with actual SVM and DNN fits on artificial data, all four RMSEs reproduced exactly from the saved predictions. The reader rejected a change of 0.2 to an RMSE even when the overall comparison agreed with the changed value. All 267 checks passed in `allRem42b.log`, including the single-view comparison and the reports. There is no held-out result yet for this comparison on the three tasks.

### Transfer between prediction tasks

**27 December on the Mac.** I checked all [105 proposed directions](../tests/experiments/blueprint_transfer_pairs.txt). The earlier review counted 20 directions with shared samples. The check with [the worker’s sample comparison](../tests/experiments/opig_blueprint_transfer.py) found 21. [Each direction](transfer.tsv) appears once. Each count below uses the first unmet requirement.

| Reason for review | Directions |
|---|---:|
| Source and target have samples in common | 21 |
| QM9 has 4,992 distinct molecules and LogD has 5,028. The source must be larger. | 12 |
| Another QM9 property needs its own search settings | 36 |
| No overlap found and the direction meets the size and task requirements. Check the features. | 36 |

The 21 include 11 pairs of QM9 properties. LogD and Caco-2 share 2,125 molecules. Rat microsomal clearance and MDR1 share 2,431. The two ADME tasks share seven and five molecules respectively with hERG Ki. The two Koenig tasks share 4,275 samples. Four Ginkgo pairs share 238 to 241 distinct sequences each. AbAgym EGFR and binding free energy share 11. Verify the samples on ARC before selecting directions. No directions were removed or reversed.

The Mac check used the complete InChIKeys from the individual pretraining exclusion files, replacing the old QM9 list with the [corrected QM9 reference](../tests/experiments/papers/qm9_structures.py). The new QM9 keys matched the reference. The 5,028 LogD keys matched a fresh read of the local source. The comparison retained stereochemistry. For antibodies the check matched both sequences together using [the original order](../tests/experiments/papers/check_antibody_views.py). The Mac used RDKit 2022.09.5. Exact agreement with ARC inputs is unverified.

**Features.** The 36 remaining directions have 46 shared-model comparisons. Of 188 shared views counted by direction, 58 had matching widths and sample orders consistent with their respective local inputs. For 125 views, at least one matching local file was missing. Five views depend on training samples. The 58 matches do not establish feature identity. Verify the feature definitions, sample order and saved arrays on ARC.

**Exact features.** Three directions use graph features learned on the source. Two more use ESM-2 entropy from Koenig binding to Ginkgo colloidal stability or titer. The [transfer code](../tests/experiments/opig_blueprint_transfer.py) previously used the target’s entropy scores even when applying the source’s exact features. On artificial data, all 3,840 values differed from the expected source selection despite equal feature counts. The local correction applies source entropy scores to each target sequence. Reselecting features on the target stays separate. The saved comparison records the change only when ESM-2 entropy is among the shared views. All 83 transfer and training checks passed. Test scores and ARC time remain unmeasured.

### How to check the proposed transfers before choosing them

**Mac check on 28 December.** The [transfer review](../tests/experiments/papers/transfer_inputs.py) reads the original samples in worker order. It compares full InChIKeys, including stereochemistry, or both antibody sequences together. The same molecule under different SMILES counts as shared. A paired antibody needs both sequences to match. Each direction is counted once under the first unmet requirement. All 105 directions stay listed.

On a private test plan with three real local molecule lists, the review reproduced 2,431 shared molecules between ADME RLM and MDR1, seven between ADME RLM and hERG Ki and five between MDR1 and hERG Ki. It left all files unchanged. The other 102 directions were outside this check. See `realTransfer28a.log`.

**LogD to hERG Ki.** A separate check on 5,028 and 1,412 molecules found no shared InChIKeys. It read all seven shared views on each task. I used real local arrays and artificial build records, leaving out the Pruned records to test that the report still identified the missing evidence. See `transferStatic28a.log`, 75.67 seconds. The 144 local tests in `transferSuite28b.log` passed, including a changed Pruned file while the other task was loading.

**Why compare values as well as feature counts?** The 58 matching widths above used 61 distinct task and view combinations. Of the 35 with two copies on the Mac, 14 had different values after loading, despite identical dimensions and sample order. Small numerical differences account for some of these. For hERG Ki, all 1,412 molecules matched both copies of Avalon, ECFP4 and atom-pair fingerprints. For physical descriptors, one copy matched the current raw values on all 1,412 molecules. The other matched the old scaling over the entire dataset on all 1,412. The [Papers linker](../tests/experiments/papers/representation_cache.py) already excludes older PDV files. Nothing here establishes a problem with the ARC arrays. See `featureMatch28a.log`, `featureDiff28a.log`, `fingerprintCheck28a.log` and `pdvFull28b.log`.

**Feature values on the Mac, 28 December.** I recalculated the fingerprints for LogD (5,028 molecules), ADME RLM (3,053), ADME MDR1 (2,641), Caco-2 (2,158) and hERG Ki (1,412). All 24 available files matched every value. All seven antibody files also matched. Those covered 48 mutation features on AbAgym EGFR, Ang2 and `ddg_combined`, and 40 amino acid frequencies on EGFR and Ginkgo HIC.

Counting each shared view once per direction gives 15 fingerprint checks across six directions and three antibody checks across three directions. These cover 18 of the 58 matching widths. The other 40 still need feature checks. The 125 without matching files and five that depend on training samples are separate. Verify all inputs again on ARC. The Mac used RDKit 2022.09.5. The first check reached 11 files before its 139-second limit. I checked the remaining files separately. See `fingerprintCheck28a.log`, `moleculeIdentity28a.log`, `moreMolecule28a.log` and `antibodyIdentity28a.log`.

**What to check on ARC.** Once the updated report is available, run this inside a compute allocation in the checkout with the new report and the run path in `NEW_RUN`.

```bash
python3 -Bu tests/experiments/papers/blueprint_pairs.py --run "$NEW_RUN" --inputs --details
```

The report checks the sample order, reads each required view and compares it with the original Pruned inputs on every available fold. It recalculates raw PDV values for comparison. Graph and entropy features use the original inputs to the training folds. Missing files, mismatches and missing search records are reported separately from the directions with shared samples. Matching the original inputs cannot by itself show that feature positions mean the same thing across datasets. The transfer worker checks the training folds and applies source features when it builds each comparison. This check never selects a direction, starts a search or changes the run.

### Reaction yields

On 27 December both local copies of each [input file](../src/kirby/datasets/reaction_yields.py) matched byte for byte. B10 and the Papers calculation gave the same test reactions on all five folds per task with scikit-learn 1.6.1. No additive group occurred in training and test on the same fold.

| Input | Reactions used | Additive groups | Test reactions on folds 0 through 4 |
|---|---:|---|---|
| Buchwald–Hartwig, `FullCV_01` | 3,955 of 3,955 | 22 named, each with distinct canonical SMILES | 898, 720, 720, 720, 897 |
| Doyle plates, `data_table.csv` | 4,312 of 4,599 | 23 named and one group of 180 reactions without an additive recorded | 899, 898, 898, 897, 720 |

**Component features.** B10 uses [all component names](../tests/experiments/benchmarks/b10_reaction_views.py). The [Papers comparison](../tests/experiments/opig_cgr_comparison.py) learns the available names from training reactions on each fold. For Buchwald–Hartwig the count fell from 45 to 40 or 41 features. For Doyle plates the count fell from 78 to 68 or 70 because the name and SMILES each supply a feature per additive. All omitted features were zero throughout training and each held-out reaction used at least one. All retained features matched exactly. The effect on test RMSE is unmeasured.

**Evidence.** On the Mac see `reactionAudit27a.log` and `ac27/reactionAudit27.json` in `/Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP`. Neither file contains B10 prediction scores. The standard Mac results directory had no B10 files. The [recorded screen directory](../NEW_DATASETS.md) on ARC still needs checking.

**B10 before view selection.** The [read-only report](../tests/experiments/papers/reaction_report.py) checks each task separately. For random forest and LightGBM each task needs 16 views alone and 15 with 30 bond-change counts added. Each of the 62 results needs predictions for the same held-out reactions. Compare mean RMSE in yield percentage points over the same five folds. Linear CKA with CGR Morgan comes from the summary. The report checks matching values on both sides of the table. B10 gives the mean over available folds. The summary alone cannot confirm the number of folds used for CKA.

The 27 December Mac check used real reaction files, the B10 summary writer and artificial features and predictions. The report recomputed all 620 fold errors and left 255 files unchanged. All 43 reaction and cache tests passed. The checks caught repeated test folds, mismatched sample order, different predictions and a missing file. See `reactionAuditScreen27a.log` and `reactionCheck27a.log` beside the input check above.

**28 December · check all five folds before choosing reaction views.** The original report accepted a summary based on four Chemprop folds. It also accepted five CGR Morgan features for one model and six for the other. These were deliberate changes to artificial results. The 620 prediction errors still matched. See `beforeB1028a.log`.

The Mac [comparison](../tests/experiments/papers/reaction_comparison.py) now checks the feature counts between models. The additional [overlap check](../tests/experiments/papers/reaction_cka.py) reads the original feature files for 16 views per task. It checks the training and test indices for each Chemprop fold. It checks the order of fixed views where the file records it. It recalculates linear CKA with CGR Morgan for all five test folds and compares the mean with the two decimal places in the B10 summary. The summary alone cannot establish the original order of a fixed view.

On the real reaction splits with artificial features and predictions, the check reproduced 160 overlap calculations and 620 test errors in 11.09 seconds. All 335 files were unchanged. All 14 [reaction tests](../tests/test_papers_reaction_comparison.py) passed, including missing and switched inputs. See `verifyB1028a.log` and `reactionAll28a.log`. The actual B10 scores and overlaps still need checking on ARC.

**Checking the prediction after the screen · 28 December.** The comparison with and without condensed graphs stored a score for each fit. A change of ten yield percentage points to any one of four RMSEs passed the original check when the paired difference was recalculated. The four examples covered a single view, a hybrid, the full fingerprint and the features the hybrid took from the fingerprint.

On the Mac, the [comparison](../tests/experiments/opig_cgr_comparison.py) stores the test indices, yields and individual predictions. The [ledger](../tests/experiments/papers/reaction_comparison.py) checks those reactions against the input order and recalculates each score before using a saved fold or accepting the result. With 20 artificial reactions, the random forest and LightGBM reproduced the same scores as before and the check rejected all four changes. Both searches read back all five folds. In a separate test, changing one prediction repeated just that fold for that search. All 47 [reaction and reporting tests](../tests/test_papers_reaction_comparison.py) passed. See `reactReplay39a.log`, `reactReplay39fixed.log` and `reactionVerify40a.log` in the directory above. The actual B10 results and Adelaide’s choice of views are still needed.

After the report is installed, run inside an allocated session from the KIRBy directory. The [screen notes](../NEW_DATASETS.md) give the B10 path. The separate preview for antibody searches does not install the report.

```bash
python3 -Bu tests/experiments/papers/ledger.py --run /data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7 audit --reaction-cka /data/stat-ecr/scat9264/screen/run_2026_11_01/reactions/b10_views
```

## Which search supplies a result?

Check the [search comparisons](../PAPER_2_OUTLINE.md) against the [December settings](../PAPERS_TONIGHT.md#four-ways-of-finding-a-hybrid). The last confirmed plan uses pruned winners.

- **Pruned.** Preserve all 195 original searches. The [ARC preview](../PAPERS_LEDGER_BLOCKERS.md#the-main-search-comes-first) adds 310 capped and uncapped searches on 31 tasks with donors. Verify each [condition](../tests/experiments/papers/main_augmentation.py) starts before pruning, with identical folds, models and eight budgets. Retain ties.
- **Full.** At the budget selected by Pruned, compare the inner scores and times on matching folds. Full is a reference only. For C02, verify the [Pruned selection](../tests/experiments/papers/clean_read.py) and both augmentation settings. A separate [Reduced search](../tests/experiments/papers/additional_search.py) handles a changed prediction task, including the individual measurements comparison on hERG IC50.
- **Fast and reduced.** The fixed fast list covers eight budgets. Its uncapped option and 400 reduced comparisons were previewed only. Reduced learns four lists from each task’s five pruned folds. [Additional searches](../tests/experiments/papers/additional_search.py) can use the lists separately. Disclose reuse across folds, including possible influence from samples held out on another fold.
- **Search tables.** [Match each shorter search with full](../tests/experiments/papers/matched_searches.py) by task, model, fold, budget and condition. Check uncapped where available. Inspect [`--matched` and `--summary`](../tests/slurm_scripts/runbook/PAPERS.md#compare-each-search-with-full) for scores, loss frequency and size, and seconds for matching work including early pruning. Flag conflicting common fits and missing times. Whole searches need separate timing. Compare capped and uncapped scores and actual feature counts.
- **Methods.** Local C02 analysis (`tests/analysis/paper2/prediction.py`) supplies each chosen allocation method and best inner score per method. Check all five methods and spread across folds. Document all six search settings, augmentation, three levels of grouped splitting and the [comparison with other methods](../thesis.tex). Explain Jaccard on binary views and support for other pairwise distances.

### How often did 2,000 win?

**29 December, 15:55 UTC · original Pruned general search.** The [review across 39 tasks](budgets.md) found 18 outright wins at 2,000 requested features on 62 verified outer folds across 16 tasks. One more tied. On Ginkgo Titer fold 4 the random forest gave the same inner Spearman correlation at 500, 1,000 and 2,000. The other 43 favoured fewer features. Counting the models separately gives 37 outright wins and one tie in 127 results.

[The ARC check](../tests/experiments/papers/budget_folds.py) compares inner validation scores across the selected downstream models. It takes the lowest RMSE or highest Spearman correlation or AUROC and counts each fold once, including after a retry. This excludes kNN, the similarity search and both searches with added features. The [task and model results](budget_times.tsv) keep matched timings separate from scores. The earlier [individual reports](pruned_budgets.tsv) show the best budget for each model. A dash means a score was unavailable in that report.

| Task with repeated outright wins at 2,000 | Wins | Verified folds |
|---|---:|---:|
| ADME RLM | 4 | 4 |
| ADME HLM | 2 | 4 |
| ADME MDR1 | 2 | 5 |
| AbAgym EGFR | 2 | 5 |
| Ginkgo Colloidal | 2 | 5 |

Across the nine tasks with all five folds verified, none chose 2,000 outright on a majority of folds. Examples below compare the best inner score with all smaller budgets, allowing the model to change.

| Inner RMSE, lower is better | Best below 2,000 | At 2,000 |
|---|---:|---:|
| ADME HLM fold 0 | 0.436278 | 0.434391 |
| ADME HLM fold 3 | 0.429813 | 0.429788 |
| ADME MDR1 fold 0 | 0.439521 | 0.435844 |
| ADME MDR1 fold 3 | 0.443731 | 0.443148 |
| Factor Xa fold 0 | 0.913074 | 0.911450 |

On AbAgym EGFR fold 4, the DNN reached an inner Spearman correlation of 0.412161 at 25 features. The SVM reached 0.416747 at 2,000. Higher is better.

**Would 5,000 help?** Check [Ginkgo Colloidal and AbAgym EGFR](budgets.md#what-does-doubling-the-budget-buy) at the larger C33 budgets first. RLM has 15,317 features across nine fixed views on the Mac before selection. Its SVM improved by 0.00122 RMSE on average at 2,000 compared with 1,000. Both models combined took 7 h 35 min to score at 2,000 across four folds.

**What the timings cover.** Use `--budget-times` on the [Mac reader](../tests/experiments/papers/master_list.py) with an optional task name. The report `saved_check_M3LownU3` on ARC saved the eight scores per model and fold in `pruned_budgets.tsv`. Its `pruned_costs.tsv` gives features used, time per budget and time for matching settings. A recorded feature count averages the inner folds and is stored as an integer. No additional fits were needed.

**Mac check.** The private check reproduced all 232 reported scores for 29 model results across 13 folds before HLM fold 3 arrived. The check used simulated times and ledger checks. See `bud128a.log` and `cost128a.log`. The [later ARC check](budgets.md#where-the-numbers-came-from) supplied the measured times.

**Protecting completed folds.** [The check for Pruned results](../tests/experiments/papers/pruned_winners.py) expects exactly eight budgets. [The restart check](../tests/experiments/papers/search_inputs.py) compares the list against the settings saved at the start. Editing the existing list could prevent original results from passing verification or resuming. An exact 5,000 request is open. Testing a new budget separately would preserve those original results. Adelaide wrote “if those are winning I want the winning combinations used”. Compare the eligible [blueprints on the same training samples](budgets.md#how-should-the-winner-reach-prediction) using inner validation before fitting the winner.

**What C33 already tests.** On the Mac I checked the retained molecules, scaffold groups, training counts and available feature counts without fitting a model. The three RLM training folds each have 2,442 molecules. The largest budget based on the training count is twice that number, **4,884**. On MDR1 the three counts are 2,112, 2,113 and 2,113, so the same calculation gives **4,224**. Both tasks also have the fixed requests of 4,000 and 8,000. Confirm the counts with the actual ARC inputs. The ordinary prediction still cannot use the larger winner. The [new C33 check](budgets.md#can-the-exact-winning-hybrid-be-recovered) can reproduce the first hybrid’s features on the same fold.

To check a task on the Mac, use `python3 -B tests/experiments/papers/master_list.py --task adme_rlm`. The original Pruned figures come from the dated report. `--topic budgets` gives the count across tasks.

**Earlier evidence.** In October's separate C33 results, the Ginkgo Colloidal SVM improved from 0.35190 at 2,000 to 0.39231 at 4,000 requested features. The DDG SVM fell from 0.32650 to 0.27718. These are mean held-out Spearman correlations across five folds from an earlier search. They cannot tell us the best training budget for a December fold.

### Which budgets did C33 actually test?

**Where the settings come from.** The main Pruned search ends at 2,000 requested features. [Reduced](../tests/experiments/reduced_search.py) narrows the list of importance methods, allocation methods, internal evaluators and view counts. It leaves the experiment in charge of the budgets. [C33](../tests/experiments/papers/reduced_nested.py) runs this search separately, so a budget missing from Pruned can still be tested for overfitting. Its results do not enter the usual predictions in either paper.

**LogD · 8 October.** The DNN selected a budget of **5,028** on outer fold 3. Its five selected budgets in fold order were 8,044, 4,022, 2,000, 5,028 and 3,016. The smallest training set had 4,022 molecules. One of the budgets was 1.25 times that count, rounded to 5,028. The code used the training count even though the whole dataset also had 5,028 molecules.

Mean held-out RMSE across five folds in the older LogD comparison is shown below. Lower is better. Each line uses the same requested budget on every fold.

| Features requested | DNN | SVM |
|---:|---:|---:|
| 2,000 | 0.41544 | 0.43122 |
| 3,016 | 0.40664 | 0.43174 |
| 5,028 | 0.41390 | 0.43523 |

**Features actually used.** At 5,028 the per-budget records average 3,805 features for DNN and 3,990 for SVM. On fold 3 the DNN record for that budget lists 3,453, while the separate rebuild of the first hybrid lists 3,580. Both records name the same budget. [Across 120 matches in October](budgets.md#can-the-two-october-records-be-combined), 39 differ in feature count. Check each rebuild separately. The [current checks](../tests/experiments/papers/budget_results.py) match the selected budget to its training score, held-out score, number of features and equally many random features. The October results lack this evidence. Keep them separate from the December run.

**Which tasks?** The October archive `/Volumes/seagate/kirby_results_2026-10-10b/complexity/c33_budget_overfitting/` contains scores at 4,000 and 8,000 for 13 of the current task names. Both models have five fold scores for hERG Ki, Caco-2, LogD, hERG blocking, combined ΔΔG, AbAgym EGFR, Ginkgo titer, AC-SINS and colloidal stability, AbCoV KD and Buchwald–Hartwig. QM9 gap and therapeutic humanness have three each. The older 30 September AbAgym Ang2 file in `kirby_server_results_2026-10-01` also has three. The [chat history](../PAPERS_TONIGHT.md#what-do-the-messages-and-code-show) led to the earlier `kirby_results_2026-10-09` copy of `logd.json`. Both copies match. See `c33archive119a.log` for the checks. These are historical results only.

**Current plan · 29 December.** [C33](../tests/experiments/complexity/c33_budget_overfitting.py) uses its own Reduced search with the original views on all 39 tasks. Each outer fold tests the budgets together. The eight main budgets through 2,000 are joined by 4,000 and 8,000. C33 also multiplies the smallest training sample count across the folds it uses by 0.5, 0.75, 1, 1.25, 1.5 and 2. It rounds these budgets and omits duplicates, values below 10 and values at or above the total number of available features. The fixed budgets remain. A hybrid can use fewer features than requested.

**Mac checks.** With artificial inputs the ARC revision `1e8bd145` and current Mac code both passed the larger budgets to the search on all 39 tasks (`c33test118b.log` and `c33mac119a.log`). With the corrected 4,992 QM9 molecules, the first three folds had 3,993, 3,993 and 3,994 training molecules. That gives 4,991 at 1.25 if the views together have more than 4,991 features. The October file used 9,978 molecules. On the Mac H3K27me3 had 3,572 training samples in the smallest fold and 9,160 available features, giving budgets of 4,465 and 5,358 at 1.25 and 1.5 (`c33size119b.log`). These checks fitted no models. The December run still needs its own results.

### How many searches run inside C06, C23 and C33?

**Why these searches run.** C02 can use the hybrid selected by Pruned. C06 changes a model setting. C23 changes the internal evaluator. C33 checks budgets near the number of training samples as well as the usual budgets. The existing search need not contain a score for a changed setting. A worker runs these searches inside the experiment. Opening one calculation per task and experiment would add 117 calculations across 39 tasks.

**28 December · local count before sample limits.** The [C06](../tests/experiments/complexity/c06_within_family_gradient.py), [C23](../tests/experiments/complexity/c23_evaluator_model_matching.py) and [C33](../tests/experiments/papers/budget_results.py) comparisons currently use the original features. The main Pruned searches and the repeated searches on changed training labels retain all three options wherever donors exist. These three comparisons have their own search settings. No change to those settings follows from this count.

| Question | What counts as one search on one outer fold? | Current count | Extra if both augmentation choices were repeated |
|---|---|---:|---:|
| C06 · Does changing model capacity change the preferred budget? | One capacity setting in one model family | 872 | 1,328 |
| C23 · Does the choice of internal evaluator matter? | One downstream model and one evaluator comparison | 1,242 | 1,898 |
| C33 · What happens as the budget approaches the number of training samples? | All models and requested budgets together | 141 | 210 |
| Total | | 2,255 | 3,436 |

For example, hERG Ki uses five folds. Four SVM and four DNN settings give 40 C06 searches. Four comparisons per model and one additional DNN comparison give 45 for C23. C33 adds five. That makes 90 searches inside three calculations. Repeating all of them with both kinds of augmentation would give 270. The number of configurations per search varies. Neither runtime nor the change in held-out error follows from that ratio.

**How to reproduce the count on the Mac.** See `ac28/p2counts36.py` and `p2counts36a.log` in the [local check directory](results.md). Sum by prediction task using the registered models, eligible model families before sample limits and the assigned outer folds. The 31 tasks with donors contributed 664, 949 and 105 searches respectively. The other eight contributed 208, 293 and 36. The latter have no added searches. A missing model family is reported separately by C06. Check the sample limit against the loaded data before using the counts as a forecast. For hERG IC50 the limit uses the largest training fold, counting measurements grouped by molecule.

**C06 result checks on 28 December.** A saved budget and score alone did not identify the winning hybrid. The [reader](../tests/experiments/papers/capacity_results.py) now checks the fold, Reduced search, evaluator, allocation and importance methods, view count, feature counts by view and augmentation. The [tests](../tests/test_papers_capacity_results.py) damaged each in turn. All 15 damaged examples passed the old reader. All were rejected after the change. In the nine restart examples, only the affected fold ran again. The 48 checks passed. See `capRepro37a.log` and `capChange37a.log`.

On 64 artificial training samples and 16 held-out samples the same SVM and ten features gave identical RMSE on all five inner folds with two and three views. The mean was 1.10517. The two selected hybrids had different features. Their held-out RMSEs were 0.92430 and 0.91011. Asking for three of three views matched asking for all views. At a budget of 25, the two hybrids used 13 and 18 features respectively. All six outcomes were unchanged when the order was reversed with separate caches. See `capReal37a.log` and `capCold37a.log`. This checks record keeping only. No Paper 2 performance result follows from artificial samples.

## Which predictions need checking?

**HER2 by mutation count.** [The checks in C02](../tests/test_papers_mutation_scores.py) at `1833950c` compare the number of test samples in each group across models, preserve the order in small examples and reject unexplained missing scores. Check the first production files against the [local counts for the two HER2 tasks](paper3.md#her2-by-mutation-count). A binary group containing only one class has no defined AUROC. Keep its sample count. The Mac and ARC samples still need matching.

**C01 and C02.** On QM9 the final DNN can use molecules from the same scaffold for fitting and early stopping. [The measured split comparison](../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) leaves outer folds unchanged. Decide this before starting the affected DNN predictions. Preserve results of other models.

Use the local task, model, metric and fold list (`tests/analysis/paper2_figure_and_table_register.md`) for all 39 vector tasks. Verify the same ordered samples, labels, groups and training features throughout.

- **Splits.** Check the two Adams random splits, Ginkgo competition folds, separate CDR loops and HER2 single linkage at 80% identity. Give the [Adams counts and HER2 comparison with 70%](../PAPER_OUTLINE_NOTES.md#the-two-adams-scans-compute-nodes-and-the-counts-behind-the-random-folds). Check [hERG IC50 individual measurements](../tests/experiments/papers/view_results.py) separately from searches on molecule means.
- **C01.** Report samples, metric, views, their widths and each model’s held-out score on every view. From all single views in the local report (`tests/analysis/paper2/prediction.py`), count how often each wins and where models disagree. Retain ties.
- **C02.** The local reader (`tests/analysis/paper2_prediction_folds.py`) pairs C01 and C02 on all five folds. Show the hybrid, training-selected view, best observed view and joined principal components at the selected budget. Check training-only scaling and the sample limit on components. Report actual widths, losses and small differences. C02 alone checks only two single views.
- **Separate results.** [C02 records](../tests/experiments/papers/paper2.py) both HER2 tasks by mutation count and MAE from the same predictions as RMSE for D2, Factor Xa and Mpro. Check the [published MAEs and differing folds](../PAPER_OUTLINE_NOTES.md#the-three-chembl-targets-the-published-error-ranges) separately. Verify humanness for RF and XGBoost. Germline identity alone still needs matching evidence.
- **C04.** For every regression task verify [ten-neighbor prediction](../tests/experiments/complexity/c04_importance_as_metric.py) on joined views with inverse distance weighting. Compare unweighted distance, each training-only importance weighting and three separate weight permutations per fold.

### Does C02 use the selected features?

**28 December on the Mac.** Selecting nine features from the right views is insufficient if one of the nine changes. Replacing one index with a different index in the same view passed the old check for both capped and uncapped hybrids. The [new check](../tests/experiments/papers/selected_features.py) compares each selected index with the selection on the training samples. Both changes now stop that prediction before fitting. No such error was observed in a production result.

On four artificial examples, each with 64 training samples and 16 held out, I fitted the same SVM with three choices at a requested budget of ten. Each choice used one configuration. I then read the saved training scores and used [C02](../tests/experiments/complexity/c02_complexity_grid.py) for prediction.

| Example | Original inner RMSE | Capped | Uncapped | Lowest inner RMSE |
|---|---:|---:|---:|---|
| One original feature gave the label | 0.87565 | 0.81715 | 0.85587 | Capped |
| Binary views with an added signal | 1.02869 | 0.48205 | 0.45366 | Uncapped |
| Continuous views with an added signal | 1.04473 | 0.49023 | 0.57273 | Capped |
| Six original features gave the label | 2.37469 | 2.44113 | 2.58600 | Original |

Changing every held-out label left the selected features and both hybrid choices unchanged in each example. In the last example, the original beat the capped hybrid on the initial test set, with RMSE 1.0753 against 1.6844. With changed test labels the capped hybrid scored better, 32.3007 against 32.6163. The original still supplied the prediction chosen in training. The four examples test that selection rule. They give no estimate of how much augmentation helps on real tasks.

The [Papers reader](../tests/experiments/papers/view_results.py) checks the saved feature indices, widths, distinct selections and training record for each fold. Changing an index in one fold required that fold alone to run again in the restart check. Older C02 examples without these records cannot verify a new Papers result. The thesis files retain their earlier format. ARC has no recorded C02 results in this run. On ARC, check an actual selection that adds features as well as one that keeps the original.

### Can a restart detect changed views?

**28 December · Mac.** C01 and C04 both reused a finished result after a feature value changed. The same happened when a feature learned from the training samples changed. The sample counts, labels and feature counts stayed the same. On a separate example of 64 artificial samples, altering one value changed C04’s unweighted RMSE from 0.892188 to 0.891908.

[The restart](../tests/experiments/papers/paper2_views.py) now checks the values in each fixed view, the training and test indices of every fold and the features learned on its training samples. A change in one view invalidates the joined comparison in C04. C01 can still reuse an unaffected fit. [Both experiments](../tests/test_papers_c01_c04_restart.py) rejected changed examples and resumed unchanged ones. [S01](paper3.md#which-s01-results-can-a-retry-keep) also checks each representation separately. An earlier file without this evidence cannot justify skipping a calculation. No affected production score has been identified.

The [ledger also checks the saved results](results.md#checking-saved-results-when-a-pruned-fold-finishes-later) as matching original Pruned folds become available. C01 and C04 can still start before the hybrid searches finish.

### Can a restart detect a changed score?

**29 December · Mac, artificial data.** A C01 restart accepted a changed prediction score and a changed estimate of mutual information. It also accepted a result copied from another set of labels. In C04 I could copy a complete importance calculation from a different task, set of labels, groups, fixed feature values or split. The widths, method and fold number still matched. All eight tests failed in `partial85a`. This was a local test of how the files are read. There is no evidence that any of the ARC files changed in this way.

[The saved calculation](../tests/experiments/_checkpoint.py) now includes a digest of its inputs, settings and values. [C01](../tests/experiments/complexity/c01_rep_characterization.py) checks each view profile and model fit. [C04](../tests/experiments/complexity/c04_importance_as_metric.py) checks each importance method on each fold. An unverified calculation in an interrupted run needs repeating. A finished result still goes through its usual checks. There is no request to repeat the ARC examples.

- `partial85b` passed 103 tests, including all eight failures. `isol85a` passed 417 tests in a separate copy with 166 project imports checked.
- `record85a` checked 390 sets of importance scores from the earlier artificial tests on 26 tasks. All 130 per method matched after saving with the new checks. A change to one score, a different task or a missing record of the inputs was detected in every example.
- `abc85b` interrupted C01 and C04 after each had saved seven calculations. Both reused all seven on restart. C01 finished all 10 view profiles and 100 fits, five folds for each view with LightGBM and XGBoost. C04 finished all 15 importance calculations. S01 reported 30 mean correlations. All three reports on the 60 artificial AbCoV KD samples agreed on inputs and passed the ledger checks. Only the timestamps differed from the earlier reports. The next start read the completed files unchanged.

### C04 before the hybrid searches

**29 December · faster distances on the Mac.** [C04](../tests/experiments/complexity/c04_importance_as_metric.py) can leave exact zeros out of a Manhattan sum. It still calculates every importance score and shuffles the complete list of weights before each control. It keeps the full calculation for other distances, possible changes to the neighbor search and nonfinite features.

On hERG Ki fold 0, 11,756 of the 15,085 LightGBM weights were zero. DeepLIFT had 1,007 zeros. With 1,129 training and 283 held-out molecules, the two methods, three shuffles each and the unweighted comparison took **35.37 seconds**, down from **55.73 seconds**. Every neighbor, distance, prediction and score matched. Held-out RMSE was 0.627992 without weights, 0.616830 with LightGBM gain and 0.623995 with DeepLIFT. These are Mac checks for one fold. They exclude importance calculation and TreeSHAP. Keep them separate from the five ARC folds.

**After an interruption**, the regression comparison now reads the predictions already made for each fold and shuffle. It checks the run, method, distance, number of neighbors, scaled values, labels, weights and predictions. The Mac test interrupted the same example after six of nine calculations. Restart finished just the other three in 18.65 seconds. Reading all nine again took 1.21 seconds. Changing one saved shuffle made only that shuffle repeat. The earlier sources remained unchanged.

See `speed107b.log`, `compare107a.log` and `fold108a.log` on Seagate. The earlier Mac importance file predates the new check of the run. The timing test checked the original record and its feature and sample order on a copy. The production reader still requires its full record. All 343 related tests passed, including changes to training and held-out features. These changes are outside the proposed worker.

**29 December · hERG Ki on ARC.** [Job `14430600`](results.md#herg-ki-distances-on-arc) ran C04 in 535.9 seconds and verified the saved result. Across the five held-out folds, mean RMSE was 0.619965 without weighting. Mean RMSE with weighting was 0.620763 for DeepLIFT, 0.600003 for LightGBM gain and 0.604532 for TreeSHAP. A second invocation verified the saved C04 file without repeating the calculation. The five folds matched the original Pruned searches. Production results remain outstanding.

**29 December · real hERG Ki data on the Mac.** The [replacement distance check](../PAPERS_ARC_NEXT.md#check-distances-in-parallel-on-arc) launched C04 through `run_dataset.py`. DeepLIFT and LightGBM gain on training fold 0 finished before the 125 second limit. A separate copy of the worker verified both sets of 15,085 importance scores against the saved values and the order of the features. The Mac check stopped before the other 13 calculations and held-out RMSE. The five-fold check on 64 artificial samples finished all 15 calculations and read the results without repeating the fits.

**28 December · saving work during C04.** In the separate [hERG Ki check](antibodies.md#checking-the-changes-together) the Mac reached the 107 second limit while calculating feature importance. The [Mac code](../tests/experiments/complexity/c04_importance_as_metric.py) now saves each method on each training fold. A retry checks the original labels, groups, views, folds, fitted feature values, methods and the version of the calculation. The saved values must match the method and fold. A changed score, incomplete array or change to the features makes the affected calculation run again.

**What passed.** On 60 generated samples with seven features, I interrupted the calculation after four of the 15 training calculations. The restart used those four and ran the other 11. A second read used all 15. Every number matched the code before the change, including predictions scored on each fold. I used DeepLIFT, LightGBM gain and TreeSHAP. These are tests of recovery. They give no estimate of the prediction error or time for the real datasets.

An explicit request to rerun from Python now starts fresh for C01, C04 and S01. Ordinary retries keep their earlier work. The 237 related tests passed. The logs are `suiteC0448a.log` and `realC0448b.log` in `ledger_checks_20261224_1324/master26.teNTdglP` on the papers drive. The new restart code is local. Use the [parallel check](../PAPERS_ARC_NEXT.md#check-distances-in-parallel-on-arc) for C04 and S01. The earlier combined worker check used different versions of both programs.

The [selected request](results.md#what-can-the-command-open) lets C04 proceed on its own or together with S01. I checked that it leaves C01 closed, preserves earlier choices and refuses to open either experiment in a combined request if one check fails. The updated command still needs an ARC check.

C04 needs the joined representations on a regression task. The search for a hybrid and the C01 decision on neural network training can wait. The December plan has 26 regression tasks. The Mac rehearsal found 23 with completed builds in the latest ARC example. The first production result still needs checking.

**28 December · Testing the weighting.** The [calculation](../tests/experiments/complexity/c04_importance_as_metric.py) used the input feature type for the weights. With integer features every fractional weight became zero. On 64 artificial samples, the weighted prediction and all three permutations gave the same RMSE of 0.9256. Keeping fractional weights gave RMSE 0.8558 and the three permutations gave 0.8342, 0.8378 and 0.8605. All saved scores then matched the same inputs stored as floating point. No affected ARC score has been identified. The two Mac caches had at least one floating-point view for 25 tasks. Ginkgo titer lacked local files for this check.

**Work per task.** With three importance methods and five folds, the unweighted predictions took 15 nearest-neighbor calculations. The Mac now makes those predictions once per fold, saving ten of the previous 75 calculations. All 15 weighted predictions and 45 permutations remain. This does not measure the saving in ARC hours.

A separate artificial check computed importance with DeepLIFT, LightGBM gain and TreeSHAP using the 51 or 52 training samples per fold. An initial restriction on the Mac temporary folder blocked DeepLIFT. The ledger rejected the incomplete comparison. With the temporary folder on the external drive the [report](../tests/analysis/paper2/prediction.py) read every method and permutation on all five folds. Restarting used the saved file without repeating any fit. The [tests](../tests/test_papers_paper2_inputs.py) also reject importance scores assigned to the wrong number of features in one view, even if the total matches. All 127 related checks passed.

## Which comparisons explain the prediction?

The [worker](../tests/experiments/papers/worker.py) passes the [settings and checks](../tests/experiments/papers/paper2.py) to the experiments. Each item still needs a verified production result. [C06, C23 and C33](../tests/experiments/_shared.py) use folds 0–2 outside the listed exceptions. Report actual coverage.

### Budget, feature selection and the downstream model

- **C09.** [C02 and C06 must finish first](../tests/experiments/papers/plan.py). Plot held-out curves at each budget with C02 picks and C17 comparisons. Check prediction of leading principal components and compare effective rank at equal widths. [C09 saves the variance shares](../tests/experiments/complexity/c09_formal_analysis.py) for model, budget, interaction and residual. Check validity and report the shares separately. The local reader (`tests/analysis/paper2/budgets.py`) omits them.
- **C09 · 28 December.** The [check of agreement between models and between budgets](../tests/experiments/complexity/c09_formal_analysis.py) kept the last configuration for each model and budget. It now takes one mean per configuration, using the same scores as the variance calculation. On 12 artificial configurations the earlier check gave an intraclass correlation of 1 for the two models and −1 for the two budgets. Both are approximately zero when all configurations count. Changing the order three ways kept the corrected answers. The mean training Spearman correlation across configurations stayed 0.39583. These checks concern the summary. They do not change the selected hybrid, its predictions or the searches.
- **Which configurations count?** Pruning can leave a configuration on just one outer fold. [The C02 reader](../tests/experiments/papers/view_results.py) accepts that case and distinguishes original, capped and uncapped. A duplicate within the same fold and method, inconsistent saved inner scores and an incorrect spread can change the evidence even when a summary was regenerated from the same file. Five damaged examples had passed. They now fail at the affected fold. The [combined tests](../tests/test_papers_formal_results.py) passed 233 checks, including reports and figures. See `icc45a.log`, `icc45b.log`, `evidence45a.log` and `evidence45b.log`.
- **C09 verification.** Rechecking C02 outside the worker wrongly rejected three local examples covering capped and uncapped augmentation, full winners and both together. [Fix `9b385ca0`](../tests/experiments/papers/formal_results.py) passed 56 local checks including [rejection of inconsistent settings](../tests/test_papers_formal_results.py). Verify ledger completion and a separate audit on ARC.
- **C17.** [mRMR limits](../PAPERS_LEDGER_QUESTIONS.md#20-feature-selection-limits) remain open for budget, candidate features and training samples. Match recursive elimination, random selection and mRMR to C02’s selected budget. Give test scores, actual widths and paired fold counts. Leave unavailable mRMR results unreported.
- **C18.** Use the [new comparison](../tests/experiments/complexity/c18_diversity_vs_depth.py) on every task. Match importance method, budget and folds. Plot one, two, three, five and all views against the hybrid’s contributing views. Verify both equal allocations, distinct hybrids, shortfalls and donors. Earlier results used a different design.
- **C06 and C16.** Check [capacity versus selected budget](../tests/experiments/papers/capacity_results.py), including undefined GP results. For [regularization](../tests/experiments/papers/regularization_results.py), fix two distinct hybrids per available budget and two full single views. Compare score changes at the budget extremes. DNN dropout, LightGBM and XGBoost depths and GP length scales remain open.
- **C23.** Check [all five internal evaluator comparisons](../tests/experiments/papers/evaluator_results.py) with separate searches. Report each picked budget, score and spread across folds in the supplement. Budget can change with evaluator.
- **C19.** Verify [unweighted, feature-weighted, sample-weighted, combined and above-median features](../tests/experiments/papers/training_weights_results.py) at 100 features where available or the fold’s best budget elsewhere. Flag unsupported GP weights. Multiclass HER2 agreement and minimum weight remain open. Evidence across every budget remains outstanding.

### Added features and contributions by view

**28 December · hERG Ki features.** The Mac check used the saved SVM examples on fold 0 with 10 features requested, 1,129 training molecules and 283 held out. It compared each selected feature to the original arrays on both sets of molecules. It then checked every prediction input in C22, including five shuffles per contributing view. The ledger checks and the analysis recovered the same views and feature counts.

| Example | Original features | Added features | Views contributing, including donors | Prediction calls checked |
|---|---:|---:|---:|---:|
| Original | 10 | 0 | 10 | 51 |
| Capped | 5 | 5 | 7 | 36 |
| Uncapped | 10 | 20 | 14 | 71 |

The capped example added three Coulomb matrix features and two 3D pharmacophore features. Uncapped added three Coulomb matrix, five 3D pharmacophore, six MACCS and six USRCAT features. The three saved inner RMSEs were 0.743061, 0.740908 and 0.661272 in table order. These are individual examples. The check used the model's own unshuffled predictions as a reference and never calculated a test score.

The checks took 13.86, 13.30 and 14.13 seconds on the Mac, excluding setup. See `realContrib28a.log`. No search ran and all three source databases remained unchanged. The ARC examples with zero additions and this Mac check cover different cases. Verify the final scores and view contributions on actual ARC results.

- **C21.** The [outline](../PAPER_2_OUTLINE.md) describes engineered features, top features from other views and both on a fixed view and hybrid. The [Mac comparison](#what-do-extra-features-add-to-the-same-starting-point) now supports all three when requested. The earlier settings supply only engineered features to the hybrid. Eight tasks lack engineered features. [Task and admission settings](../AUGMENTATION.md#paper-2-augmentation-comparison) remain open. Verify both decoy donors, random controls, zero additions and the unchanged starting features.
- **C22.** [Five shuffles per contributing view](../tests/experiments/complexity/c22_explainability.py) give held-out score changes without refitting. The original code skipped donor shuffles. The change at `140f28f2` measures donors in the fitted order and checks the feature total, prediction count, signed shares and scores. Earlier donor-free results keep their format. All 122 focused tests passed locally, including a test where only a donor predicts the label. Verify a real result with added features on ARC and through the [Mac analysis](../tests/analysis/paper2/importance.py).
- **Which features move together in C22?** The original view names and donor names are disjoint on each of the 39 tasks. C22 uses the main hybrids. It does not read the extra features offered separately in C21. That removes the joint versus separate shuffling question from the current work. The [master list check](../tests/experiments/papers/master_check.py) reports a new overlap if the registered lists change. This checks names. It says nothing about correlations between different views.
- **27 December, artificial features.** For each task the last contributing view alone determined the predictions. The 39 original, 31 capped and 31 uncapped examples had 1,226 contributions, including 234 from donors. Each shuffle kept both features of one view together. After saving and reopening the results, the ledger checks and the analysis identified the same single view with a positive drop on each example. The 6,231 calls include the original prediction on each example plus the five shuffles per view. No conclusion about actual feature importance follows from this test.

### Intervals, ensembles, overfitting and information

- **C08.** Compare [90% interval widths](../tests/experiments/papers/conformal_results.py) relative to held-out label range for the same model’s hybrid and best single view. Check coverage beside width on binding scans and flag zero ranges. Keep classification set sizes separate.
- **C11.** Verify training-only ensemble selection against the hybrid and best single view. Check exact membership for supplied folds. [C11 reconstructs folds from groups](../tests/experiments/complexity/c11_ensemble_vs_hybrid.py). [Compare costs per fold](../tests/experiments/papers/ensemble_costs.py) including donors, deployed models, four bytes per feature, construction, fitting and prediction. Compare fits saved per retraining with final search fits. Measure time separately.
- **C33.** [Verify outer training and held-out scores from one fit](../tests/experiments/papers/budget_results.py) beside equally many random features on the same test samples. Keep inner validation separate. Earlier files lacking a fitted training score cannot answer overfitting.
- **S03.** Check [held-out information](../tests/experiments/papers/s03_features.py) per contributing view including donors against the full view, equal-width random features and principal components. Report both differences with the [component sum and shuffled-label correction](../PAPER_2_OUTLINE.md). [The plan excludes all six nucleotide tasks](../tests/experiments/papers/plan.py). S03 disables the neighbour comparison used to justify the earlier exclusion. Check whether the same exclusion should apply here. Check uncentred SVD on wide views and whether the saved description matches when the information estimate is clipped.

## Which comparisons need their own inputs?

**27 December · checked together on the Mac.** An [artificial plan](../tests/test_papers_master_list.py) listed every proposed transfer direction, both reaction tasks, C03 and all six Matbench names. The analysis found every example alongside the original 877 entries. All four comparisons stayed on hold. The terminal report showed the missing inputs behind the closed Paper 2 step. Removing one entry from each comparison in turn exposed each omission. Repeating the extension on the intact example added nothing.

The example tests the ledger only. It includes directions with overlapping samples to check the names. It gives no approval to run them. See `optionalRead27a.log` (5.65 seconds) and `optionalReporter27b.log` (6.26 seconds) beside the Mac list.

- **C03 · absent.** [Groups and minimum task count](../tests/experiments/papers/c03.py) remain open. [A local scheduling check](../tests/test_papers_comparison_schedule.py) found an extra requirement for Full even when Pruned supplied the blueprints. After the correction, a test group of Caco-2 and LogD could proceed with 30 Pruned searches and both C02 results recorded complete. QM9 was outside the group. A missing uncapped search or failed C02 result still held that comparison. This is a local check, with no groups chosen for the paper. C03 uses the smallest tied budget and records the budget C02 actually fitted. In the 27 December Mac test a changed held-out score passed when the C03 summary was recalculated around it. The [revised check](../tests/test_papers_c03.py) derives the scores, ties, conditions and budgets from the verified C02 file again. All 11 tests passed, including five separate changes to the saved comparison. No model needed fitting again. Verify per-model Spearman correlations with effective rank, participation ratio, linearity and local smoothness. Separate variation between tasks from variation between models within tasks.
- **C24 · planned.** Verify [all 20 ordered fold pairs per model](../tests/experiments/papers/transfer_results.py) against the target’s own score. Check the three-fold fit, reselected and fixed features, and both transfers whose selection saw the target. Keep [feature stability](../PAPERS_LEDGER_QUESTIONS.md#24-what-should-count-as-the-same-feature-across-folds) separate. Earlier C24 results cannot supply this comparison.
- **Transfer between tasks · absent.** Verify the [105 directions checked on the Mac](transfer.tsv) on ARC for at least two common views, matching features and models, a larger source and no shared samples. [Twelve directions need review](../PAPERS_LEDGER_BLOCKERS.md#paper-2-decisions-after-the-main-search). QM9 has 4,992 samples against 5,028 for LogD. [The worker](../tests/experiments/papers/transfer.py) rejects nine additional QM9 properties needed by 54 pairs. Search all source samples on shared views. Check both distinct blueprints separately. Compare single view, target hybrid, reselected features and exact source features.
- **Reaction fingerprints · absent.** Verify [62 B10 results per task](../PAPERS_LEDGER_QUESTIONS.md#25-which-reaction-features-should-be-added-to-the-comparison) including predictions, bond counts alone and added, and linear CKA. Check the ARC files against the [verified additive groups](#reaction-yields). After view selection, [compare searches with and without condensed graphs](../tests/experiments/papers/reaction_comparison.py). Check `cgr_morgan` counts and scores using selected features alone versus full width. Chemprop needs inner-fold fitting if selected.
- **MODNet · absent.** Check the local Matbench notes (`PAPER2_DATASETS/matbench.md`). Registration and published folds must precede C02 and [feature export](../tests/experiments/opig_modnet_hybrid_features.py). Verify official sample IDs. [The server comparison](../tests/experiments/papers/outline_comparisons.py) supports `fit_preset` only. Confirm the published protocol, tasks, hybrids and seed. Check MAE against the published reference. Compare MODNet and hybrid features using mutual information, absolute Pearson, absolute Spearman and distance correlation. Test filtering on and off. Check ranked counts and top 100 features.
- **Mutation features.** [Koenig expression and both Adams tasks](../tests/experiments/papers/scaffold_results.py) need both mutation views alone and beside ten existing views. Count selected features. Koenig binding depends on C02 completion. Resolve [229 Adams positions versus 228 in the outline](../PAPERS_LEDGER_QUESTIONS.md#10-adams-sequence-positions).
- **Identical features.** [None of 31 tasks has every check for reuse](../PAPERS_LEDGER_QUESTIONS.md#21-which-tasks-still-need-the-count-of-identical-feature-values). The task list remains open. Recheck [both earlier faults](../PAPER_OUTLINE_NOTES.md#opig_shared_vectors_census-the-thesis-run-counts-the-figure-file-the-faults). [Separate causes](../tests/experiments/papers/census_results.py) including repeated inputs, zeros, stereochemistry, distinct structures and overlapping evidence. Check single views, pairs, all views joined, hybrids and error floors. Recheck the local hERG Ki ECFP4 figure (`tests/analysis/paper2_figure_and_table_register.md`). The same fitted model must give the pair identical predictions. Models fitted on separate folds can differ.
- **Adding two views.** [Read the measured counts and the precision check](#checking-what-the-added-views-distinguish). Keep [all original features](../tests/experiments/papers/remedy_results.py) on hERG Ki, Caco-2 and LogD. Earlier hybrids could drop them. [Adding all or selected partner features remains open](../PAPERS_LEDGER_QUESTIONS.md#7-paper-2-comparison-for-molecules-with-identical-feature-values). Compare pairs that can and cannot separate stereoisomers. Report counts across the dataset and held-out RMSE per fold.
- **Meta-learner.** Review C02 scores and measured times before task and learner selection. Check [all candidates and size limits](../tests/experiments/papers/paper2.py), 500 samples minimum, five inner folds and the best five models with fixed features. [Adams has four training groups](../tests/experiments/papers/paper2.py). [Report every learner](../tests/experiments/papers/meta_learner_summary.py), the training-selected learner, best hybrid, mean of five, C11 ensemble and best model–view pair. Disclose inner-label reuse. The [worker](../tests/experiments/papers/meta_learner_own_hybrids.py) now supplies the training groups to the DNN during each inner fit and refit. [The reader](../tests/experiments/papers/meta_learner_summary.py) checks which fits used the corrected early stopping. Earlier predictions remain intact. Affected DNN predictions can change. The 76 local tests included checks for changed groups, order and classification probabilities. No production meta-learner result had been recorded at the last reading.

### Checking what the added views distinguish

**28 December, Mac data only.** The [three comparisons](../PAPERS_LEDGER_QUESTIONS.md#how-many-molecules-can-two-complete-views-distinguish) used the stored build identities and the same sample order as the local input files. All ten candidate views were present on each task. The [experiment](../tests/experiments/opig_shared_vectors_remedy.py) selected the graph kernel on hERG Ki and Caco-2 and topological torsion on LogD. I rebuilt the graph kernel on each training fold. The number of graph kernel features varied from 261 to 285 and 309 to 324 respectively. Each sample appeared once in a test fold. I checked each count by appending the full feature vectors for the molecules the original view could not tell apart.

**Where the zero counts come from.** Among molecules still identical after ECFP4, I compared every pair that shared features on at least one fold. I rebuilt MHG-GNN features for all 56 affected molecules on hERG Ki, 177 on Caco-2 and 641 on LogD. The hERG Ki and LogD values matched exactly. The largest change on Caco-2 was 0.000031, within the existing file check. This tolerance checks repeatability. It does not change the rule for identical features.

[The builder](../src/kirby/representations/molecular.py#L2244) uses the pretrained encoder in evaluation mode. Its local wrapper reads each molecule with `torch_geometric.utils.smiles.from_smiles`. I compared the directed graphs allowing for atom renumbering and requiring equality of every atom and bond feature. One pair on Caco-2 and one on LogD matched. I verified the two full InChIKeys in each task. The same pair occurs in both tasks. For that pair the largest differences in the saved features were about 0.0000019 and 0.0000038. For every other pair at least one feature differed by more than 2.8. Keep the exact counts and this limitation together.

The [thesis](../thesis.tex#L2704) scores are from hybrids that could omit original features. The current [worker](../tests/experiments/papers/remedy_results.py) requires the choice of added features for each task. Prediction results, the counts with selected features and a comparison with ARC files are still missing.

The Mac evidence is under `ledger_checks_20261224_1324/master26.teNTdglP` on the papers drive. Read `viewCounts31*.log` for each fold, `verifyMhg32v2a.log`, `verifyMhg32v2b.log` and `verifyMhg32v3a.log` for fresh features, `pairGraphs32*.log` for the atom and bond comparisons and `pairOverlap32*.log` for the identity check. The scripts and input hashes are in `ac28` under the same folder.

## What stays separate?

- **Earlier evidence.** [C05](../tests/experiments/complexity/c05_learning_curves.py) needs the sample-size trend and group limitation checked from saved results. The local C07 and C15 reader (`tests/analysis/paper2/earlier.py`) covers only October hERG Ki SVM. Check C07’s four partitions on matching test samples. Compare C15 shuffled-label training R² with equal-width principal components. All five widths differed at 2,000 features in the local example (`tests/analysis/paper2_figure_and_table_register.md`). Keep real-label test scores separate. No new fits are listed.
- **Tentative generator.** [Generator and HER2 checks](../tests/experiments/papers/outline_comparisons.py) create no jobs. REINVENT 4 needs four distinct LightGBM inputs on hERG Ki. Compare ECFP4, best single view, hybrid and equal-width random features. Judge on hERG blocking after removing overlaps. The [script samples real features](../tests/experiments/opig_generator_scoring_swap.py). The outline describes Gaussian values.
- **Tentative HER2 ranking.** Compare per-residue ESMC and AntiBERTy rankings with trained predictions on identical held-out variants. The metric remains open.
- **Conditional pretraining.** [41 of 55 search comparisons](../PAPERS_TONIGHT.md#where-to-resume) were recorded complete. Verify exclusion of Mordred, graph kernel and DimeNet++, full DNN blueprint and [four objectives against training from scratch](../tests/experiments/papers/pretraining_ready.py). Include [training samples and objectives](../PAPER_2_OUTLINE.md) only if the pretrained hybrid beats released checkpoints. Retraining published models on matched samples comes last if time permits.
- **New datasets.** [Promotions and sweeps remain on hold](../PAPERS_TONIGHT.md#where-to-resume), including LSST. Keep Matbench, ProteinGym, DroneRF and other local proposals (`PAPER2_DATASETS/README.md`) separate from the 39 tasks. Preserve [all six nucleotide vector searches](../tests/experiments/decided_grid.json), including LightGBM and DNN for TATA. Local sequence proposals (`PAPER2_DATASETS/nucleotide.md`) have open settings.
- **Publication.** Reconcile [`paper-results 2 --verify`](../tests/experiments/papers/paper_results.py) with the local report (`tests/analysis/PAPER2_REPORT.md`). An error-free exit can still leave comparisons absent or pending. List incomplete, failed, skipped or undefined results. Reproduce each table and figure from the same folds. Write the ordered usage guidance, limitations and takeaways after review. The [1,000 group resamples](../PAPER_2_OUTLINE.md) remain open.
