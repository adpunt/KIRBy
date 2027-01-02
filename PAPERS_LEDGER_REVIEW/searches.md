# Which searches do Papers 2 and 3 need?

[Master list](../PAPERS_TONIGHT.md) · [Paper 2 outline](../PAPER_2_OUTLINE.md) · [Search chat](codex://threads/01a2aeb6-051a-7b23-89df-5ebae458883d)

**Two different results matter.** The prediction tables need a hybrid chosen without using the test samples. The advice to users needs a fair measurement of how much time a shorter search saves and how much accuracy it gives up. Fast never has to choose the prediction result.

## Claims after the ARC outage

**2 January 2027 · 19:57:24 UTC.** [ARC progress](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) reported six workers marked FAILED by Slurm between 19:16:24 and 19:18:44 UTC. No Papers workers were active. Six searches remained marked running in the ledger. The count of 319 ready calculations excludes all six. The Paper 2 opening leaves the six claims unchanged.

- Attempt 1 ended for uncapped HLM fold 0, uncapped hERG Ki fold 1, capped Mpro fold 1 and uncapped Factor Xa fold 2.
- Attempt 2 ended for capped MDR1 fold 2 and capped RLM fold 2.
- Separately, uncapped Mpro fold 0 reached the four-hour limit on attempt 4 on 1 January. Slurm confirmed TIMEOUT. The ledger recorded exhausted attempts.

**Earlier failures on the login node.** Five second attempts stopped while loading libraries. FLAb Koenig binding and Adams expression builds lacked `libcufft.so.11`. Uncapped hERG Ki fold 0 and capped DDG combined fold 2 lacked `libtorch_cpu.so`. Capped hERG Ki fold 1 lacked `libcusparse.so.12`. Run workers only inside an allocation.

Capped DDG combined fold 1 repeated the invalid score with nine added features on the login node. On a compute node, uncapped folds 1 and 2 repeated the invalid scores with 20 and ten added features respectively. Capped fold 2 first failed with five added features. The later library failure on capped fold 2 did not test the score.

## Nucleotide similarity searches

**H3K27me3, outer fold 1.** The original search stopped on 30 December at 13:06:21 UTC after 51,581.4 seconds. Inner fold 3 could score neither selected view for similarity. The logged configuration requested ten features, performance weighting, DeepLIFT, a random forest internal evaluator and DNN.

**Mac check of the six original vector tasks.** Using `1e8bd145`, the [check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/nc31a.log) reproduced the 5,000-sample selection with seed 42. The [allocation split](../src/kirby/hybrid.py) uses the first part of a grouped split within training. The similarity score predicts each label from neighbours outside its group. A part with just one chromosome has no such neighbours.

Each line names a training split with one group in the part used for scoring views. The alternative keeps the same five parts and uses the first with at least two groups. Neither the inner validation samples nor the outer test samples enter this choice.

| Task | Outer fold | Inner fold | Current validation samples | Next part, samples | Next part, groups |
|---|---:|---:|---:|---:|---:|
| H3K27me3 | 1 | 3 | 497 | 479 | 3 |
| Promoter TATA | 2 | 3 | 482 | 429 | 2 |

The other 148 inner training splits and all 30 outer training sets already had at least two groups in the first part. The TATA risk is local only. On ARC, the H3K27me3 labels, groups, outer training and test indices and inner splits all matched the Mac. The 497 validation samples came from chromosome 1 alone, with 180 negatives and 317 positives. No fitted result, split or live setting changed.

**31 December · input checks.** The [ARC reader](../PAPERS_ARC_NEXT.md#run-without-the-chat) checks the original Pruned records on these two folds. The five checksums cover labels, chromosome groups, outer training indices, outer test indices and all ordered inner splits. The [Mac reproduction](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/nc31b.log) matched both local records. A match on ARC would confirm the search inputs only. It cannot establish that the alternative gives finite scores or that TATA failed.

**31 December · scores for allocating features.** The [Mac check of all 19 representations](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/nc349b.log) used the ARC code at `1e8bd145` on the same 5,000 selected samples for each task as the earlier split check. The feature allocation used only the training samples in inner fold 3. The next part was the first with at least two chromosomes. No scores or labels went into choosing that part.

| Task | Finite scores on the first part | Finite scores on the next part | Successful allocations on the first part | Successful allocations on the next part |
|---|---:|---:|---:|---:|
| H3K27me3 | 0 of 10 | 10 of 10 | 0 of 45 | 45 of 45 |
| Promoter TATA | 0 of 9 | 9 of 9 | 0 of 36 | 36 of 36 |

Each allocation divided ten features between two representations by performance weighting. The check used the saved feature arrays to compute the individual scores and then gave the scores and widths to the allocator for every pair. It took 11.47 seconds on H3K27me3 and 3.96 seconds on promoter TATA. It tested neither the full hybrid nor prediction accuracy. The earlier H3K27me3 cache recorded sequence order on a later load. The TATA cache recorded order when built.

The [December reader](../PAPERS_ARC_NEXT.md#run-without-the-chat) now compares the saved feature widths, values and order as well as the splits. [Both local records](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/nc350c.log) matched. The digest combining H3K27me3 view order, widths and saved values differed on ARC (`deeba83a…`) and Mac (`12628c90…`). This digest alone cannot distinguish an order or width difference from different values. The comparison by view, the TATA split check on ARC and the choice about changing the two internal splits remain open. No other fold, search or live setting changed.

## Which Pruned scores are available before a fold finishes?

**31 December · 20:33 UTC.** ARC verified [76 original searches](../PAPERS_TONIGHT.md#later-pruned-scores) and both DDG additions on fold 0. Caco-2 DNN won at 2,000 features on folds 0–2. For FLAb Adams binding the best requests were 500 features for XGBoost on fold 0 and 2,000 for LightGBM on fold 1.

**DDG combined, fold 0.** Each score is the best inner Spearman for that model and method. Time covers the last attempt across both models. The DNN gained 0.08279 with the cap, but the original SVM still scored highest.

| Method | DNN at requested features | SVM at requested features | Last attempt in seconds |
|---|---:|---:|---:|
| Original | 0.30741930 at 100 | 0.45905378 at 500 | 2,590.7 |
| Capped | 0.39020954 at 25 | 0.45159044 at 500 | 12,344.7 |
| Uncapped | 0.29446723 at 1,000 | 0.45456611 at 500 | 9,937.7 |

For each method with added features, 7 of 10 inner fits for the best settings used at least one. The counts ranged from 0 to 40.

### DDG combined failed attempts

**2 January · two repeated errors.** The uncapped DNN on fold 2 reached the same invalid comparison with ten added features in 117.5 seconds. The capped kNN on fold 1 reached the same invalid comparison with nine additions in 439.9 seconds. The second worker ran on `arc-login01` without an allocation. Run workers only in a job on a compute node. The error messages do not identify the cause, and neither log measures how many scores the worker reused.

**Private check if needed.** [Repeat only the failed comparisons](ddg_arc.py) inside a free ARC interactive allocation with at least 4 CPUs and 16G. Paper 2 can open independently. The command reads the latest matching DDG failures, loads the original code at `1e8bd145` in a private directory and checks the saved inputs before fitting. The check reports whether the model produced constant predictions, raised an error or gave a different result on the repeat. The check leaves jobs, retries and the ledger untouched.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && git --no-pager show 57a5c6131e2a:PAPERS_LEDGER_REVIEW/ddg_arc.py | /data/stat-cadd/scat9264/py311-kirby/bin/python3 -IBu -
```

[Artificial examples](../tests/test_papers_ddg_arc.py) reproduced both errors locally with constant predictions. A separate example identified a fitting exception. The actual cause on ARC remains unverified.

**1 January 2027, 16:48:31 UTC.** The [ARC progress report](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) counted 17,021 saved scores across seven failed first attempts. The score databases, associated files and recorded attempts remained unchanged during the check. Reuse on retry remains unverified.

Saved scores by outer fold and method follow. The seven attempts hold 7,156 DNN, 9,636 SVM and 229 kNN scores.

| Outer fold | Capped | Uncapped |
|---|---:|---:|
| 1 | 3,132 | 3,060 |
| 2 | 616 | 648 |
| 3 | 3,248 | 3,177 |
| 4 | 3,140 | Marked running in the ledger |

**Fold 4 capped.** All 69 kNN predictions were finite and identical. The 69 validation labels had 46 distinct values. Spearman correlation was undefined on inner fold 0. The search used five views, performance weighting, DeepLIFT, a budget of ten features and kNN as internal evaluator. Only this failure confirmed constant predictions.

**Fold 3.** The capped comparison failed with nine added features on inner fold 1. The uncapped comparison failed with 40 additions on inner fold 2. Both scores were invalid. The cause remains unknown.

For folds 1 and 2, the log search found no matching warnings about constant inputs, failed fits or non-finite predictions. The [worker on ARC](https://github.com/adpunt/KIRBy/blob/1e8bd14559717c4e88b7d63679e9d6ff23ed1131/src/kirby/hybrid.py#L3261-L3279) can return a non-finite score after a fit or scoring exception. The [proposed worker](https://github.com/adpunt/KIRBy/blob/86bad4130e2e4ee9937630d6a002ff457b9d6699/src/kirby/hybrid.py#L4541-L4566) checks the predictions themselves. Identical finite predictions with varying validation labels would explain an undefined Spearman score. Constant predictions remain unverified for both methods on folds 1–3.

**DDG combined, folds 1 and 2 · 31 December, 21:00 UTC.** Four attempts ended with non-finite scores when choosing how many features to add. All four scored the same validation labels successfully with zero additions. This rules out constant labels. The logs do not distinguish constant predictions from a fit or scoring error.

| Outer fold | Method | Inner fold | Prediction model | Features added at failure | Attempt in seconds |
|---:|---|---:|---|---:|---:|
| 1 | Capped | 3 | kNN | 9 | 26,102.8 |
| 1 | Uncapped | 4 | kNN | 20 | 18,200.0 |
| 2 | Capped | 3 | DNN | 5 | 10,620.9 |
| 2 | Uncapped | 3 | DNN | 10 | 8,966.1 |

Fold 1 used performance weighting with TreeSHAP at budget 10 when capped, and power 2 with DeepLIFT at 50 when uncapped. Both used kNN internally. Fold 2 used performance weighting, DeepLIFT and a budget of 250. Random forest allocated features and the DNN scored the additions. Each fit used two representations. Check the failed fits separately from the Ginkgo split errors.

**30 December · ARC at `1e8bd145`.** A missing original score in `ledger.py search-report` can mean a capped or uncapped search is still outstanding. The [score report](https://github.com/adpunt/KIRBy/blob/1e8bd14559717c4e88b7d63679e9d6ff23ed1131/tests/slurm_scripts/papers_tonight.py) checks each saved method independently. Only a fold with all requested methods verified on the same inputs can supply a prediction.

For the scores in an ARC interactive session, run

```bash
cd /data/stat-ecr/scat9264/KIRBy && export KIRBY_SKIP_INSTALLS=1 && source ./setup.sh && python3 -Bu tests/slurm_scripts/papers_tonight.py --run /data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7 --scores
```

The [updated report](https://github.com/adpunt/KIRBy/commit/eb2c8e8ff8ad45ae2e9ee1007305058529ac3621) also shows individual scores in `search-report` for a named task. The report counts verified original, capped and uncapped searches separately. The December plan contains 195 original, 155 capped and 155 uncapped searches on 195 outer folds. These are planned counts.

**Mac check only.** In an artificial LogD run, the original score stayed visible while capped had failed and uncapped was running. Completing uncapped still left the fold unfinished. Completing capped gave one verified fold. Removing a completed method’s database raised an error. All 113 [report and search checks](../tests/test_papers_search_report.py) passed in 70.09 seconds. A separate check with the ARC revision’s Python files reproduced the saved score lines without changing any result files. The update still needs deployment on ARC.

## Which hybrid supplies the prediction?

**Adelaide, 26 December 2026.** “papers 2 and 3 experiments primarily take from those sets of searches, selecting the best hybrid”. The two sources are the main Pruned searches and the Reduced searches derived from them. The earlier proposal to take Full winners has been withdrawn.

1. **Use Pruned for the original question.** For each prediction task, downstream model and outer fold, choose the best inner validation score from the permitted Pruned configurations. The main search starts with the complete list of settings and the eight feature budgets. On tasks with donors, original, capped and uncapped are allowed to win. Preserve the original score and the actual selected features.
2. **Use Reduced when the experiment calls for a new search.** Learn the shorter list from the prediction task’s Pruned settings. Run the experiment on its own training samples and choose the best permitted hybrid there. Preserve explicitly fixed hybrids, budgets, objectives and other experiment-specific comparisons. Check how information from the other folds enters the list before interpreting a test score.
3. **Compare Fast, Pruned and Reduced with Full.** Full checks all settings at the selected budget. Keep the matched score and time comparisons in Paper 2. A better Full score measures what Pruned missed. It does not replace the prediction in either paper. Starting those experiments requires no Full comparison.

**What can start before Full finishes · 27 December.** The [local checks](paper3.md#checks-before-starting-the-noise-experiments) now cover comparisons across prediction tasks and later noise folds. With Pruned selected, they require the Pruned searches for every contributing task. Leave the Full comparisons on the plan for measuring time and accuracy.

**What the local checks covered on 26 December.** The test gave Full a better inner RMSE than Pruned and read the same saved scores with each paper’s instructions. Both papers kept the Pruned prediction. Opening the Full comparison left the predictions available while the comparisons were still pending. The 67 search checks and the 26 checks on starting experiments passed. The tests used artificial scores. The check on the live December selections still needs the ARC records.

**An exact tie matters.** On the original Ginkgo titer search, random forest on fold 4 had the same best inner Spearman correlation of 0.49738 at 500, 1,000 and 2,000 features. All three Pruned scores remain available. [Compare the cost of checking the tied budgets](#when-pruned-ties).

**Where ARC differs.** The last confirmed production settings selected Pruned and contained the 195 original searches. The additional 310 searches were previewed only. The 400 Full comparisons were closed. Check the live settings and the first saved winners together. Preserve existing results. The separate kNN and similarity searches retain their own objectives. Check that `use_full_winners` is absent or false before opening experiments. Keep earlier results separate if a previous run selected Full.

**Before either paper opens.** The [Mac preview](../tests/experiments/papers/paper_start.py) checks that Pruned includes the original, capped and uncapped searches for each task with augmentation features. Opening the whole paper stops if either added method is missing from the plan. The individual experiments that can use the representations directly remain available through `--only`. Adding both methods to the plan does not require waiting for every task to finish.

**Before accepting a Paper 3 result.** A Reduced list can come from all three Pruned searches even if the prediction worker tried only the original. The [audit](../tests/experiments/papers/verify_reduced.py) checks the worker instructions as well as the list. The [test](../tests/test_papers_verify_reduced.py) deliberately removed the added methods, substituted fold 0 for the later folds and dropped the roles of the restricted hybrids in separate checks. Verification stopped in each case. The combined audit now checks one noise experiment per task on both sets of folds.

**Whole plan on the Mac, 26 December.** The ledger read 505 synthetic Pruned searches for 39 tasks. The Reduced settings retained the best score for every model and fold. All saved files and modification times matched after the audit. The separate N43 test case for hERG blocking correctly reported a wait when the extra DNN search had no permitted importance method. These checks used artificial scores. The real searches still require verification on ARC.

**How groups affect the searches.** The [thesis](../thesis.tex) describes a random early stopping split for the network scoring views. The downstream network used to predict a property receives groups in [the search](../src/kirby/find_best_hybrid.py). Keep these roles separate. The [question for the final prediction fits](../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) leaves existing searches intact. Changing the evaluator itself could change the selected features and winners. No such change is proposed.

**One search whose original reason for exclusion has changed.** The [binary HER2 similarity calculation](paper3.md#her2-by-mutation-count) was excluded because earlier validation folds could have a single group. All 25 current local validation folds contain both classes and hundreds of groups. Check representation scores on the actual folds. No additional search was authorised by this check. The three-class exclusion has a different reason.

### When a larger budget wins

Adelaide, 29 December · “if those are winning I want the winning combinations used”. The [budget review](budgets.md) covers all 39 current tasks. On the 61 earlier C33 folds, 4,000 or 8,000 beat the best request at up to 2,000 on eight folds. Including all larger C33 requests raised this to thirteen. Exact 5,000 scores and timings remain unknown.

Keep C33 intact. It can now save and rebuild the first hybrid chosen for each downstream model. The [current plan](budgets.md#which-folds-can-supply-a-winner) covers 141 of 195 folds, on original views only. Compare the full winning blueprint with the other eligible choices using inner validation on the same training samples and labels. A different outer fold cannot supply that winner. Keep experiments that specify their own budget or method unchanged. The [budget choices](../PAPERS_LEDGER_QUESTIONS.md) are open, including which tasks to include and how to cover larger capped and uncapped hybrids.

### Added features on hERG Ki

**29 December, ARC · one SVM setting on outer fold 0.** Both fits finished. Capped kept the original ten features, one per view. Uncapped kept those ten and added one Coulomb matrix feature, eight 3D pharmacophore features and one USRCAT feature. Five-fold inner RMSE was 0.71710814 capped and 0.65674751 uncapped. Lower is better. The difference of 0.06036063 applies only to this setting on these training molecules. These scores say nothing about the held-out molecules or the best setting after the entire search.

The following RMSE values come from the validation split used to choose how many features to keep in the rebuild. They serve a different purpose from the five-fold inner scores. Both fits began at 0.632264 with the original ten.

| How the SVM used extra features | Number tried and validation RMSE | Number kept |
|---|---|---:|
| Replace original features within the budget | 5 gave 0.644731 and 9 gave 0.799032 | 0 |
| Keep all original features and add more | 5 gave 0.627208, 10 gave 0.619789, 20 gave 0.632171 and 40 gave 0.619853 | 10 |

The separate run `check_pruned_herg_ki_14327266` used 1,129 training and 283 held-out molecules, five donor views and the registered setting below. Its `logs/check_added_features_f56671762f67e3f6` folder contains both scores, the validation comparisons and the selected features. The checks took 175.11 and 175.22 seconds respectively, including feature reconstruction. The earlier script `check_added_features_f92f3eb802.sh` stopped after both results had been read because it required both to retain added features. Zero was the correct choice with the cap. This example cannot test an actual replacement on ARC.

The [new reader](../tests/experiments/papers/check_augmentation.py) accepts a zero only with the recorded alternatives and the matching training selection. It compares the original features and the donor inputs across the two fits. Its separate review can check an interrupted final comparison without fitting, writing a result or marking production complete. The [ARC check](../PAPERS_ARC_NEXT.md#check-added-features-on-herg-ki) verified both saved scores and the feature selections against the original Pruned fold without refitting. On the Mac a fresh artificial original ledger and copies of the two earlier Mac fits passed. The previous artificial ledger had a different file number on the external drive and was left unchanged.

**26 December, separate local check.** The four earlier ARC fits took no augmentation features. To check both behaviours on real data I used a registered example on outer fold 0. The SVM requested 10 features from the 10 general views. It used `power_2` for allocation and LightGBM for importance and the internal evaluator. The same five donor views were available in both augmented fits. The molecule order matched the saved files. The 1,129 training and 283 test molecules had disjoint scaffolds.

Each line is one configuration. Inner RMSE uses five validation folds within training. Lower is better.

| Method | Original features | Added features | Inner RMSE |
|---|---:|---:|---:|
| Original | 10 | 0 | 0.743061 |
| Capped | 5 | 5 | 0.740908 |
| Uncapped | 10 | 20 | 0.661272 |

**What the check proves.** Both fits retained added features. Changing all 283 test labels in a private copy changed the file identity as expected. It left the training labels, training splits, admission scores, feature counts and inner RMSE unchanged. Both saved scores passed readback. No outer test score was computed. The example does not establish which method would win after searching the grid.

**28 December, did the prediction use the features selected in training?** The rebuild used by C02 matched all 10 capped features and all 30 uncapped features, including the exact indices within each view. Capped added three Coulomb matrix features and two 3D pharmacophore features. Uncapped added three Coulomb matrix, five 3D pharmacophore, six MACCS and six USRCAT features. Both inner RMSE values matched the table. Both saved score files remained byte for byte unchanged during verification.

The capped check reached its time limit before saving a score. It resumed from ten baselines, five importance calculations and five allocations. The uncapped check had saved a score when time ran out. Its restart read the score and rebuilt the features. This tests recovery on either side of a saved score. It does not measure the cost of running the search twice from scratch.

**Independent loading check on 28 December.** The temporary ledger rejected a direct copy without the build records. The normal worker linked 14 verified views, built the 200 physical and chemical descriptors in 32.8 seconds and loaded 1,412 molecules from 769 scaffolds. The new descriptor file matched the earlier file byte for byte. This used the real features and scores of the two examples and an artificial original search record to exercise the comparison. The [separate ARC check](../PAPERS_ARC_NEXT.md#check-added-features-on-herg-ki) reads the actual original record.

**Time on this Mac.** The first capped attempt reached its 150 second limit. Its restart reused ten baselines and five importance calculations and took 44.50 seconds for the fit and feature check. Uncapped took 20.15 seconds with saved training calculations. Original took 3.38 seconds for scoring alone. These times cover different work. The refits with altered test labels took 30.39 and 30.52 seconds for capped and uncapped with saved training calculations. Comparable total ARC time is unmeasured.

### Does one method win for a whole dataset?

**26 December. The answer often depends on the model.** Of 17 tasks with matched scores, seven favoured different methods for different models. Six favoured the same method for both models. Two had a tie for one model. Two had results for just one model.

- **Both models favoured capped** on Ginkgo HIC, Ginkgo colloidal stability and promoter TATA.
- **Both models favoured uncapped** on hERG blocking, H3K27me3 and H3K9me3.
- **The models disagreed** on QM9 gap, hERG Ki, Ginkgo titer, Ginkgo AC-SINS, H3K4me3, H3K9ac and human enhancers.
- **One model tied** on binding free energy and Buchwald–Hartwig yield. LogD and Koenig expression had paired scores only for the DNN.

**How convincing are the leads?** On Ginkgo HIC, capped gave higher Spearman correlation on three of five folds for each model. No winner beat the alternative on all five folds. In 29 of 32 comparisons, capped led at some budgets and uncapped at others. Using the mean of the ten best scores instead of the single best changes the SVM preference on Ginkgo colloidal stability and the DNN preference on promoter TATA.

**If the original also competes**, QM9 gap, Ginkgo AC-SINS, H3K4me3 and H3K9ac each needed both kinds of augmentation to retain both models’ best recorded scores. On hERG Ki, the original gave the lowest RMSE for each model. These comparisons use the [same settings for all three methods](#should-augmentation-be-the-default).

**Reading the scores.** Each line compares two hybrids selected separately for one downstream model. Each score is the mean across the same five validation folds. The fold counts compare those selected hybrids on those same folds. Selection used all five, so these counts do not measure performance on independent test folds. The earlier searches used unchanged labels. The effect of choosing a method in advance for repeated searches with changed labels is unmeasured.

**RMSE.** Lower is better.

| Prediction task | Model | Capped | Uncapped | Better mean | Folds favouring capped / uncapped / tied |
|---|---|---:|---:|---|---:|
| QM9 HOMO–LUMO gap | DNN | 0.316713 | 0.319982 | Capped | 4 / 1 / 0 |
| QM9 HOMO–LUMO gap | LightGBM | 0.344814 | 0.344743 | Uncapped | 2 / 3 / 0 |
| hERG Ki | SVM | 0.548455 | 0.548746 | Capped | 2 / 3 / 0 |
| hERG Ki | DNN | 0.564843 | 0.561297 | Uncapped | 1 / 4 / 0 |
| LogD | DNN | 0.398958 | 0.400573 | Capped | 3 / 2 / 0 |
| Buchwald–Hartwig yield | Random forest | 13.656157 | 13.656157 | Tie | 0 / 0 / 5 |
| Buchwald–Hartwig yield | LightGBM | 14.409810 | 14.438520 | Capped | 2 / 3 / 0 |

**AUROC.** Higher is better.

| Prediction task | Model | Capped | Uncapped | Better mean | Folds favouring capped / uncapped / tied |
|---|---|---:|---:|---|---:|
| hERG blocking | LightGBM | 0.868313 | 0.868354 | Uncapped | 2 / 3 / 0 |
| hERG blocking | XGBoost | 0.866243 | 0.867340 | Uncapped | 2 / 3 / 0 |

**Spearman correlation.** Higher is better.

| Prediction task | Model | Capped | Uncapped | Better mean | Folds favouring capped / uncapped / tied |
|---|---|---:|---:|---|---:|
| FLAb Koenig expression | DNN | 0.760143 | 0.761137 | Uncapped | 2 / 3 / 0 |
| Binding free energy | SVM | 0.398939 | 0.436158 | Uncapped | 2 / 3 / 0 |
| Binding free energy | DNN | 0.436745 | 0.436745 | Tie | 0 / 0 / 5 |
| Ginkgo Titer | DNN | 0.429180 | 0.442887 | Uncapped | 1 / 4 / 0 |
| Ginkgo Titer | Random forest | 0.421233 | 0.402446 | Capped | 2 / 3 / 0 |
| Ginkgo AC-SINS | LightGBM | 0.581657 | 0.581198 | Capped | 2 / 3 / 0 |
| Ginkgo AC-SINS | GP | 0.579294 | 0.584925 | Uncapped | 2 / 3 / 0 |
| Ginkgo Colloidal stability | DNN | 0.455453 | 0.438625 | Capped | 3 / 2 / 0 |
| Ginkgo Colloidal stability | SVM | 0.418636 | 0.418461 | Capped | 2 / 3 / 0 |
| Ginkgo HIC | GP | 0.612364 | 0.604421 | Capped | 3 / 2 / 0 |
| Ginkgo HIC | DNN | 0.587812 | 0.580680 | Capped | 3 / 2 / 0 |

**Matthews correlation coefficient (MCC).** Higher is better.

| Prediction task | Model | Capped | Uncapped | Better mean | Folds favouring capped / uncapped / tied |
|---|---|---:|---:|---|---:|
| H3K27me3 | DNN | 0.555251 | 0.555927 | Uncapped | 2 / 3 / 0 |
| H3K27me3 | LightGBM | 0.551541 | 0.551555 | Uncapped | 4 / 1 / 0 |
| H3K4me3 | DNN | 0.673279 | 0.671095 | Capped | 3 / 2 / 0 |
| H3K4me3 | LightGBM | 0.670319 | 0.671204 | Uncapped | 0 / 1 / 4 |
| H3K9ac | DNN | 0.531707 | 0.536258 | Uncapped | 1 / 4 / 0 |
| H3K9ac | LightGBM | 0.520634 | 0.520060 | Capped | 2 / 3 / 0 |
| H3K9me3 | DNN | 0.367817 | 0.370962 | Uncapped | 1 / 4 / 0 |
| H3K9me3 | LightGBM | 0.344799 | 0.349118 | Uncapped | 2 / 3 / 0 |
| Promoter TATA | LightGBM | 0.718450 | 0.715568 | Capped | 4 / 1 / 0 |
| Promoter TATA | DNN | 0.700013 | 0.698469 | Capped | 3 / 2 / 0 |
| Cohn human enhancers | DNN | 0.512207 | 0.512364 | Uncapped | 2 / 3 / 0 |
| Cohn human enhancers | LightGBM | 0.501745 | 0.500911 | Capped | 2 / 3 / 0 |

**Which tasks are missing?** Of 31 tasks with donors, 14 lacked a matched comparison in these files. They were QM9 dipole moment and polarizability, hERG IC50, Caco-2, the three ADME tasks, the three ChEMBL tasks, Koenig binding, both Adams tasks and Doyle plates. Eight other tasks have no registered donors for the main search.

**Why the counts differ from the earlier comparison.** The direct comparison requires capped and uncapped scores. The [three-method comparison](../AUGMENTATION.md#scores-and-hours-for-the-same-settings-under-all-three-conditions) also requires the original score. Removing that requirement added 255 configurations, taking the total to 20,797. The best capped and uncapped scores stayed the same for all 32 comparisons. Capped took 107.91 hours in total and uncapped took 101.21 hours. These are sums of recorded evaluation times.

**Source.** The earlier general searches of the whole dataset in `/Volumes/seagate/slim_precompute` used seed 42. I matched labels, groups, folds, metric, model, budget, feature selection settings, views, donors and the other augmentation settings. I used the registered general models and required five finite scores without imputation. I excluded ambiguous matches. No December search was refitted or changed.

### Should augmentation be the default?

**Decision on 26 December.** After reviewing the earlier scores by dataset, Adelaide wrote “Okay yea just keep all of them, including the non-augmented too bc its quick” and “I think the reduced searches is enough cutting, it doesn't make sense to cut compute here”. The original, capped and uncapped hybrids can all win. Keep all three in the main Pruned searches and when Paper 3 repeats the selection with changed labels. A task without donor features has the original alone.

**Dropping the original saved 5.0% of the recorded time and lost the best score in six comparisons.** The [earlier general searches](../AUGMENTATION.md#scores-and-hours-for-the-same-settings-under-all-three-conditions) covered 20,542 matched settings. Each comparison concerns one prediction task and one model. The 32 comparisons cover 17 prediction tasks. The table counts how often each choice retained the best five-fold search score available across all three methods, including ties.

| Eligible hybrids | Recorded evaluation time | Comparisons retaining the best score |
|---|---:|---:|
| Original alone | 11.00 h | 6 of 32 |
| Capped alone | 107.46 h | 14 of 32 |
| Uncapped alone | 100.86 h | 14 of 32 |
| Capped and uncapped | 208.33 h | 26 of 32 |
| Original, capped and uncapped | 219.33 h | 32 of 32 |

The figures sum the recorded time once per matched setting and method, using the unrounded measurements. The matched settings came from earlier searches before the October cuts. Elapsed time on ARC and differences in held-out scores remain unmeasured.

**Where did the original win?** On hERG Ki the DNN obtained RMSE 0.55372 with the original and 0.56130 with the better of the augmented hybrids. The SVM obtained 0.54722 and 0.54846 respectively. On Ginkgo titer the random forest obtained Spearman 0.42860 and 0.42123 respectively. The other three were H3K27me3 with LightGBM, human enhancers with the DNN and Buchwald–Hartwig with LightGBM. Among the 18 comparisons shared with Paper 3, dropping the original saved 4.4% of the time and lost the best score in three. On QM9, capped won for the DNN and uncapped won for LightGBM.

**Why the scoring rule matters.** The papers choose the best individual hybrid. Under the thesis comparison of the mean of the ten best scores for each method, the original ranked first in 13 of the same 32 comparisons. Neither figure measures statistical significance.

**On changed training labels.** In the hERG Ki SVM check below, allowing only capped and uncapped took 463.1 seconds and selected uncapped at 500 features with inner RMSE 0.733173. Keeping the original cost another 24.9 seconds and improved the best inner RMSE to 0.731376. This example concerns the SVM in the neighbor comparison. The DNN used for noise-robust training needs its own evidence.

**What would change in the ledger?** On 31 tasks extra views are available. An augmented hybrid can select zero augmentation features, as the hERG Ki examples on ARC did. If an augmented hybrid does select augmentation features, the original candidate can still score better. The [ledger](../tests/experiments/papers/main_augmentation.py) currently uses the original search to check matching inputs and compare winners. Eight tasks lack extra views, and [Paper 2 C21](../tests/experiments/papers/selected_features.py) needs the original hybrid as a fixed starting point. A change to which hybrids can win would still leave a use for the original search. The original remains eligible whenever both augmented searches run.

### What would trying all three cost in Paper 3?

**26 December.** [Keep all three](#should-augmentation-be-the-default). The [comparison by dataset](#does-one-method-win-for-a-whole-dataset) uses earlier general searches.

**A Reduced hybrid search runs again.** Pruned supplies a shorter list of settings. Reduced tries combinations of the retained settings and compares their inner validation scores on the changed training labels. A single blueprint would fix the winning settings in advance. Full would try every allowed setting at the budget under comparison.

For example, [noise-robust training](../tests/experiments/noise/n43_noise_aware_training.py) on hERG Ki has three nonzero Gaussian noise levels and three repetitions per level. One outer fold therefore has nine sets of changed training labels for Gaussian noise, plus a comparison without noise. Each changed set needs its own selection. The training methods then reuse the selected hybrids. The DNN chooses the hybrids used for prediction. The searches for the neighbor comparisons are separate.

**Measured cost on changed labels.** The hERG Ki example on the Mac used one SVM setting at all eight budgets, each with five inner folds. Each line sums the time spent evaluating the candidates once. The times exclude setup, abandoned attempts and training the final model.

| Hybrids allowed to win | Evaluation time on the Mac |
|---|---:|
| Original alone | 24.9 seconds |
| Original, capped and uncapped | 488.0 seconds |

**Trying all three took 19.6 times as long and chose the same original hybrid.** The best inner RMSE was 0.731376 at 500 features. Trying all three increased the number of inner fits from 40 to 120. Building the augmented hybrids accounted for 437.9 of the 463.1 extra seconds. The two smallest budgets favoured uncapped. Uncapped can exceed the requested number of features.

**Would the same hybrid win elsewhere?** In the [earlier DNN searches](../AUGMENTATION.md#how-much-time-did-the-searches-take), hERG Ki was the only one of eight Paper 3 tasks where neither augmented hybrid beat the original. Capped improved the best inner RMSE on QM9 from 0.31837 to 0.31671. Capped improved the best inner Spearman correlation on Ginkgo colloidal stability from 0.41957 to 0.45545. Across 6,752 matched DNN settings the unrounded times sum to 3.07 hours for original and 74.16 hours for all three. Adding the individual hours displayed to two decimals previously gave 3.08 and 74.19 hours. The earlier searches used unchanged labels. Only a comparison on changed labels with held-out predictions could show whether the additional search helps noise-robust training.

The number of settings retained depends on the main Pruned results. The time for the whole noise experiment on ARC remains unmeasured. Training the selected models, prior calculations reused by the search and repeated searches on changed labels all affect that time.

### What happens when Paper 3 changes training labels?

**Which settings are available?** On 26 December I checked the requests for all 877 Paper 2 calculations, 1,080 initial Paper 3 calculations and 800 later noise calculations in the local plan. With Pruned selected, none requested a Full winner. Each request for a Reduced list named the same task’s five Pruned folds. This checks the instructions sent to the experiments. It does not establish that any experiment finished.

**Which hybrids actually compete?** The earlier code could learn the shorter list from three Pruned searches and then try only the original hybrid on changed labels. The Mac code now passes the same three choices to the DNN search and the ordinary searches used for the neighbor comparisons. The comparisons restricted to binary features or to binary features and counts keep their restrictions. Comparisons that deliberately hold the selected features fixed still do so.

**Local plan on 26 December.** In each set of 800 noise calculations, 650 request all three methods and 150 use the original alone. The first set covers fold 0 and the second covers folds 1–4. These counts describe the requests. The number of actual fits depends on the lists retained and reuse of earlier calculations. The seven tasks without donors are AbAgym Ang2 and EGFR, AbCoV KD, CDR flexibility H3 and L3 and both HER2 tasks. The check also read 276 worker commands covering each applicable experiment and prediction task in both sets of folds.

**Local prediction check.** On hERG Ki with the changed labels below, one SVM configuration at a budget of ten features gave inner RMSE of 0.872147 original, 0.871666 capped and 0.815405 uncapped. Lower is better. I checked the errors from all 15 sets of inner predictions against the changed labels. The winning uncapped blueprint produced the same ten original and ten added features on 1,129 training molecules and 283 held-out molecules. This check supplied a single configuration as the Reduced list. It used no test score for selection. The [eight-budget check](#what-would-trying-all-three-cost-in-paper-3) below found a different overall winner.

**Checking saved results.** A restart checks the requested methods, the settings learned from Pruned, the training labels and the requested folds. The later folds require the same choices as fold 0. The [local tests](../tests/test_papers_noise_augmentation.py) cover each method winning, a missing donor, earlier results with only the original, and the second distinct hybrid when the six highest scores select the same features. Production searches and results remain unchanged by these checks.

**Which answers tell the search what to choose?** On 26 December Adelaide confirmed that both searches should use the changed training labels. In the earlier code the DNN search already did so. The search comparing SVM and DNN trained on the changed labels and then used the original answers to choose a hybrid.

On hERG Ki outer fold 0, the Mac check used N43 with Gaussian noise at level 0.5, repetition 0. Both searches now fit and compare hybrids on the same 1,129 changed labels. The original 283 test answers stayed unchanged. The original Pruned searches are unaffected.

I compared those two ways of checking the *same* SVM predictions across all eight budgets and five inner folds, with the other settings held fixed as above. All 1,129 training molecules were checked once at each budget. No scaffold crossed from fitting into validation within a fold.

| Answers used to choose the hybrid | Winning budget | Inner RMSE at that budget |
|---|---:|---:|
| Original training labels | 500 features | 0.586874 |
| Changed training labels | 500 features | 0.731376 |

The answers differ, so the two errors measure different things. Both chose the same budget in this example. Scoring both ways reused the predictions. The first attempt reached 163 seconds, and the restart reused all ten baselines and five importance calculations and completed in 60 seconds. The effect on the final test RMSE and time on ARC is unmeasured.

**Checking a restart.** The corrected search repeated all 40 fits and recorded 0.731376. All 40 pairs of errors matched the earlier calculation. The private Mac search took 142.3 seconds, including baselines and feature importance. It read the same winner in 1.2 seconds on a repeat without making predictions. The eight earlier scores and the eight new ones are stored separately. The ledger checks the label rule on interrupted calculations and completed results before further use. These are local checks using one set of SVM settings. The full comparison on ARC is still outstanding.

**When the labels change, does augmentation help?** In a second check I kept the SVM settings and the 1,129 changed answers fixed. Each line below gives the mean RMSE over five inner validation folds at one requested budget on hERG Ki. Lower is better. These are local examples. No test answer was used to choose a hybrid.

| Requested features | Original | Capped | Uncapped |
|---:|---:|---:|---:|
| 10 | 0.872147 | 0.871666 | **0.815405** |
| 25 | 0.791814 | 0.784449 | **0.777545** |
| 50 | **0.769926** | 0.775067 | 0.774586 |
| 100 | **0.746728** | 0.749765 | 0.751160 |
| 250 | **0.740535** | 0.743573 | 0.742240 |
| 500 | **0.731376** | 0.733820 | 0.733173 |
| 1,000 | **0.734236** | 0.734483 | 0.734500 |
| 2,000 | **0.735603** | 0.735894 | 0.735894 |

Uncapped did best at the two smallest budgets. The original did best at the other six. Each method chose 500 features. Evaluation over all eight budgets took 24.9 seconds for original, 243.9 seconds for capped and 219.2 seconds for uncapped on the Mac. At 2,000 features alone the times were 7.3, 108.8 and 103.1 seconds respectively.

**What was verified.** The original and uncapped checks at 2,000 features finished first. The capped check stopped after four inner folds. A repeat finished all five and reproduced the first four errors. At 2,000, capped and uncapped had identical errors on all five inner folds. For the other seven budgets the augmented scores come from the individual errors in the logs because the earlier runs stopped before saving to the database. The check covered all 120 inner scores and confirmed all ten available database entries. These measurements are local checks. No production search received credit. The earlier comparison of 17.6 seconds against 268.8 seconds covered only the first seven budgets.

## Why try capped and uncapped?

At a request for 500 features, capped makes room for added features within 500. Uncapped can exceed 500. A hybrid can also use fewer features than requested. The following [earlier Ginkgo titer results](codex://threads/01a2aeb6-051a-7b23-89df-5ebae458883d) use random forest. Each entry is the highest inner Spearman correlation among 180 matched settings. Higher is better. A different choice won at each budget.

| Requested features | Original | Capped | Uncapped |
|---:|---:|---:|---:|
| 25 | 0.317511 | 0.318363 | **0.333030** |
| 250 | **0.428599** | 0.403822 | 0.399669 |
| 500 | 0.403541 | **0.421233** | 0.397413 |

At 500, the capped winner used 500 features. The uncapped winner averaged 516. On [earlier QM9 DNN searches](../AUGMENTATION.md#capped-and-uncapped-on-the-same-search-settings), the best inner RMSE was 0.31837 original, 0.31671 capped and 0.31998 uncapped. Lower is better. Across 32 matched task and model comparisons, capped beat uncapped 15 times, lost 15 times and tied twice. The effect on December test results remains unmeasured.

**Compute.** The [recorded times](../AUGMENTATION.md#how-much-time-did-the-searches-take) across the same 20,542 earlier settings summed to 11.00 hours original, 107.46 capped and 100.86 uncapped. These are sums of calculation times. Parallel work, setup, saved scores and pruning change elapsed time on ARC. The [four isolated hERG Ki fits](../PAPERS_TONIGHT.md#herg-ki-checks-on-25-december) added zero features. They verified that the scores and selected features could be read back. The [Mac check](#added-features-on-herg-ki) used augmentation features. The corresponding ARC check is still needed.

## When Pruned ties

Full measures whether pruning missed a better setting at a given feature budget. The [current comparison](../tests/experiments/papers/full_check.py) uses the smallest budget with the best score. The choice only matters if different budgets have exactly the same best score before rounding. It leaves all Pruned winners available to the papers.

**Ginkgo titer, random forest, outer fold 4.** The original Pruned search tied at 500, 1,000 and 2,000 features. The [Full search](../tests/experiments/papers/full_budget.py) has 180 settings per budget for this model. Its ten views can use two additional views for augmentation. Either augmented search might break the tie.

| Budgets for Full on this fold | Original only, settings | If all three budgets still tie after adding both augmentation methods, settings |
|---|---:|---:|
| 500 | 180 | 540 |
| 500, 1,000 and 2,000 | 540 | 1,620 |

Across 39 tasks and five folds, one budget for each model gives 400 comparisons. The [list of settings](../tests/experiments/papers/saved_search.py) gives 80,400 settings with the original views alone or 206,400 including both augmentation methods where available. If the one Ginkgo tie were the only tie and held under both designs, checking all tied budgets would give 80,760 and 207,480 respectively. These are possible settings before checking for saved scores. Actual hours on ARC and the difference in score are unknown.

**How often did this happen before?** On 28 December I checked 20,542 settings present in all three earlier searches on 17 tasks. Among 32 task and model combinations, 31 had all eight budgets. The DNN on H3K27me3 had five. No two budgets shared the best score for any model, whether comparing each method separately or taking the best across methods. These are earlier five-fold results on whole datasets. They do not establish the frequency of ties in the December outer folds. The Ginkgo example comes from December.

The [choice for Adelaide](../PAPERS_LEDGER_QUESTIONS.md#full--what-if-pruned-gives-the-same-best-score-at-several-budgets) remains open. For a comparison at one fixed budget I recommend using the smallest tied budget and reporting every tie. To claim that pruning retained the best result at every tied budget, check each of them.

## What can run less often?

**Fast** · The [outline](../PAPER_2_OUTLINE.md) asks what a shorter fixed list costs. Keep the augmentation method the same on both sides, uncapped where available and original elsewhere. Running a second capped Fast search would answer a different question. The December Fast setting still uses original. The new uncapped option is a preview. No scope change has been made.

At 500 features in the earlier titer example, Full with uncapped augmentation scored 0.397413 Spearman. The best of the 18 Fast settings scored 0.375965. Limiting the list cost 0.021448 Spearman. This comparison cannot tell us how much faster Fast ran.

| Question Adelaide could choose to measure | Planned settings across 39 tasks | Independent elapsed time |
|---|---:|---|
| Same prediction budget as Full | 8,040 | Unmeasured |
| Allow Fast to choose among eight prediction budgets | 64,320 | Unmeasured |
| Also run Fast for kNN and similarity | 120,540 | Unmeasured |

I recommend the first comparison for the paper’s question about speed at the same budget. Full contains the matched Fast settings. Read their scores only where samples, labels, splits, model, augmentation and inner fits match. Measure execution separately with equivalent hardware, preparation and cache use. Include interrupted attempts. Timing the last attempt alone understates total work. The wider options ask about choosing a budget or about two other objectives. The 7,020 kNN and 49,200 similarity settings have no Full reference in the current comparison.

**Reduced** · Retaining the best Pruned setting is a check on existing scores. [Earlier results](../PAPER3_IMPLEMENTATION/clean_cutoffs.md) retained all 62 source model scores. The proposed 400 Reduced comparisons ask a further question about running the shorter lists at all eight budgets. A score already available for an identical setting can serve both questions. Missing settings and actual execution times need separate measurements. The December plan lacks these 400 comparisons. Adding them and running them are separate changes.

- To document the procedure, the ledger can check retention first. To report recovery of results missed by pruning, keep the comparison with Full and state which budgets were measured. Earlier Reduced matched Full on 18 complete comparisons. Another 619 candidate settings had no scores. The 18 pairs cannot answer for the missing settings.
- Lists derived from all five outer folds can describe retention on the same dataset. A sample held out in one fold was in training for other folds. Independent prediction requires deriving the lists without that sample’s label. Check this before interpreting the results of repeated experiments.
- **Training samples differ by fold.** Graph-kernel widths differed between folds 0 and 1 on hERG Ki (280 and 270) and Caco-2 (324 and 312). [The corrected check](../tests/experiments/reduction_record.py) compares each fit to its own training inputs. A legitimate difference across folds passes. A changed input on the same fold still fails.
- **The extra DNN search for N43.** This search uses Fast settings when the DNN is absent from the task’s standard models. On earlier Ang2 and Koenig binding results the available importance methods shared none with Fast. That would leave an empty search, even though ordinary Reduced searches could run. The [new check](../tests/experiments/papers/n43_search.py) uses the verified searches for this task across all required folds and augmentation conditions. If the lists have no method in common, the report names the task and the restriction. The worker leaves that N43 calculation waiting without spending an attempt. It still checks the ordinary Reduced searches. This does not select a replacement method. Verify the result against the December scores.

### Can another fold affect the list of settings?

**Yes.** The [current code](../tests/experiments/reduced_search.py#L188) makes one list from all five Pruned searches. A molecule held out on fold 0 can influence that list through its training label on folds 1 to 4. This matters when the shorter list is used to choose a prediction for fold 0. A comparison of how many of the saved Pruned winners survive is still possible.

In a synthetic check with two models and all eight budgets, changing the preferred importance method on fold 4 increased the choices on fold 0 from 16 to 32. Fold 0’s training samples and scores were unchanged. Across five folds, the common list gave 160 possible configurations and a list derived separately for each training fold gave 80. Both retained the original best scores. This is an example of how the choice can matter. The change in held-out scores and cost on ARC remain unmeasured.

**How many scores could we reuse?** The [ARC check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) now looks for a saved Pruned score for each setting on the same training fold, with the same model, budget and augmentation. In a separate artificial check, 80 of 160 settings from the shared list and 80 of 80 from the separate lists matched, for each of the three augmentation choices. Only recorded times for matched settings contribute to the time shown. A missing time remains unknown. A setting without a score can include a failed fit. The check does not reuse a score when the training labels change. The ARC counts follow.

**28 December, measured configuration counts.** The ARC report `worker_check_FiKJVCUD/reduced_lists.log` compared the two lists on the eight tasks with all five original Pruned folds verified. All 40 folds differed. The other 31 tasks were waiting. This check read existing scores without fitting models.

Each line counts possible prediction configurations across the five folds, all models and eight feature budgets. “Together” uses the same list derived from all five Pruned searches. “Separately” uses only the Pruned results for the training samples in that fold.

| Prediction task | Together | Separately | Only together | Only separately |
|---|---:|---:|---:|---:|
| hERG Ki | 4,800 | 896 | 4,192 | 288 |
| Binding free energy | 13,440 | 2,448 | 11,232 | 240 |
| AbAgym EGFR | 6,000 | 832 | 5,168 | 0 |
| Ginkgo titer | 7,680 | 368 | 7,376 | 64 |
| Ginkgo colloidal stability | 11,520 | 832 | 10,784 | 96 |
| CDR flexibility H3 | 12,600 | 640 | 12,120 | 160 |
| CDR flexibility L3 | 10,080 | 672 | 9,408 | 0 |
| Therapeutic humanness | 13,440 | 3,600 | 10,752 | 912 |
| All eight tasks | 79,560 | 10,288 | 71,032 | 1,760 |

The lists shared 8,528 configurations. A separate list admitted 1,760 configurations that the combined list excluded. The effect goes beyond removing settings. The counts do not measure speed, prediction error or performance with added features. Original Pruned scores are still available for either comparison.

**29 December · which scores already exist?** ARC read `worker_check_MJ5v4XBw/reduced_lists.log`. Each line counts the original Pruned scores matching a possible Reduced configuration with the same training fold, downstream model, budget and augmentation. Both comparisons use the eight tasks above.

| How the shorter list is made | Possible configurations | With a Pruned score | Without a matching score |
|---|---:|---:|---:|
| All five folds together | 79,560 | 68,368 | 11,192 |
| Each training fold separately | 10,288 | 7,360 | 2,928 |

A missing score does not prove that a configuration can be fitted. The recorded time is for matching Pruned scores only. Reduced runtime and held-out error remain unmeasured. A changed training label requires a fresh score in either case.

Each line gives the matched scores and the seconds recorded for those scores on one task.

| Prediction task | Together, scores | Together, seconds | Separately, scores | Separately, seconds |
|---|---:|---:|---:|---:|
| hERG Ki | 4,800 | 20,020.34 | 608 | 1,385.42 |
| Binding free energy | 10,304 | 6,781.16 | 1,536 | 873.17 |
| AbAgym EGFR | 5,736 | 6,300.55 | 808 | 652.12 |
| Ginkgo titer | 6,528 | 2,328.20 | 240 | 79.79 |
| Ginkgo colloidal stability | 10,560 | 3,064.55 | 760 | 324.95 |
| CDR flexibility H3 | 10,848 | 3,628.27 | 448 | 176.11 |
| CDR flexibility L3 | 8,544 | 2,065.00 | 664 | 173.09 |
| Therapeutic humanness | 11,048 | 9,572.85 | 2,296 | 1,806.78 |
| All eight tasks | 68,368 | 53,760.92 | 7,360 | 5,471.43 |

**How to check the real searches.** The [worker preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) includes the same comparison as the [terminal report](../tests/slurm_scripts/runbook/PAPERS.md#compare-the-reduced-lists-without-fitting-a-model). The preview can run before the next installation. It checks for a complete set of Pruned scores for each task, including any requested augmentation, then verifies the inputs and the winning scores. It compares the configurations available with either list, resolving a matched internal evaluator to the actual model. Two lists of equal size can permit different configurations. The report does not publish a new list or change any prediction.

**What is still open.** For a prediction that must be independent of test labels, I recommend deriving the list from the Pruned scores on that outer training fold alone. Keep the all-five list for the comparison of saved scores. Adelaide’s current choice of one list across all five folds stays in place pending review. This does not call for a new main Pruned search.

## Which searches belong inside experiments?

- [C01, C04 and S01](../PAPERS_ARC_NEXT.md#open-the-three-checked-experiments) use verified views independently. The installation does not open them. The [five-section instructions](codex://threads/01a28030-3c9c-7dc3-a550-5303d17cd2f2) put Paper 3 and pretraining after sections 0 and 1. The 26 December checks on the Mac confirmed that [C04 can open alone](../PAPERS_ARC_NEXT.md#preview-c04-alone) before Full. C01 needs the DNN training decision. Confirm when S01 should run.
- [C21](paper2.md#added-features-and-contributions-by-view) asks what adding features changes at a fixed starting point. It cannot replace augmentation competing during selection. C22 must preserve the chosen features when measuring their contribution.
- C24 can share a search in both transfer directions only if both folds are excluded from all selection inputs. Ten unordered pairs can serve 20 directions.
- [S08](#the-extra-knn-search-in-s08) compares all eight feature budgets. The extra kNN search runs inside that experiment.
- [Noise experiments](paper3.md#finding-and-handling-noise) change training labels. Search on those labels inside the experiment where required. Check which labels each inner validation uses. N47 can reuse an identical damaged-label search. Selecting features on original labels and then fitting with damaged labels is a different calculation.
- [Pretraining](inputs.md#what-remains-before-pretraining) has 55 separate comparisons on 11 tasks because three views are excluded. Reuse the checked selected features across objectives. Keep the earlier 55 searches separate. The 220 training calculations remain closed.

[Detailed dependencies](../PAPERS_TONIGHT.md#which-searches-do-the-experiments-need) · [Choices and evidence](../PAPERS_LEDGER_QUESTIONS.md) · [Analysis checks](../tests/experiments/papers/matched_searches.py)

### The extra kNN search in S08

Prediction and distance are compared at 10, 25, 50, 100, 250, 500, 1,000 and 2,000 features. The main kNN search stops at 500. S08 asks for one additional Reduced kNN search per fold and available method. That search covers all eight budgets together. It keeps the same candidate settings across budgets. The experiment reports ties. The [comparison across tasks](paper3.md#distance-and-prediction) reads these results later.

**27 December · [Mac check](../tests/test_papers_s08_reduced.py).** I supplied artificial scores so each available method had to win at a known budget. On one example fold for all 30 tasks, 23 tasks had three methods and seven had only the original. Across 240 requests for a winner, the experiment asked for 76 additional kNN searches. It selected the expected method every time. Only training samples reached the search. This check did not fit models or measure performance or time on ARC.

The extra search uses its own saved files. Changing which training samples enter a search also requires separate results. For hERG IC50, the worker also requests Reduced for prediction. Check the [first ARC results](results.md#which-representations-capture-similarity) for the actual samples, method, budget and costs. The check is in `s8aug27b.log` and `groupCheckS08.log`.
