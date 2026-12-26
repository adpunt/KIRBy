# Which searches do Papers 2 and 3 need?

[Master list](../PAPERS_TONIGHT.md) · [Paper 2 outline](../PAPER_2_OUTLINE.md) · [Search chat](codex://threads/01a2aeb6-051a-7b23-89df-5ebae458883d)

**Two different results matter.** The prediction tables need a hybrid chosen without using the test samples. The advice to users needs a fair measurement of how much time a shorter search saves and how much accuracy it gives up. Fast never has to choose the prediction result.

## Which hybrid supplies the prediction?

1. **Choose a budget on the training samples.** Pruned tries eight feature budgets. The 39 existing tasks have five outer folds each, giving 195 original searches. Where extra views are available, original, capped and uncapped can each win. The 31 such tasks add 155 capped and 155 uncapped searches. The proposed 505 searches still cover the same 195 folds. Paper 3 shares 30 tasks.
2. **Search that budget fully.** For each model and outer fold, compare all eligible alternatives without pruning at the budget chosen above. The 400 Full comparisons cover model and fold combinations. Full here gives the best prediction blueprint at the selected budget. The other seven budgets keep their pruned scores. The search cannot establish the best Full result across eight budgets.
3. **Score the selected hybrid on held-out samples.** Preserve its exact features, model, method, selected budget and actual feature count. Report prediction performance in the task’s metric. Selection uses inner validation only. Check that the [Full winner](../tests/experiments/papers/full_winners.py) actually reaches each experiment that needs it.

**Where ARC differs.** The last confirmed production settings selected Pruned and contained the 195 original searches. The additional 310 searches were previewed only. The 400 Full comparisons were closed. Check the live settings and the first saved winners together. Preserve existing results. The separate kNN and similarity searches do not acquire Full winners from the general prediction comparison.

**How groups affect the searches.** The [thesis](../thesis.tex) describes a random early stopping split for the network scoring views. The downstream network used to predict a property receives groups in [the search](../src/kirby/find_best_hybrid.py). Keep these roles separate. The [question for the final prediction fits](../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) leaves existing searches intact. Changing the evaluator itself could change the selected features and winners. No such change is proposed.

**One search whose original reason for exclusion has changed.** The [binary HER2 similarity calculation](paper3.md#her2-by-mutation-count) was excluded because earlier validation folds could have a single group. All 25 current local validation folds contain both classes and hundreds of groups. Check representation scores on the actual folds. No additional search was authorised by this check. The three-class exclusion has a different reason.

## Why try capped and uncapped?

At a request for 500 features, capped makes room for added features within 500. Uncapped can exceed 500. A hybrid can also use fewer features than requested. The following [earlier Ginkgo titer results](codex://threads/01a2aeb6-051a-7b23-89df-5ebae458883d) use random forest. Each entry is the highest inner Spearman correlation among 180 matched settings. Higher is better. A different choice won at each budget.

| Requested features | Original | Capped | Uncapped |
|---:|---:|---:|---:|
| 25 | 0.317511 | 0.318363 | **0.333030** |
| 250 | **0.428599** | 0.403822 | 0.399669 |
| 500 | 0.403541 | **0.421233** | 0.397413 |

At 500, the capped winner used 500 features. The uncapped winner averaged 516. On [earlier QM9 DNN searches](../AUGMENTATION.md#capped-and-uncapped-on-the-same-search-settings), the best inner RMSE was 0.31837 original, 0.31671 capped and 0.31998 uncapped. Lower is better. Across 32 matched task and model comparisons, capped beat uncapped 15 times, lost 15 times and tied twice. The effect on December test results remains unmeasured.

**Compute.** The [recorded times](../AUGMENTATION.md#how-much-time-did-the-searches-take) across the same 20,542 earlier settings summed to 11.00 hours original, 107.46 capped and 100.86 uncapped. These are sums of calculation times. Parallel work, setup, saved scores and pruning change elapsed time on ARC. The [four isolated hERG Ki fits](../PAPERS_TONIGHT.md#herg-ki-checks-on-25-december) added zero features. They verified that the scores and selected features could be read back. A positive check with known added features is still needed.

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

## Which searches belong inside experiments?

- [C01, C04 and S01](../PAPERS_ARC_NEXT.md#open-the-three-checked-experiments) use verified views independently. The installation does not open them. The [five-section instructions](codex://threads/01a28030-3c9c-7dc3-a550-5303d17cd2f2) put Paper 3 and pretraining after sections 0 and 1. The 26 December checks on the Mac confirmed that [C04 can open alone](../PAPERS_ARC_NEXT.md#preview-c04-alone) before Full. C01 needs the DNN training decision. Confirm when S01 should run.
- [C21](paper2.md#added-features-and-contributions-by-view) asks what adding features changes at a fixed starting point. It cannot replace augmentation competing during selection. C22 must preserve the chosen features when measuring their contribution.
- C24 can share a search in both transfer directions only if both folds are excluded from all selection inputs. Ten unordered pairs can serve 20 directions. S08 needs comparable results through 2,000 features. The main kNN search stops at 500. Check which settings actually match before reusing any scores.
- [Noise experiments](paper3.md#finding-and-handling-noise) change training labels. Search on those labels inside the experiment where required. Check which labels each inner validation uses. N47 can reuse an identical damaged-label search. Selecting features on original labels and then fitting with damaged labels is a different calculation.
- [Pretraining](inputs.md#what-remains-before-pretraining) has 55 separate comparisons on 11 tasks because three views are excluded. Reuse the checked selected features across objectives. Keep the earlier 55 searches separate. The 220 training calculations remain closed.

[Detailed dependencies](../PAPERS_TONIGHT.md#which-searches-do-the-experiments-need) · [Choices and evidence](../PAPERS_LEDGER_QUESTIONS.md) · [Analysis checks](../tests/experiments/papers/matched_searches.py)
