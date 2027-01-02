# Would 5,000 features help?

**29 December · “if those are winning I want the winning combinations used”.** The proposed worker can use the best eligible hybrid from Pruned or the Paper 2 overfitting experiment (C33). ARC still uses the earlier worker. No dataset has been selected. An exact 5,000-feature search has no score or time in the records below.

## Which datasets should run C33 upfront?

Adelaide, 29 December, on letting every eligible C33 budget compete · “sure but this means it needs to be run upfront with the pruned searches, and this is a per-dataset question (something for the new datasets chat)”.

For each selected task, schedule C33 with Pruned. The order within a task matters. Pruned supplies the shorter list of settings used in C33. Experiments asking for the best hybrid must wait for the eligible comparisons on the same training fold. Independent experiments can proceed. Keep C33’s existing overfitting comparison and the current Pruned scores. Testing exactly 5,000 is a separate decision.

### First recommendations for the 39 current tasks

**2 January.** Among the 80 verified original folds on 20 tasks, [2,000 features won 25 outright](../PAPERS_TONIGHT.md#later-pruned-scores) and tied once. Caco-2 fold 3 supplied the additional win since 31 December. The other three new originals favoured 100, 500 or 1,000 features. The 62 folds with matched times remain a separate comparison.

**31 December.** The [individual scores](../PAPERS_TONIGHT.md#later-pruned-scores) identify all 76 verified original folds on 20 tasks. A request for 2,000 features won outright on 24 and tied on one. The six additional wins since the paired timing check came from Factor Xa fold 1, Mpro fold 3, Caco-2 folds 0–2 and FLAb Adams binding fold 1. Paired times still cover 62 folds on 16 tasks. A whole attempt time cannot measure the cost of a single budget.

[October](c33_choices.tsv) measured larger requests on 13 tasks. Eight also have individual December Pruned scores, giving 25 tasks with at least one source and 14 still missing both. I recommend four for review. LogD, hERG blocking and EGFR had larger wins on a majority of October folds. Caco-2 had two larger wins, and its DNN won at the December limit on four of five original folds.

The October comparison has 61 usable folds. Count a win only when the larger request beat every request up to 2,000 on that fold.

**How informative is a win at 2,000?** On the [same October folds](c33_choices.tsv), first compare only the eight standard budgets from 10 to 2,000, across the selected models. Then check whether a larger request beat every C33 request up to 2,000, including the requests based on training sample counts.

| Best standard budget | Folds | A larger request won | A request up to 2,000 won | Tied at four decimals |
|---|---:|---:|---:|---:|
| 2,000 | 22 | 11 | 10 | 1 |
| Smaller | 39 | 2 | 37 | 0 |

Both exceptions came from EGFR. Fold 1 improved from Spearman 0.4442 at 100 to 0.4451 at 8,000. Fold 4 improved from 0.3994 at 250 to 0.4093 at 8,000. Use repeated wins at 2,000 to decide where to check next. Keep evidence from earlier larger searches in view too. These are inner validation comparisons. No request for exactly 5,000 was measured.

| Task | Folds won above 2,000 | Of those, folds using over 2,000 features | Extra C33 folds needed for prediction |
|---|---:|---:|---:|
| LogD | 4 | 4 | 2 |
| hERG blocking | 3 | 3 | 2 |
| AbAgym EGFR | 3 | 2 | 0 |
| Caco-2 | 2 | 2 | 2 |

- **LogD.** The DNN won at requests of 8,044, 4,022, 5,028 and 3,016 on folds 0, 1, 3 and 4. It used 2,904–4,394 features. Inner RMSE fell by 0.0002–0.0052 on those folds. The October comparison took 30 h 56 min.
- **hERG blocking.** LightGBM won at requests of 7,640, 6,112 and 3,056 on folds 0, 1 and 2. It used 3,022–4,931 features and gained 0.0007–0.0016 AUROC. One further fold tied. The comparison took 21 h 44 min.
- **AbAgym EGFR.** The SVM won at 4,000 on fold 0 and 8,000 on folds 1 and 4. It gained 0.0009–0.0158 Spearman. The comparison took 3 h 49 min.
- **Caco-2.** The October DNN requested 8,000 and used 7,672 and 7,507 features on folds 1 and 2. Inner RMSE fell from 0.2829 to 0.2811 and from 0.2810 to 0.2804. The whole comparison took 17 h 1 min. For the five December originals, the DNN won at 2,000 on folds 0–3 with inner RMSE 0.288578, 0.279073, 0.280742 and 0.272718. On fold 4 the DNN won at 1,000 with inner RMSE 0.281481. The successful attempts took 3,197.7, 2,838.7, 42,355.5, 41,749.9 and 41,166.8 seconds in fold order. These times cover all budgets on each attempt and exclude prior timeouts. Use the current training folds for a fresh comparison before prediction.

October scores were printed to four decimals. An EGFR request for 4,000 used only 1,911 features. Count the budget separately from the features used. October HTC times include the earlier comparison at every budget. December ARC costs above 2,000 remain unmeasured. hERG Ki had one larger win. The other eight October tasks had none.

**Next to check · ADME RLM.** A request for 2,000 won on all four completed folds across models. Mean SVM inner RMSE fell from 0.49295 to 0.49173. Time for the paired settings rose from 12,517 to 17,871 seconds. Check fold 4 and the usable widths. There is no measurement over 2,000 yet. Including RLM for predictions would require two further folds.

**How to check the remaining tasks.** As Pruned completes, compare 2,000 with the best smaller choice on each training fold across the selected models. Check actual widths and the [time for matching settings](budget_times.tsv). For each selected task compare all eligible C33 budgets with the best Pruned score on the same training fold. Record the model, requested and used features, gain and seconds. Use inner validation for selection and reserve held-out predictions for evaluation. Review [smaller budgets separately](../PAPER2_DATASETS/step5.md) on native and converted inputs.

**Smaller budgets for S and T.** The [Crop example](crop.md#crop-widths-before-choosing-budgets) shows why the width check comes first. The 15 named sequence views give 829 trajectories if each name contributes one setting. Eight views have just one or two trajectories each. A 5,000-feature request cannot create more trajectories. Use the widths of the views actually retained in each training fold. Check each vector conversion separately.

**ARC preview on 29 December.** `c33_preview.JqSIo4BK/report.log` checked all 39 tasks. Nine had the required Pruned work, seven with all five C33 folds planned. Thirty were waiting, including LogD and hERG blocking. EGFR was ready with 104 settings per budget, 1,664 in total and 208 above 2,000. Of the 104, 101 had matching timings at 1,000 and 2,000. Those took 115.46 and 145.54 seconds respectively. The preview fitted no models.

**Proposed order on each selected task.** The [ledger](../tests/experiments/papers/budget_schedule.py) waits for all five required Pruned folds on that task. C33 can then start while Pruned continues on other datasets. C04 and S01 have separate requirements. Opening C33 alone cannot release either paper.

**Local check of the [per-dataset command](../PAPERS_ARC_NEXT.md#after-a-dataset-decision).** In a temporary ledger with 39 tasks, the previews for the 12 five-fold tasks and 27 three-fold tasks left every file unchanged. Confirming EGFR in a fresh process changed only the C33 choice for EGFR. Repeating the command made no change. See `terminal267.log`. No ARC choice was made.

**Four extra C33 folds.** The opt-in check covered all 27 three-fold tasks. In the isolated example, extending LogD and hERG blocking raised the number of C33 comparisons from 141 to 145. EGFR already had five. All 195 Pruned folds, other tasks and results stayed unchanged. A separate test with artificial scores checked that an 8,000-feature winner on each of folds 3 and 4 reached prediction and a fixed 1,000-feature request still returned its original hybrid. Neither test chose a dataset on ARC.

**Local queue check.** [Three CPU workers](../tests/test_papers_budget_training.py) took EGFR C33, LogD Pruned and hERG Ki Pruned without being given task names. The same check passed with four and 48 hours available. The check tested assignment only. See the [separate restart check](../PAPERS_ARC_NEXT.md#concurrent-interactive-work).

**Where the settings come from.** [Reduced](../tests/experiments/reduction_record.py) normally combines five folds into one list. A held-out label can influence the list through a different training fold. The [proposal for C33](../tests/experiments/papers/budget_training.py) builds five separate lists. Fold 0 uses only Pruned settings from the training samples of fold 0. The same rule applies to every other fold. [Adelaide’s choice of Reduced settings](../PAPERS_LEDGER_QUESTIONS.md#reduced--which-training-samples-should-determine-the-shorter-list) remains open.

The terminal reader’s `--c33` lists each task with verified original Pruned folds, planned C33 folds, earlier larger wins, whole-attempt seconds and whether donors exist. `--c33 logd` adds the winning combinations. Of the nine tasks with five verified original Pruned folds, seven also have all five C33 folds planned. ADME MDR1 and therapeutic humanness have only three planned. No dataset is selected by this report. [Step 5](../PAPER2_DATASETS/step5.md#should-c33-run-upfront) covers new tasks.

## When did more than 2,000 win?

The [October record](c33_choices.tsv) contains two downstream models per fold. Compare the best inner validation score at up to 2,000 features with the best above 2,000. Larger requests won on **13 of 61 folds**, smaller requests on 47. One hERG blocking fold tied at the precision in the logs.

Each line gives one dataset where a larger budget won. Scores and widths are in the same fold order. Positive gains mean a lower RMSE or higher AUROC or Spearman.

| Task and downstream model | Outer folds | Requested features | Features used | Inner validation gain |
|---|---|---|---|---|
| LogD DNN | 0, 1, 3, 4 | 8,044 · 4,022 · 5,028 · 3,016 | 4,394 · 3,703 · 3,580 · 2,904 | RMSE 0.0036 · 0.0002 · 0.0020 · 0.0052 |
| hERG blocking LightGBM | 0, 1, 2 | 7,640 · 6,112 · 3,056 | 4,931 · 4,823 · 3,022 | AUROC 0.0016 · 0.0015 · 0.0007 |
| AbAgym EGFR SVM | 0, 1, 4 | 4,000 · 8,000 · 8,000 | 1,911 · 7,987 · 7,989 | Spearman 0.0158 · 0.0009 · 0.0049 |
| Caco-2 DNN | 1, 2 | 8,000 · 8,000 | 7,672 · 7,507 | RMSE 0.0018 · 0.0006 |
| hERG Ki DNN | 2 | 4,000 | 3,944 | RMSE 0.0002 |

**How many folds improved at the two fixed budgets?** Each line uses the best inner validation score across models at up to 2,000 as the comparison. Each fold counts once per line, including when 4,000 and 8,000 both improved. Scores were logged to four decimal places.

| Larger budgets compared | Folds with a better inner score out of 61 |
|---|---:|
| 4,000 | 4 |
| 8,000 | 7 |
| Either 4,000 or 8,000 | 8 |
| All larger requests in C33 | 13 |
| Exactly 5,000 | Unmeasured |

The five additional wins from the training sample budgets were on LogD (three) and hERG blocking (two). Six folds selected 4,000 or 8,000 as the best request overall. Seven selected other budgets based on training sample counts. Twelve of the thirteen first hybrids used more than 2,000 features. Only four used at least 5,000. No time per larger budget was available in these records.

The comparison uses the first hybrid’s exact inner validation score to compare models. The best scores at each budget were printed to four decimal places. EGFR fold 0 ties at 4,000 and 8,000 and LogD fold 0 ties at 4,000 and 8,044 at that precision. The requested budgets above come from the first hybrid. The [rebuild comparison](#can-the-two-october-records-be-combined) explains why a budget alone cannot recover a prediction.

The other eight tasks with October records had no clear larger win across models. The Ginkgo Colloidal SVM selected 4,000 on fold 4, but the DNN at 142 scored higher. AbCoV KD LightGBM at 8,000 also lost to XGBoost at 2,000. Held-out scores below describe separate comparisons and never decide a winner.

### Did larger requests improve held-out predictions?

**October only.** Among the 13 folds where a larger request won on inner validation across models, the separate fits at each budget improved on eight. The first and second hybrids gave a direct comparison on seven folds. Four improved. The two comparisons overlap.

| Task | Improved in the separate fits at each budget | Improved among matching first and second hybrids |
|---|---:|---:|
| AbAgym EGFR | 2 of 3 | 2 of 2 |
| LogD | 3 of 4 | 1 of 2 |
| hERG blocking | 1 of 3 | 1 of 2 |
| Caco-2 | 2 of 2 | No matching pair |
| hERG Ki | 0 of 1 | 0 of 1 |

The [training scores](c33_choices.tsv) identify the model and requests on each fold. For all 13 the same downstream model won both above and up to 2,000. Compare the held-out scores for those two requests within each set of fits. Use the second hybrid only when its request and logged inner score match the best smaller request. On six folds the second hybrid also requested more than 2,000. On LogD fold 1, asking for 4,022 instead of 2,000 reduced RMSE by 0.006781 in the separate fits, but increased it by 0.007067 in the two ranked hybrids. [Keep both results](#can-the-two-october-records-be-combined).

Some experiments ask for the best hybrid for each downstream model. Counting each model separately gives 25 larger wins in 122 comparisons, four ties and 93 smaller wins. Held-out scores improved in 14 of those 25 separate fits and nine of 17 matched first and second hybrids. The terminal reader checks the training choices before reporting either gain.

Use these results to judge the uncertainty in the earlier comparison. Keep the proposed shortlist based on the training scores. Choose budgets for the new predictions on the current training fold only.

### Why would 4,000 and 8,000 miss a winner?

Each line describes the best DNN on LogD outer fold 3 in October at one requested budget. Lower inner validation RMSE wins. The best smaller budget across the DNN and SVM was 2,000.

| Features requested | Inner validation RMSE |
|---|---:|
| 2,000 | 0.4358 |
| 4,000 | 0.4363 |
| 5,028 | 0.4338 |
| 8,000 | 0.4429 |

C33 multiplied 4,022 samples in the smallest training set by 1.25 and rounded to 5,028. Both fixed larger budgets lost to 2,000. The DNN requesting 5,028 won. The first hybrid used 3,580 features. The [separate fit at 5,028](c33_rebuilds.tsv) used 3,453. The October HTC attempt took 111,354.3 seconds for both models and all 16 budgets together. The cost of testing 5,028 alone is unmeasured.

**What costs more?** Comparing eligible scores already recorded by C33 requires no new search fits. Reading the records, verifying the features and fitting the downstream model for prediction take time. That time is unmeasured on ARC. A missing fold, new training labels or an untested augmentation method can require another search.

## Which folds can supply a winner?

The [October rule](../tests/experiments/_shared.py#L4449) kept all five comparison folds on a named list of tasks whose searches took under an hour per fold. Other tasks kept the first three to limit repeated searches. Among the current 39 tasks, 12 have five C33 folds and 27 have three. The [current C33 plan](tasks.tsv) therefore covers **141 of 195 outer folds**. Only using C33 for prediction on all 39 tasks would require all 54 extra comparisons. For the four recommendations above, the plan covers 14 of 20 folds. Comparing on all five folds for these tasks would require six more. The original Pruned plan covers all 195 folds. On the terminal list, `--budget-winners` followed by a task name shows that task’s planned folds above its October scores. No C33 calculation was reported complete in the December run.

The December plan includes 53 of the 61 October task and fold numbers. Within those 53 earlier results, 4,000 or 8,000 beat the best smaller option on eight folds. All larger budgets together improved on eleven. Two more October wins came from LogD folds 3 and 4. These counts compare the planned fold numbers. They do not establish matching training samples.

Of the five tasks where a larger hybrid won in October, EGFR and hERG Ki have all five C33 folds planned. LogD, hERG blocking and Caco-2 have only folds 0–2. On LogD, the October wins at 5,028 and 3,016 features were on folds 3 and 4. A hybrid selected on fold 0 may have used labels held out on fold 3. A comparison on fold 0 can therefore supply a fold 0 prediction only.

C33 evaluates the original views. It cannot by itself establish which larger capped or uncapped hybrid would win. EGFR has no registered donors. It is the first task I recommend checking because its October SVM won above 2,000 on three folds and the December SVM gained 0.01125 Spearman at an extra 264 seconds across five folds. These timings measure 1,000 to 2,000 features only.

## How should the winner reach prediction?

1. Preserve the current Pruned results and the overfitting comparison. Confirm the tasks, folds and augmentation choices before fitting. Every eligible C33 budget can win. Use only settings obtained from that outer fold’s training samples.
2. Compare eligible larger and smaller hybrids using the same ordered training samples, labels, inner folds, inputs, downstream model settings and metric. Where training labels change, repeat selection with the changed labels.
3. Supply the winning blueprint including the model, requested budget, views, feature selection settings and augmentation to experiments asking for the best hybrid. Respect experiments specifying their own budget or method.
4. Check the saved features and prediction against a rebuild of the same winner. Record time, requested features and actual width. An October result alone cannot establish a winner for December.

### Can the exact winning hybrid be recovered?

**Mac check on 29 December.** The [C33 reader](../tests/experiments/papers/budget_results.py) checks the first hybrid against the best inner score at its budget and across budgets. New results record the scoring time for matching settings at 2,000 and each other request. Timings cover the settings with a recorded duration. They exclude shared work and cannot supply missing October times.

Revision `1b96049c` saves the [blueprint and feature checks](../tests/experiments/papers/budget_blueprints.py) for each model’s first hybrid. In the test, two settings tied. The summary gave 25 features. The first hybrid requested 100 and used 14. Choosing 25 from the summary would have identified the wrong request. Rebuilding from the saved blueprint reproduced all 48 individual SVM predictions on three artificial folds, including after a restart. The 30 recorded durations were unchanged. All four comparisons of the earlier and revised outputs agreed. The 138 checks in `winner196a.log` passed. `comparison196a.log` records the separate prediction check.

**Five-fold check in two Python processes.** A real SVM on 80 artificial samples used two views and alternating Pruned allocation methods. The first process evaluated 50 configurations. A fresh process evaluated zero and reproduced all 80 predictions and all 50 saved durations. The selected requests were 100, 100, 100, 10 and 10. The [selection tests](../tests/test_papers_budget_prediction.py) separately use an artificial result where 8,000 wins. The tests check both papers, including C02, C03, C08 and C24. The isolated checkout of `e53266e6` passed 387 tests and another 267 checks of existing behaviour. The Mac logs are `fresh228.log`, `clean228.log` and `compat229.log`.

The [reader](../tests/experiments/papers/budget_prediction.py) checks the winning blueprint, the inner scores and the selected features. Earlier C33 results without the feature checks cannot supply a prediction. The two best distinct hybrids per model can enter comparisons asking for two. The eight fixed C02 budgets stay in the original table. When another budget wins, the C02 proposal also measures PCA at the winning budget for the affected model. Held-out scores cannot choose a winner. Changed training labels require a separate search.

The [ARC command](../PAPERS_ARC_NEXT.md#preview-c33-before-prediction) from `--next c33` checks [all 39 tasks or named tasks](../tests/experiments/papers/preview_c33.py) against their saved Pruned searches. It shows configurations per budget and fold. With matching training counts in the logs, it also shows the larger budgets and their configuration counts. The seconds compare matching settings at 1,000 and 2,000 in Pruned. These times cannot establish how long the proposed C33 search would take.

For 27 tasks the plan covers only folds 0–2. Adding folds 3 and 4 can lower the smallest training sample count. Budgets proportional to that count could then change even on the first three folds. Check both lists before starting C33. The proposed worker holds experiments asking for the best hybrid while any comparison fold is missing. The preview reports matching Pruned times for the two optional folds separately. It opens no work.

## What is available now?

Of 39 current tasks, 16 have December timings by budget and 13 have earlier C33 results that record how many features each hybrid used. Seven have both. For the 17 with neither comparison, a gain and a time at 5,000 remain unknown.

On 29 December at 15:55 UTC, 2,000 won outright on **18 of 62** verified original Pruned folds (29%). One more tied at 500, 1,000 and 2,000 on Ginkgo Titer. The other 43 favoured smaller budgets. These are inner validation scores. Each outer fold counts once across the selected downstream models. Counting each model separately gives 37 outright wins and one tie in 127 results.

## What does doubling the budget buy?

AbAgym EGFR has both a clear October win above 2,000 and a December improvement at 2,000. The SVM took 263.53 additional seconds over five verified folds. Ginkgo Colloidal and RLM also improved at 2,000. Ginkgo Colloidal had no outright larger win across models in October. RLM has no comparable October record.

Each line compares the same SVM settings at two budgets in December. The final time needs a separate measurement.

| SVM | Mean inner score at 1,000 | At 2,000 | At 5,000 | Recorded SVM time at 1,000 → 2,000 | At 5,000 |
|---|---:|---:|---|---:|---|
| Ginkgo Colloidal stability | 0.39246 Spearman | 0.39810 | Not measured | 0:05:02 → 0:06:06 | Not measured |
| AbAgym EGFR | 0.38034 Spearman | 0.39159 | Not measured | 0:20:35 → 0:24:59 | Not measured |
| ADME RLM | 0.49295 RMSE | 0.49173 | Not measured | 3:28:37 → 4:57:51 | Not measured |

**RLM is the most consistent, with a small gain.** The reduction in best inner RMSE from 1,000 to 2,000 was 0.00182, 0.00068, 0.00116 and 0.00122 on folds 0–3. Mean reduction 0.00122 (0.25%). At 2,000, the SVM took 43% longer on matching settings. The existing C33 calculation gives a nearby request of 4,884 on the Mac data.

**What to count for compute.** Across 22,660 matching settings the scoring time grew from 33 h 09 min to 43 h 00 min (+30%). Times below add up the saved seconds for each task’s selected models and verified folds, written as hours, minutes and seconds. The difference measures the change between budgets. An additional search would incur its own full cost. Calendar time depends on parallel work and the queue. Pruning, shared preparation, kNN and the similarity search are outside these timings.

## All 39 prediction tasks

For each task the wins compare 2,000 with all smaller budgets across models. For the time comparison the same model, outer fold, allocation method, importance method, internal evaluator and number of views must occur at both budgets. Each timing covers all inner folds. The best scores at the two budgets can come from different settings. [Model scores, times and features actually used](budget_times.tsv) are available for every measured task.

| Task | Outright wins / verified folds | Time at 1,000 | Time at 2,000 | Additional time | Evidence for the discussion |
|---|---:|---:|---:|---:|---|
| Ginkgo Colloidal stability | 2/5 | 0:11:50 | 0:14:18 | +0:02:28 | SVM gained 0.00564 Spearman. Its best budget was 2,000 on 4/5 folds. No October win above 2,000 across models. |
| AbAgym EGFR | 2/5 | 0:41:14 | 0:49:31 | +0:08:17 | SVM gained 0.01125 Spearman and preferred 2,000 on 3/5. DNN lost 0.00369. |
| ADME RLM | 4/4 | 5:41:39 | 7:34:55 | +1:53:16 | SVM gained on 4/4. Inspect 4,884 in C33 first. |
| ADME MDR1 | 2/5 | 5:31:48 | 6:47:37 | +1:15:49 | DNN chose 2,000 on 5/5. Its mean RMSE 0.44243 still trails SVM at 1,000 (0.43982). |
| ADME HLM | 2/4 | 5:43:42 | 7:39:43 | +1:56:01 | DNN chose 2,000 on 4/4. Mean RMSE 0.43345 still trails SVM at 1,000 (0.43229). |
| ChEMBL Factor Xa | 1/1 | 3:51:33 | 5:27:59 | +1:36:26 | All three chose 2,000 once. SVM gained 0.00162 RMSE. One fold took over five hours at 2,000. |
| ChEMBL Mpro | 0/2 | 2:54:27 | 3:49:24 | +0:54:57 | LightGBM and random forest both lost on average. Only two folds verified. |
| hERG Ki | 1/5 | 2:42:06 | 3:19:50 | +0:37:44 | Mean RMSE rose for both models. Older DNN results at larger budgets warrant a check in C33. |
| AbAgym Ang2 | 1/4 | 1:13:33 | 2:01:05 | +0:47:32 | Both mean Spearman correlations fell. GP took 69% longer. Fold 4 still needs a retry. |
| Binding free energy | 1/5 | 0:23:23 | 0:27:23 | +0:04:00 | Both fell. SVM lost 0.01736 Spearman. Older results differed between models. |
| Ginkgo Titer | 1/5 | 0:10:29 | 0:11:51 | +0:01:22 | Both fell. One further fold tied at 500, 1,000 and 2,000. |
| CDR flexibility H3 | 1/5 | 0:15:12 | 0:20:03 | +0:04:51 | XGBoost gained 0.00406 AUROC, LightGBM fell. Check actual feature counts. |
| CDR flexibility L3 | 0/5 | 0:07:47 | 0:09:28 | +0:01:41 | Both mean scores rose slightly. Neither model preferred 2,000 on any fold. |
| Antibody humanness | 0/5 | 0:33:49 | 0:36:54 | +0:03:05 | Changes below 0.001 AUROC in either direction. Both preferred smaller budgets. |
| Buchwald–Hartwig yield | 0/1 | 1:35:27 | 1:47:27 | +0:11:59 | LightGBM improved, but random forest at 100 won. Check whether larger requests add features. |
| Doyle plates | 0/1 | 1:30:50 | 1:42:52 | +0:12:02 | Only 918–921 features used in the best fits at 2,000. Check available features before adding a budget. |

**Remaining 23 tasks.** Their matched December scores and times are still unavailable. Keep every task on the list. Check the same comparison when its original folds verify.

| Tasks | Count | What to check |
|---|---:|---|
| AbCoV KD, Ginkgo AC-SINS, Ginkgo HIC | 3 | All 15 searches need retries. AbCoV KD has the strongest older result. AC-SINS was mixed. |
| QM9 gap, dipole and polarizability | 3 | The Mac splits give 4,991 in C33 if the available features permit it. The older gap study used 9,978 molecules. ARC has 4,992. |
| LogD, Caco-2, hERG blocking | 3 | The older LogD DNN performed better at 3,016 than at 5,028. On Caco-2 only the DNN improved on average at 4,000. hERG changes were small. |
| hERG IC50, ChEMBL D2 | 2 | Use verified original folds. Keep the pretraining searches separate. |
| FLAb Koenig and Adams, expression and binding | 4 | Adams binding reached its first search. Three view builds and all four sets of verified searches remain. |
| Trastuzumab–HER2 binary and three classes, Cohn human enhancers | 3 | No comparable December scores yet. Check that larger budgets actually add features. |
| H3K27me3, H3K4me3, H3K9ac, H3K9me3, promoter TATA | 5 | Nearby C33 requests on Mac inputs in order are 5,358, 5,308, 4,682, 4,608 and 5,122. Verify against ARC inputs. |

## Is 5,000 too much?

C33 deliberately studies overfitting. A feature count above the training sample count belongs in that comparison. Check how training and held-out performance separate, using the same folds and models. Show the features actually used, including when two requests yield the same features. A request the data cannot supply cannot support a claim about performance at exactly 5,000. The comparison includes every task for which the experiment is defined. It does not require a separate 5,000 request.

The [C33 implementation](../tests/experiments/complexity/c33_budget_overfitting.py) runs a separate Reduced search using settings from Pruned. It already requests 4,000 and 8,000 and derives other budgets from the smallest training set. The Pruned search used for prediction on ARC stops at 2,000 requested features. The proposed worker can compare both searches for a selected task. Preserve the eight existing budgets and completed results. Confirm how Reduced settings are chosen for each training fold before interpreting held-out results. A list learned across all five folds can use information from another fold’s held-out samples.

If the existing comparison leaves a gap, discuss a separate 5,000 request on the same training folds, matching the models, inputs and settings. Record elapsed seconds, used features, training and inner validation scores before looking at held-out scores. A task chosen after seeing earlier held-out results is an exploratory comparison. A winner for prediction requires a comparable inner validation score and the full blueprint.

## Earlier evidence above 2,000

Mean held-out Spearman in October’s separate C33 results. Higher is better. The last figure counts improvements over 2,000 on the same folds.

| Task and model | 2,000 | 4,000 | 8,000 | Folds better at 4,000 |
|---|---:|---:|---:|---:|
| Ginkgo Colloidal stability SVM | 0.35190 | 0.39231 | 0.38227 | 4/5 |
| AbAgym EGFR SVM | 0.32461 | 0.33297 | 0.34033 | 4/5 |
| AbCoV KD LightGBM | 0.31830 | 0.40382 | 0.44608 | 5/5 |
| Ginkgo Titer random forest | 0.31855 | 0.29065 | 0.23423 | 1/5 |
| Binding free energy SVM | 0.32650 | 0.27718 | 0.28250 | 1/5 |

**How often did a request for 8,000 reach 5,000?** Across 122 combinations of model and outer fold, 44 used at least 5,000 features, 30 used 2,000–4,999 and 48 used fewer than 2,000. These are the selected hybrids at that budget. A different setting can select different features. Equal counts alone do not prove two hybrids are identical.

**The same fold needs to meet both conditions.** Of the 44 that reached 5,000, 27 beat the held-out score at the 2,000 request. At a request of 4,000, 82 used more than 2,000 and 38 of them improved. The [fold results](c33_by_fold.tsv) pair each score with the actual number of features.

Each line shows one model at an 8,000 request. The final count requires both using at least 5,000 features and beating the held-out score at 2,000 on that same fold.

| Selected hybrid in October | Features used | Reached 5,000 | Improved | Both |
|---|---|---:|---:|---:|
| Ginkgo Colloidal SVM | 134 to 8,000 | 3/5 | 3/5 | 2/5 |
| AbAgym EGFR SVM | 1,891 to 7,989 | 2/5 | 4/5 | 2/5 |
| AbCoV KD LightGBM | 2,968 to 8,000 | 4/5 | 5/5 | 4/5 |
| AbCoV KD XGBoost | 1,163 to 7,997 | 4/5 | 2/5 | 1/5 |
| hERG Ki DNN | 3,200 to 7,690 | 4/5 | 4/5 | 3/5 |
| Buchwald–Hartwig LightGBM | 922 to 942 | 0/5 | 0/5 | 0/5 |
| Buchwald–Hartwig random forest | 910 to 963 | 0/5 | 2/5 | 0/5 |

**AbCoV KD is worth revisiting after the retries.** Its two models differed even though both reached 5,000 on four folds. The entire successful October attempt took 9,500.9 seconds on HTC. Corresponding totals were 7,032.2 seconds for Ginkgo Colloidal and 13,761.7 seconds for AbAgym EGFR. Those times include both models and all budgets. An exact 5,000 request has no measured cost. The selected settings could differ between budgets.

[October results](c33_previous.tsv) cover 13 tasks and 26 task–model combinations. The recorded successful attempt time covers the entire task across all budgets and models. Count it once per task. These older searches and sample sets can differ from December. [LogD and the earlier budgets](paper2.md#which-budgets-did-c33-actually-test) give an example.

### Which tasks are least likely to use all 5,000?

At a request of 8,000 the highest mean count printed across the inner folds was **2,858 for Buchwald–Hartwig**, 3,615 for QM9 gap, 4,327 for LogD and 4,893 for hERG blocking. I would check the new C33 counts before adding a separate 5,000 comparison for these tasks. The earlier logs cover only two of three QM9 folds and the sample set has changed. These counts describe the configurations tested. A different allocation could use more.

Across the 13 tasks, 2,940 of [8,705 logged configurations with scores](c33_logged_widths.tsv) averaged at least 5,000 features at a request of 8,000. For the Ginkgo Colloidal and AbAgym EGFR SVMs that was 286 of 675 and 100 of 450. The October AC-SINS log also recorded 180 failed GP configurations. It did not give the LightGBM counts. Do not treat missing counts as zero.

### Can the two October records be combined?

Keep the [per-budget scores and the separate rebuild](c33_rebuilds.tsv) apart. The budget selected across all requests matched the first hybrid's budget in 120 of 122 cases. Among those 120, the feature count differed in 39 and the held-out score differed by more than 0.00001 in 111. The files lack enough detail to establish identical settings. Use the October comparison to identify promising tasks. Keep selection for each new fold on its training samples.

There is a difference in how the two fits can divide a budget. In the October source at `a024641a`, `_standard_selection_fold` passes the blueprint’s representation scores to `build_fold_hybrid`. The per-budget fit in `nested_cv_evaluate` calls `apply_blueprint`, which recomputes the allocation scores on the training samples. The archived files lack the exact source revision and selected features needed to confirm the cause on any given fold. The [prediction check](../tests/experiments/papers/budget_blueprints.py) now verifies the rebuilt features before a winner can supply a prediction.

On 29 December the same two paths on one artificial fold produced identical features and the same SVM RMSE of 0.640903. Both used 14 of 20 requested features. The difference in the older records remains unexplained (`c33rebuild134a.log`).

In the table, `first_budget` is the request used to look up `by_budget_width` and `by_budget_score`. `selected_budget` is the choice recorded in the overall summary. They differ for hERG blocking LightGBM fold 4 and antibody humanness XGBoost fold 1.

## How to read the results in Terminal

On the Mac, run this for the 39 tasks. Add a task name such as `abagym_EGFR` for individual model scores, actual feature counts and timings.

```bash
python3 -B /Users/apunt/repos/KIRBy/tests/experiments/papers/master_list.py --budget-times
```

On ARC, use a separate copy from Git. Run the following in Bash on ARC login. The reader displays a dated report. The active checkout and settings stay unchanged.

```bash
cd /data/stat-ecr/scat9264/KIRBy &&
git fetch --no-tags origin similarity-metrics-study &&
D=$(mktemp -d /data/stat-ecr/scat9264/papers/reader.XXXXXXXX) &&
git archive FETCH_HEAD PAPERS_TONIGHT.md PAPERS_ARC_NEXT.md PAPERS_LEDGER_QUESTIONS.md PAPERS_LEDGER_REVIEW tests/experiments/papers/master_list.py | tar -x -C "$D" &&
M="$D/tests/experiments/papers/master_list.py" &&
python3 -B "$M" --budget-winners
```

In the same shell, use `python3 -B "$M" --budget-times` for the dated December report. Add a task name to either command for the details.

**For current scores across all three methods**, use [the ARC score check](../PAPERS_ARC_NEXT.md#verify-pruned-scores-and-times). The Mac reader prints the same command with `--next scores`.

- `scores.json` gives each model’s best inner validation score and all tied budgets. The latest attempt time excludes earlier attempts.
- `budget_times.tsv` gives results by task, outer fold, method, model and requested budget. KIRBy saves the integer part of the mean number of features used across inner folds. The minimum and maximum span configurations tied for the best score at each budget. Uncapped additions can exceed the requested budget.
- `model_times.txt` compares time at 1,000 and 2,000 requested features for settings timed at both budgets. The scores use the best setting at each budget. Times exclude pruning and shared work.

**For original Pruned scores alone, run `python3 -B "$M" --next times` and paste the printed command inside an ARC interactive session.** This [separate check](../PAPERS_ARC_NEXT.md#preview-c33-before-prediction) reads completed original Pruned folds on all 39 tasks, including those still waiting on other folds. It needs no additional fits. For each fold, it compares the best inner validation result at 2,000 across models with the best at 1,000 and with the best below 2,000. Mean gains above zero favour 2,000. The report includes the folds, the actual feature counts for the best fits at 2,000 and the seconds spent on settings timed at both 1,000 and 2,000. These timings exclude pruning and shared work. They cannot establish the time or benefit of trying 5,000.

## Where the numbers came from

- The [ARC check](../tests/experiments/papers/budget_folds.py) verified the scores, training inputs and saved winners. Report `saved_check_M3LownU3/report.log`, 29 December 2026 at 15:55 UTC. Times are summed from values printed to two decimal places. Means are over verified folds only. A positive gain in `budget_times.tsv` is an improvement, including for RMSE. The feature range is over the best settings at 2,000, including ties. The ARC files `pruned_budgets.tsv` and `pruned_costs.tsv` give the per-fold detail.
- The [model report](pruned_budgets.tsv) covers 62 verified folds. The 18:46 UTC report adds the individual model scores for RLM fold 3 and MDR1 fold 4. The increase from 17 to 18 outright wins is accounted for by RLM. The latest queue counts were checked separately at 18:52 UTC.
- The October records come from `kirby_results_2026-10-10b/complexity/c33_budget_overfitting` on Seagate, with the task and attempt checked against `events.jsonl`. Each source digest is saved. [New dataset Step 5](../PAPER2_DATASETS/step5.md#would-testing-5000-features-help) asks for the same comparison where available.
