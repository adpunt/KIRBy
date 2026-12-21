# Papers ledger questions

## 1. How should the worker average validation loss? Decided on 21 December

Adelaide wrote “sure average over every prediction being scored”.

The [worker](tests/experiments/papers/pretraining.py) adds the losses and divides by the number of predictions scored.
Each activity label counts once.
Each descriptor or functional group counts once per molecule.
For hidden features, only hidden values count.
This calculation controls the learning rate schedule and the choice of weights during pretraining, fine-tuning and training from scratch.

In the [calculation check](tests/test_pretraining_train_network.py), 256 samples have squared error 1 and the last sample has squared error 9.
The previous mean of the 2 batch losses gave 5.0000 MSE.
The mean across all 257 predictions gives 1.0311 MSE.
The effect on held-out RMSE is unmeasured.

## 2. Which labels determine the mean and standard deviation for fine-tuning and training from scratch?

The local LogD fold 0 labels, scaffolds and split matched the saved search inputs.
The worker keeps 1,006 outer test labels separate in both options.
Of the other 4,022 samples, 3,228 update the weights and 794 determine when training stops.

| Labels used | Mean in LogD units | Standard deviation in LogD units |
|---|---:|---:|
| All 4,022 outer training labels, as implemented | 2.10895 | 1.17086 |
| Only the 3,228 labels used to update the weights | 2.10235 | 1.17371 |

The second option uses the same mean and standard deviation for validation and for converting predictions back to LogD units.
The effect on held-out RMSE is unmeasured.
This choice leaves the pretraining features and descriptor targets unchanged.

## Which choices hold up the main searches?

The [local plan](PAPERS_LEDGER_STATUS.md#first-searches-by-prediction-task) has 195 standard pruned folds across 39 prediction tasks.
Each fold tests 8 feature budgets for each model.
After server checks and verified view builds, 100 folds on 20 tasks need no further choices.
Questions 3 to 6 affect the remaining 95 folds.
Questions 1, 2 and 7 have no effect on the main searches.

### 3. Graph kernel · 10 tasks · 50 folds

The [filter](src/kirby/representations/molecular.py) removes features absent from more than 95% of molecules.
Which molecules determine the feature list?

- All molecules give 1 list per task, including test molecules.
- Outer training molecules give 5 lists per task. Each inner validation fold contributes to the outer list.
- Each training split gives 5 outer lists and 25 inner lists per task. The corresponding held-out molecules never contribute.

On hERG Ki and Caco-2, the list changed on all 10 outer folds and all 50 inner folds.
The score and time differences are unmeasured.

### 4. ESM-2 · 6 tasks · 30 folds

Which sequences should determine the 20 most variable positions for each heavy or light sequence?
The [current view](src/kirby/representations/antibody.py) uses all sequences.
The [earlier survey](tests/antibody_baseline_survey.py) uses training sequences.
Choosing once per outer fold still includes inner validation sequences.
Choosing again for each inner fold excludes the inner validation sequences.
Score and time differences are unmeasured.

### 5. Reaction indicators · 2 tasks · 10 folds

Should the [category list](src/kirby/datasets/reaction_yields.py) come from a fixed experimental design or the training reactions in each fold?
The worker currently reads all reactions.
Training-only categories omit 4 to 5 test-only additives per Buchwald–Hartwig fold and 8 to 10 per Doyle plates fold.
An unseen additive would have zeroes across the additive features.
Score and time differences are unmeasured.

### 6. Promoter TATA · 1 task · 5 folds

Which model joins LightGBM after the [December SVM exclusion](tests/experiments/dataset_policy.py)?
The [October search](scratchpad/precompute_cuts/DECISIONS.md#L69) gave LightGBM 0.7173 MCC and DNN 0.6995 MCC.
Random forest MCC is unmeasured in the October comparison.

## 7. Paper 2 comparison for molecules with identical feature values

This comparison follows the main searches.
The comparison counts how often different molecules still have identical feature values after adding 2 views.
The choice affects only this comparison.

The [outline](PAPER_2_OUTLINE.md#L304) keeps every original feature.
Which features from the 2 partner views should be added?

LogD starts with 2,048 topological torsion features.
Each line shows one pair of partners and the resulting width.

| Added views | All partner features | Only partner features selected by the hybrid |
|---|---:|---|
| ECFP4 and Mordred | 5,709 features | Depends on fold and model |
| ECFP4 and MHG-GNN | 5,120 features | Depends on fold and model |

The complete pair measures what both views can distinguish.
The selected features measure which distinctions survive the hybrid search.
Both comparisons record held-out RMSE and the count of molecules still sharing identical feature values.
Both RMSE values are unmeasured.
The same choice applies to [Caco-2 and hERG Ki](tests/experiments/papers/remedy_results.py).

## MoleculeACE pair classifier

### 8. Which activity values determine a pair label?

The cutoff remains a gap of at least 2.000 log units.
In [559,447 checked pairs](PAPERS_LEDGER_STATUS.md#classifier-checks-on-21-december), the view builder disagreed with the recorded CSV decimals on 15 pairs at the cutoff.
The earlier classifier differed on 130 pairs.
Comparing the recorded decimals directly gives 0 disagreements.
Classifier score differences are unmeasured.

### 9. Does the SVM limit apply to the separate classifier sweep?

Keeping the 10,000-example limit prevents 6,093 of 115,010 requested fits.
Allowing the same SVM above the limit for the sweep alone leaves 0 fits blocked by the limit.
The extra hours are unmeasured.
The separate matched-pair kernel still needs up to 699.44 GiB for one training matrix.

## Questions 10 to 17

[Later choices and results still needed](PAPERS_LEDGER_STATUS.md#questions-waiting-for-adelaide)
