# Papers ledger questions

**23 December** · Adelaide asked for the ledger first, then every open question, one at a time.
The numbers identify topics in these notes.
Adelaide answered questions 1 to 6.
The main searches have all required choices for the 39 vector tasks.
Adelaide also wants per-series models and vector models on transformed nucleotide sequences.
The choice of QM9 structures comes first.
The hydrogen choice for the hERG blocking MolCLR view comes next.
The next Paper 2 question concerns a comparison on LogD, Caco-2 and hERG Ki.

After the [ledger checks](PAPERS_LEDGER_STATUS.md#work-available-to-the-100-general-jobs), return to each open topic.
Give the prediction task, the calculation affected, the options, the measured differences and a recommendation before asking for a decision.

- Questions 7 and 10 to 16 concern Paper 2 and new prediction tasks.
- Questions 8 and 9 concern the separate cliff classifier sweep.
- Question 17 follows the representative noise results on fold 0.

## QM9 SELFIES conversion

Adelaide wrote “QM9 is my MOST IMPORTANT dataset as it is computed molecular properties (free of noise)”.
The 3 prediction tasks share 14 representations.

**23 December, ARC** · Withdraw both earlier proposals to change the SELFIES limits.
RDKit 2026.09.3 rejected the original and decoded SMILES for `gdb_20631` at molecule index 762.
The saved SMILES has 1 more hydrogen atom than the coordinates.
The earlier check compared each decoded molecule with the saved SMILES alone.

### Which structures should supply the QM9 views?

The [QM9 authors](https://www.nature.com/articles/sdata201422) published the original GDB structures and the coordinates used to calculate the properties.
The [source comparison](tests/experiments/papers/check_qm9_source.py) uses the same 5,000 sampled identifiers before KIRBy checks for duplicates.
All 5,000 identifiers, coordinates and sets of bonds between atoms matched the [original QM9 files](https://doi.org/10.6084/m9.figshare.978904_D12).
All 5,000 values matched for each of the 3 properties.
On the Mac, 1,004 of the 4,995 retained SMILES described extra hydrogen atoms.

Both options use the original GDB bond orders, keep the hydrogen atoms explicit and use the original SELFIES limits.
The numbers below come from local checks with RDKit 2022.09.5 and SELFIES 2.1.1.

| Original GDB structures | Molecules with stereochemistry after reading the SMILES | Matching structures after SELFIES conversion and decoding | Distinct InChIKeys |
|---|---:|---:|---:|
| With stereochemistry from the QM9 coordinates | 3,898 molecules | 5,000 of 5,000 molecules | 4,992 molecules |
| Without stereochemistry | 0 molecules | 5,000 of 5,000 molecules | 4,992 molecules |

Both checks compared canonical isomeric SMILES and InChIKeys before and after conversion.
For the first option, `gdb_39761` needed an equivalent SMILES starting at a different atom for SELFormer.
The existing duplicate rule retains the first occurrence of each InChIKey.
Both options restore `gdb_42130` and identify 4 more duplicates.
The 4 additional duplicates are `gdb_29083`, `gdb_29136`, `gdb_115034` and `gdb_133443`.
Neither option removes a molecule because conversion failed.
ARC results, changes in held-out RMSE and rebuild hours remain unmeasured.
The structure choice remains open.

### Earlier local checks against the saved SMILES

On the local QM9 sample, SELFIES 2.1.1 accepted 4,974 molecules and rejected 21 molecules.
The conversion failed on positively charged carbon in 15 molecules and neutral nitrogen in 6 molecules.

Each line covers the same 21 failures.
The identity check compares canonical isomeric SMILES after decoding with the original molecule.
Both successful alternatives also matched all 21 original InChIKeys.

| Conversion on failed molecules only | Molecules recovered after decoding |
|---|---:|
| Original SMILES with the current limits | 0 of 21 molecules |
| Disable strict encoding and keep the current decoding limits | 0 of 21 molecules |
| Canonical SMILES with the current limits | 6 of 21 molecules |
| Original SMILES with the SELFIES hypervalent settings | 6 of 21 molecules |
| Original SMILES allowing 4 bonds for positively charged carbon and 5 for neutral nitrogen | 21 of 21 molecules |
| Allow 4 bonds for positively charged carbon and use RDKit canonical SMILES for the 6 nitrogen cases | 21 of 21 molecules |

The locally cached SELFormer tokenizer recognized every token for all 4,995 molecules under both successful conversions.
The longest input had 89 tokens against a limit of 512 tokens.
The alternatives gave different tokens for the 6 nitrogen cases only.
Both alternatives left the other 4,974 successful conversions unchanged.

The effect on held-out RMSE and the time to rebuild SELFormer on ARC are unmeasured.
Neither earlier conversion has approval.

## hERG blocking MolCLR inputs

This question affects the [MolCLR view for hERG blocking](tests/experiments/complexity/complexity_helpers.py#L163).
No other current vector task requests MolCLR.
The separate pretraining comparison has its own implementation.

MolCLR assigns hydrogen index 0 and carbon index 5.
KIRBy previously assigned carbon index 0.
The earlier mapping disagreed with MolCLR on all 237,159 atoms across 7,772 local molecules.
The [Papers conversion](src/kirby/representations/molecular.py) now uses atomic number minus one for both options.

MolCLR's [prediction loader](https://github.com/yuyangw/MolCLR/blob/3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab/dataset/dataset_test.py#L124-L159) adds hydrogens.
KIRBy previously left hydrogens implicit.
The two options change the graph for 7,768 of 7,772 local molecules.

| Input to the MolCLR encoder | Additional hydrogen atoms | Total atoms |
|---|---:|---:|
| Explicit hydrogens | 200,149 atoms | 437,308 atoms |
| Implicit hydrogens | 0 atoms | 237,159 atoms |

The changes in held-out AUROC and ARC hours are unmeasured.
Hydrogen handling remains open.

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

## 2. Which labels determine the mean and standard deviation for fine-tuning and training from scratch? Decided on 22 December

Adelaide replied “yes i agree with that” to using only the 3,228 training labels in the LogD example.
For every fold, calculate the mean and standard deviation from the labels used to update the weights.
Use the same values for fine-tuning and training from scratch at both learning rates.

The local LogD fold 0 labels, scaffolds and split matched the saved search inputs.
Both calculations exclude the 1,006 outer test labels.
Of the other 4,022 samples, 3,228 update the weights and 794 determine when training stops.

| Labels used | Mean in LogD units | Standard deviation in LogD units |
|---|---:|---:|
| Earlier calculation with all 4,022 outer training labels | 2.10895 | 1.17086 |
| Approved calculation with the 3,228 labels used to update the weights | 2.10235 | 1.17371 |

The [training code](tests/experiments/papers/pretraining.py) uses the same mean and standard deviation for validation and for converting predictions back to LogD units.
The effect on held-out RMSE is unmeasured.
This choice leaves the pretraining features and descriptor targets unchanged.

## Choices for the main searches

The [local plan](PAPERS_LEDGER_STATUS.md#first-searches-by-prediction-task) has 195 standard pruned folds across 39 prediction tasks.
Each fold tests 8 feature budgets for each model.
The 195 folds include 30 folds on the 6 existing nucleotide vector tasks.
The server still needs the updated plan and search check.
Questions 1, 2 and 7 have no effect on the main searches.

### 3. Graph kernel · 10 tasks · 50 folds · Decided on 22 December

Adelaide chose C. Use training molecules in each outer and inner split to select features.
Keep features present in at least 5% of the training molecules.

The [filter](src/kirby/representations/molecular.py) removes features absent from more than 95% of molecules.
Which molecules determine the feature list?

- All molecules give 1 list per task, including test molecules.
- Outer training molecules give 5 lists per task. Each inner validation fold contributes to the outer list.
- Each training split gives 5 outer lists and 25 inner lists per task. The corresponding held-out molecules never contribute.

On hERG Ki and Caco-2, the list changed on all 10 outer folds and all 50 inner folds.
The score and time differences are unmeasured.

### 4. ESM-2 · 6 tasks · 30 folds · Decided on 22 December

Adelaide chose C. Use training sequences in each outer and inner split to select the 20 positions.

Which sequences should determine the 20 most variable positions for each heavy or light sequence?
The [current view](src/kirby/representations/antibody.py) uses all sequences.
The [earlier survey](tests/antibody_baseline_survey.py) uses training sequences.
Choosing once per outer fold still includes inner validation sequences.
Choosing again for each inner fold excludes the inner validation sequences.
Score and time differences are unmeasured.

### 5. Reaction features · 2 tasks · 10 folds · Decided on 22 December

Adelaide wrote “yes it should only use the training”.
In each outer and inner split, use only the training reactions to choose the [yes/no features for chemicals](src/kirby/representations/reaction.py).
Keep every test reaction.
A chemical found only in the test set has no feature of its own.
All other features for the same role are zero for an unseen chemical.
Score and time differences are unmeasured.

### 6. Promoter TATA · 1 task · 5 folds · Decided on 22 December

Adelaide wrote “If so, DNN  not SVm” for the vector task.
The vector version of TATA uses LightGBM and DNN.
The [December SVM exclusion](tests/experiments/dataset_policy.py) still applies to all nucleotide tasks.
Adelaide confirmed both vector and per-series input for nucleotides.
Keep the 6 existing vector tasks.
Test sequences directly and as vectors after the per-series transformations.
The new comparisons need separate searches and caches.
The number of sequences and the first tasks to try remain open.
No model for a new sequence task follows from the vector choice.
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
