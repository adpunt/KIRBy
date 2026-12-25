# Papers ledger questions

[Tonight’s shared list](PAPERS_TONIGHT.md) · [Current questions, ARC status and handoff](PAPERS_LEDGER_BLOCKERS.md)

**24 December** · Adelaide asked for the ledger first, then every open question, one at a time.
The numbers identify topics in these notes.
Adelaide answered questions 1 to 6.
The 39 vector tasks have their models.
The 3 QM9 prediction tasks use the same scaffold groups.
Adelaide also wants per-series models and vector models on transformed nucleotide sequences.
Adelaide chose QM9 structures with stereochemistry.
Adelaide approved explicit hydrogens for the hERG blocking MolCLR view.
On 24 December Adelaide chose the **main pruned search** for augmentation in Papers 2 and 3.
[Question 22](#22-can-augmentation-change-which-hybrid-wins) records all three answers. Original, capped and uncapped compete wherever extra views exist.
Question 7 concerns why two views might help on LogD, Caco-2 and hERG Ki.
Question 16 concerns augmentation features. Neither changes the main searches.

After the [ledger checks](PAPERS_LEDGER_CHECKS.md), return to each open topic.
Give the prediction task, the calculation affected, the options, the measured differences and a recommendation before asking for a decision.

- Questions 7 and 10 to 16 concern Paper 2 and new prediction tasks.
- Questions 8 and 9 concern the separate cliff classifier sweep.
- Question 17 follows the representative noise results on fold 0.
- Question 18 is closed. Questions 19 to 21 concern Paper 2 only.

## Which samples stop the prediction network from training?

**Open on 25 December.** When a neural network makes the final predictions, should it use the same rule for keeping related samples together as it used during search?

**Where it matters.** The search helps choose a hybrid using the training data. The paper then trains a fresh prediction model to compare that hybrid with individual views. If a molecule has a close relative in training, its error can improve even while the error on unfamiliar scaffolds gets worse. The two ways of checking progress can therefore pick different versions of the network. We have not measured that difference on QM9.

**Take the first QM9 fold.** We set aside 999 molecules for the final test. That leaves 3,993 molecules for training. During training the network updates its weights on some molecules and measures its error on the others. That error helps it adjust its learning rate and choose which set of weights to keep.

- In the current final fit, 3,194 molecules update the weights. Of the 799 used to decide when to stop, 608 share their core structure, or scaffold, with a molecule used to update the weights.
- Keeping scaffolds together gives 2,923 molecules to update the weights and 1,070 to decide when to stop. No scaffold appears on both sides. This asks the network to predict properties for unfamiliar scaffolds, as it must in the final test.

[Compare the five QM9 folds in a browser](PAPERS_LEDGER_REVIEW/qm9_training.html). The random split sets aside about a fifth of the molecules. The grouped split sets aside about a fifth of the scaffolds. Some scaffolds cover many more molecules than others. Grouping gives the network 271 fewer molecules to learn from on the first fold and more on each of the other four. Across the five folds, molecules contribute to weight updates 134 more times in total.

The [prediction network](src/kirby/models/dnn.py) currently uses all the outer training labels to scale the property and set the prediction limits in both cases. Neither choice gives it any final test labels. [The LogD decision](#2-which-labels-determine-the-mean-and-standard-deviation-for-fine-tuning-and-training-from-scratch-decided-on-22-december) already restricts the calculation of the mean and standard deviation for the separate pretraining comparison. That decision stands.

The [thesis](thesis.tex) describes two different jobs for a neural network. The first scores views so the hybrid can allocate features. Its early stopping split is random. The second predicts the property. The [search](src/kirby/find_best_hybrid.py) gives that prediction model the training groups. The current Paper 2 [single-view](tests/experiments/complexity/c01_rep_characterization.py) and [hybrid](tests/experiments/complexity/c02_complexity_grid.py) prediction fits omit those groups. [Some Paper 3 fits](PAPERS_LEDGER_REVIEW/paper3.md#which-samples-stop-a-neural-network-from-training) do too.

**Measured on the 4,992 corrected QM9 molecules.** The [local check](tests/test_papers_qm9_training_split.py) read the real splits and stopped before building a network. Zero of 4,992 outer test molecules shared a scaffold with training. This stays true with either choice below.

| Early stopping within training | Stopping examples that share a scaffold with a fitting example |
|---|---:|
| Random split in the current final fits | 3,000 of 3,995 |
| Keep scaffolds together, as for prediction during search | 0 of 3,861 |

These counts sum appearances over the five training folds. One molecule can appear more than once. Group sizes change the number used to decide when to stop. The effect on RMSE and time is unmeasured.

I recommend keeping groups together for the prediction fits, with the existing exception for the two Adams scans. The choice leaves the main searches and the separate network that ranks views unchanged. The DNN appears as a downstream model on 26 of 39 Paper 2 tasks and 20 of 30 Paper 3 tasks. Check which fits used the DNN before identifying any results to repeat.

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
Held-out RMSE and rebuild hours remain unmeasured.
**23 December, Adelaide** · “sure keep stereochemistry”
Use the original GDB bond orders and assign stereochemistry from the published QM9 coordinates.
The same ordered structures supply all 14 views and the pretraining exclusion keys.

All 21 previously failed records now convert.
The existing first-occurrence rule keeps 20 of those records.
The other record, `gdb_29136`, shares a full InChIKey with `gdb_29089`.
The HOMO–LUMO gaps differ by 0.324 eV.
Of the 8 repeated keys, 7 pairs have different canonical isomeric SMILES.
The [Paper 2 outline](PAPER_2_OUTLINE.md#L292) identifies repeats by the full InChIKey.
No rule for repeats changed.

**24 December, ARC** · RDKit 2026.09.3 and SELFIES 2.1.1 verified all 5,000 conversions with stereochemistry.
The ARC preview confirmed 4,992 distinct molecules, 8 repeated keys and 20 previously failed records retained.
ARC then accepted the retry for all 3 prediction tasks. All 3 builds were pending at the next check.
One job can build the shared views. Each task checks the saved views before starting its searches.

### How Garrett Morris and coauthors handled stereochemistry

Adelaide asked for the papers and the associated code on 23 December.
The papers address different uses of molecular structure.

| Paper | What the code does |
|---|---|
| [Punt et al., NoiseInject manuscript, QM9](https://github.com/adpunt/qsar_qm_models/blob/43d69c5847a9e3f9d7f263f7f34f9002971f3eaf/noise_inject.tex#L206-L217) | The [QM9 code](https://github.com/adpunt/qsar_qm_models/blob/43d69c5847a9e3f9d7f263f7f34f9002971f3eaf/scripts/process_and_train.py#L1302-L1380) removes stereochemistry for PDV, ChemBERTa, MHG-GNN, Avalon and ECFP4. [Sort & Slice](https://github.com/adpunt/qsar_qm_models/blob/43d69c5847a9e3f9d7f263f7f34f9002971f3eaf/scripts/process_and_train.py#L1209-L1220) turns chirality off. [Scaffold assignment](https://github.com/adpunt/qsar_qm_models/blob/43d69c5847a9e3f9d7f263f7f34f9002971f3eaf/scripts/process_and_train.py#L665-L697) ignores chirality. The code keeps repeated molecules together. |
| [Raja et al., quantum chemistry pretraining](https://openreview.net/pdf?id=ffSLXl666Q#page=3) | The study uses QM9 coordinates. The [later public training code](https://github.com/arunraja-hub/quadmetformer/blob/b5789c52a2701009005b98930fae24f8c136142f/pretraining/pretrain.py#L209-L245) loads QMugs. The QM9 SMILES conversion remains unverified. |
| [Deng and Morris, MolReps](https://arxiv.org/abs/2611.20848) | On ChEBI-20-MM the [SELFIES conversion](https://github.com/kdeng03/MolReps/blob/ac3d30f0adfea8cdb87a4f19df988c9f2237d0a8/src/dataset/mol_reps.py#L15-L28) keeps assigned stereochemistry. The [evaluation](https://github.com/kdeng03/MolReps/blob/ac3d30f0adfea8cdb87a4f19df988c9f2237d0a8/src/utils.py#L139-L150) compares full InChIKeys. |
| [Raja et al., MolRepBench](https://aclanthology.org/2026.emnlp-main.2621.pdf#page=4) | On ChEBI-20 the [SMILES comparison](https://github.com/arunraja-hub/molrepbench/blob/666cfb732e0b1cd226a6f9efe7ebd2d010100916/scripts/utils/representations.py#L121-L151) uses canonical ordering with stereochemistry on and off. |
| [Money-Kyrle et al., ECFP pretraining](https://arxiv.org/html/2605.10722v2) | Missing chirality made some enantiomers appear identical in QMugs. The [loader](https://github.com/oxpig/topological-pretraining/blob/1f6694f694dac60a39f8bc0392d3dd6663ca5dd5/topological_pretraining/data/datasets/qmugs.py#L77-L102) retrieves SMILES from ChEMBL 27 before checking duplicate SMILES. [Tautomer handling](https://github.com/oxpig/topological-pretraining/blob/1f6694f694dac60a39f8bc0392d3dd6663ca5dd5/topological_pretraining/data/mol.py#L916-L934) preserves tetrahedral chirality. |
| [Dablander et al., activity cliffs](https://doi.org/10.1186/s13321-023-00708-w) and [Sort & Slice](https://doi.org/10.1186/s13321-024-00932-y) | The [saved D2 fingerprint settings](https://github.com/MarkusFerdinandDablander/QSAR-activity-cliff-experiments/blob/3081a1a40e3f5105a60b6d8b41f1ce69f8a0f453/results/chembl_dopamine_d2/ecfp_rf/experimental_settings.txt#L15) and [Sort & Slice experiments](https://github.com/oxpig/ECFP-Sort-and-Slice/blob/ec080049710e3d3d8a6d74cc066081d9ec629d7e/substructure_pooling_experiments.ipynb) include chirality. |
| [Buttenschoen et al., PoseBusters](https://doi.org/10.1039/D3SC04185A) | The [docking identity check](https://github.com/maabuu/posebusters/blob/5fa994f92ffe50a2bcdd2b9665057c8b70576834/posebusters/tools/inchi.py#L34-L63) checks valence and assigns stereochemistry from 3D coordinates before calculating InChI. |

### Local QM9 checks prompted by the papers

On the 21 failed molecules, canonical SMILES from the saved inputs still failed SELFIES for 15 molecules with either stereochemistry setting.
Molecule index 762 still had 6 hydrogen atoms either way.
The original GDB bonds and QM9 coordinates gave 5 hydrogen atoms at index 762.
Both stereochemistry settings then passed all 21 conversions and identity checks.

The [KIRBy scaffold code](tests/find_best_hybrid_molecular.py#L58-L85) retains stereochemistry in the scaffold SMILES when present.
The comparison below kept the same 4,992 corrected molecules, with stereochemistry, and varied only the scaffold SMILES.
The 531 molecules without rings stayed together under the current KIRBy rule in both checks.
NoiseInject gives each distinct acyclic structure a separate group.
The comparison used RDKit 2022.09.5 and scikit-learn 1.6.1 with the [5 outer regression folds](src/kirby/find_best_hybrid.py#L12694) and seed 42.

| Stereochemistry in the scaffold grouping | Groups | Test molecules with the same scaffold in training after ignoring stereochemistry |
|---|---:|---:|
| Retained | 2,061 groups | 1,060 of 4,992 molecules |
| Ignored | 1,629 groups | 0 of 4,992 molecules |

Each molecule counts once on the fold where the molecule was held out.
The overlap counts stereochemical variants of a scaffold.
Each full InChIKey occurred once after deduplication.
No prediction model was fitted. The effect on held-out RMSE is unmeasured.
**23 December, Adelaide** · “Keep each scaffold together. 0 of 4,992 test molecules shared a scaffold with training molecules.”
All stereochemical versions of a QM9 scaffold stay together in the same fold.
All 14 molecular views and the full InChIKeys keep stereochemistry.
The [local check](tests/test_papers_qm9_source.py) compared all 5 outer folds across all 3 properties.
All 3 prediction tasks had identical test molecules on each fold.
Each property still has a separate search.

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
Garrett Morris and coauthors' [QuADMET-Former](https://github.com/arunraja-hub/quadmetformer#citation) includes [TDC hERG and hERG_Karim](https://github.com/arunraja-hub/quadmetformer/blob/b5789c52a2701009005b98930fae24f8c136142f/finetuning/preprocessing_tdc_dataset.py#L196-L206).
The [authors' code](https://github.com/arunraja-hub/quadmetformer/blob/b5789c52a2701009005b98930fae24f8c136142f/finetuning/preprocessing_tdc_dataset.py#L345-L375) adds hydrogen atoms before building each graph.
QuADMET-Former uses a different model and different hERG data from KIRBy.
MolCLR's [pretraining code](https://github.com/yuyangw/MolCLR/blob/3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab/dataset/dataset.py#L60-L66) leaves hydrogens implicit in one implementation.
The [mixed pretraining implementation](https://github.com/yuyangw/MolCLR/blob/3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab/dataset/dataset_mix.py#L86-L90) adds hydrogens.
KIRBy previously left hydrogens implicit.
The two options change the graph for 7,768 of 7,772 local molecules.

| Input to the MolCLR encoder | Additional hydrogen atoms | Total atoms |
|---|---:|---:|
| Explicit hydrogens | 200,149 atoms | 437,308 atoms |
| Implicit hydrogens | 0 atoms | 237,159 atoms |

The changes in held-out AUROC and ARC hours are unmeasured.

**24 December, Adelaide** · “Sure that sounds good” in response to including hydrogen atoms in MolCLR for hERG blocking only.
The [view build](tests/experiments/papers/representation_cache.py) now follows MolCLR's prediction code.
The choice leaves the hERG Ki and IC50 tasks unchanged.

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

On 24 December Adelaide wrote about the hybrid, “it picks what it picks”, and asked “What happened to using augmented features?”
These concern separate comparisons. No choice of added features was recorded.

- The [count for each single view](PAPER_2_OUTLINE.md#L287) records how many distinct molecules it gives identical feature values. The view stays unchanged.
- The main hybrid search selects features on each fold's training samples.
- This [separate comparison](PAPER_2_OUTLINE.md#L304) asks whether telling more molecules apart also lowers held-out RMSE. It keeps every feature of the original view.

In the [earlier hERG Ki comparison](thesis.tex#L2704), 105 molecules shared feature vectors with the graph kernel alone.
With ECFP4 and PDV, 56 still shared vectors. With ECFP4 and MHG-GNN, none did.
Mean held-out SVM RMSE over 5 folds was 0.611, 0.575 and 0.571 pKi respectively.
For the DNN the corresponding errors were 0.624, 0.580 and 0.581 pKi.
The DNN gave almost the same error with 56 molecules still sharing vectors as with none sharing vectors.
The earlier hybrids retained between 72 and 252 of the original 276 graph-kernel features.
The earlier hybrid could drop original features. Those scores cannot answer the question with every original feature kept.

The 2 possibilities below refer only to that last comparison.
Neither specifies which augmentation features to use.

On hERG Ki and Caco-2, each fold keeps the graph-kernel features determined by its training molecules.
The 276 features from the older hERG Ki file were determined across all molecules.
The earlier example of 3,348 total features therefore does not give the total for each fold.
LogD starts with 2,048 topological torsion features.
Each line counts only features added to the original view, using the dimensions reported on ARC.

| Prediction task | Added views | All partner features | Only partner features selected by the hybrid |
|---|---|---:|---|
| hERG Ki | ECFP4 and PDV | 2,248 features | Depends on fold and model |
| hERG Ki | ECFP4 and MHG-GNN | 3,072 features | Depends on fold and model |
| Caco-2 | ECFP4 and SMI-TED | 2,816 features | Depends on fold and model |
| Caco-2 | ECFP4 and MHG-GNN | 3,072 features | Depends on fold and model |
| LogD | ECFP4 and Mordred | 3,661 features | Depends on fold and model |
| LogD | ECFP4 and MHG-GNN | 3,072 features | Depends on fold and model |

The complete pair measures what both views can distinguish.
The selected features measure which distinctions survive the hybrid search.
The comparison calls for held-out RMSE and a count of molecules still sharing identical feature values across the dataset.
Held-out RMSE and ARC time are unmeasured for both choices.
The [ledger](tests/experiments/papers/remedy_results.py) now reads the choice for each prediction task from `paper2.partner_features`.
With `all` it adds every feature in the named pair. With `selected` it adds only the features the hybrid took from those two views. If the hybrid chose none, the original score and count stay the same.
It records the ordinary hybrid separately. Neither option changes the main search or the separate augmentation comparison.
The choice remains open. The [local checks](PAPERS_LEDGER_CHECKS.md) used artificial inputs.

### Where augmentation fits

The [Paper 2 augmentation experiment](PAPER_2_OUTLINE.md#L167) compares one strong view and a hybrid, each with and without augmentation features.
The [ledger](tests/experiments/papers/paper2.py) requests only the single view and the two pairs of views in question 7.
The older script also has separate comparisons with augmentation features.

An earlier hERG Ki check used LightGBM on 2 folds.
The local file `tests/results/comparisons/opig_shared_vectors_remedy.json` records 25 graph-kernel features with and without 5 MACCS augmentation features.
Of 1,412 molecules, 253 and 233 shared feature vectors on folds 0 and 1 respectively.
With augmentation, the counts were 224 and 199. Mean held-out RMSE fell from 0.708 to 0.702 pKi.
The full graph kernel alone gave 0.641 pKi. This check did not test adding MACCS to the full view.

The earlier experiment used fixed hybrid settings and skipped the augmented hybrid when the general search excluded augmentation.
The [Paper 2 comparison](AUGMENTATION.md#paper-2-augmentation-comparison) now reads its own settings, including the named single view and the choice of hybrid.
Question 16 remains open. No comparison with the winning hybrid from the current searches has been verified on ARC.

### 15. Do smaller hybrids still need regularization?

**What this changes.** C16 tests whether the model still needs help avoiding overfitting when it gets fewer features. Only the Paper 2 comparison waits for these choices. The main searches and Paper 3 continue independently.

On each outer fold we take the two highest scoring distinct hybrids at each budget, where available. We also use the two strongest single views at their full width. Each selection uses training samples only. We then change one model setting and measure the change in test score. The selected features stay fixed, including the augmentation features.

**What we can learn from October.** These are five-fold mean test scores for the first hybrid. The limits below are the smallest and largest means across model settings. The single view was chosen on training samples in each fold.

| Task, model and metric | 250 features | 2,000 features | Best single view |
|---|---|---|---|
| hERG Ki, SVM, lower RMSE is better | 0.554 to 0.842 | 0.548 to 0.866 | 0.576 to 0.870 |
| Ginkgo titer, random forest, higher Spearman is better | 0.286 to 0.299 | 0.253 to 0.308 | 0.170 to 0.250 |

At 250 features on hERG Ki, C of 0.01 gave 0.842 RMSE and C of 10 gave 0.554. At 250 on Ginkgo titer, forest depths of 3 and 10 gave Spearman correlations of 0.286 and 0.299. The effect of regularization can depend on the model and budget.

Source files checked on 24 December in `/Volumes/seagate/kirby_results_2026-10-10b/complexity/c16_feature_selection_as_regularization` were `herg_ki.json` and `ginkgo_titer.json`. These examples give no test scores for the four choices below.

**Open settings.** The numbers in the second column come from [the earlier experiment code](tests/experiments/complexity/c16_feature_selection_as_regularization.py). They are proposals. The live ledger requires the values in `paper2.c16_sweeps`. No values have been entered by the ledger chat.

| What changes | Earlier proposal | Current prediction tasks | At most this many final fits per value |
|---|---|---:|---:|
| DNN dropout, the fraction of units switched off during training | 0%, 20%, 50%, 70% | 26 | 2,340 |
| LightGBM maximum tree depth | 3, 5, 10, unlimited | 20 | 1,800 |
| XGBoost maximum tree depth | 2, 4, 6, 10 | 8 | 720 |
| Gaussian process length scale, how close two samples need to be for similar predictions | Fit it, or fix it at 0.1, 0.3, 1, 3 or 10 times the square root of the feature count | 3 | 270 |

Each task can contribute up to 90 fits per value. Five folds each have up to 16 hybrids across eight budgets and two single views. A task can use several models. These counts exclude selection, retries and search time. ARC time and changes in test score remain unmeasured.

**First question for discussion.** Which dropout values should C16 compare? I recommend starting the discussion with the four proposed values. They include no dropout and the 20% used by the search, plus two stronger settings. The other three choices remain separate.

**Verification.** All 48 proposed model, setting and task type combinations constructed locally, including the existing SVM and forest settings. This was a construction check. Tiny examples checked fixed selections, distinct feature counts for capped and uncapped, recovery after interruption and rejection of missing fits. No ARC C16 result was supplied.

### 16. Which comparisons belong in the separate Paper 2 augmentation experiment?

**When can a view offer more features to a fixed hybrid?** A hybrid can already include features from several views. One option excludes every view that already contributed. The other lets each view offer its best unused features. Remove selected features before taking the requested number. I recommend the second option. The first can leave no candidates when every view contributed.

The [Paper 2 chat](codex://threads/01a2aeb6-1bca-7171-a3eb-ecd13c08dc2c) found ten views and nine offered features per other view in an October Ginkgo colloidal comparison. That gives 81 candidates for one starting view. For illustration, a hybrid using all ten views could receive zero candidates under the first rule or up to 90 under the second. The effect on Spearman correlation and time is unmeasured. The example sets no budget for December.

This affects top features on their own and together with engineered features. Preserve earlier comparisons with identical inputs. Check the chosen feature indices before reuse and allow the two missing fits to start separately. A capped fit can still displace earlier features when space runs out. Record those replacements.

**Open.** [C21](AUGMENTATION.md#paper-2-augmentation-comparison) measures the change in prediction when the starting view stays the same. The hybrid also stays the same. Question 22 already settled how a hybrid wins the main search.

There are 31 tasks with engineered features and eight antibody tasks without any. For example, anti-coronavirus binding has ten ordinary views. Start with one view, compare its prediction score with the score after adding selected features from the other nine, and compare that with adding equally many random features. The original hybrid provides another reference. There are no engineered features to add to the hybrid for this task.

The eight tasks can support that comparison if Adelaide chooses it. The code requires the explicit choice `other_views`. The effect on held-out scores and computation time is unmeasured. The other C21 choices, including the starting views and how many features each view offers, remain open. These settings leave both main searches unchanged.

### 22. Can augmentation change which hybrid wins?

**Yes.** On 24 December Adelaide answered “yes” to “Should a hybrid with augmentation be allowed to win the main search for Papers 2 and 3?”
**Where it runs is also settled.** Adelaide wrote “Yes, I recommend letting augmentation compete during the main pruned search - then this needs to be fixed asap”.
Include augmented candidates before pruning and before choosing a budget. This applies to the main search used by both papers.
Do not restrict augmentation to the original winner or to the candidates that survived an earlier search without augmentation.
The table below records the alternatives considered. Adelaide chose the first.

The last ARC report covers searches without augmentation. Preserve those results. They alone cannot establish the winner of the expanded search.
**Methods settled.** Adelaide wrote on 24 December “And yes it seems like I need both uncapped and capped.” Add both to the 31 tasks with extra views. This adds 310 searches, retaining all 195 original searches. No change to the separate pretraining searches was requested.

**Where would the search run?** One ARC job takes a prediction task and an outer fold from the ledger.
The job ranks candidate hybrids using the training samples. The outer test samples stay out of that choice.
Only the selected hybrid goes forward to the comparisons that use that winner.

| Where to compare augmented hybrids | Can augmentation change the budget and settings? | What needs checking |
|---|---|---|
| Inside the main pruned search | Yes, including which settings survive pruning. | The pruning decisions can change. Earlier unaugmented results cover only the candidates already evaluated. |
| In a separate search using the settings from the main pruned searches | Yes, within the settings carried forward. | A setting discarded before adding augmentation could have won. The difference in held-out score and elapsed time is unmeasured. |
| Add features only to the original winning hybrid | No. | This is a separate Paper 2 experiment. It cannot answer which augmented candidate would win a search. |

The [three-way comparison](AUGMENTATION.md#how-much-time-did-the-searches-take) covers the same 20,542 settings under each condition.
The recorded time was 11.00 hours without augmentation, 107.46 hours capped and 100.86 hours uncapped.
The sum is 219.33 hours. This does not measure the cost of either December search plan.
The [Ginkgo scores](AUGMENTATION.md#ginkgo-results-and-the-cost-of-augmentation) distinguish the models used in October from kNN.

[Earlier search results](AUGMENTATION.md#12-should-augmentation-change-the-main-searches) cover 77 comparisons on 24 of the 39 current prediction tasks.
The counts refer to earlier search scores. The difference in held-out scores is unmeasured.

| Where augmentation enters | Earlier comparisons improving on the unaugmented winner | Effect on the December run |
|---|---:|---|
| After choosing the hybrid | 15 of 77 | A separate experiment can use the current winners. |
| While choosing the hybrid | 50 of 77 | Each affected fold needs augmented candidates evaluated separately. The existing searches supply unaugmented results. |

The [size of the change](AUGMENTATION.md#how-large-were-the-changes) matters.
With the earlier 1% and 3% margins, 1 of 77 comparisons improved beyond the margin after selection and 11 of 77 during selection.
The median relative improvements across the 77 comparisons were −0.51% and +0.12% respectively.

Question 22 affects the choice of hybrid for both papers. Question 16 concerns adding features to an existing hybrid and a strong single view in Paper 2.
Question 7 concerns whether two specific views distinguish molecules with identical feature values.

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

## Additional Paper 2 requirements

### 10. Adams sequence positions

The [scaffold comparison](PAPERS_LEDGER_STATUS.md#paper-2-comparisons-on-21-december) asks whether a view of what changed from the reference antibody helps the hybrid.
For the positional view, each position contributes five features. The binding and expression files from Adams both contain 229 positions.
The two Koenig files have 228. These counts apply only to this comparison.

| Input | Positions | Features | What the current files support |
|---|---:|---:|---|
| Full Adams sequences | 229 | 1,145 | Every observed position is retained |
| Length in the outline | 228 | 1,140 | Needs a matching reference or an explanation of which position to exclude |

I recommend keeping every observed position and recording the difference from Koenig. The effect on held-out scores is unmeasured.
The decision is open. The ledger requires `paper2.adams_positions` to agree with the files before either Adams comparison starts.
It also checks the ordered sequences, the reference and all retained positions on reuse. No position is removed automatically.

### 18. Prediction intervals on Factor Xa and Mpro

**Closed on 24 December.** Adelaide declined the extra comparison that switches models.
The [Paper 2 outline](PAPER_2_OUTLINE.md#L488) asks whether the same model can give a narrower 90% prediction interval when it uses the hybrid instead of its best single view.
For each model, [C08](tests/experiments/complexity/c08_calibration.py) uses the feature budget chosen on the training samples.
It records interval width as a fraction of the held-out label range, and how often the interval contains the true value.
The target is 90%. Check the observed coverage, especially for the antibody binding scans.

Factor Xa and Mpro each keep their three models and five folds. For example, the Factor Xa DNN uses the features selected for the DNN.
The older experiment also gave those features at a larger budget to other models. Paper 2 omits that comparison for every task.
The existing checks at different budgets keep the same model. No main search or Paper 3 result changes.

### 19. Training weights for multiclass HER2

[C19](tests/experiments/complexity/c19_importance_weighted_training.py) compares five ways of training a model.
Two use a weight for each training sample based on agreement with its ten nearest neighbours.
The HER2 class numbers have no numerical order. Imagine a sample from class B whose ten nearest training samples include five A and five C.
When A, B and C are numbered 0, 1 and 2, the old calculation gives B a weight of 1 because the neighbour average is 1.
Renumbering A, B and C as 1, 0 and 2 changes that weight to 0.25. The samples are identical.

I recommend counting how many of the ten neighbours have the same label, keeping the existing minimum weight of 0.1.
In the example, none agree, so the weight is 0.1 under either numbering. Seven matches would give a weight of 0.7.
This agrees with the binary rule and leaves all five training comparisons available for multiclass HER2.
The effect on held-out scores is unmeasured.

The rule and minimum are open. The ledger requires both explicitly in `paper2.c19_multiclass` for this task.
A test used `same_label_fraction` with a minimum of 0.1. Neither value was written to the run.

### 20. Feature selection limits

**Could a simpler way of choosing features do as well as a hybrid?** In [C17](PAPERS_LEDGER_STATUS.md#c17-feature-selection), mRMR joins all the views. It favours features that help predict the label and add information beyond those already chosen. Only this Paper 2 experiment on the 39 vector tasks waits for these limits. The main searches and Paper 3 can continue.

**What the thesis found.** Each comparison uses one prediction task, one downstream model and one budget. Higher mean test Spearman correlation across five outer folds wins.

| Prediction task | mRMR scored higher | Hybrid scored higher |
|---|---:|---:|
| AbAgym Ang2 | 6 | 0 |
| Binding free energy | 0 | 2 |
| Ginkgo AC-SINS | 1 | 3 |
| Nanobody thermostability | 2 | 2 |

At 50 features on Ang2, SVM scored 0.603 with mRMR and 0.450 with the hybrid. At 100 features on binding free energy, DNN scored 0.043 with mRMR and 0.329 with the hybrid. These 16 comparisons share data, so nine wins for mRMR do not establish a general advantage.

The [thesis appendix](thesis_rework/stage1_takeaways_bullets/additional_files_body.tex#L2050) identifies the saved results. On 24 December I checked the five test scores behind each mean in the four original files. The thesis limit was 200 features. QM9 started at 500, so the thesis had no mRMR comparison for QM9. The new grid starts at ten features for molecules too.

**First choice. At which budgets should we compare mRMR with the hybrid?** The other methods keep their budgets. With 2,000 candidates and enough features, the [calculation](tests/experiments/complexity/c17_information_theoretic_decomposition.py#L131) estimates redundancy once per pair below. The same selection serves every downstream model in that fold.

| Maximum features | Budgets covered | Pairs checked per outer fold |
|---:|---|---:|
| 200, as in the thesis | 10, 25, 50, 100 | 194,950 |
| 500 | Also 250 and 500 | 874,750 |
| 2,000 | All eight | 1,999,000 |

I recommend discussing 500 first. It includes the smallest QM9 budget in the thesis. At 2,000 features from 2,000 candidates, the model takes every candidate, so redundancy cannot affect which features it receives. A larger candidate list would preserve that comparison.

**Two other choices remain open.** How many candidate features should mRMR consider after scoring each feature against the label? At 100 selected features, 500 candidates require 44,950 pair comparisons per fold and 2,000 require 194,950. How many training samples should it use to estimate those scores? On the hERG Ki check fold, a 2,000 sample limit and all training samples both use 1,129 molecules. On larger tasks they can differ. Model fitting always uses the full training fold. Differences in test scores and ARC hours for these choices remain unmeasured.

No settings changed. The [June record](MASTER_ISSUES_2026_06_04.md#L101) describes the earlier 2,000 candidate features and 2,000 training samples. The [ledger](tests/experiments/papers/feature_selection_results.py#L14) needs all three choices for this run.

### 21. Which tasks still need the count of identical feature values?

**25 December · Which counts can we reuse?** The earlier results are useful examples. None of the 31 tasks in the current [comparison](tests/experiments/opig_shared_vectors_census.py) has every check needed for reuse.

| Earlier records | Prediction tasks | What the files contain |
|---|---:|---|
| October | 8 | Five folds each for Caco-2, ADME HLM, RLM and MDR1, binding free energy, AbAgym EGFR and Ang2, and AbCoV KD |
| October | 1 | Adams binding folds 0 and 1 |
| September only | 2 | Single views for hERG Ki and LogD. The file also includes Caco-2, counted above. |
| No earlier counts found | 20 | The files checked contained no counts for the other tasks. |

None of the 42 earlier fold records identifies the ordered samples, labels, groups, feature values and splits for a comparison with December. The eight summaries lack the separate counts for repeated inputs, zero vectors and mixed groups required by the [current check](tests/experiments/papers/census_results.py).

The names of the views and models in those eight summaries still match. Four tasks now calculate graph kernel features on each training fold. Five have donors for augmentation in the main search.

**Do identical features occur outside molecular datasets?** On AbAgym EGFR, 432 of 659 antibodies shared an amino acid composition with another antibody. All sequences were distinct. For both SVM and DNN, the first hybrid distinguished all 659 on every fold. On Ang2, joining every view still left 38 of 397 samples with identical features. The Ang2 file also recorded 19 repeated inputs.

Those counts alone cannot tell us whether distinguishing samples lowered the held-out prediction error. [Question 7](#7-paper-2-comparison-for-molecules-with-identical-feature-values) addresses that separately.

**Proposal for Adelaide** · Count all 14 molecular and 17 antibody tasks again using their main searches. This adds no main searches. The time on ARC is unmeasured. The list remains open.

The local files checked were `tests/results/comparisons/opig_shared_vectors_census.json` from 16 September and five copies of `opig/shared_vectors_census/opig_shared_vectors_census.partial.jsonl` from 8 to 10 October. Repeated copies of a fold count once. The records in the 9 October and both 10 October copies are identical.

### 23. How should we compare feature budgets across datasets?

C02 already records which feature budget gave the best training score for each model and fold, and its score on held-out samples. C03 asks whether that budget is related to properties of the dataset. It reads C02 and fits no more predictors.

**25 December · The comparison is per model.** All 39 tasks together would give DNN 26 observations and Gaussian processes only three. All three Gaussian process tasks concern antibodies.

Each number below counts prediction tasks that use the model. These are the 80 task and model combinations in the [current plan](tests/experiments/papers/plan.py) and [general search](tests/experiments/decided_grid.py). Each combination contributes one median budget across five folds.

| Model | Together | Molecular | Antibody | Nucleotide | Reaction |
|---|---:|---:|---:|---:|---:|
| DNN | 26 | 13 | 7 | 6 | 0 |
| LightGBM | 20 | 6 | 6 | 6 | 2 |
| SVM | 17 | 9 | 8 | 0 | 0 |
| XGBoost | 8 | 1 | 7 | 0 | 0 |
| Random forest | 6 | 1 | 3 | 0 | 2 |
| Gaussian process | 3 | 0 | 3 | 0 | 0 |

Grouping all tasks together describes an association across domains. Grouping by domain asks whether the association holds within each kind of data. Prediction tasks can share samples. The three QM9 properties would each contribute a budget for DNN and for LightGBM.

With only two tasks, Spearman correlation must be +1 or −1 if defined. With three tasks and no ties it can only be +1, +0.5, −0.5 or −1. The two reaction tasks use the same two models.

**What would the minimum change?** A minimum of three tasks would leave six models together or 11 model and domain combinations separately. A minimum of four, five or six would leave five models together or nine combinations separately. A minimum of eight would leave four models together or three combinations separately. These counts assume complete C02 results. A constant budget or descriptor still gives no correlation.

The [calculation](tests/experiments/papers/c03.py) reads each prediction task once even if it appears in several groups. Runtime on ARC is unmeasured. The groups and the minimum remain open.

### 24. What should count as the same feature across folds?

C24 asks how consistently the hybrid chooses the same features. Two folds can offer different features even within the same view. For example, one training fold offers A and B. Another offers B and C. If both hybrids choose the first feature, comparing by position gives a stability score of 1. They actually chose A and B.

Matching names identifies the difference. Counting the three features offered across both folds gives a Nogueira stability score of −0.5 in this example. Another choice is to report this score only where all folds offered exactly the same features. This choice affects the stability summary. The prediction scores and selected features can be saved either way. No new rule has been selected.

Paper 3 asks the same question when measuring what happens to feature selection after noise is added. If every fold offers the same features, the Paper 2 and Paper 3 calculations now agree. If the graph features available on the folds differ, Paper 3 saves the feature names, the overlap and the predictions. Only the Nogueira score for those different lists still needs your choice. The comparisons of damaged and original labels within one fold use exactly the same available features.

### 25. Which reaction features should be added to the comparison?

On Buchwald–Hartwig and the Doyle plates the question is whether a hybrid gains from information on which chemical bonds changed. B10 measures RMSE for each individual view and tests the effect of adding 30 counts of bond changes. On each task it has 16 views alone and 15 with the counts added, each tested with two models. That gives 62 results per task. The B10 files and the held-out predictions need checking before choosing the views.

The comparison runs a search on each training fold without the reaction graph features and a second search with the chosen ones. The outline includes CGR Morgan. The choice of other graph features remains open. B10’s saved Chemprop features used labels that must be held out in the inner folds. They need fitting again within those folds if selected.

### 26. What is still conditional in Paper 2?

The generator experiment needs four distinguishable feature sets. Its random comparison could use random numbers or a random subset of actual features. The outline leaves that open. The tentative trastuzumab–HER2 comparison concerns ranking candidates without fitting on their labels. MODNet requires the Matbench task list, published folds, model settings and C02 results before it can be compared. The choice of adding uncertainty intervals from 1,000 resamples of molecule groups can wait for the results. It does not hold any search.

The [Matbench comparison](tests/experiments/papers/outline_comparisons.py) has five held-out folds. Each needs one reference fit and eight comparisons of the original features. Each selected C02 hybrid adds eight more fits per fold. One hybrid on each of six tasks gives 510 fits in total. Four on each gives 1,230. Runtime for these fits is unknown. The earlier short check used a smaller model and cannot establish a production time.

For the tentative generator comparison, the [description](PAPER_2_OUTLINE.md#L256) specifies Gaussian values and the [open issue](PAPER_2_OUTLINE.md#L657) records the difference from the script. The two proposed trastuzumab rankings would give ten held-out AUROCs over five folds. The earlier whole-dataset ranking cannot supply them. Neither tentative comparison creates a job.
