# Published work that trains a classifier on an activity cliff label

Searched 2026-11-28 for TBD7, her outline item "4. Train my own model on MoleculeACE (TBD7)".
Claude's search results, not reviewed by the author. Written from abstracts and search
summaries; the papers' own results tables were NOT opened at the time.
**2026-12-16: every claim in this file was then checked by opening the papers. Several were
wrong. The checked wording is in `PAPER_3_OUTLINE.md`, section "What the literature gets on
cliff classification", and that section, not this file, is the one to cite.** What was wrong:
the Dablander quote about the plain difference of two molecules' vectors is not in their paper;
the 80 to 90 per cent support vector machine accuracies are not in the kinase paper, which fits
no support vector machine and reports no accuracy; the 2026 bioactivity-profile study predicts
single compounds, not pairs; and the 0.5 Matthews correlation is a leaky number, not a
leakage-controlled one.

## The headline

No paper was found that trains a classifier on MoleculeACE's per-molecule `cliff_mol` flag.
Every classification paper found predicts whether a PAIR of molecules is a cliff, on matched
molecular pairs, not whether one molecule carries the flag. MoleculeACE's own paper uses the
flag only to split the test molecules in two and report RMSE separately on each half; it does
not train anything to predict the flag.

So `moleculeace_cliff_model.py` has no published counterpart to be scored against, and its
median Matthews correlation of 0.4464 cannot be compared to a published number, because the
published numbers are for a different task.

## One row per paper

| paper | what it predicts | models | representation | split | metric | number |
|---|---|---|---|---|---|---|
| van Tilborg, Alenicheva, Grisoni 2022, J. Chem. Inf. Model. 62, MoleculeACE | nothing; the flag labels test molecules | 24 regression methods | ECFP, descriptors, SMILES, graph | their own, stratified on the flag and similarity-aware | RMSE, and RMSE on cliff molecules | not a classification number |
| Dablander et al. 2023, J. Cheminform., DOI 10.1186/s13321-023-00708-w | whether a PAIR is a cliff, and the direction of the potency difference | 9 combinations of 3 representations and 3 regression techniques | ECFP, physicochemical descriptors, graph isomorphism network features | 2-fold cross-validation, 3 random seeds | Matthews correlation, sensitivity, precision | their words: "a significant portion of our QSAR models exhibit an AC-MCC value greater than 0.5"; per-model values are in their GitHub numerical results, not read |
| arXiv 2411.13688, 2024, same group | whether a PAIR is a cliff | graph neural networks and classical features | ECFP-MLP, GIN-MLP | 2-fold cross-validation, 3 random seeds | Matthews correlation | "reasonably high MCC across MMP sets", no value read |
| J. Comput.-Aided Mol. Des. 2025, DOI 10.1007/s10822-025-00721-1, protein kinase inhibitors | whether a PAIR is a cliff, at a 100-fold potency difference | deep autoencoder feeding SVM and a neural network; names Siamese networks as the natural fit | autoencoder features | not read | not read | not read |
| GraphCliff, arXiv 2511.03170, KDD 2026 | potency, not the flag | their own gated graph network | molecular graph | MoleculeACE's own splits | RMSE, RMSE on cliff molecules | mean RMSE 0.665 overall, 0.619 on non-cliff molecules, best overall on 18 of 30 targets |
| iCliff, bioRxiv 2025.03.09.642269 | how many cliffs a dataset holds | none, not a model | - | - | a dataset-level roughness value | not a classification number |

## What this changes about her own run

Three differences between her run and the closest published work, Dablander et al.

1. Hers is per molecule, theirs is per pair. `cliff_mol` is set on a molecule because some
   other molecule in the same target is similar and differs in potency, so her classifier is
   given one molecule's features and asked for a property of its neighbourhood. Theirs is
   given both molecules of a pair.
2. Hers fits each classifier at its registry defaults: `moleculeace_cliff_model.py:173` calls
   `factory()` and fits, with no search over settings. Theirs reports each representation and
   technique combination in full.
3. Theirs reports Matthews correlation per target and per matched-molecular-pair set. Hers
   pools all 30 targets and all 5 folds into one list per arm and reports its median, so a
   fold of a target where 8.8 per cent of molecules carry the flag sits in the same list as
   one where 54.0 per cent do.

Her instruction of 2026-11-28, her words: "I've never cared about averages. I would only in
practice use the BEST one ... This is a TOOL."

## Sources

- https://pubs.acs.org/doi/pdf/10.1021/acs.jcim.2c01073 and the 2023 correction,
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11683855/ (a splitting bug from incorrectly
  labelled cliff pairs; the authors report the same conclusions)
- https://arxiv.org/pdf/2301.13644 (Dablander), code and numerical results at
  https://github.com/MarkusFerdinandDablander/QSAR-activity-cliff-experiments
- https://arxiv.org/html/2411.13688
- https://link.springer.com/article/10.1007/s10822-025-00721-1
- https://arxiv.org/pdf/2511.03170 (GraphCliff), checkpoints for all 30 targets at
  https://zenodo.org/records/21787497
- https://www.biorxiv.org/content/10.1101/2025.03.09.642269v1.full.pdf (iCliff)

---

# How this task is set up in the literature

Searched 2026-11-28, second pass, for her question: "what is the best practice way of using
this data" and "HOW to train the models or what models I should be training or on what data".
Search summaries only; no paper's methods section or results table was opened.

## The unit is a pair, not a molecule

Every classification paper found labels a PAIR of molecules as a cliff or not. The pairs come
from matched molecular pair analysis: two molecules that differ by one chemical change. The
per-molecule flag is used only to split test molecules in two for reporting potency error, as
MoleculeACE's own paper does. Nothing found predicts the per-molecule flag.

## What the classifier is given for a pair

Three constructions appear, and no source read says which wins.

- A twin network, also called Siamese, with shared weights encoding each molecule of the pair
  and trained on the pair label with binary cross-entropy. Dablander's thesis version
  introduces one; a 2024 ICML workshop paper uses one.
- A classical model on a pair representation. Historically a support vector machine with a
  matched molecular pair kernel.
- A difference of the two molecules' vectors. Dablander calls these pairwise difference
  vectors and reports them "consistently inferior to ECFPs and GINs at both QSAR-prediction
  and AC-classification", so the plain difference is the one construction with a published
  verdict against it. A 2026 preprint instead uses the absolute difference of two embeddings
  with logistic regression and XGBoost.

## The split, which is where the published numbers went wrong

- Leakage is compound overlap: the same molecule appearing in a training pair and a test pair.
  A similarity-based model then recognises the molecule rather than the chemistry.
- The old support vector machine results of 80 to 90 per cent accuracy were obtained where
  that overlap was possible. One study's finding, searched not recalled: without leakage,
  "AC prediction accuracy based on chemical structure is low or moderate at best".
- The recommended split is two-stage: split the MOLECULES first, by scaffold or cluster, then
  assign each pair by how many of its two molecules were seen in training, and report the
  pairs with both molecules unseen, one seen, and both seen separately. A stricter variant
  splits on the structural cores of the matched molecular pairs.
- One review's words: there is "no consensus about which data splitting strategy should be
  canonically used".

## Which models, and what a good number is

- Across 100 activity classes, a support vector machine was preferred overall "though by
  relatively small margins", deep learning gave no clear advantage, and median Matthews
  correlation reached about 0.5. XGBoost was reported as poor in that study.
- A 2026 study on bioactivity profiles reports Matthews correlation between 0 and 0.5 for
  random forest, XGBoost and support vector machine.
- Graph isomorphism network features were competitive with or better than classical
  representations for cliff classification; in GraphCliff's own paper a support vector machine
  on ECFP still beats their network on cliff pairs for a subset of the 30 targets.

**CORRECTED 2026-12-16, after the papers themselves were opened.** The sentence that stood
here read that the published ceiling under leakage control is a median Matthews correlation
around 0.5 or below, and that her 0.4464 sits just under it. The 0.5 is not a
leakage-controlled number. Tamura, Miyao and Bajorath report it on a random 80/20 split of
pairs, which their own paper calls "data leakage possibly included"; with compound overlap
removed, the same paper reports "MCC values to less than 0.25" over 42 activity classes, and
Dablander et al. report about 0.3 when both compounds of a pair are unseen. Her folds remove
that overlap, so her 0.4464 is **above** the published leakage-controlled numbers. The two are
still not comparable: theirs score a pair of molecules and hers scores a single molecule.

## What her own run would have to change to be the published task

1. Build matched molecular pairs per target. `mmpdb` is already named in her outline under
   "Which pairs count as similar", so the pair source exists in her plan.
2. Label each pair a cliff by potency difference, not read the per-molecule flag.
3. Split molecules first, then assign pairs by how many of their two molecules were seen, and
   report those groups separately. Her folds are already scaffold-grouped on Bemis-Murcko
   groups, which is the molecule-level half; the pair assignment does not exist.
4. Choose the pair input: twin network, a kernel on the pair, or an embedding difference. The
   plain difference has a published verdict against it.
5. Search each model's settings. `moleculeace_cliff_model.py:173` fits at registry defaults.

None of that is written. Each of the five is hers to decide and none is implied by the others.

## Sources, second pass

- https://link.springer.com/article/10.1186/s13321-022-00676-7 (100 activity classes, support
  vector machine preferred, median Matthews correlation about 0.5, XGBoost poor)
- https://pubmed.ncbi.nlm.nih.gov/42612264/ (leakage-controlled kinase analysis)
- https://link.springer.com/article/10.1186/s13321-026-01210-9 (bioactivity profiles, Matthews
  correlation 0 to 0.5)
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8401777/ (matched molecular pair kernel)
- https://research.latinxinai.org/papers/icml/2024/pdf/Cesar_Valdez.pdf (twin network on pairs)
- https://arxiv.org/pdf/2404.09738 (AMPCliff, a different setting, XGBoost best there)
- https://en.wikipedia.org/wiki/Matched_molecular_pair_analysis

---

# How to train, which models, on what data

Searched 2026-11-28, third pass, for her complaint: "You have not done enough research to
explain HOW to train the models or what models I should be training or on what data." Search
summaries only; no paper's methods section was opened, so every number below carries its
source and none should be cited without reading that source.

## On what data

Two sources of labelled pairs exist, with different sizes.

ACNet, Zhang et al. 2023, https://arxiv.org/pdf/2302.07541, is the benchmark built for this
task. ACNet holds matched molecular pairs against 190 targets. One target's pairs number 36 at
the smallest and 26,376 at the largest. ACNet also ships a pooled set of 278,367 pairs across
all targets, and five named subsets for imbalance, low data and out-of-distribution. ACNet's
own splits are published splits and this lab does not use published or random splits, so ACNet
would be a source of pairs and labels only.

MoleculeACE's 30 targets can also supply pairs, built with mmpdb from the same molecules
already on `/Volumes/seagate/moleculeace_benchmark`. MoleculeACE's targets hold 615 to 3,657
molecules each, and 12 of the 30 hold under 1,000 molecules, which the MTPNet repository
describes as a low-data setting (https://arxiv.org/pdf/2506.05427).

## One model per target, or one model across targets

Not settled in the literature. ACNet treats each of its 190 targets as a separate task and
also ships the pooled set, so both are provided for. MTPNet's authors state that previous
models were limited to one target at a time and give that as their reason for a unified model.

Tamura, Miyao and Bajorath 2023 report no significant correlation between training set size
and prediction accuracy across their nine methods. Poor models did come from small training
sets, but their best accuracies for different methods came from training sets of varying size,
small ones included.

## Which models, and how they were assessed

Tamura, Miyao and Bajorath 2023,
https://jcheminf.biomedcentral.com/articles/10.1186/s13321-022-00676-7, compared nine methods
over 100 activity classes: pair-based nearest neighbour classifiers, decision tree methods,
kernel methods, and deep neural networks. A support vector machine was best overall by small
margins and deep learning showed no clear advantage. They scored with balanced accuracy and
Matthews correlation. Their main result set used random splits, which they themselves label
"data-leakage possibly included", and a separate leakage analysis covers 42 of the 100 classes.

Abe, Miyao and Bajorath 2026, J. Cheminform. 18, 72,
https://link.springer.com/article/10.1186/s13321-026-01210-9, is the leakage-controlled
follow-up; random forest, XGBoost and support vector machine land between 0 and 0.5 Matthews
correlation there.

## The support vector machine, concretely

Her decision of 2026-11-28: "Let's definitely test SVM, maybe with some hyperparameter tuning".

The published kernel is the matched molecular pair kernel, described in Molecules 26 (2021)
4916, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8401777/. The kernel is a product of two
Tanimoto kernels: one on the pair's shared core and one on the two substituents that differ.
It was used on thrombin and carbonic anhydrase II.

Two consequences for tuning. A Tanimoto kernel has no gamma, so gamma only exists if a radial
basis function is wrapped around the kernel. The penalty C is the parameter the published work
selects, in inner cross-validation folds. Separately, the standard Tanimoto support vector
machine's feature weighting cannot be applied to this kernel, because the kernel does not
decompose into a sum of feature weights; the Molecules paper works around that with its own
decomposition. So an interpretable version of this model is not free.

## The cliff label on a pair

The matched molecular pair literature calls a pair a cliff at a potency difference above
2 log units (Molecules 26 (2021) 4916, and MMP-Cliffs, Hu, Stumpfe and Bajorath). MoleculeACE
uses a 10-fold difference, which is 1 log unit, together with three similarity criteria. The
2025 kinase paper used 100-fold, which is 2 log units. The cutoff is a setting and the three
sources disagree on it.

## What none of these sources state

- How class imbalance was handled in any of them.
- Any concrete C value.
- A minimum number of pairs per target for a usable model.
- Any head-to-head test of one model per target against one model across targets.

---

# How many pairs each target makes, measured 2026-11-30

Not literature. This is a measurement on the laptop over the 30 MoleculeACE CSVs in
`/Volumes/seagate/moleculeace_benchmark`, by `cliff_pairs.build_pairs`, which is RDKit's
`rdMMPA` with one cut. Nothing was fitted. Full table in
`/Volumes/seagate/claude_tmp/pair_counts.json`.

**Why it is here.** The pair-classifier sweep's cost was estimated at about 85 minutes per
target from one target, CHEMBL4203_Ki. That target turns out to make the FEWEST pairs of all
30, so the estimate was the cheapest case and not a typical one. The sweep was started on the
server on 2026-11-30 and stopped on the first target for this reason.

One row is one target. `pairs` counts pairs of molecules sharing a core and differing in one
substituent, at `MAX_SUBSTITUENT_SHARE = 0.5`.

| target | molecules | pairs | molecules in a pair | seconds to build |
|---|---|---|---|---|
| CHEMBL4203_Ki | 731 | 897 | 415 | 2.3 |
| CHEMBL262_Ki | 856 | 1,967 | 602 | 3.1 |
| CHEMBL1871_Ki | 659 | 2,108 | 491 | 2.5 |
| CHEMBL238_Ki | 1,052 | 3,538 | 880 | 4.0 |
| CHEMBL2034_Ki | 750 | 3,938 | 659 | 3.6 |
| CHEMBL218_EC50 | 1,031 | 4,755 | 893 | 6.5 |
| CHEMBL2047_EC50 | 631 | 4,918 | 561 | 4.1 |
| CHEMBL231_Ki | 973 | 5,872 | 830 | 4.7 |
| CHEMBL237_EC50 | 955 | 6,728 | 791 | 5.9 |
| CHEMBL3979_EC50 | 1,125 | 7,936 | 1,016 | 9.6 |
| CHEMBL228_Ki | 1,704 | 8,148 | 1,493 | 7.2 |
| CHEMBL4005_Ki | 960 | 8,753 | 907 | 5.0 |
| CHEMBL287_Ki | 1,328 | 8,768 | 1,133 | 5.3 |
| CHEMBL4616_EC50 | 682 | 9,025 | 559 | 4.5 |
| CHEMBL239_EC50 | 1,721 | 13,011 | 1,615 | 13.8 |
| CHEMBL236_Ki | 2,598 | 16,424 | 2,047 | 14.2 |
| CHEMBL204_Ki | 2,754 | 16,973 | 2,517 | 18.8 |
| CHEMBL235_EC50 | 2,349 | 17,228 | 2,181 | 20.3 |
| CHEMBL2147_Ki | 1,456 | 19,734 | 1,198 | 5.5 |
| CHEMBL1862_Ki | 794 | 20,234 | 635 | 3.3 |
| CHEMBL237_Ki | 2,603 | 22,083 | 2,197 | 14.3 |
| CHEMBL4792_Ki | 1,471 | 22,459 | 1,407 | 6.1 |
| CHEMBL233_Ki | 3,142 | 22,576 | 2,653 | 19.0 |
| CHEMBL219_Ki | 1,865 | 24,364 | 1,640 | 8.6 |
| CHEMBL244_Ki | 3,097 | 31,148 | 2,927 | 21.7 |
| CHEMBL214_Ki | 3,317 | 35,992 | 2,999 | 18.6 |
| CHEMBL264_Ki | 2,862 | 38,229 | 2,668 | 12.9 |
| CHEMBL2835_Ki | 615 | 54,482 | 593 | 5.6 |
| CHEMBL2971_Ki | 976 | 55,204 | 803 | 7.0 |
| CHEMBL234_Ki | 3,657 | 71,955 | 3,310 | 22.9 |

Lowest 897 pairs, median 14,717, highest 71,955. Building the pairs is cheap everywhere, 2.3
to 22.9 seconds a target, 4.6 minutes for all 30.

**The pair count does not follow the molecule count.** CHEMBL2835_Ki has 615 molecules, the
fewest of the 30, and makes 54,482 pairs. CHEMBL4203_Ki has 731 molecules and makes 897. How
many molecules share a core is a property of how the target's series were made, not of its
size, so a cost estimate taken from one target carries no information about another.

**What this costs the matched molecular pair kernel.** `cliff_classifiers.mmp_kernel` builds
five pair-by-pair matrices, so its memory and its time both grow with the square of the pair
count. One float64 matrix at the three points above:

| pairs | one matrix | five matrices |
|---|---|---|
| 897 | 6 MB | 32 MB |
| 14,717 | 1.6 GB | 8.1 GB |
| 71,955 | 38.6 GB | 193 GB |

The support vector machine then fits on that matrix 16 times, five penalty values over three
inner folds plus one final fit, and a support vector machine on a precomputed kernel costs
between the square and the cube of the training pair count. That happens once per potency
cutoff, per label rule, per fold: 20 times per target. The kernel is therefore out of reach at
the top of this table on the server's 64 GB, and its cost at the median is not measured.

**Not measured, and needed before the sweep is scoped:** the seconds one matched molecular
pair kernel fit takes at a known pair count, and the same for the twin network and the pair
vector models, which grow linearly in the pair count rather than with its square. Her decision
of which targets the sweep covers waits on those numbers, and none of TBD2, TBD3 or TBD6 waits
on any of it.
