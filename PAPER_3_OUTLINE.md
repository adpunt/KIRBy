Sources behind every number here are recorded in `PAPER_OUTLINE_NOTES.md`, and the
per-experiment inventory is in `PAPER_EXPERIMENT_TABLES.md`, both beside this file.
Every term follows `VOCABULARY.md`. This paper is about molecules, so it says
"representation", not "view".

# Paper 3 — detecting and handling noisy labels

Three questions kept apart: can the suspect labels be found, does acting on them improve
the held-out score, and does either answer change with the feature space.

## Takeaways

- Whether a noise-handling method works depends on the model and the feature space it
  runs in, so methods cannot be ranked on their own.
- Most reported gains are better training, not noise removed. A dataset with computed
  labels tells the two apart.
- Where the data record how a label was produced, that record beats every detector.
- Ranking the wrong labels above chance is not enough to improve the score.
- Deleting behaves like removing noise. Changing a label or counting it less behaves like
  regularisation.
- A better feature space helps prediction under noise but does not make wrong labels
  easier to find.

## Sections

**Introduction**

- Noise in measured labels, and why finding it depends on the feature space.
- The three groups: finding the suspect labels, acting on them, noise-robust training.
- Most of what follows reads a distance: a detector that compares a label with its
  neighbors' labels, a cleanup that spares a molecule because its neighbors agree, a
  nearest-neighbor prediction used as a reference. So the feature space the neighbors are
  found in sets what any of them can do. In every single representation, the distance between
  two held-out molecules rises with the difference in their labels only weakly, which is
  why that space is a choice and not a given. Source s01.

**Methods**

- The six noise conditions and the seven flip rules, with the unit of each level. The six:
  gaussian, outliers on a 5 per cent share, outliers on that share alone, the grouped shift,
  censoring at a reporting limit, and the shift applied to a 10 per cent share. The seven:
  uniform, class imbalance, binary asymmetric, instance noise, class dependent, confusion
  directed and the grouped flip.
- The detectors: what each reads and what it scores.
- The mitigation methods, by what selects the molecules and what is done to them.
- Noise-robust training (changing the model instead of the labels), and the nine methods for learning with noisy labels.
- The split (2026-10-30): every method with a test and an action inside it is taken apart,
  its test joining the detectors and its action joining the cleanups, so the two can be
  recombined. The published method still runs whole. The recombination is reported as a
  result of its own.
- What counts as a method having raised the score (Adelaide, 2026-10-26). The best treated
  held-out score beats the best untreated score, across all models and all representations,
  on the same damaged training labels. This is her definition. It is not replaced, softened,
  or swapped for a mean across datasets.
  Two checks support that result. They are tests, not the result. Too few have been run to
  draw wide conclusions from them, so they must not be used to sort or rank methods. The
  first is shuffled detector scores: the detector's scores shuffled across molecules, then
  the same cleanup run on them. The second is QM9, whose labels are computed, so it has no lab error.
  Her two lists of methods that raised the top score: list 1 under at least one noise
  condition other than censoring, grouped by cleaning, selection and training; list 2 under
  censoring only, as one group.
- Datasets (Adelaide, 2026-11-01). Small molecules: QM9 HOMO-LUMO gap, QM9 dipole moment,
  QM9 polarizability, hERG Ki, hERG IC$_{50}$ (repeat measurements), Caco-2, LogD, rat
  microsomal clearance, human microsomal clearance, MDR1-MDCK efflux, hERG blocking, and
  three ChEMBL targets from Dablander et al. 2023 (dopamine D2, factor Xa, SARS-CoV-2
  Mpro). Antibodies: anti-VEGF expression and binding scans (Koenig), binding free energy,
  EGFR and angiopoietin-2 binding, Ginkgo expression titer, AC-SINS, SMAC colloidal
  stability, HIC retention, CDR3 flexibility (one dataset per loop), anti-coronavirus binding, two
  trastuzumab--HER2 tasks, and the Adams expression and binding scans (added 2026-11-03).
  The two Adams scans use random folds (Adelaide, 2026-11-03), the only random split in
  either paper, because no grouping holds a mutation out of them: 5,000 variants of one
  antibody carrying 1 to 3 mutations each among 20 heavy-chain positions.
  \citet{Chungyoun2024}, the benchmark these two files come from, splits them at random.
  Paper 2's dataset paragraph gives the counts.
  Antibody humanness is in Paper 2 only: one representation
  solves it, so there is nothing for a noise method to show.
  No reaction datasets (Adelaide, 2026-11-02): Buchwald--Hartwig and the Doyle plate run are
  in Paper 2 only.
  Scope of the activity cliff work (Adelaide, 2026-11-04): small molecules only, while the
  paper as a whole keeps both small molecules and antibodies. No published work applies
  the term to antibodies or protein variants, and no external antibody cliff set exists to
  check a definition against. Cliff put-back therefore runs on
  small molecules only, which is a scope statement and drops no dataset from any other
  experiment.
  Two measurements of the same molecule are never a cliff pair, and no held-out label is read
  when the cliff set is built.
  The trastuzumab--HER2 folds group the CDRH3 loops at 80 percent identity
  (single linkage, so every near-identical loop stays on one side), after
  \citet{Chinery2024}'s clonotype split. The one deviation is the threshold, 70 percent in
  theirs, and the Methods section states it with the reason: at 70 percent most of the
  variants merge into one group and the folds come out very uneven. 80 percent is also the
  threshold the CDR3 flexibility sets use. Scores are still reported per number of changes
  under this grouping.
- The controls, and what each can and cannot show. Shuffled detector scores show whether the
  choice of molecules mattered. QM9's labels are computed, so a method that removes noise
  should leave it alone or make it worse.
- QM9 plays two parts (Adelaide, 2026-11-01). It is one dataset among the others, and it is
  the clean comparison point. Its three properties are the only clean data. Every measured
  dataset carries real noise as delivered, so a cleanup that raises its score with no noise
  added has found real noise: a success, not a failure. The ideal method does that and
  leaves QM9 unchanged or slightly worse. Keeping a random 90% of molecules, best of 20
  seeds, is the yardstick for any best-of-several-settings result.
- **The feature space the neighbors are found in, measured on its own before any
  detector runs.** Six entries, all from the similarity suite. They establish what a
  distance can do on each dataset, which is the setup for every detector and cleanup that
  reads neighbors.
- **How far apart two molecules are in one representation, against how far apart their
  labels are.** For every dataset, every one of its ten representations and every distance,
  the Spearman correlation between the distance separating two held-out molecules and the
  absolute difference in their labels. No model is fitted and no features are selected.
  Report one number per domain with its spread across folds. Do not say which
  representation came out best: the representations are scored at the number of features
  each one has, so one beating another is also one being wider than the other.
  Source s01.
- **The same correlation with the distance measured in a hybrid.** The measurement above,
  repeated with the distance taken in a hybrid the search returned, at each of the dataset's
  budgets and under each of the dataset's distances. Each side is scored twice, once on the
  features as they are and once with every feature multiplied by its importance.
  **Two changes to the comparison before it runs again (Adelaide, 2026-11-02).** First,
  choose the single representation it is compared against by this same correlation, measured
  on the fold's training molecules. Second, compare importance-weighted
  features only with importance-weighted features, and plain with plain.
  State either way: the single representation is scored with all of its features, and the
  hybrid is the best of a search. Both of those differences sit inside any lead.
  The part that needs no such caveat is what happens as the hybrid is given more features.
  Source s02.
- **Ten numbers from the similarity suite, with the hybrids as the candidates.** The two
  entries above measure one thing, the correlation between distance and label difference, in a
  single representation and then in a hybrid. This entry widens the measurement to every metric
  the similarity suite holds and narrows the spaces to hybrids, so the hybrids are compared
  with each other rather than with a single representation. Every candidate is scored on the
  same molecules and folds, that fold's training molecules only (Adelaide, 2026-11-16: "Over
  that 80").
  The numbers divide in two, decided 2026-12-03, and the division is the paper's own argument.
  Four evaluate a similarity space and may rank the candidates: the nearest-neighbor
  prediction, MODI, the share of violating pairs and BEDROC, each scored against the
  measured labels alone. Three are diagnostics and never rank anything: cliff AUROC, agreement
  with ECFP4 Tanimoto, and how much of the lost score a cleanup wins back. Her reason: "I'm
  challenging the premise that ECFP4/tanimoto should be the standard similarity metric, so a
  comparison like this is a real-world extension/test of ECFP4/Tanimoto agreement".
  The downstream diagnostic is to be rebuilt before the paper reports it (Adelaide,
  2026-12-03), with a detector and a cleanup from this paper's own lists, chosen once the rest
  of the noise results are in: "I just need a good all-around detection method that will help
  me show using the hybrid reps help".
  The candidates are the five hybrids Adelaide chose on 2026-12-03 ("Final set, no more
  discussion."): the similarity search on the binary representations only, the general search on
  the binary and count representations for each of the dataset's two downstream models, the kNN
  search, and the first hybrid of the general search for model 1.
  Source: the hybrid comparison across the ten metrics.
- **Predicting each molecule from its nearest training molecules, in a hybrid's features
  and in one representation's.** Nothing is fitted: the prediction is the average of the
  labels of the nearest training molecules, so the only thing that changes between the two
  sides is which features the distance is measured in. A setting means one combination of
  distance (Manhattan, cosine, Minkowski p=0.5; two of the three on the larger datasets),
  neighbor count (5, 10 or 20), and neighbor weighting (by 1/rank or by 1 over
  the distance squared). Every feature space is scored at every setting, on the features as
  they are and with every feature multiplied by its importance.
  **Added 2026-12-16, Adelaide's "yea that should 100% be added":** Tanimoto and Dice join that
  distance list on the searched spaces whose features are 0 or 1, and Tanimoto, Dice and Soergel
  on those whose features are counts.
  The result is read two ways and they do not agree: at one setting fixed in advance
  (Manhattan, 5 neighbors, 1/rank, features as they are), and with each fold given the
  setting that scored best on the other folds' held-out molecules. Report both.
  The two sides do not choose from the same number of options. Choosing the
  best of more options raises a score, so the second reading favours the hybrid.
  **One change still to decide (Adelaide, 2026-11-02):** either give the two sides the same
  number of options, or choose each fold's setting on that fold's training molecules instead of
  from the other folds' held-out molecules. Until one is done, the second reading has to be
  reported with the option counts beside it.
  In the thesis run the hybrid was ahead on all five small-molecule datasets under both
  readings, ahead on 8 of 10 antibody sets at the fixed setting and behind on 7 datasets
  when the setting was chosen per fold.
  Source s05.
- **The number of features a model predicts best at, against the number distance follows
  the label difference best at.** The sweep is the question, so both sides are swept over
  the number of features: the dataset's two downstream models on their own hybrids at each
  budget, scored on the held-out molecules in the dataset's own metric, and the top hybrid at each budget from the
  kNN search, scored by the correlation in the s01 and
  s02 entries above.
  **One change before it runs again (Adelaide, 2026-11-02): sweep both sides over the same
  budgets.** In the thesis run they were swept over different lists. Until both sides share
  one list, part of any gap is the two lists and not the data.
  Report ties as ties.
  Source s08.
- **Multiplying each feature by its importance, in the four things that read a distance.**
  Small, one entry. Nearest-neighbor prediction, a Gaussian process, a support vector
  regressor, and the dataset's two models given four added features read off each molecule's
  neighbors, each fitted twice: on the scaled features, and on the same features with every
  feature multiplied by its importance. Same features, same number of features, same fold
  and same setting on both sides, so the comparison carries none of the caveats the entries
  above carry.
  Do not report the Gaussian process as a result. Report the support vector
  regressor as the kernel case and say the Gaussian process did not converge under
  weighting, with the count of fits that did not.
  In the thesis run weighting helped nearest-neighbor prediction on 15 of 17 datasets and went
  the other way on expression titer and antibody humanness; it hurt the support vector
  regressor on 10 of 13 datasets.
  Source s10.
- **Which search every hybrid in this paper came from (Adelaide, 2026-12-16).** Short, pointing
  at Paper 2's search-setting section, where the searches are compared; that table is not
  repeated here. The complete space with no pruning and the complete space with the
  calibrated pruning schedule ran once per dataset as that comparison, her "yea I need pruned"
  settling which of the two the runs read. Every search after it ran in a reduced space derived
  from that dataset's own completed search. The cutoff that sets the reduced space is not
  chosen yet.
- Where the code does not compute the published method of the name it carries.

**Results**

Headings state the finding. The sections below are the results, one heading each, in this
order.

**What a distance can do before any detector runs**

The setup for everything that follows. Short: six tables and the paragraphs beside them.

- **One short table and one sentence, the premise the rest of the section is measured
  against.** The highest correlation any single representation and distance reaches on each
  dataset, with its spread across folds, grouped by domain. In the thesis run eight datasets
  carried at least one representation at zero or negative, all eight antibody sets, and on the
  small antibody sets the spread across folds was as large as the number. Source s01.
- **Table, one row per dataset, the correlation in the hybrid against the correlation in one
  representation, plus one short paragraph.** Both sides with plain features and both sides
  with features multiplied by importance, in separate blocks, and a column for the number of
  features on each side. The paragraph covers how the correlation moves as the hybrid is
  given more features. In the thesis run the hybrid was ahead on 16 of the 17 datasets that
  ran, and anti-coronavirus binding
  was the exception; against the single representation whose own correlation is highest it
  was lower on Caco-2, anti-coronavirus binding and expression titer, and on LogD and QM9
  multiplying a single representation's features by importance reached a higher correlation
  than the plain hybrid. Source s02.
- **Two tables, both one row per candidate hybrid: the four metrics that evaluate a
  similarity space, then the diagnostics.** One row is one candidate, so each table is five
  rows, and the number of folds behind each column is stated in the caption because it is not
  the same on every dataset. The first table is blocked by metric, since the four are in
  different units. The second holds the diagnostics: agreement with ECFP4 Tanimoto, cliff
  AUROC, and the share of the lost score won back on each of the three training sets of the
  put-back test. Neither table ranks a candidate on a diagnostic.
  In the run of 2026-12-03 the searches given only the binary representations led on all four
  datasets under the cliff AUROC, and the kNN search beat them only on LogD's nearest-neighbor
  Spearman.
  The paragraph's own finding, and the reason this entry is in a noise paper: the metrics
  measured with no noise injected separate the candidates widely, and the ones measured with
  noise injected barely separate them at all. That is the same statement as this paper's sixth
  takeaway, reached by a second route: the space matters for prediction and hardly at all for
  finding wrong labels.
  Source: the hybrid comparison across the ten metrics.
- **Table, one row per dataset and downstream model, blocks by metric, plus one short
  paragraph.** Predicting each molecule from its nearest training molecules in the hybrid's
  features against the same in the best single representation's, in the dataset's own
  metric, at the setting fixed in advance and at the setting chosen per fold, both readings
  in the same table. The paragraph states the split by domain, small molecules against
  antibodies, and the number of options each side chose from under
  the second reading. Binding free energy is reported as its five folds, not their mean.
  Source s05.
- **Table, one row per dataset and downstream model: the number of features that predicts
  best and the number that tracks the label difference best, plus one short paragraph.** The
  paragraph gives the direction and how wide the gap is, and states whether the two sides
  were swept over the same budgets. In the thesis run, where they were not, the two
  disagreed in most comparisons and prediction nearly always wanted more features, MDR1--MDCK
  efflux and AC-SINS being the examples. The usable statement is that a hybrid built to predict
  well is not the hybrid to measure distance in, and the gap is hundreds of features wide.
  Source s08.
- **One small table: multiplying each feature by its importance, weighted against
  unweighted, for nearest-neighbor prediction and for the support vector regressor.** The
  same features on both sides, so no caveat about the number of features or about having
  been searched. One line saying the Gaussian process did not converge under weighting
  and is not reported. Source s10.

**Can the suspect labels be found**

- First, before any detector: how accurate must a detector be for deletion to help?
  Flag sets built from the injected noise at a set accuracy (none right, a quarter, half,
  three quarters, all), each cleanup applied, and the accuracy at which the model starts
  to gain. Reported before any real detector, so every detector's accuracy below is read
  against it. (Author, 2026-10-31: this result comes first in the results. It was the
  third bullet of "Does acting on them help".)
- Detection under each noise condition, with the chance level beside every number.
- Which detector suits which noise condition, and why a model residual cannot see a label moved to
  a reporting limit.
- The space the neighbors are found in.
- Ranking above chance against knowing which to flag.

**Does acting on them help**

- The QM9 test, sorting every method by what it does to QM9.
- No noise added: each method's result on the measured datasets beside its result on
  QM9's three properties. A gain on a measured dataset with a null or slight loss on QM9
  is the ideal.
- Deleting against changing a label against counting it less.
- The labels as delivered, with the number of held-out molecules beside every gain.
- Noise-robust training, and how much of that survives the QM9 test.

**Which labels the features are chosen with**

The labels that rank the features need not be the labels the model is fitted on. Four
combinations.

**Labels clipped at an assay reporting limit**

Short and self-contained. The record is in the data, so no detector is needed. Five
methods were tried under clipping and nothing else, which the paper states as that: constant
lift, truncated-normal mean, censored EM, own lift, and delete clipped.

**Labels pooled from different papers: anti-coronavirus binding (Adelaide, 2026-11-01)**

Short and self-contained, like the clipped labels. The binding labels come from different
papers, the antigen is not recorded, and identical sequences differ by up to 1.26 log
units between papers. Pooling measurements from many sources should give a lot of label
noise, so this is a specific case of whether the methods help where the noise is known to
be large. 141 antibodies. The thesis left it out for these label problems; here they are
the point.

**Effect by dataset and by feature space**

- Small molecules.
- Antibodies, with the number of held-out antibodies beside every gain.
- Repeat measurements on hERG IC$_{50}$.
- The hybrid against the best single representation, as three separate answers.

**Discussion**

- Choosing a method for a new dataset, as an ordered rule.
- Limitations: most results on the first of five outer folds; each method's best setting
  picked on the molecules that score it; one dataset with computed labels, and three properties
  of it.

## Experiments to run

opig_activity_cliff_qsar, s01, s02 (the single representation chosen by the correlation being
reported; importance weighting compared only with importance weighting), s05 (both
readings; the setting imbalance fixed or stated), s08 (both sides swept over the same
budgets), s09 (builds the per-fold hybrid-minus-single-representation tables from the others;
run it last), s10 (small; the Gaussian process not reported)
opig_moleculeace_cliff_check
the hybrid comparison across the ten metrics (`tests/experiments/cliffs/hybrid_metric_scores.py`;
ran 2026-12-03 on hERG Ki, Caco-2, QM9 and LogD; the two metrics measured with noise injected
re-run once the noise mitigation method they read is settled)

## Needs work

<!-- Add to this list. One line each. -->

- The noise experiments, n43, n44, n45, n46 and n47: the grid decisions are in
  `PAPER_3_NOISE_EXPERIMENTS.md`. Open there: the grid review.
- s01 has two things to settle before it runs again, and s10 has two open settings and a missing
  citation. Both are in `PAPER_EXPERIMENT_TABLES.md`.
- s09 — has never run. It builds the per-fold hybrid-minus-representation tables. Two changes
  needed: its inputs from s04 and s06, which are not in this paper, become optional, and s02's
  change of which single representation it reports has to land before s09 reads it.

## Open questions

<!-- TODO: no published method confirms that a pair is really an activity cliff, and the
     paper should say so where it introduces the cliff work. The consequence for this paper:
     the test of whether a cliff definition works has to be functional -- does naming those
     molecules improve a cleanup, against putting back the same number at random. -->
<!-- TODO: one sentence in the text, not a published result (Adelaide, 2026-11-06): we tried
     cutoffs either side of the published 0.90 on their own any-of-three similarity, and 0.90
     agreed with their cliff flag best on the metrics we were considering. -->

**A pair whose potencies differ by exactly the gap is a cliff pair (Adelaide, 2026-12-16: "in").**
Every cliff count written down before 2026-12-16 may be low.

<!-- TODO: the published similarity cutoff finds almost nothing on this paper's datasets,
     and the paper has to say so. Taking the most similar 1% of pairs instead gives thousands
     of pairs, but then a large share of the molecules are cliffs. Both halves belong
     in the paper: the fixed cutoff is comparable across datasets and nearly empty, the
     per-dataset cutoff is usable and no longer means the same thing on two datasets. -->
<!-- TODO: activity cliffs. Random put-back cannot run on Caco-2, hERG blocking or LogD.
     Redefining a cliff in a hybrid distance needs two decisions the code leaves open: what
     threshold means "similar" in that distance, and whether the molecules put back may come
     from the same features the detector reads. -->
<!-- TODO: stored confident-learning results predate the 2026-10-29 fix. -->
<!-- TODO: the nearest-neighbor Shapley value is the one detector above chance under
     clipping on every dataset tested, and was never used to clean. -->

## What the literature gets on cliff classification

Searched 2026-11-28, sources and the full write-up in
`thesis_provenance/LITERATURE_SEARCH_TBD7_2026-11-28.md`. Her instruction in the same message:
"I meant those SOURCES need to go in paper 3 outline."

Every number and quote below was checked against the paper itself on 2026-12-16. Where a paper
reports something different from what the earlier search summary said, the paper's own number and
wording are here.

No peer-reviewed work trains a classifier on MoleculeACE's per-molecule cliff flag. GraphCliff
(Kim et al., KDD 2026, arXiv:2511.03170) uses all 30 targets and states that the flag "is never
provided as a training signal". One publicly archived master's thesis does train on that flag:
Valdez Cordova, JKU Linz, August 2024, on 7 of the 30 targets, scored by AUROC. MoleculeACE's own
paper trains nothing to predict the flag; it stratifies its 80:20 split by the flag, and reports
RMSE over all test molecules beside RMSE over the cliff molecules among them, so the cliff
molecules enter both numbers.

Most published cliff classification labels a pair of molecules, usually drawn from matched
molecular pair analysis, but not all. Namasivayam, Iyer and Bajorath (*J. Chem. Inf. Model.* 2013,
53, 3131-3139) classify individual compounds as cliff-forming. MoleculeACE's own definition of an
AC deliberately excludes matched molecular pairs.

**The published Matthews correlation for the pair task depends on leakage, by more than a factor
of two, so the two settings are kept apart here.** Where the same molecule may appear in both a
training pair and a test pair, Tamura, Miyao and Bajorath (*J. Cheminform.* 15:4, January 2023)
report median Matthews correlation "of up to ~ 0.5" across 100 activity classes. With compound
overlap between training and test pairs removed, the same paper reports balanced accuracy
"typically reduced to ~ 0.6 or less and MCC values to less than 0.25", over 42 of those classes.
Dablander et al. (*J. Cheminform.* 2023, 15, 47) reach Matthews correlation above 0.5 only on the
pair set where one of the two compounds is in the training set, and about 0.3 when both compounds
are unseen. https://link.springer.com/article/10.1186/s13321-022-00676-7 and
https://arxiv.org/pdf/2301.13644.

Across Tamura's 100 activity classes a support vector machine was the overall preferred approach,
"albeit by relatively small margins", a message passing network on separate input graph components
was slightly ahead of it on balanced accuracy, deep learning gave no clear advantage, and XGBoost
"approach[ed] random prediction accuracy". Those 100 activity classes are that paper's own, from
ChEMBL version 29 with Ki or Kd potencies only, and none of MoleculeACE's data, splits or cliff
criteria are used. 22 of MoleculeACE's 29 ChEMBL targets are nonetheless among the 100, with
different molecules.

A 2026 study on bioactivity profiles reports Matthews correlation between 0 and 0.5 for random
forest, XGBoost and support vector machine under its series-unit split. Under its stricter
intra-series split only the bioactivity-profile representation beats random accuracy, and its
ECFP4 representation falls below random. That study predicts whether each single compound taken
from a cliff is active or inactive, not whether a pair is a cliff.
https://link.springer.com/article/10.1186/s13321-026-01210-9.

A leakage-controlled kinase analysis (Agboola et al., *Bioorg. Chem.* 181:110406, 2026) fits a
random forest, reports no support vector machine and no accuracy, and finds mean average precision
across 20 kinases falling from 0.821 under random splits of pairs to 0.309 when pairs are grouped
by scaffold and 0.211 when grouped by molecular component.
https://pubmed.ncbi.nlm.nih.gov/42612264/.

Three ways the published work turns a pair into one input for a classifier. A twin network with
shared weights encoding each molecule, the two embeddings joined by a Manhattan or cosine distance
- Valdez Cordova, LXAI at ICML 2024,
https://research.latinxinai.org/papers/icml/2024/pdf/Cesar_Valdez.pdf; in that paper the twin
network is a pre-training step, and the classifier behind every reported number takes one
molecule's 2048-bit ECFP. Concatenating the two molecules' representations, which is a second
model in that same paper. Or a support vector machine with a kernel built for matched molecular
pairs - Iqbal, Vogt and Bajorath, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8401777/.
Dablander et al. build no pair representation at all: they predict each molecule's activity
separately and threshold the difference of the two predictions.

On representations, Dablander et al. report that for predicting activity "ECFPs tend to lead to
better performance (i.e. a lower QSAR-MAE) compared to GINs, which in turn tend to lead to better
performance compared to PDVs", and that for classifying cliffs "in most cases, GINs perform better
than the other molecular representation methods with respect to the AC-MCC".

Her decisions of 2026-11-28, her words: "Let's definitely test SVM, maybe with some
hyperparameter tuning" and "obviously I'll want to try this with hybrids in the full set of
experiments, my hope would be it works better with hybrids".
