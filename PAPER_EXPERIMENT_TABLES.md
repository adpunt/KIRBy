# Experiment tables behind the Paper 2 and Paper 3 outlines

What each experiment reads, writes and fits, and its dataset list. This file does not decide
what runs. The "Experiments to run" section of each outline does.

Each section below is the text as it stood in the outline on 2026-12-16 (commit 078cb438),
copied word for word. Where the outline kept a shorter version, the full text is here.

The earlier file of this name, 143 lines, one row per experiment, was deleted on 2026-11-17 and
is not copied back: `git show a929a144^:PAPER_EXPERIMENT_TABLES.md`.

# Paper 3

## s01, what it scores and what to settle before it runs again

  representation came out best: the representations are scored at the number of features
  each one has, from 40 to 17,920, so one beating another is also one being wider than the
  other.
  The file also scores two other things, which the thesis never used and the paper does not
  need: how often a molecule's nearest training molecules have a far-away label, and the
  structure--activity landscape index of each pair. Leave both out.
  Two things to settle before it runs again. The inventory counts 18 datasets and the thesis
  outline counts 17 after one was removed. And the thesis outline records a gap nobody has
  explained: a status page implies that multiplying a single representation's features by
  their importance raises this correlation on hERG $K_i$ to about 0.33, where the experiment
  gives 0.03 to 0.09 without that step.
  Source s01.

## s02, the two changes to the comparison

  **Two changes to the comparison before it runs again (Adelaide, 2026-11-02).** First,
  choose the single representation it is compared against by this same correlation, measured
  on the fold's training molecules. The thesis run chose it by how well a nearest-neighbor model
  predicts in it, so the two sides were chosen on different grounds. The correlation for
  every single representation is already measured in s01, so this changes which
  representation is named, not what is computed. Second, compare importance-weighted
  features only with importance-weighted features, and plain with plain.
  State either way: the single representation is scored with all of its features and the
  hybrid with 100 to 2,000, and the hybrid is the best of a search while the single
  representation is one of about ten names. Both of those differences sit inside any lead.
  The part that needs no such caveat is what happens as the hybrid is given more features.
  Source s02.

## The hybrid comparison across the ten metrics: metrics, citations, the diagnostic to rebuild

  The paper reports seven numbers per candidate: predicting each molecule's activity from its
  five nearest neighbors, as negative RMSE in the dataset's own label units; the
  class-balanced rate at which a molecule's nearest neighbor sits on the same side of the
  median activity (MODI); the share of nearest-neighbor pairs whose label difference exceeds
  the global median; BEDROC over the most active quarter; whether local label disagreement
  among the nearest neighbors flags an externally defined cliff set; agreement with ECFP4
  Tanimoto's own distances; and how much of the lost score a cleanup wins back once labels
  have been damaged. Citations are in the file that computes them: Golbraikh et al. 2014,
  Guha and Van Drie 2008, Truchon and Bayly 2007. The share of violating pairs carries none
  there.
  The numbers divide in two, decided 2026-12-03, and the division is the paper's own argument.
  Four evaluate a similarity space and may rank the candidates: the nearest-neighbor
  prediction, MODI, the share of violating pairs and BEDROC, each of them scored against the
  measured labels alone with no fingerprint anywhere in it. Three are diagnostics and never
  rank anything: they say how far a candidate sits from the standard fingerprint, and how it
  behaves in a downstream noise task. Her reason: "I'm challenging the premise that
  ECFP4/tanimoto should be the standard similarity metric, so a comparison like this is a
  real-world extension/test of ECFP4/Tanimoto agreement". Cliff AUROC is in the diagnostic half
  because its answer key is ECFP4 Tanimoto at 0.55 plus a large label difference, which
  `simeval.EVAL_IS_ACTIVITY_GROUNDED` already marks as not activity-grounded, and agreement
  with ECFP4 is one by its own docstring.
  The downstream diagnostic is to be rebuilt before the paper reports it (Adelaide,
  2026-12-03). It becomes one column, the share of the lost score a cleanup wins back on each
  of the three training sets of the put-back test, by Equation~\ref{eq:recovery}: the damaged
  set, the set cleaned without AC-awareness, and the set cleaned with it. Its detector and its
  cleanup come from this paper's own lists and not from the fixed pair inside `simeval.py`, and
  which ones is chosen once the rest of the noise results are in: "I just need a good
  all-around detection method that will help me show using the hybrid reps help".
  `PAPER_3_NOISE_EXPERIMENTS.md` section 3 names the checkpoint in the run where that choice is
  made, and nothing in this entry's first table waits on it.
  The candidates are the eight hybrids of her TBD2 list, which come to twelve rows because the
  searches given a restricted input split four ways: the dataset's binary representations
  alone, or those with its count representations added, each under the general search and under
  the similarity search.
  Source: `tests/experiments/cliffs/hybrid_metric_scores.py`, which calls
  `tests/experiments/similarity_metrics/simeval.py` directly and carries no s number. Nothing
  in `tests/experiments/cliffs/` called one of these metrics before it.

## s05, the Tanimoto and Dice addition and the number of options on each side

  **Added 2026-12-16, Adelaide's "yea that should 100% be added":** Tanimoto and Dice join that
  distance list on the searched spaces whose features are 0 or 1, and Tanimoto, Dice and Soergel
  on those whose features are counts. Before this, Tanimoto reached one fixed ECFP4 bit space and
  Dice reached nothing, because an ordinary searched hybrid mixes fingerprints with embeddings and
  comes out continuous, where those coefficients are undefined. The same search handed only a
  dataset's 0/1 representations returns a 0/1 hybrid, which is what makes those coefficients
  defined on a hybrid at all.
  The result is read two ways and they do not agree: at one setting fixed in advance
  (Manhattan, 5 neighbors, 1/rank, features as they are), and with each fold given the
  setting that scored best on the other folds' held-out molecules. Report both.
  The two sides do not choose from the same number of options. The hybrid side has 6
  feature spaces -- two hybrids for each of the dataset's two downstream models, the kNN hybrid
  (the top hybrid of the kNN search), and the similarity hybrid -- against 2 single representations, each
  scored over the 18 settings above (12 where the dataset has two distances). Choosing the
  best of more options raises a score, so the second reading favours the hybrid.
  **One change still to decide (Adelaide, 2026-11-02):** either give the two sides the same
  number of options, or choose each fold's setting on that fold's training molecules instead of
  from the other folds' held-out molecules. The second removes the imbalance rather than
  describing it. Until one is done, the second reading has to be reported with the option
  counts beside it.
  The similarity search could not run on
  binding free energy or the four Ginkgo sets, so the hybrid has one fewer option on those
  five.
  In the thesis run the hybrid was ahead on all five small-molecule datasets under both
  readings, ahead on 8 of 10 antibody sets at the fixed setting and behind on 7 datasets
  when the setting was chosen per fold.

## s08, the budgets each side was swept over in the thesis run

  **One change before it runs again (Adelaide, 2026-11-02): sweep both sides over the same
  budgets.** In the thesis run they were swept over different lists -- prediction over the
  budgets of the dataset's general search, distance over the budgets of its search that fits kNN and the two downstream models. On Caco-2, LogD
  and SMAC colloidal stability the prediction budgets were 500, 1,000 and
  2,000 and the distance budgets 100, 250 and 500, so the two could only agree at 500 and
  prediction could not peak below it. On 7 of 17 datasets the two lists overlapped at one
  number of features only. Until both sides share one list, part of any gap is the two
  lists and not the data.
  Report ties as ties: in the thesis run Caco-2 with the DNN scored 0.2785 RMSE at
  1,000 features and 0.2783 at 2,000, so its peak is not at one number.
  Source s08.

## s10, the Gaussian process counts, the open exponent and the thesis-run numbers

  Do not report the Gaussian process as a result. It is missing on 5 datasets, and where
  it ran many weighted fits ended at a length-scale bound where every held-out molecule is
  given the training mean -- in the thesis run 121 of 260 fits on Buchwald--Hartwig, which
  is not in this paper; take the count from a dataset that is. Report the support vector
  regressor as the kernel case and say the Gaussian process did not converge under
  weighting, with that count.
  The exponent applied to the weights and whether they are rescaled are both marked open in
  the code, so whatever the rerun uses has to be written down. q-RASAR needs a citation;
  `refs.bib` has none.
  In the thesis run weighting helped nearest-neighbor prediction on 15 of 17 datasets, by
  0.0178 on LogD with 300 of 312 settings better and 0.0270 on QM9, and went the other way on
  expression titer and antibody humanness; it hurt the support vector regressor on 10 of 13
  datasets.
  Source s10.

## Needs work: s09, what it reads

- s09 — has never run; no folder exists. It fits nothing and assembles the per-fold
  hybrid-minus-representation tables from s02, s04, s05, s06 and s08, which is the shape
  every similarity table in this outline takes. Two changes needed: s04 and s06 are not in this paper, so those inputs become optional rather than required, and it pairs each
  hybrid with the single representation its input chose, so s02's change of that choice has
  to land before s09 reads it.

## Experiment inventory

## Experiment inventory

<!-- TODO: same list for the noise experiments, after Paper 2's is settled. -->

- opig_activity_cliff_qsar — the three ChEMBL targets of Dablander et al. 2023 (dopamine
  D2, factor Xa, SARS-CoV-2 Mpro). Scores held-out prediction and, separately, whether a
  pair is called a cliff. Moved here from Paper 2 (Adelaide, 2026-11-01).
- opig_moleculeace_cliff_check — every definition of an AC in `tests/experiments/noise/cliff_rules.py`
  scored against the `cliff_mol` column MoleculeACE's own authors ship, on their 30 ChEMBL
  targets, 48,714 molecules in the files on disk (the research session quotes 48,707 for the paper). Fits no model and uses no split. `cliff_mol` is the output of one published
  definition of an AC, so this repo's implementation of that same definition recovering it is a check
  on the code, and every other definition's distance from it measures how far two definitions sit
  apart rather than ranking them. The 30 CSVs are fetched once from molML/MoleculeACE into
  `/Volumes/seagate/moleculeace_benchmark` (Adelaide, 2026-11-02).
  One sentence in the text, not a published result (Adelaide, 2026-11-06): we tried
  cutoffs either side of the published 0.90 on their own any-of-three similarity, and 0.90
  agreed with their cliff flag best on the metrics we were considering. Measured
  2026-11-06 over the 30 targets: pooled Matthews correlation 0.7647 at 0.90 against
  0.5876 at 0.95 and 0.5387 at 0.85, with the same ordering at every label gap swept.

- the hybrid comparison across the ten metrics — every candidate hybrid of the TBD2 list
  scored on all eight metrics of `tests/experiments/similarity_metrics/simeval.py`, which give
  ten numbers, on one dataset at a time. Fits the per-fold searches it needs and then fits no
  model: each candidate becomes a distance matrix and the metrics read that. Built for this
  paper because no cliff or noise experiment called those metrics before (checked 2026-11-18).
  Adelaide, 2026-11-06, on using all of them: "great yes please add all 8". Her settings of
  2026-11-18: that fold's training molecules only, the 2,000-feature budget cut, four datasets,
  the two noise metrics at the outliers and gaussian conditions at level 1. Ran 2026-12-03 to
  `/data/stat-ecr/scat9264/cliff_tbd2_3fold` and `_1fold`, 1,764 and 588 rows.

# Paper 2

## Takeaways: pointer to the inventory

Held open until the experiment inventory below is filled in. What survives from the
thesis chapter is:

## opig_generator_scoring_swap: the generator set-up and molecule counts

  in its loop, and convention hands that predictor one fingerprint. The generator is
  REINVENT 4 \citep{Loeffler2024}, pinned at one commit, its published reinforcement
  learning configuration copied in unedited and called through its own ExternalProcess
  scoring plugin, so no line of it differs between the four predictor feature sets and only the
  predictor's features change. Four such feature sets, same model class (LightGBM), same molecules, same generator settings:
  ecfp4 at full width as the control, the blueprint the search picks, a random Gaussian
  matrix of the same width as that blueprint, and the single view that scores
  best alone. The predictor is fitted on hERG $K_i$ (1,412 molecules) and steered to
  maximise predicted pKi. The molecules that come out are judged by a separate model
  fitted on the hERG blocking set (7,772 molecules), with the 166 molecules the two sets
  share removed first, so the model that steers is never the model that judges. The
  blueprint is credited over the random matrix of the same width or not at all. REINVENT's
  own three published scoring components stay in all four; each adds one predictor
  beside them. Source opig_generator_scoring_swap, built 2026-09-28, not yet run.

## opig_modnet_feature_scores and opig_modnet_hybrid_features: what is recorded, the two environments

  its error compare under the same measure. Run on the Matbench v0.1 tasks on Matbench's
  own five folds, with MODNet's network, its settings search and all features ranked held
  the same as the published run (b04). MODNet's own rule of dropping a feature whose
  mutual information with itself is below 0.2 is swept on and off, and its published
  setting -- mutual information with the pair scores read from the file computed on
  Materials Project -- is run as the reference. Recorded per task, fold, input, measure
  and setting: test-fold MAE, how many features were ranked, and the 100 top-ranked
  feature names, so two measures can be compared by what they pick.
  The hybrids are c02's, built into feature files per fold by
  opig_modnet_hybrid_features.py: MODNet 0.1.12 needs numpy 1.19 and runs in its own
  environment, so the features pass between the two as files, and the train and test
  indexes are checked against Matbench's folds. It reads c02's cached search rather than
  searching again, so c02 must have run on these tasks first. Server only.
  Source opig_modnet_feature_scores and opig_modnet_hybrid_features, both built
  2026-11-01, not yet run.

## opig_scaffold_hybrid: how it runs on each fold

  the two. Scoring them alone, against those ten, is the supporting number. Run on
  the three of its four datasets that this paper keeps: flab_expression_koenig and the
  two Adams scans. flab_binding_koenig is conditional on its runs finishing, so it is
  added only if they do. Per outer fold, one search on that fold's training samples over the twelve
  views on the dataset's search grid, then per decided model the 2 best single
  views and the 2 best hybrids, each fitted on the training samples and scored on
  the held-out samples, plus each mutation-difference view alone with its rank
  among every view the search scored. The per-view feature count has
  been recorded since 2026-10-05, which is what makes the kept question answerable; it
  was dropped on 2026-09-11 when it was not. Source opig_scaffold_hybrid, not yet run.

## opig_trastuzumab_enrichment: the state of its files

  Source opig_trastuzumab_enrichment, never run: its partial file holds a header line and
  no rows. Its datasets were cut on 2026-10-08 and are back in both papers' dataset lists
  as of 2026-11-01.

## s03: the training-sample half

  The file measures the same thing on the training samples, which are the samples the selection
  was fitted on. The training-sample half is dropped (Adelaide, 2026-11-02).
  Source s03.

## meta_learner_own_hybrids: the fold procedure and settings

  The outer held-out fold is left out of everything until the final score, and it is the
  meta-learner's test set. On the remaining folds, the inner hybrid search finds each
  model's best blueprint. That blueprint is run once on all the remaining folds, which gives one
  fixed feature set per model. Every fit of that model then uses those fixed features:
  on inner folds, for the predictions the meta-learner trains on, and on all the remaining
  folds, for the predictions on the outer held-out fold (Adelaide, 2026-11-05).
  The blueprint, the fixed features and the top-5 pick have seen the labels of the inner
  held-out folds whose predictions the meta-learner trains on, and the Methods section
  says so.
  Minimum 500 samples for a dataset to qualify (Adelaide, 2026-11-05).
  Inner folds: 5 (Adelaide, 2026-11-05).
  Net sizes: (64, 32) and (512, 256, 128) beside the shipped DNN (Adelaide, 2026-11-05).
  Compared with (Adelaide, 2026-11-06): the best single model's hybrid, the plain average of
  the 5 predictions, c11's ensemble, and the best model and base view pair.
  The meta-learner that counts has the best cross-validated score on the training folds;
  all are reported (Adelaide, 2026-11-06). The test set is the outer held-out fold. Datasets
  are chosen from c02's results and the recorded search hours (Adelaide, 2026-11-06).
  Source meta_learner_own_hybrids (tests/experiments/papers/), built 2026-11-05, not yet run.

## Results: pointer to the inventory

Headings state the finding. To be written from the inventory below.

## Experiments she dismissed

## Experiments she dismissed

Do not bring one of these back unless she asks.

- c13, skipped by her on 2026-10-09. Her words on what the experiment should be, date not
  recorded: "Forward compatibility was supposed to showcase what happens when a super
  powerful new representation/model comes out. Specificially new models who's embeddings can
  be used as representations." and "It should be able to run this experiment for recently
  published new embeddings. With the embedded features and without."
- c14, not used in the thesis (2026-10-09).
- c20, never in the run list, "not important" (Adelaide, 2026-10-31).
- c31 and c32, dropped 2026-11-01. c18 covers drawing from several views against
  the best single one, and the allocation methods are read from the per-fold searches.
- c43, deleted 2026-11-01. Its measurement of the condensed-graph features a hybrid picks,
  scored alone, is in opig_cgr_comparison.
- Five OPIG experiments cut from both papers (Adelaide, 2026-11-02). opig_ginkgo_developability:
  c02 runs the Ginkgo sets on the competition's own folds. opig_graphinity_ddg: binding free
  energy is in c02's dataset list. opig_humanness: c02 covers antibody humanness.
  opig_kingsmith_component_splits. opig_scaffold_similarity: nothing is scored on held-out
  samples, and its two mutation-difference views reach this paper through
  opig_scaffold_hybrid.

## Experiment inventory (Paper 2)

## Experiment inventory

One bullet per experiment: what it found, whether it reached the thesis, and whether it
should go to the paper. Being filled in from the result files now.

Only four complexity experiments are cited anywhere in `thesis.tex`: c04, c06, c09 and
c23. Coverage is thinner than the folder listing suggests — the run ledger counts
(dataset, condition) units, and for several experiments most units are pending.

<!-- TODO: fill this list, then decide the takeaways from it. -->
