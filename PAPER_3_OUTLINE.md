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

- The six noise conditions and the seven flip rules, with the unit of each level.
  (Note 2026-12-16: the six regression conditions are now gaussian, outliers on a 5 per cent
  share, outliers on that share alone, the grouped shift, censoring at a reporting limit, and
  the shift applied to a 10 per cent share -- `PAPER3_KIND_ORDER` in
  `tests/experiments/papers/plan.py`. The sparse d-prime condition is out and the outlier-only
  condition is in, Adelaide's "okay then test it only with that condition, whats the problem?",
  because the formula predicting a detector's score from the size of the injected noise assumes
  the molecules outside the damaged share kept their labels and that is the only condition where
  it is true. The flip rules are seven, not five: the grouped flip was built 2026-12-16 as the
  classification parallel of the grouped shift, so classification now runs uniform, class
  imbalance, binary asymmetric, instance noise, class dependent, confusion directed and the
  grouped flip.)
- The detectors: what each reads and what it scores.
- The mitigation methods, by what selects the molecules and what is done to them.
- Noise-robust training (changing the model instead of the labels), and the nine methods for learning with noisy labels.
  (Note 2026-10-29: the method called uncertainty curriculum is renamed self-paced learning.
  Two variants that use the network's uncertainty were tried on one fold each of three
  datasets and dropped 2026-10-30. Note 2026-10-30: contrast-to-divide is renamed Jo-SRC
  weighting, Jo-SRC's noisy-sample test used as a weight; Jo-SRC as published was built and
  cut, both regression forms of its clean test losing to the plain DNN under noise on one fold
  of hERG Ki and logD. Note 2026-10-31: repeating find-and-delete (the trimmed refit) is cut
  from the detector-by-cleanup experiment; it raised the top score no more often than
  deleting the same number at random.)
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
  Her two lists of methods that raised the top score are section `#s6` of
  `~/Documents/ch7_noise_methods_audit.html`: list 1 under at least one noise condition other
  than censoring, grouped by cleaning, selection and training; list 2 under censoring only,
  as one group.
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
  The other datasets in `NEW_DATASETS.md` are out of the cliff work too (Adelaide,
  2026-11-04). Kepler and DroneRF have nothing outside their own features to measure
  similarity with. ProteinGym has sequence edit distance as a reference and the same
  objection as the antibody sets. Of Matbench's six targets, the measured band gap over
  4,604 compounds is the one that could test whether a cliff definition travels outside drug
  discovery, and it was not taken up.
  Everything in the repository that touches activity cliffs is handled in one thread, s04 and
  s12 included (Adelaide, 2026-11-02).
  Two rules fixed on 2026-10-06 and not reopened. Two measurements of the same molecule are never a
  cliff pair. And in s04 the cliff set is built per outer fold from that fold's training
  molecules only, with a held-out molecule counting as a cliff when at least two training
  molecules similar to it differ in label by more than the gap, so no held-out label is read;
  s12 shares the same two calls.
  The trastuzumab--HER2 folds group the CDRH3 loops at 80 percent identity
  (single linkage, so every near-identical loop stays on one side), after
  \citet{Chinery2024}'s clonotype split: they report their main result on a random
  70:15:15 split and, beside it, a split by clonotype, clustered by V and J gene and by
  70 percent identity across the CDRH3. Every variant here carries trastuzumab's V and J
  genes, so only the CDRH3 rule applies, and a random split is not used anywhere in this
  work except the two Adams scans (below). The one deviation is the threshold, and the Methods section states it with the
  reason: at 70 percent (at most 3 of the 10 loop positions differing) the groups merge
  into one group holding 3,950 of the 5,000 variants, and the five folds then hold out 1,
  242, 266, 278 and 4,213 variants. At 80 percent the largest group holds 284 variants,
  there are 3,039 groups, and the folds hold out 740 to 1,354 variants with the binding
  share between 0.29 and 0.39. It is also the threshold the CDR3 flexibility sets use.
  Grouping instead on the number of changed residues, which the folds did until
  2026-11-02, held out 13 to 3,035 variants per fold with the binding share running from
  0.92 at three changes to 0.16 at ten. \citet{Chinery2024} report the same imbalance in
  the full library and treat the number of changes as a shortcut a model can take,
  reporting precision per count on the random split's test set rather than splitting on
  it. Scores are still reported per number of changes under this grouping.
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
- **The same correlation with the distance measured in a hybrid.** The measurement above,
  repeated with the distance taken in a hybrid the search returned, at each of the dataset's
  budgets and under each of the dataset's distances. Each side is scored twice, once on the
  features as they are and once with every feature multiplied by its importance.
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
- **Ten numbers from the similarity suite, with the hybrids as the candidates.** The two
  entries above measure one thing, the correlation between distance and label difference, in a
  single representation and then in a hybrid. This entry widens the measurement to every metric
  the similarity suite holds and narrows the spaces to hybrids, so the hybrids are compared
  with each other rather than with a single representation. Every candidate is scored on the
  same molecules and folds, that fold's training molecules only (Adelaide, 2026-11-16: "Over
  that 80").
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
  Source s05.
- **The number of features a model predicts best at, against the number distance follows
  the label difference best at.** The sweep is the question, so both sides are swept over
  the number of features: the dataset's two downstream models on their own hybrids at each
  budget, scored on the held-out molecules in the dataset's own metric, and the top hybrid at each budget from the
  kNN search, scored by the correlation in the s01 and
  s02 entries above.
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
- **Multiplying each feature by its importance, in the four things that read a distance.**
  Small, one entry. Nearest-neighbor prediction, a Gaussian process, a support vector
  regressor, and the dataset's two models given four added features read off each molecule's
  neighbors, each fitted twice: on the scaled features, and on the same features with every
  feature multiplied by its importance. Same features, same number of features, same fold
  and same setting on both sides, so the comparison carries none of the caveats the entries
  above carry.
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
- **Which search every hybrid in this paper came from (Adelaide, 2026-12-16).** Paper 2's
  search-setting section is where the three searches are compared and that table is not repeated
  here. What this paper states: the complete space with no pruning and the complete space with the
  calibrated pruning schedule ran once per dataset as that comparison, her "yea I need pruned"
  settling which of the two the runs read. Every search after it -- one per damaged-label pass of
  the noise work, and the cliff work's own -- ran in a reduced space derived from that dataset's
  own completed search, because a regression dataset carries 226 damaged-label passes across the
  five noise experiments and searching each one in the complete space is not affordable. The
  reduction keeps, per axis, the values that reach within a cutoff of the best score at any
  budget, and the cutoff comes from a sweep over stored results that refits nothing, following
  `tests/experiments/framework/F33_PRUNING_PROCEDURE.md`. The reduced search is reported in
  Paper 2's table with the same two numbers as the others: its shortfall against the complete
  space's best, and the share of the complete space's gain over the best single representation
  that it keeps. The cutoff is not chosen yet.
- Where the code does not compute the published method of the name it carries.

**Results**

Headings state the finding. The sections below are the results, one heading each, in this
order.

**What a distance can do before any detector runs**

The setup for everything that follows. Short: six tables and the paragraphs beside them.

- **One short table and one sentence, the premise the rest of the section is measured
  against.** The highest correlation any single representation and distance reaches on each
  dataset, with its spread across folds, grouped by domain. In the thesis run these ran from
  0.0155 Spearman on SMAC colloidal stability to 0.3885 on antibody humanness, median 0.1387
  over 18 datasets, with 6 of the 18 below 0.10 and eight datasets carrying at least one
  representation at zero or negative, all eight antibody sets. Small molecules: QM9 0.2789,
  Caco-2 0.2292, LogD 0.1470, hERG $K_i$ 0.1170, hERG blocking 0.0412. On the small antibody
  sets the spread across folds is as large as the number: anti-coronavirus binding 0.0942,
  spread 0.1002. Source s01.
- **Table, one row per dataset, the correlation in the hybrid against the correlation in one
  representation, plus one short paragraph.** Both sides with plain features and both sides
  with features multiplied by importance, in separate blocks, and a column for the number of
  features on each side. The paragraph covers how the correlation moves as the hybrid is
  given more features. In the thesis run the hybrid was ahead on 16 of the 17 datasets that
  ran, hERG $K_i$ 0.0729 to 0.2625 under Manhattan distance, and anti-coronavirus binding
  was the exception; against the single representation whose own correlation is highest it
  was lower on Caco-2, anti-coronavirus binding and expression titer, and on LogD and QM9
  multiplying a single representation's features by importance reached a higher correlation
  than the plain hybrid. In the thesis this is `tab:distance_tracks_activity`. Source s02.
- **Two tables, both one row per candidate hybrid: the four metrics that evaluate a
  similarity space, then the diagnostics.** One row is one candidate, so each table is twelve
  rows, and the number of folds behind each column is stated in the caption because it is not
  the same on every dataset. The first table is blocked by metric, since the four are in
  different units. The second holds the diagnostics: agreement with ECFP4 Tanimoto, cliff
  AUROC, and the share of the lost score won back on each of the three training sets of the
  put-back test. Neither table ranks a candidate on a diagnostic.
  Measured 2026-12-03 on four datasets, three folds on hERG $K_i$ and Caco-2 and one on QM9 and
  LogD. The searches given only the binary representations lead on all four datasets under both
  the cliff AUROC and the nearest-neighbor Spearman reading: on hERG $K_i$ the lowest of those
  six candidates is 0.7368 AUROC against 0.6853 for the highest candidate searched over the
  whole representation pool. The kNN search is the only candidate that beats them anywhere, on
  LogD nearest-neighbor Spearman 0.8088 against 0.7892, and it does not beat them on the same
  dataset's cliff AUROC, 0.5351 against 0.6242.
  The paragraph's own finding, and the reason this entry is in a noise paper: the metrics
  measured with no noise injected separate the candidates widely, and the ones measured with
  noise injected barely separate them at all. On Caco-2 the cliff AUROC runs 0.7628 to 0.6274
  across the twelve candidates and the AUROC for finding the damaged molecules runs 0.7521 to
  0.7246; on LogD the latter runs 0.7583 to 0.7393 and puts the candidates in a different order
  from every other metric. That is the same statement as this paper's sixth takeaway, reached by
  a second route: the space matters for prediction and hardly at all for finding wrong labels.
  Source: `tests/experiments/cliffs/hybrid_metric_scores.py`.
- **Table, one row per dataset and downstream model, blocks by metric, plus one short
  paragraph.** Predicting each molecule from its nearest training molecules in the hybrid's
  features against the same in the best single representation's, in the dataset's own
  metric, at the setting fixed in advance and at the setting chosen per fold, both readings
  in the same table. The paragraph states the split by domain, small molecules against
  antibodies, and the number of options each side chose from under
  the second reading. Binding free energy is reported as its five folds, not their mean.
  In the thesis this is `tab:nearest_neighbour_prediction`, which gives one reading per
  dataset. Source s05.
- **Table, one row per dataset and downstream model: the number of features that predicts
  best and the number that tracks the label difference best, plus one short paragraph.** The
  paragraph gives the direction and how wide the gap is, and states whether the two sides
  were swept over the same budgets. In the thesis run, where they were not, the two
  disagreed in 149 of 184 comparisons and prediction wanted more features in 158 of 184, the same
  number in 22 and fewer in 4; MDR1--MDCK efflux predicted best at 1,000 to 2,000 features
  and tracked best at 100 to 250, and AC-SINS predicted best at 2,000 and tracked best at 50
  to 100. The usable statement is that a hybrid built to predict well is not the hybrid to
  measure distance in, and the gap is hundreds of features wide. Source s08.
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
methods were tried under clipping and nothing else, which the paper states as that. They are
list 2 of section `#s6` of `~/Documents/ch7_noise_methods_audit.html`: constant lift,
truncated-normal mean, censored EM, own lift, and delete clipped. Winsorising is not one of
them; it is in list 1, having raised the top score under other kinds of damaged label as well,
and `n46` runs it under clipping alongside these five. The XGBoost accelerated-failure-time
interval model she took off list 2.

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

- Noise grid decisions of 2026-11-04 (noise conditions cut, the first base representation and the hybrid only, checks after
  results) are in `PAPER_3_NOISE_EXPERIMENTS.md`. Checked in the code 2026-11-17: the three
  cut noise conditions are `noise_helpers.PAPER3_CUT_CONDITIONS` (commit 031f4535), and
  `noise_helpers.level0_owner` with the
  variant cleanups run under `KIRBY_N44_SECOND_RUN` are in commit b497ba42. The ledger units that run
  the full noise grid, `PAPER3_FULL_GRID_NOISE` in `tests/experiments/papers/plan.py`, are
  uncommitted edits, as is the time recording in the two cliff experiments.
  (Note 2026-12-16: n15, n20 and n36 are deleted from the experiments ledger, Adelaide's "okay
  then delete them from the ledger", because her standing rule of the same day is "many
  experiments were cut - if they're not mentioned in the outline DO NOT run them" and none of the
  three is named here. They stay in `noise_helpers.SINGLE_DATASET_EXPERIMENTS` and can be run by
  hand. The "Repeat measurements on hERG IC50" bullet under effect by dataset still has a
  producer without n36: n43, n45, n46 and n47 each build that dataset's replicate groups and n45
  loads its measurements.)
  The inputs changed on 2026-12-01 (Adelaide: "let's add second hybrid to that list, for
  everything. Considering those were the results"): `MODEL_INPUTS` is now
  `('base_1', 'hybrid', 'hybrid__general2')` in n44, n45 and n46, n43 and n47 already carried
  the second hybrid, and the cut of the second base representation stands. Any n43 to n47
  result or checkpoint written before that date has a different input list in its
  fingerprint, so it does not resume.
  Open per `PAPER_3_NOISE_EXPERIMENTS.md`: the grid review.
  Two of the three that stood here are closed, both 2026-12-16. n43 keeps `weighted_hybrid`, her
  "yes it should be tested", so it stays one of the five feature spaces the nine noise-aware
  training methods are fitted on. And the cut of the second base representation does cover the
  spaces where neighbors are found, her "cut it", so `base_2` and `base_2_aug_uncapped` leave
  `similarity_space.GROUP_SPACES['full_knn']`.
- s09 — has never run; no folder exists. It fits nothing and assembles the per-fold
  hybrid-minus-representation tables from s02, s04, s05, s06 and s08, which is the shape
  every similarity table in this outline takes. Two changes needed: s04 and s06 are not in this paper, so those inputs become optional rather than required, and it pairs each
  hybrid with the single representation its input chose, so s02's change of that choice has
  to land before s09 reads it.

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

<!-- TODO: no published method confirms that a pair is really an activity cliff, and the
     paper should say so where it introduces the cliff work. Searched 2026-11-04. What the
     literature does instead is curate the data BEFORE detecting cliffs, so that false
     cliffs are prevented rather than tested for: equilibrium constants only and never
     IC50, Ki and Kd pooled, because mixing assay types manufactures cliffs out of unit
     differences; censored values dropped, since a bound has no gap; records carrying
     ChEMBL's own data-validity flag excluded; a potency gap of at least two orders of
     magnitude for a "high-confidence" cliff; and, in van Tilborg et al. 2022, a compound
     dropped when the standard deviation of its own repeat measurements exceeds 1 log unit,
     which removed about 4.33% of their molecules over 30 targets. Applied to this paper's
     hERG IC50 that rule drops 69 of the 1,218 molecules measured more than once, 5.67% of
     those and 0.70% of all 9,802 (measured 2026-11-04). The only validation of a cliff in
     the literature is prospective: the SAR Matrix method predicted an MMP-1 cliff, the
     compounds were synthesised and retested, and the predicted partner came out 60-fold
     more potent. Not available here. The consequence for this paper: the test of whether a
     cliff definition works has to be functional -- does naming those molecules improve a
     cleanup, against putting back the same number at random -- and that is not a weaker stand-in
     for an established method, because there is no established method. -->

## Open questions

**A pair whose potencies differ by exactly the gap is a cliff pair (Adelaide, 2026-12-16: "in").**
Dablander et al. 2023, the paper the matched-pair definition here comes from, calls a pair an
activity cliff when the two potencies differ by at least a factor of 100, and a factor of 100 is 2
log units, so a pair sitting exactly on the gap is in. The wider cliff literature uses "at least
two orders of magnitude" as well. The code tested a strict "more than the gap"
(`cliff_rules._far`), so the dopamine D2 set's own loader counted 460 cliffs where the definition
counted 456, four pairs apart. **Every cliff count written down before 2026-12-16 used the strict
test and may be low, the counts in the two notes below included.**

<!-- TODO: the published similarity cutoff finds almost nothing on this paper's datasets,
     and the paper has to say so. Measured 2026-11-02 by the threshold sweep in
     tests/experiments/noise/cliff_census.py --sweep, 2,100 settings per dataset, written up
     in thesis_provenance/CLIFF_DEFINITIONS_2026-11.md section 3c. At the usual ECFP4
     Tanimoto 0.90, with the activity gap at twice the labels' median absolute deviation:
       hERG Ki, 1,412 molecules: 103 of 996,166 pairs similar, 5 cliff pairs, 0.6% of molecules
       Caco-2, 2,158 molecules: 143 of 2,327,403 pairs similar, 7 cliff pairs, 0.6%
       MDR1-MDCK, 2,641 molecules: 6 of 3,486,120 pairs similar, 0 cliff pairs, 0.0%
     MDR1-MDCK has 2,318 Bemis-Murcko scaffolds for 2,641 molecules, close to one each.
     Taking the most similar 1% of pairs instead gives thousands of pairs on all three, but
     the cliff share then runs 30.5% / 74.5% / 88.9% of molecules. Both halves of that belong
     in the paper: the fixed cutoff is comparable across datasets and nearly empty, the
     per-dataset cutoff is usable and no longer means the same thing on two datasets. -->
<!-- TODO: activity cliffs. The ECFP4 Tanimoto 0.55 test calls 1,740 to 3,056 of
     Buchwald--Hartwig's 3,057 training molecules cliff molecules, and 19 of QM9's 7,982.
     Buchwald--Hartwig is out of this paper since 2026-11-02.
     Random put-back cannot run on Caco-2, hERG blocking or LogD. Redefining a cliff in
     a hybrid distance needs two decisions the code leaves open: what threshold means
     "similar" in that distance, and whether the molecules put back may come from the same
     features the detector reads. -->
<!-- TODO: stored confident-learning results predate the 2026-10-29 fix. -->
<!-- TODO: the nearest-neighbor Shapley value is the one detector above chance under
     clipping on every dataset tested, and was never used to clean. -->
## What the literature gets on cliff classification

Searched 2026-11-28, sources and the full write-up in
`thesis_provenance/LITERATURE_SEARCH_TBD7_2026-11-28.md`. Her instruction in the same message:
"I meant those SOURCES need to go in paper 3 outline."

No published work trains a classifier on MoleculeACE's per-molecule cliff flag. Every cliff
classification paper found labels a pair of molecules drawn from matched molecular pair
analysis, and MoleculeACE's own paper uses the per-molecule flag only to split test molecules
in two and report potency error on each half.

Under leakage control, which here means the same molecule never appears in both a training
pair and a test pair, the published Matthews correlation for that pair task is about 0.5 or
below. Across 100 activity classes a support vector machine was preferred overall "though by
relatively small margins", deep learning gave no clear advantage, XGBoost was poor, and the
median Matthews correlation reached about 0.5 — Tamura, Miyao and Bajorath,
*J. Cheminform.* (January 2023), https://link.springer.com/article/10.1186/s13321-022-00676-7.
That study's 100 activity classes are its own; it does not use MoleculeACE's 30 targets. A
2026 study on bioactivity profiles puts random forest, XGBoost and support vector machine
between 0 and 0.5 — https://link.springer.com/article/10.1186/s13321-026-01210-9. The older
support vector machine accuracies of 80 to 90 per cent were obtained where that same molecule
could appear on both sides; a leakage-controlled kinase analysis finds that without it, cliff
prediction from chemical structure is low or moderate at best —
https://pubmed.ncbi.nlm.nih.gov/42612264/.

Three ways the published work turns a pair into one input for a classifier. A twin network
with shared weights encoding each molecule —
https://research.latinxinai.org/papers/icml/2024/pdf/Cesar_Valdez.pdf. A support vector
machine with a kernel built for matched molecular pairs —
https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8401777/. Or the difference of the two
molecules' vectors, which Dablander et al. call "consistently inferior to ECFPs and GINs at
both QSAR-prediction and AC-classification" — https://arxiv.org/pdf/2301.13644.

This repo's own run of 2026-11-27 covers all 30 MoleculeACE targets and is per molecule, not
per pair: median Matthews correlation 0.4464 for random forest on `ecfp4_count` against 0.3107
for ECFP4 Tanimoto 0.55 with the gap at twice the median absolute deviation. The numbers and
how they were aggregated are in `AC_GRID_TEST_PLAN.md`, section TBD7.

Her decisions of 2026-11-28, her words: "Let's definitely test SVM, maybe with some
hyperparameter tuning" and "obviously I'll want to try this with hybrids in the full set of
experiments, my hope would be it works better with hybrids".
