# Notes behind the Paper 2 and Paper 3 outlines

Where the numbers, dates, file paths, function names and table labels behind the two outlines
are kept.

Each section below is the text as it stood in the outline on 2026-12-16 (commit 078cb438),
copied word for word. Where the outline kept a shorter version, the full text is here.

The earlier file of this name, 2,027 lines, was deleted on 2026-11-17 and is not copied back:
`git show a929a144^:PAPER_OUTLINE_NOTES.md`.

The numbers of the hybrid comparison of 2026-12-03 are provisional: that comparison re-runs once
its list of coefficients is decided (`PAPER3_IMPLEMENTATION/10_check_these_against_the_code.md`,
C6).

# Paper 3

## Where her two lists of methods that raised the top score are kept

  Her two lists of methods that raised the top score are section `#s6` of
  `~/Documents/ch7_noise_methods_audit.html`: list 1 under at least one noise condition other
  than censoring, grouped by cleaning, selection and training; list 2 under censoring only,
  as one group.

## The trastuzumab--HER2 folds (Paper 3)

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

## Which search every hybrid in Paper 3 came from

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

## Results, s01: the thesis-run correlations

  dataset, with its spread across folds, grouped by domain. In the thesis run these ran from
  0.0155 Spearman on SMAC colloidal stability to 0.3885 on antibody humanness, median 0.1387
  over 18 datasets, with 6 of the 18 below 0.10 and eight datasets carrying at least one
  representation at zero or negative, all eight antibody sets. Small molecules: QM9 0.2789,
  Caco-2 0.2292, LogD 0.1470, hERG $K_i$ 0.1170, hERG blocking 0.0412. On the small antibody
  sets the spread across folds is as large as the number: anti-coronavirus binding 0.0942,
  spread 0.1002. Source s01.

## Results, s02: the thesis-run correlations and table label

  given more features. In the thesis run the hybrid was ahead on 16 of the 17 datasets that
  ran, hERG $K_i$ 0.0729 to 0.2625 under Manhattan distance, and anti-coronavirus binding
  was the exception; against the single representation whose own correlation is highest it
  was lower on Caco-2, anti-coronavirus binding and expression titer, and on LogD and QM9
  multiplying a single representation's features by importance reached a higher correlation
  than the plain hybrid. In the thesis this is `tab:distance_tracks_activity`. Source s02.

## Results, the hybrid comparison: the numbers of 2026-12-03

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

## Results, s05: table label

  the second reading. Binding free energy is reported as its five folds, not their mean.
  In the thesis this is `tab:nearest_neighbour_prediction`, which gives one reading per
  dataset. Source s05.

## Results, s08: the thesis-run counts

  were swept over the same budgets. In the thesis run, where they were not, the two
  disagreed in 149 of 184 comparisons and prediction wanted more features in 158 of 184, the same
  number in 22 and fewer in 4; MDR1--MDCK efflux predicted best at 1,000 to 2,000 features
  and tracked best at 100 to 250, and AC-SINS predicted best at 2,000 and tracked best at 50
  to 100. The usable statement is that a hybrid built to predict well is not the hybrid to
  measure distance in, and the gap is hundreds of features wide. Source s08.

## The published similarity cutoff and the 0.55 cutoff: the counts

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

# Paper 2

## Internal evaluator: the size of the differences, table label (c23)

  running its own per-fold search. On small molecules the settings sit within 0.005 of
  each other; on antibodies they differ by up to 0.08 Spearman in no fixed direction,
  less than the spread across folds. So the search uses the cheaper evaluator. Table in the
  supplement, as the thesis has it in `app:add:evaluator`. Caveat beside it: each
  setting picks its own budget, so two things differ at once. Source c23.

## Allocation method: what it replaced and where it is read

  the five allocation methods rather than fixing one. Decided 2026-11-01, in place of c31
  and c32. Source: the per-fold searches, namespace `ocv<n>f<i>s42`.

## What justifies the search space: the provisional table, how the reduced search is made, the caveat about compute

- **What justifies the search space the runs use.** Each dataset was searched four ways on
  the same folds: the complete space with no pruning (full), the complete space with the
  calibrated pruning schedule (pruned), the engine's reduced lists (fast), and a space reduced
  for that dataset alone off its own completed search. Fast holds one
  importance method of the three and two representation counts of the four; pruned holds all
  of them and deletes losing values after the search's own inner folds 0 and 1. Measured on
  fold 0, 15 datasets, 2 downstream models and 8 budgets each. ⛔ PROVISIONAL NUMBERS. Every
  value below was read on 2026-12-15 out of the papers run while it was still going
  (`run_2026_11_03`), from fold 0 only and from the 15 datasets that had finished all three
  searches by then. It is here to show the shape of the comparison, not as the paper's table.
  The paper's table is rebuilt from the finished run over all five folds and every dataset,
  and no number below is quoted until that happens. Compute is the summed fit time
  of every configuration the fold evaluated, as a percentage of full's. The drop is the mean
  shortfall against full's best score at the same model and budget, as a percentage of full's
  mean best score on that dataset, so a positive number is worse than full in every metric.
  One row is one dataset.

  **The per-dataset reduced search, added 2026-12-16.** Her words: "based on a set of input
  hybrid searches (I'll input the search results across budgets for the top two models) / Run some
  kind of pruning step (inspired by the pruning I already have) ... / Create a custom fast search
  for that dataset for these additional searches", and "I did this manually with my thesis / But I
  want to be able to look at the results like pruning and say hey, these things dont need to be
  searched, let's not search them for this dataset bc it's a waste of time".
  It reads that dataset's own finished search -- every configuration scored, both downstream
  models, every budget -- and refits nothing. Per axis separately, it drops the values that never
  reach within a cutoff of the best score at any budget, and what survives is that dataset's
  reduced space. The cutoff comes from a sweep following
  `tests/experiments/framework/F33_PRUNING_PROCEDURE.md`, whose first step is the only one that
  costs compute and is already paid for by the finished search; the rest replay stored results.
  The cutoff is not chosen yet, so the table's three reduced-search columns -- its compute as a
  percentage of full's, its drop, and its keeps -- are empty.
  Why it exists: a Paper 3 regression dataset carries 226 damaged-label passes across the five
  noise experiments and each pass searches on its own damaged labels, so the complete space would
  run 226 times per fold.
  **What the paper says about when each search ran (Adelaide, 2026-12-16).** Full and pruned ran
  once per dataset, as this comparison. Every search after it -- the noise conditions and the
  cliff work -- ran in the reduced space.

  **⛔ A caveat for whoever rebuilds this table.** The compute column is the summed fit time of
  every configuration the fold evaluated. It is not the papers ledger's hours. The ledger records
  `seconds` as wall clock around the whole unit (`papers/ledger.py:541`), which includes loading
  data and building representations, and the four searches share one cache by symlink
  (`prepare_cache`, same file), with representations absent from `FRESH_CACHE_ENTRIES`, so
  whichever search ran first on a dataset paid to build them. A wall-clock table built from the
  ledger on 2026-12-16 appeared to show pruned costing twice full on CDR3 flexibility, 1.95 h
  against 0.95 h per fold, which is that representation build. Pruned searches full's own space
  and deletes as it goes, so it cannot cost more than full.

  | dataset | metric | best single representation | full best | full compute, h | fast compute | fast drop | fast keeps | pruned compute | pruned drop | pruned keeps | reduced compute | reduced drop | reduced keeps |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | abagym_Ang2 | spearman | 0.6282 saprot | 0.7496 | 4.89 | 4% | 12.2% | 31% | 70% | 0.0% | 100% | | | |
  | abagym_EGFR | spearman | 0.3866 mutation_features | 0.3810 | 3.61 | 7% | 8.6% | full loses to the rep | 60% | 0.6% | full loses to the rep | | | |
  | abcov_kd | spearman | 0.3839 abroberta | 0.5252 | 1.11 | 11% | 9.2% | 81% | 68% | 0.0% | 100% | | | |
  | adme_hlm | rmse | 0.4719 pdv | 0.4368 | 17.06 | 5% | 0.8% | 100% | 75% | 0.0% | 100% | | | |
  | cdr_flexibility_h3 | auc | 0.6825 esm2_concat | 0.7325 | 1.49 | 9% | 9.1% | below the rep | 72% | 0.0% | 100% | | | |
  | cdr_flexibility_l3 | auc | 0.8064 ablang2 | 0.8601 | 1.06 | 14% | 2.7% | 69% | 54% | 0.0% | 100% | | | |
  | chembl_qsar_fxa | rmse | 0.9016 ecfp4 | 0.9066 | 14.43 | not comparable | 2.4% | full loses to the rep | not comparable | 0.0% | full loses to the rep | | | |
  | chembl_qsar_mpro | rmse | 0.6352 mhg_gnn | 0.6069 | 10.12 | 11% | 1.0% | 93% | 98% | 0.0% | 93% | | | |
  | ddg_combined | spearman | 0.3139 esm2_wt_delta | 0.4434 | 1.41 | 7% | 26.5% | 62% | 78% | 0.2% | 100% | | | |
  | ginkgo_acsins | spearman | 0.5076 igt5 | 0.5809 | 1.41 | 6% | 2.3% | 100% | 52% | 0.1% | 100% | | | |
  | ginkgo_colloidal | spearman | 0.4658 prot_t5 | 0.4682 | 0.83 | 6% | 11.6% | below the rep | 63% | 0.7% | below the rep | | | |
  | ginkgo_hic | spearman | 0.5550 esm2_concat | 0.6066 | 1.11 | 5% | 8.1% | 39% | 59% | 0.0% | 100% | | | |
  | ginkgo_titer | spearman | 0.3154 igt5 | 0.4159 | 1.18 | 8% | 15.7% | 47% | 59% | 0.5% | 100% | | | |
  | herg_ki | rmse | 0.5918 mhg_gnn | 0.5614 | 9.17 | 4% | 2.0% | 101% | 78% | 0.0% | 100% | | | |
  | humanness_therapeutic | auc | 0.9693 antiberty_cdr | 0.9781 | 3.01 | 8% | 0.2% | 81% | 66% | 0.0% | 100% | | | |

  The sentence the table supports: pruned returns full's own winning configuration -- the same
  importance method, allocation method, internal evaluator and representation count -- in 222
  of the 240 dataset, model and budget cells, for roughly two thirds of full's compute, and
  where it differs the shortfall never exceeds 0.7 per cent. Fast returns a different
  configuration in almost every cell, because its single importance method is lightgbm_gain
  and full's winner is deeplift or treeshap in most cells, and its shortfall reaches 26.5 per
  cent on ddg_combined. Of the 18 cells where pruned and full differ, 14 are at budget 500 or
  above, which is past the schedule's tail drop at budget 100. chembl_qsar_fxa's compute is
  marked not comparable because full's fold-0 distance search stored 1,080 configurations of
  1,800 and ran no similarity search, so the two searches summed different work. "Keeps" is each search's gain over the best single representation as a share of full's gain over it, so 100 per cent means the search bought the whole benefit the complete space found and a figure below zero means the search's best hybrid scored worse than one representation used alone. Separate from the search setting, on four of the 30 dataset and downstream-model pairs even the complete space does not pay on fold 0: abagym_EGFR with SVM, 0.3810 against the single representation's 0.3866 spearman; chembl_qsar_fxa with SVM, 0.9066 against 0.9016 RMSE; ginkgo_colloidal with SVM, ahead by 0.0024 spearman; and ginkgo_hic with the DNN, where fast falls below the single representation. That belongs in the results, not here.

## The two Adams scans: compute nodes and the counts behind the random folds

  The Adams scans are in (Adelaide, 2026-11-03); their searches run on ordinary compute
  nodes, never htc-g011, which restarted the thesis-run searches about every four hours.
  **The two Adams scans use random folds (Adelaide, 2026-11-03), the only random split in
  either paper.** They are 5,000 variants of one antibody, 4-4-20, carrying 1 to 3
  mutations each among 20 heavy-chain positions, so no grouping holds a mutation out:
  grouping on the set of mutated positions gives 267 groups on expression and 263 on
  binding, and in all five folds every held-out mutation also appears in a training
  variant. Joining any two variants that share a mutated position gives one group of 4,945
  of the 5,000. \citet{Chungyoun2024}, the benchmark these two files come from, splits
  them at random, and the Methods section says so and gives these counts.

## The trastuzumab--HER2 folds (Paper 2)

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

## Nucleotides: where the cut from 21 to 6 is recorded

  Nucleotides (Adelaide, cut from 21 to 6 on 2026-07-18, recorded in DATASET_STATUS.md):

## opig_shared_vectors_census: the thesis-run counts, the figure file, the faults

  On hERG $K_i$, ECFP4, atom pairs, PDV, Mordred and SMI-TED give the same 56 molecules
  identical rows, so joining any of those five leaves all 56 merged; the graph-kernel
  features merge 105 of 1,412, of which 49 are not stereoisomers; ChemBERT, GROVER,
  MHG-GNN, MoLFormer and GraphMVP merge none. Joining all of a dataset's views
  leaves no molecule merged. The error floor this sets is small -- at most 0.134 p$K_i$ on
  hERG $K_i$ against a label standard deviation of 0.915.
  **Every number in this bullet is from the thesis run and reruns.** Two faults apply to
  all of them: the DNN scores predate the clip of predictions to the training-label
  range, and a hybrid is built below its stated budget wherever importance reaches zero,
  so a budget label is not a width.
  **Figure:** the two hERG $K_i$ stereoisomers with identical ECFP4 vectors, from the
  thesis (`figures_code_input/herg_ki_ecfp4_stereo_pair.pdf`, thesis.tex:1049). They
  differ at the carbon bearing the amide nitrogen and are 1.14 p$K_i$ apart, so an ECFP4
  model can at best predict their mean and leave each one 0.57 p$K_i$ out. The panel
  below shows the 55 of 2,048 ECFP4 bits set in both.
  Two faults. Three datasets have hybrids that leave
  more molecules merged than all views side by side, and on one of those, 35 of
  35 hybrids do. And one field name holds two different quantities between the
  view rows and the hybrid rows, so those two columns cannot be compared as
  they stand. Source opig_shared_vectors_census: ten datasets complete, one errored, one
  partial, everything alphabetically after binding free energy never reached.

## opig_shared_vectors_remedy: the thesis-run scores and counts, the faults, the datasets

  On hERG $K_i$ (1,412 molecules, 5 folds, two models) the view being fixed is
  the graph kernel, which merges 105 of the 1,412 and scores 0.6109 RMSE with the support
  vector regressor. Two sets of partners were added, picked so that one of them cannot
  work. ecfp4 with mhg_gnn: mhg_gnn merges no molecule, so it can separate them, and the
  result is 0.5715 RMSE with 0 molecules still merged, lower on all 5 folds. ecfp4 with
  pdv: both ignore stereochemistry, so they cannot separate 56 of the merged pairs, and
  the result is 0.5755 RMSE with 56 still merged, lower on 5 of 5 folds.
  Both sets lower the error by about the same amount, and only one of them fixed the
  merging. On one fold the hybrid kept 244 of the graph kernel's 276 features and the
  count stayed at 105, so what changed came from the partners' features and not from
  dropping the graph kernel's own.
  Caveat to state: the count of merged molecules is over all 1,412, while the error is
  over the 282 held out, so the two numbers are measured on different molecules.
  **Every number in this bullet is from the thesis run and reruns.** Two faults apply to
  all of them: the DNN scores predate the clip of predictions to the training-label
  range, and a hybrid is built below its stated budget wherever importance reaches zero,
  so a budget label is not a width.
  Runs on Caco-2 and LogD as well as hERG $K_i$ (Adelaide, 2026-11-02), each with the
  same shape of pair: one that cannot separate the stereoisomers and one that can. On
  Caco-2 the view being fixed is the graph kernel, merging 203 of 2,158, and on
  LogD it is topological torsions, merging 675 of 5,028.
  Source opig_shared_vectors_remedy: hERG $K_i$ has 16 rows from the thesis run; Caco-2
  and LogD have not run.

## Results, c02: table label

  This is the thesis's `tab:hybrid_vs_best_single`, which gives means over five folds;
  show per-fold scores here, because the thesis carries the fold detail in prose and a
  paper has no room for that. Source c02.

## The three ChEMBL targets: the published error ranges

  \citet{Dablander2023}, whose Figures 4, 5 and 6 report mean absolute error across nine
  view and model combinations: dopamine D2 0.46 to 0.57 pK$_i$, factor Xa 0.58
  to 0.72 pK$_i$, SARS-CoV-2 main protease 0.42 to 0.55 pIC$_{50}$. Both numbers come
  from the same predictions, so this costs no extra run. Two sentences of caveat beside
  it: their folds are their own, not these, and mean absolute error is below RMSE on the
  same predictions, so the two columns of our own table are not a like-for-like pair.
  Every other dataset in the paper keeps RMSE alone.

## Antibody humanness: the thesis scores

  already solves the task, so the hybrid has nothing to add. In the thesis, best single
  against hybrid, mean over five folds: random forest 0.9659 against 0.9614 AUROC,
  XGBoost 0.9511 against 0.9555; germline identity alone gives 0.968. Say it as the case
  where the search has no headroom, not as a failure of the search. Not in Paper 3.

## Results, c04: how many datasets have results

  also works as a distance weighting. The thesis table shows 13 datasets; 20 have
  results. One sentence of prose beside it: the same weights permuted across the features

## c21: what the 10-06 run tested

  The 10-06 run tested the augmentation features on SMAC colloidal stability and HIC retention
  only, and there features from the decoy donors were admitted and features picked at random from the other views did as well as
  chosen ones, so nothing from that run is reported. Source c21.

## Results, c09: figure label

  recursive-elimination and random-feature comparators on the same axes. This is the
  thesis's `fig:best_number_of_features` and its antibody twin. The sentence: the
  held-out score barely moves across the whole budget range on most datasets, Caco-2 and
  LogD being the clearest. Source c09 for the curves, c02 for the per-fold picks, c17 for
  the comparators.

## Results, c17: table label

  wherever its feature cap lets it run, which is antibodies only. In the thesis this is
  `tab:method:feature_reduction` with mRMR in an additional file; here the comparison is
  one table and the curves are already in the figure above, so it needs no figure of its
  own. Source c17.

## Results, c11: table label

  row — so this is the ensemble winning, not the single views. Same shape as the
  thesis's `tab:method:ensembles`. Source c11.

## Results, c22: table label

  two or three. The thesis has this table as Additional file
  `app:add:hindsight_shuffle`. Source c22.

## c24: what the 10-06 run had

  (Adelaide, 2026-10-31).** The 10-06 run had only the three-fold search against the
  fold's own blueprint, which differ in training molecules and not in whose blueprint was
  applied, so nothing from it is a transfer result. In the thesis the fold-to-fold
  version is nowhere; the dataset-to-dataset version is opig_blueprint_transfer. Source
  c24.

## Results, c33: section label

  In the thesis this is the overfitting section (`sec:method:results_overfit`). Source c33.

## Results, opig_blueprint_transfer: the file listing the pairs

  and which do not, by domain, and whether a QM9 property carries into an assay. The
  pairs are `tests/experiments/blueprint_transfer_pairs.txt`. Source
  opig_blueprint_transfer.

## Needs work: c16, the results script, the bootstrap, c03 and the generator experiment

- c16 — the sweep values for the four families added on 2026-10-31 (LightGBM depth,
  XGBoost depth, DNN dropout, GP length scale at multiples of the square root of the
  number of features) were set by Claude, not by her, and have not run.

- `tests/analysis/paper2_results.py` is not written. One function per Results bullet,
  each reading that bullet's result files and printing the table or saving the figure the
  bullet describes. It takes the results folder as an argument and prints MISSING for a
  number the files do not hold. The script prints; she writes the findings. Nothing from it
  is written into this outline.

- Open: whether a bootstrap goes beside those numbers. 1,000 resamples of molecule groups
  is the form she is open to. She has not decided, so ask before adding one.

- c03 has no unit in the papers ledger. `tests/experiments/papers/plan.py:96-97` says c03
  and the OPIG scripts read several datasets and are not planned yet.

- c03's dataset groups are hers to choose, and that is planned together before anything
  launches. Four questions are open and are not answered alone: one set of all available
  datasets or several groups run separately, for example one per domain and one mixed;
  whether a group needs a minimum number of datasets before its correlation is reported;
  whether antibodies are grouped with small molecules or kept apart, given the antibody
  datasets are much smaller; and whether the two reaction datasets go in at all.

- c03 has never run, and its docstring records alignment decisions of 2026-09-12,
  2026-10-05 and 2026-10-06, all before the 2026-10-26 and 2026-10-29 code changes. Nothing
  has exercised those paths.

- Open: how many datasets a Spearman across datasets needs before it means anything. The
  number of datasets is that correlation's sample size, and nothing in the file states a
  minimum. Its own docstring says no p-values.

- The generator experiment's random null (`arm == 'D'` in the code) is described two ways. The Methods bullet above calls it a random
  Gaussian matrix of the same width as the blueprint. The code
  (`tests/experiments/opig_generator_scoring_swap.py:294-306`) and
  `tests/experiments/opig_generator_scoring/README.md:51` build it as the same number of
  features as the blueprint, drawn at random from the views the blueprint drew from. So the two
  disagree on what is drawn at random: the numbers in the matrix, or which features are
  taken. The code's comment offers a random Gaussian projection of the joined
  views as the other option, and calls it a different null.

- Arm A of the generator experiment is dropped (Adelaide, 2026-09-28,
  `tests/experiments/opig_generator_scoring/README.md:46`): REINVENT's published scoring
  function predicts no measured property, so steering by it would differ from the ecfp4 control
  in two ways at once. This outline does not say so.
