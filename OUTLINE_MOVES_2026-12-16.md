# What moved out of the two outlines, 2026-12-16

For Adelaide to read beside the outlines. The categories are her four. Every entry below was
copied word for word to its new place before the outline was shortened. Nothing was deleted.
The "Experiments to run" section of each outline is unchanged.

Words in `PAPER_3_OUTLINE.md`: 7,123 before, 4,362 now.
Words in `PAPER_2_OUTLINE.md`: 10,711 before, 7,841 now.

## For you to look at

1. **The six noise conditions differ between two documents.** The outline and the code
   (`PAPER3_KIND_ORDER`) have outliers on the 5 per cent share alone and not `hetero_seen`.
   `PAPER_3_NOISE_EXPERIMENTS.md` section 2 has `hetero_seen` and not the outliers alone.
2. **Eight hybrids or five.** The outline says the ten-metric comparison's candidates are the
   eight hybrids of your TBD2 list. `AC_GRID_TEST_PLAN.md` records TBD2 as decided on 2026-12-03
   with five. The outline's sentence is unchanged.
3. **A Paper 2 result has no place in Results.** On 4 of the 30 dataset and downstream-model
   pairs, even the complete search was behind or barely ahead of the best single view on fold 0,
   or the fast search fell below it. The Methods text said that belongs in the results, and
   Results has no bullet for it. It is in `PAPER_OUTLINE_NOTES.md`.
4. **The REINVENT condition dropped on 2026-09-28** (steering by REINVENT's own published scoring
   function) is still not mentioned in Paper 2's outline. The note saying so moved.
5. **The cliff classification literature** stays in the Paper 3 outline, because you asked for
   the sources there. Its write-up says only abstracts and search summaries were read, so its
   numbers need checking against the papers.
6. **Space I wrote in, not you:** "one paragraph" beside Paper 2's search-setting table, and
   "short" on Paper 3's entry about which search its hybrids came from.
7. **Settings of the meta-learner** that you decided (at least 500 samples, 5 inner folds, the two
   extra net sizes) are now only in `PAPER_EXPERIMENT_TABLES.md`.

## Paper 3

| what moved | where it went | category | shorter text left in the outline |
|---|---|---|---|
| The six noise conditions and the seven flip rules | `PAPER_3_NOISE_EXPERIMENTS.md` | in between | yes |
| Noise-robust training: renamed and cut methods | `PAPER_3_NOISE_EXPERIMENTS.md` | in between | yes |
| Where her two lists of methods that raised the top score are kept | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Datasets outside drug discovery are out of the cliff work | `NEW_DATASETS.md` | doesn't belong in the outline | no |
| One thread for the cliff work, and the two rules of 2026-10-06 | `AC_GRID_TEST_PLAN.md` | in between | yes |
| The trastuzumab--HER2 folds (Paper 3) | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| s01, what it scores and what to settle before it runs again | `PAPER_EXPERIMENT_TABLES.md` | in between | yes |
| s02, the two changes to the comparison | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| The hybrid comparison across the ten metrics: metrics, citations, the diagnostic to rebuild | `PAPER_EXPERIMENT_TABLES.md` | in between | yes |
| s05, the Tanimoto and Dice addition and the number of options on each side | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| s08, the budgets each side was swept over in the thesis run | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| s10, the Gaussian process counts, the open exponent and the thesis-run numbers | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| Which search every hybrid in Paper 3 came from | `PAPER_OUTLINE_NOTES.md` | good, needed modifying | yes |
| Results, s01: the thesis-run correlations | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, s02: the thesis-run correlations and table label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, the hybrid comparison: the numbers of 2026-12-03 | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, s05: table label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, s08: the thesis-run counts | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Clipped labels: where her list 2 is kept, winsorising, the interval model | `PAPER_3_NOISE_EXPERIMENTS.md` | in between | yes |
| Needs work: the noise grid decisions and the state of the code | `PAPER_3_NOISE_EXPERIMENTS.md` | doesn't belong in the outline | yes |
| Needs work: s09, what it reads | `PAPER_EXPERIMENT_TABLES.md` | in between | yes |
| Experiment inventory | `PAPER_EXPERIMENT_TABLES.md` | doesn't belong in the outline | no |
| No published method confirms a cliff: the literature of 2026-11-04 | `thesis_provenance/CLIFF_DEFINITIONS_2026-11.md` | in between | yes |
| A potency difference of exactly the gap is a cliff pair | `AC_GRID_TEST_PLAN.md` | in between | yes |
| The published similarity cutoff and the 0.55 cutoff: the counts | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| This repository's own run on the 30 MoleculeACE targets | `AC_GRID_TEST_PLAN.md` | doesn't belong in the outline | no |

## Paper 2

| what moved | where it went | category | shorter text left in the outline |
|---|---|---|---|
| Takeaways: pointer to the inventory | `PAPER_EXPERIMENT_TABLES.md` | in between | yes |
| Internal evaluator: the size of the differences, table label (c23) | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Allocation method: what it replaced and where it is read | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| What justifies the search space: the provisional table, how the reduced search is made, the caveat about compute | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| The two Adams scans: compute nodes and the counts behind the random folds | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| The trastuzumab--HER2 folds (Paper 2) | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Nucleotides: where the cut from 21 to 6 is recorded | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| opig_generator_scoring_swap: the generator set-up and molecule counts | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| opig_modnet_feature_scores and opig_modnet_hybrid_features: what is recorded, the two environments | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| opig_scaffold_hybrid: how it runs on each fold | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| opig_shared_vectors_census: the thesis-run counts, the figure file, the faults | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| opig_shared_vectors_remedy: the thesis-run scores and counts, the faults, the datasets | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| opig_trastuzumab_enrichment: the state of its files | `PAPER_EXPERIMENT_TABLES.md` | in between | yes |
| s03: the training-sample half | `PAPER_EXPERIMENT_TABLES.md` | in between | yes |
| meta_learner_own_hybrids: the fold procedure and settings | `PAPER_EXPERIMENT_TABLES.md` | good, needed modifying | yes |
| Results: pointer to the inventory | `PAPER_EXPERIMENT_TABLES.md` | in between | yes |
| Results, c02: table label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| The three ChEMBL targets: the published error ranges | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Antibody humanness: the thesis scores | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, c04: how many datasets have results | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| c21: what the 10-06 run tested | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, c09: figure label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, c17: table label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, c11: table label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, c22: table label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| c24: what the 10-06 run had | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, c33: section label | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Results, opig_blueprint_transfer: the file listing the pairs | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Experiments she dismissed | `PAPER_EXPERIMENT_TABLES.md` | doesn't belong in the outline | yes |
| Needs work: c16, the results script, the bootstrap, c03 and the generator experiment | `PAPER_OUTLINE_NOTES.md` | in between | yes |
| Experiment inventory (Paper 2) | `PAPER_EXPERIMENT_TABLES.md` | doesn't belong in the outline | no |

## Your quotes that moved with their text

- Paper 3, to `PAPER_3_NOISE_EXPERIMENTS.md`: "okay then test it only with that condition, whats
  the problem?", "okay then delete them from the ledger", "many experiments were cut - if they're
  not mentioned in the outline DO NOT run them", "let's add second hybrid to that list, for
  everything. Considering those were the results", "yes it should be tested", "cut it".
- Paper 3, to `PAPER_EXPERIMENT_TABLES.md`: "great yes please add all 8".
- Paper 2, to `PAPER_OUTLINE_NOTES.md`: the two on the per-dataset reduced search, starting "based
  on a set of input hybrid searches" and "I did this manually with my thesis".
- Paper 2, to `PAPER_EXPERIMENT_TABLES.md`: the two on c13, and "not important" on c20.

## Still over 120 words

Sorted as good, needs modifying. The first committed version of each outline has no shorter text
to use for these. Not every commit in between was checked for one. One line is one block, with
its word count now.

Paper 3:
- 151: What counts as a method having raised the score (Adelaide, 2026-10-26). The best treated   held
- 360: Datasets (Adelaide, 2026-11-01). Small molecules: QM9 HOMO-LUMO gap, QM9 dipole moment,   QM9 p
- 150: The same correlation with the distance measured in a hybrid. The measurement above,   repeated 
- 257: Ten numbers from the similarity suite, with the hybrids as the candidates. The two   entries ab
- 311: Predicting each molecule from its nearest training molecules, in a hybrid's features   and in o
- 128: The number of features a model predicts best at, against the number distance follows   the labe
- 159: Multiplying each feature by its importance, in the four things that read a distance.   Small, o
- 125: Table, one row per dataset, the correlation in the hybrid against the correlation in one   repr
- 211: Two tables, both one row per candidate hybrid: the four metrics that evaluate a   similarity sp
- 155: Under leakage control, which here means the same molecule never appears in both a training

Paper 2:
- 265: What justifies the search space the runs use. One table, one row per dataset, and one   paragra
- 491: Datasets. A dataset is listed here only after Adelaide has decided it is in; the route   a cand
- 148: Three sentences on the three other ways of choosing the same number of features,   because one 
- 158: Three or four sentences on carrying a blueprint from one dataset to another. The   search runs 
- 132: Three sentences on carrying a blueprint from one fold to another. For every ordered   pair of f
- 207: TODO (Adelaide, 2026-11-01): a short subsection, a case study on the reaction   datasets. Can t
- 168: TENTATIVE (Adelaide, 2026-11-02): a short subsection, the features a generator's   predictor se
- 176: TODO (Adelaide, 2026-11-02): a short subsection, handing a published feature   selector the hyb
- 121: TODO (Adelaide, 2026-11-02): a few sentences, the antibody twin of the fingerprint   case study
- 207: TODO (Adelaide, 2026-11-02): a small point, smaller than the thesis gives it, with   the figure
- 231: TODO (Adelaide, 2026-11-02): the follow-on, why the score goes up. The bullet above   counts ho
- 163: TENTATIVE (Adelaide, 2026-11-02): a few sentences, ranking variants without training   anything
- 177: How much label information the kept features hold, against the same number of   features chosen
- 267: TODO (Adelaide, 2026-11-05): a meta-learner over models that each have their own   hybrid (stac
- 126: One short paragraph, in the text, against published scores on the three ChEMBL   targets (Adela
- 148: Table, one row per dataset and downstream model, blocks by metric, plus one short   paragraph. 
- 138: One figure, held-out score against the number of views, one panel per   dataset and downstream 
- 124: One or two sentences, or a short table if there is room. Choosing the features   narrows the 90
- 124: Whether the budget a dataset picks tracks measurable properties of that dataset:   effective ra
- 213: TODO (Adelaide, 2026-11-01): case study, does a new fingerprint carry useful signal?   A short 
- 152: At the same number of features, the features the search kept hold no more label   information t
- 142: A limitation of the meta-learner over models with their own hybrids (Adelaide,   2026-11-05). E
- 132: One sentence in limitations, from a null. Splitting a dataset into an easier and a   harder hal

## Everything else

Not listed above means unchanged, and sorted as good.

## Experiment names that are no longer in the outlines

None was in an "Experiments to run" section.

- Paper 3: n15, n20, n36 (named only in the note saying they were deleted from the ledger) and
  s12 (named only in the note about one thread for the cliff work). n43 to n47 are still named.
- Paper 2: c13, c14, c20, c31, c32, c43 and the five OPIG experiments you cut. The list is in
  `PAPER_EXPERIMENT_TABLES.md`.

## Other changes

- `PAPER_OUTLINE_NOTES.md` and `PAPER_EXPERIMENT_TABLES.md` are new files holding only what moved.
  The versions deleted on 2026-11-17 were not copied back, because they predate the cuts and the
  word list. Each file gives the git command that shows its old version.
- Four lines that still called something open were marked closed, from the decisions of
  2026-12-16: two in `PAPER_3_NOISE_EXPERIMENTS.md` (`weighted_hybrid` in n43, the second base
  representation where neighbors are found) and two in `AC_GRID_TEST_PLAN.md` (a potency
  difference of exactly the gap).
- `PAPER3_IMPLEMENTATION/` was not touched. It cites `PAPER_2_OUTLINE.md:103` and `:121` for the
  search-setting table, which is now in `PAPER_OUTLINE_NOTES.md`.
