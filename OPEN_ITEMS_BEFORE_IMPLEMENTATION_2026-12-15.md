# Open items before the Paper 3 implementation chat

Written 2026-12-15. Thirty items, each checked against the code in the session of 2026-12-15.
Twenty-two are open items Adelaide's own documents already record; eight were found in the code
this session. Nothing here is decided. No value in this file is a decision of hers unless her
sentence is quoted beside it.

Order of work agreed with her 2026-12-15: group by group, starting at items 20-26, then 27-30,
then the rest. For each item: what needs deciding, her options, one recommendation.

## Before any Paper 3 unit can start

1. `experiments_search`: pruned, fast or full.
2. How jobs reach the queue: `queue_ledgers.py submit`, which calls sbatch, or srun sessions.
3. Whether a Paper 3 crash check is built before queueing. `see_every_kind.py` takes screen,
   searches and paper2, and has no paper3.
4. `flab_expression_adams` and `flab_binding_adams`: Paper 3 units or Paper 2 only.
   `PAPER_3_OUTLINE.md` lists 30 datasets; `plan.py` holds 28.

## The noise grid as the ledger would run it today

5. `hetero_seen` in n45, n46 and n47. Only n43 and n44 carry it.
6. `outlier_only_p05`, which n45 runs by hand and which has no ledger unit.
7. The classification grid: 5 datasets, 6 flip conditions, 6 levels, 3 repetitions,
   10,997,350 results.
8. n36, which the ledger plans on 28 datasets and whose own loader rule reaches herg_ic50 alone.
9. The grids of n15, n20 and n36, which carry the screen and not her Paper 3 grid.
10. `weighted_hybrid` in n43.
11. `base_2` as a space where neighbors are found, still in `similarity_space.py`.
12. `conformal_bh` in n45, which still grades it.
13. The three hybrids of her TBD2 that `tests/experiments/noise/` cannot reach:
    `hybrid_bits__similarity` and the two `hybrid_counts__<model>`. And whether each is a space
    where neighbors are found, an input of a configuration, or both.
14. Tanimoto and Dice as neighbor distances. Tanimoto runs on ECFP4 only, Dice runs nowhere.

## What the fold-0 pause needs before it can happen

15. How the 60 per cent of fold-0 results is measured. The ledger's progress command counts the
    whole paper3 step, which mixes noise, similarity and cliff units.
16. Whether an item that raised the top score once can still be cut. Recorded in
    `PAPER_3_NOISE_EXPERIMENTS.md` as asked and not answered.
17. Whether a gain smaller than refitting the same model counts. Refitting moves the score by a
    median of 2.66 per cent for the DNN and 1.61 per cent for LightGBM.
18. The cutoff for the more-data list, today "fewer than 3 Paper 3 datasets with a ranked score
    pair", which is a proposal and not hers.
19. Which results the review reads: the old results as they stand, the old results only where the
    code has not changed, or fold 0 of today's code.

## The cliff settings file

20. `representations` is `"all"` against her TBD2 set of two base representations, ecfp4 and five
    hybrids.
21. `definition_scope` is `["per_fold"]` and `held_out_cliff_rule` is `["same_as_training"]`, both
    narrowed with no sentence of hers recorded.
22. SVM in `moleculeace_cliff_model.py`, whose model list is random forest and LightGBM, and
    whether it is tuned.
23. The held-out cliff rule of `THESIS_OUTLINE.md`: keep it and state the two shares, or apply the
    training rule.
24. mmpdb on `chembl_qsar_d2`: a potency difference of exactly 2.000, which is 460 cliffs or 456.
25. Whether GraphCliff's, SemiMol's and the 2025 foundation model's per-molecule flag files are
    obtained, and for which datasets.
26. The 30-target comparison against MoleculeACE's own flag: dropped or separate work.

## The outline against the code

27. s09, opig_activity_cliff_qsar, opig_moleculeace_cliff_check and the ten-metric hybrid
    comparison: four of the nine entries of the outline's run list, with no ledger unit.
28. `PAPER_3_OUTLINE.md` says twelve methods for learning with noisy labels; n43 holds nine.
29. `PAPER_3_OUTLINE.md` says five methods were tried under clipping; n46 runs eleven censoring
    methods, controls and model swaps.
30. On QM9 and LogD the count list adds no representation, so her five TBD2 candidates are four
    distinct ones there.

## Five that cannot be settled by talking

Items 1, 15, 17, 19 and 22 need a number measured first. Items 15 and 19 need a script that does
not exist.

## One disagreement between two of her own documents

`PAPER_3_NOISE_EXPERIMENTS.md` gives n44's standard cleanup run as 124,915,705 results over the 28
Paper 3 datasets, recounted 2026-12-04 after the second hybrid joined. `AC_GRID_TEST_PLAN.md`
gives 89,587,420, counted 2026-11-20 with two inputs per model. The newer number is the live one.

## Decisions as she makes them

(Her sentence, dated, under the item number. Nothing written here without her words.)
