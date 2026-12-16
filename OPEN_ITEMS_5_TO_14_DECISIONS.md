# Decisions on items 5 to 14 of OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md

One block per item, with her sentence and the date. Nothing here without her words.
To be merged into `OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md` later. Items 1 to 4 and the
"Decisions as she makes them" section of that file are another chat's and are not touched here.

**5, the noise condition `hetero_seen`.** 2026-12-16: "so then don't run it". So `hetero_seen`
runs in no Paper 3 experiment, and item 5 as written, which asked whether the three experiments
that do not run it should, does not arise.

What she was answering. `hetero_seen` adds Gaussian noise to every training label, with the noise
size on a molecule proportional to that molecule's heavy-atom count, so the thing setting the
noise size is something the features carry. It entered the code on 2026-09-25 (commit 6c0fe03c),
from a literature report of that date on noise mitigation organised by noise type, which asked for
two paired conditions: one whose noise size follows a feature the model can see, and one whose
noise size follows something the model cannot see. `hetero_seen` is the first of that pair and
`hetero_hidden` the second. `hetero_hidden` was cut on 2026-11-04 as a near-duplicate of
`outlier_p05`, both giving molecules random error widths, which is a reason about that one
condition and not about the pair. `hetero_seen` has never been run on any dataset
(`NOISE_GRID_MORE_DATA_NEEDED.md`, zero results; `NOISE_GRID_CUT_WALKTHROUGH.md` line 332,
"hetero_seen never ran"). It appears in no outline and nowhere in `thesis.tex`.

The quote this item rested on. `PAPER_3_NOISE_EXPERIMENTS.md` line 30 and `AC_GRID_TEST_PLAN.md`
line 1318 both record "Keep hetero_seen" in a column headed "Her words". She said on 2026-12-16
that she did not write it: "I didn't write anything, that was an internal note from you". The
other quotes in those two tables have not been checked against her messages.

Where `hetero_seen` is in the code, read 2026-12-16 (nothing changed; a later chat implements):
- `noise_helpers.PAPER3_CUT_CONDITIONS` holds the three conditions cut on 2026-11-04 and does not
  hold `hetero_seen`.
- `n43_noise_aware_training.py` line 787 and `n44_detect_and_clean.py` line 1064 each set
  `MODEL_ERROR_CONDITIONS = ('hetero_seen',)` and add it to their own condition list on a
  regression set.
- `tests/experiments/papers/plan.py` `PAPER3_KIND_ORDER` ends with `hetero_seen`, so the ledger
  gives `n43` and `n44` a `__hetero_seen` unit on every Paper 3 dataset.
- `tests/test_papers_ledger.py` line 521 asserts that unit exists for `n43` and `n44`.
- `noise_helpers.inject_condition` routes it to `inject_relative_train_labels`, which needs a
  heavy-atom count per molecule; `n43` and `n44` pass one, and `n45`, `n46` and `n47` do not.

**11, the second base representation as a place neighbors are looked up.** 2026-12-16: "cut it".
So `base_2` and `base_2_aug_uncapped` come out of `similarity_space.GROUP_SPACES['full_knn']`;
`GROUP_SPACES['fast_knn']`, the datasets over 5,000 molecules, already has neither. The seven that
stay on both: `base_1`, `base_1_aug_uncapped`, `hybrid`, `hybrid__general2`, `hybrid_similarity`,
`hybrid__distance1` and `forest_proximity`, plus `tanimoto_ecfp4` on the datasets of 5,000
molecules or fewer.

Her decision of 2026-10-05 (`KNN_SEARCH_SPACE_RECORD.md`, axis 1) set this list and is unchanged
otherwise: it kept nine of ten places on the smaller datasets, cutting the model's own matrix as
degenerate, and cut the second base representation, its augmented version, ECFP4 under Tanimoto
and the model's own matrix on the larger ones.

**12, `conformal_bh`.** 2026-12-16: "cut it properly, this should not be an open item. I said cut
it, so the impolementation should cut it", on her cut of 2026-12-14, "sure cut them all". So
`conformal_bh` is graded nowhere. The detect-and-clean experiment records the cut at
`n44_detect_and_clean.py` line 349 and the detector-grading experiment still grades it
(`n45_detector_grading.py` line 389).
