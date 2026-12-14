# Noise grid items that need more data before they can be judged (Paper 3)

Her words, 2026-12-09: "I also need a running list of what I need more data on". Every step of
`NOISE_GRID_CUT_WALKTHROUGH.md` adds to this list. Each item's workflow adds the items it finds
the old results too thin for, with the reason.

**Agreed 2026-12-14: these are decided at the ledger's fold-0 pause.** The noise grid runs fold 0,
and folds 1 to 4 (`paper3_noise_rest`) wait at the back of the ledger's queue while she cuts. The pause comes at
about 60% of fold-0 results, with fold 0 in on the four similarity-comparison datasets. See
`NOISE_GRID_CUT_WALKTHROUGH.md`, "the pause in the ledger". The older text below predates this.

**The checkpoint where some of these may be decided.** Her words: "There's a certain checkpoint in
the noise experiments - after a certain amount are run a bunch gets cut. Some of this cutting may
happen there if I am missing the data". `PAPER_3_NOISE_EXPERIMENTS.md` section 3 places it in the
`paper3` step. It comes after every n44 standard cleanup run unit on the four datasets of the
similarity comparison is `ok`, and before the n44 variant cleanup run opens. Three of the four
datasets are Caco-2, LogD and QM9 (`AC_GRID_TEST_PLAN.md`, "Her decisions of 2026-12-01"); the
fourth is not checked. So at that checkpoint, today's code has results for n44 items on those four
datasets.

Checked 2026-12-09 in `tests/experiments/papers/plan.py` and `papers/ledger.py`: no noise unit
waits for anything. On each dataset the units are claimed in the order n43, n44, n45, n46, n47,
n15, n20, n36, and several jobs can run them at once. So n43 units start before n44 on every
dataset. n45, n46 and n47 run alongside n44 or after it; nothing holds them back until the
checkpoint. Whether a given n43 to n47 result exists at the checkpoint depends on how many jobs
run, not on the code. The checkpoint itself is written only in `PAPER_3_NOISE_EXPERIMENTS.md`;
the n44 variant cleanup run is not a ledger unit and starts only when `KIRBY_N44_SECOND_RUN` is
set by hand.

The "At the checkpoint" column says whether that checkpoint gives the item results from today's
code. "Likely" is not a guarantee: the ledger does not wait for it. Fits are per dataset for the 17 regression datasets of 5,000 molecules or fewer where both
models take a sample weight. Fit time is not measured for any item.

## 1. No old result at all (36)

| Item | Paper 3 file | Fits per dataset | At the checkpoint |
|---|---|---|---|
| leave_one_out | n44 detector | 110,740 | yes, 4 datasets |
| feature_outlier | n44 detector | 110,740 | yes, 4 datasets |
| neighbor_label_spread | n44 detector | 110,740 | yes, 4 datasets |
| label_zscore | n44 detector | 110,740 | yes, 4 datasets |
| net_small_loss | n44 detector | 110,740 | yes, 4 datasets |
| net_josrc_test | n44 detector | 112,700 | yes, 4 datasets |
| net_loss_mixture | n44 detector | 112,700 | yes, 4 datasets |
| net_meta_weight | n44 detector | 112,700 | yes, 4 datasets |
| net_trusted_weight | n44 detector | 112,700 | yes, 4 datasets |
| net_evidential_spread | n44 detector | 112,700 | yes, 4 datasets |
| network_rewrite | n44 cleanup | 268,170 | yes, 4 datasets |
| ema_rewrite | n44 cleanup | 268,170 | yes, 4 datasets |
| score_weight | n44 cleanup | 38,850 | yes, 4 datasets |
| invvar_weight (old rows all have no score) | n44 cleanup | 1,470 | yes, 4 datasets |
| reliability_weight strength 0.3 | n44 cleanup setting | 4,410 | yes, 4 datasets |
| reliability_weight strength 1 | n44 cleanup setting | 4,410 | yes, 4 datasets |
| reliability_weight strength 9 | n44 cleanup setting | 4,410 | yes, 4 datasets |
| score_weight paired only with a flag detector or `UNIT_DETECTORS` | n44 pairing rule | 38,850 | yes, 4 datasets |
| mentornet_dd | n43 | 980 | likely (n43 runs first) |
| xgboost pseudo-Huber c 0.5 | n43 | 980 | likely (n43 runs first) |
| xgboost pseudo-Huber c 1.0 | n43 | 980 | likely (n43 runs first) |
| xgboost pseudo-Huber c 1.5 | n43 | 980 | likely (n43 runs first) |
| xgboost pseudo-Huber c 2.0 | n43 | 980 | likely (n43 runs first) |
| xgboost absolute loss | n43 | 980 | likely (n43 runs first) |
| gp_ml_nugget | n43 | 1,960 result lines | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| gp_nugget_cv | n43 | 1,960 result lines | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| gp_nugget_from_gamma | n43 | 117,600 result lines | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| gp_nugget_cp | n43 | 117,600 result lines | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| lightgbm_plus_gp_residual | n43 | 1,960 result lines | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| lightgbm host | n43 | 1,960 result lines | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| gp_means_ml_nugget | n43 | not counted | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| gp_means_per_molecule_alpha | n43 | not counted | not on the four datasets (runs only at 1,000 training molecules or fewer) |
| part (b), grading against database disagreement | n45 | not split by part | depends on job count |
| real censoring on adme_hlm | n46 | not counted | depends on job count |
| real censoring on adme_rlm | n46 | not counted | depends on job count |
| within_document_rank (never runs: needs xgboost, herg_ic50 has none) | n46 | 0 | no |

The n43 GP rows run only on the 10 Paper 3 datasets of 1,000 training molecules or fewer.

Taken off this part by step 2 (2026-12-09), because an old result was found:
- propagation of injected noise under gaussian (n47): old n27 result on 7 datasets, 6 of them
  Paper 3, level 1.0 (0.5 and 1.5 on caco2 only), folds 0-4. Old n27 and today's n47 both search
  on clean labels and rebuild the hybrids on damaged labels, with code unchanged since the run.
  One difference: base_2.
- error against repeat count, ols, binned and gamma fits (n46): old n26 result on herg_ic50,
  folds 0-2, svm and dnn, written 2026-10-08 14:15 by today's n26 code. Whether today's n46
  computes the same: not checked. Step 4 sets the match.

## 2. Old result from code fixed after the old run (her decision: "no, not close enough")

The old run started 2026-10-06 08:23. Re-checked in step 2 from the diffs (2026-12-09).

| Item | Paper 3 file | Code change |
|---|---|---|
| self_paced_learning | n43 | last-stage checkpoint added, 2026-10-29/30 |
| dividemix | n43 | guessed labels fixed, 2026-10-29/30 |
| mentornet | n43 | frozen mentor fixed, 2026-10-26 and 2026-10-30 |
| heteroscedastic_gp | n43 | rewritten as Kersting 2007 |
| prox_smooth, setting "default" | n44 cleanup | forest-proximity fix, 2026-10-26 (d1027e29) |
| forest_proximity neighbor setting, in every item that reads it | n44, n43 knn_mean, n45 part (a), n47 Gamma test | forest-proximity fix, 2026-10-26 (d1027e29) |
| every old n42 result under the forest_proximity setting (neighbor detectors, label_smooth, knn_smooth, reliability_weight, move_confidence, knn_shapley grades) | n44 | forest-proximity fix, 2026-10-26. Only this slice loses its match; the rest of each item keeps it |
| n20 prox_smooth, and n20 knn_smooth and label_smooth under forest_proximity | n20 | forest-proximity fix, 2026-10-26, in n07's cleanups that n20 calls |
| downweight_pairs | n46 close_pairs | n35 close-pair flag fixed 2026-10-26 (d1027e29) |
| cleanlab: the n09 confident_learning grade only | n44 detector | ConfidentLearning rewritten 2026-10-29. cleanlab keeps its match on the n32 and n41 grades, whose code did not change |

Taken off this part by step 2, because the diffs show no change to what the item computes:
hetero_gp (n44 detector), cleanlab on the n32 and n41 grades, shrink_flagged_one_weight,
shrink_flagged_per_row, the tanimoto_ecfp4 neighbor setting (no old dataset with SMILES has an
unparseable one), not_at_floor_control seeds 0 to 2, n14 stage-0 diagnostics.

The "To check first" items are answered. n19 did not use the 2026-10-07 change, and that change
moves no number. n29 used it, and n29 has not changed since. The c10 and n20 changes of
2026-10-07 and 2026-10-08 change no number those items read.

**Model code fixed during the old run: these keep their match (her decision, 2026-12-09).**
- 1ffb1e31, 2026-10-08 11:03: the gp's length scale starts at sqrt(features) instead of 1.
- 63e17873, 2026-10-08 13:04: dnn predictions capped at the training-label range.
- Asked whether old gp and dnn results from before these fixes keep their match, under "different
  models is fine", her answer: "yes".

## 3. Added by each item's workflow

Written 2026-12-14 by `step4_script_pages.py` (Seagate, `noise_grid_process_2026-12-09/`), no
agent. An item is listed here when its ranked score pairs in the old results cover fewer than 3
Paper 3 datasets; the cutoff of 3 is a proposal, not her decision. Ranked groups = groups
(dataset, noise condition, level, model, model input) where the item has a score pair ranked
against its rivals. Full table for every item: `step4/summary_script.csv`.

| Item | Kind | Ranked groups | Paper 3 datasets with a ranked pair | Folds |
|---|---|---|---|---|
| n36_remeasure_priority | n36 remeasure rule | 6 | herg_ic50 | 0 |
| xgboost_pseudohuber_c1.5 | n43 loss swap | 0 | none | none |
| lightgbm_expectile_t0.4 | n43 training method | 39 | qm9 | 0 |
| lightgbm_expectile_t0.6 | n43 training method | 39 | qm9 | 0 |
| lightgbm_fair | n43 training method | 39 | qm9 | 0 |
| lightgbm_huber_c0.5 | n43 training method | 39 | qm9 | 0 |
| lightgbm_huber_c1.0 | n43 training method | 39 | qm9 | 0 |
| lightgbm_huber_c1.5 | n43 training method | 39 | qm9 | 0 |
| lightgbm_huber_c2.0 | n43 training method | 39 | qm9 | 0 |
| lightgbm_quantile_median | n43 training method | 39 | qm9 | 0 |
| lightgbm_tukey | n43 training method | 39 | qm9 | 0 |
| rf_1000_trees | n43 training method | 24 | none | 0 |
| rf_l1 | n43 training method | 24 | none | 0 |
| net_small_loss | n44 detector | 0 | none | none |
| tanimoto_ecfp4 tanimoto | n44 neighbor setting | 60 | caco2 herg_ki | 0 0, 1 1 |
| on classification, regression-only cleanups and knn_smooth are dropped | n44 pairing rule | 198 | herg | 0 |
| not_at_floor_control seed 0 | n46 fix: censoring | 12 | qm9 | 0, 1, 2, 3, 4 |
| not_at_floor_control seed 1 | n46 fix: censoring | 12 | qm9 | 0, 1, 2, 3, 4 |
| not_at_floor_control seed 2 | n46 fix: censoring | 12 | qm9 | 0, 1, 2, 3, 4 |
| swap rf_l1 | n46 fix: censoring | 12 | ginkgo_titer | 0 |
| swap xgboost_aft | n46 fix: censoring | 6 | abcov_kd | 0 |
| ginkgo_pr_cho, lower limit | n46 fix: real_censoring | 6 | none | 0, 1, 2, 3, 4 |
| calibrated | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| count_feature | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| count_weighted | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| gp_per_molecule_noise | n46 fix: repeats_n19 | 6 | herg_ic50 | 0 |
| invvar_and_count_feature | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| invvar_weighted | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| label build: averaged | n46 fix: repeats_n19 | 16 | herg_ic50 | 0 |
| label build: single | n46 fix: repeats_n19 | 16 | herg_ic50 | 0 |
| ngboost_count_feature | n46 fix: repeats_n19 | 6 | herg_ic50 | 0 |
| precision_weighted | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| shrunk | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| spread_pooled_weighted | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| spread_weighted | n46 fix: repeats_n19 | 12 | herg_ic50 | 0 |
| xgboost_interval_aft | n46 fix: repeats_n19 | 6 | herg_ic50 | 0 |
| document_quantile_map | n46 fix: repeats_n29 | 6 | herg_ic50 | 0 |
| mean_label_bias_corrected | n46 fix: repeats_n29 | 6 | herg_ic50 | 0 |
| per_record | n46 fix: repeats_n29 | 6 | herg_ic50 | 0 |
| per_record_bias | n46 fix: repeats_n29 | 6 | herg_ic50 | 0 |
| per_record_random_effect | n46 fix: repeats_n29 | 6 | herg_ic50 | 0 |
| hetero_seen 0 | noise condition and level | 0 | none | none |
| hetero_seen 0.1 × out-of-fold MSE | noise condition and level | 0 | none | none |
| hetero_seen 0.3 × out-of-fold MSE | noise condition and level | 0 | none | none |
| hetero_seen 1.0 × out-of-fold MSE | noise condition and level | 0 | none | none |
