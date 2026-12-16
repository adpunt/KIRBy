# How much of the best clean hybrid score survives reduction?

**Selected on 16 December 2026.** Adelaide chose the expansion up to three
after comparing it with the frequency rules. Keep an exact best configuration
for every registered model on every outer fold. The shared rule is
`conditional_3_v1`.

The simplest version needs 2,928 configurations and preserves all 62 source
scores. The expanded version needs 5,296. It also recovers the one known
full-search winner that earlier calibrated pruning missed. Both estimates count
configurations across 31 earlier searches. Neither measures runtime.

## The rule

1. Use the completed standard clean pruned searches. For each outer fold and each
   model, rank all configurations together across all eight budgets by unrounded
   mean score. Use the dataset's metric and direction.
2. Keep at least one best configuration for each model on each fold. Find the
   smallest shared lists of importance methods, allocations, internal evaluators
   and representation counts that do this. Count distinct combinations after
   resolving the matched evaluator for each model. For equal costs prefer fewer
   list entries, then the fixed grid order. Keep every registered model and every budget.
3. If every setting occurred somewhere in those source scores, stop. If any
   setting was absent across both models and every fold, try keeping each model's
   top three distinct combinations of the four settings per fold. A combination's
   best budget determines its score. Include ties at the boundary and restore the
   absent setting values. A missing individual combination does not trigger this.
4. Use the expansion only if its planned count across folds is smaller than the
   recorded source count for **each** model. Otherwise try two, then one, with
   absent settings restored. If none qualifies use step 2. The exact minimum
   itself cannot guarantee a smaller search on every future dataset.
5. Use the same four lists on all folds. No comparison score enters the rule.

The clean source winner survives by construction. This guarantees zero additional
loss on the same saved scores even where the best base is unknown. It does not
prove pruning found the true full winner. The test of step 3 is whether it
recovers anything that the original source did not find.

## Same-data comparison

One row represents the same rule applied separately to each dataset. The 62
comparisons each use one model's best score across all budgets. The full-search
column covers only the 18 model results for which every configuration was scored.
The nine complete searches supplied 26,480 scores after replaying calibrated
pruning. The other 22 supplied all 35,562 available scores. Each earlier search
has five inner scores per configuration. There is no outer-fold pooling in
these historical files. The implementation also supports multiple outer folds.

| Rule | Planned configurations on 31 datasets | Worse than source out of 62 | Planned on nine complete datasets | Worse than full out of 18 |
|---|---:|---:|---:|---:|
| Require one budget win | 76,128 | 0 | 22,104 | 0 |
| Require two budget wins | 43,512 | 10 | 9,128 | 5 |
| Require three budget wins | 25,488 | 26 | 1,864 | 12 |
| Keep at least 95% of gain | 2,848 | 3 | 880 | 2 |
| Keep at least 99% of gain | 2,896 | 1 | 896 | 2 |
| Exact winners | 2,928 | 0 | 928 | 1 |
| Expand up to one | 3,376 | 0 | 1,088 | 1 |
| Expand up to two | 4,144 | 0 | 1,408 | 1 |
| **Expand up to three** | **5,296** | **0** | **2,080** | **0** |
| Expand up to four | 7,184 | 0 | 2,240 | 0 |
| Expand up to five | 8,848 | 0 | 2,880 | 0 |

The budget votes keep settings that never had a chance to compete. That can
create many unscored combinations on partial searches. The gain rules allow
loss only when a matched positive gain exists. In every comparison a tie with
the best base counts as losing the advantage. Of 62 model results, eight had
verified matching bases and all eight beat them. Both exact and expanded rules
retain 100% of all eight source gains. The other 54 base comparisons are unknown.

### Why three is a candidate

On ginkgo_titer RF, full scored **0.428599 Spearman**. Calibrated pruning scored
**0.405331**, a loss of **0.023268**. The full winner used DeepLIFT, wglobal_power2,
RF and two representations at budget 250. No DeepLIFT score survived pruning.
Restoring that method alone missed the necessary combination. With the top three
distinct configurations, the other required settings were present and the full
score returned. Even the top ten alone missed it without restoring absent values.

The expansion changed six datasets. On the complete searches it added 416
configurations on ginkgo_titer and 736 on abagym_EGFR. Only ginkgo_titer improved.
The threshold of three therefore rests on one recovered winner. This is an
in-sample comparison. The stronger mathematical result is the exact minimum for
the stated clean source objective.

On partial searches there are 3,216 planned combinations, of which 2,597 were
scored. The 619 others are unknown. Every source winner remains reachable.
No full score is inferred for those 22 datasets.

### What happens when the best hybrid disappears?

One row compares the source winner with the best surviving configuration
across all budgets for that model. The metric is RMSE unless marked otherwise.

| Candidate | Dataset and model | Before | Best survivor | Loss | Base | Gain retained |
|---|---|---:|---:|---:|---:|---:|
| Two budget wins | herg_ki SVM | 0.547223 | 0.547415 | 0.000192 | 0.586082 | 99.51% |
| Two budget wins | abagym_Ang2 SVM, Spearman | 0.531101 | 0.502221 | 0.028880 | unknown | unknown |
| Three budget wins | humanness_therapeutic XGBoost, AUC | 0.969830 | 0.965834 | 0.003996 | 0.963493 | 36.94% |
| Top nine at all eight budgets | buchwald_hartwig RF | 13.588831 | 14.603497 | 1.014666 | 14.366383 | advantage lost |
| 95% gain | herg_ki SVM | 0.547223 | 0.548683 | 0.001459 | 0.586082 | 96.24% |
| 95% gain | logd DNN | 0.404948 | 0.405700 | 0.000751 | 0.463809 | 98.72% |
| 95% gain | logd SVM | 0.422138 | 0.425237 | 0.003100 | 0.495316 | 95.76% |

The 95% threshold saves 80 configurations beyond the exact minimum at the
expense of three scores. Only eight known positive gains could be relaxed.
The all-eight-budget example also left 18 of 62 comparisons with no scored
survivor. Those cases count as failures to produce an assessable search.

### Handwritten settings and missing evidence

Only nine of the 31 earlier tables exactly match the four handwritten lists
applied at all budgets. Applying them again everywhere would discard 35,421
recorded scores. A separate replay uses the intersection with those lists.
The expanded rule preserved every hand-source score. Four earlier losses
remained relative to the broader recorded search.

| Dataset and model | Broader best | After hand cuts and reduction | Loss | Gain retained |
|---|---:|---:|---:|---:|
| logd SVM, RMSE | 0.422138 | 0.425846 | 0.003708 | 94.93% |
| adme_hlm SVM, RMSE | 0.420866 | 0.421658 | 0.000791 | unknown |
| flab_expression_koenig DNN, Spearman | 0.763931 | 0.760482 | 0.003450 | unknown |
| buchwald_hartwig LightGBM, RMSE | 14.057313 | 14.347988 | 0.290675 | 75.57% |

Eight earlier files were unavailable for qm9_mu, qm9_alpha, herg_ic50,
chembl_qsar_d2, chembl_qsar_fxa, chembl_qsar_mpro, cdr_flexibility_h3 and
cdr_flexibility_l3. There were no refits.

## Automatic use by the ledger

With `experiments_search` set to `pruned`, the ledger waits for every expected
standard pruned fold to be marked successful and for the score files to exist.
It does not wait for full or fast. Before the first dependent experiment starts,
the worker verifies the clean scores, derives the four lists and saves them
under `cache_pruned/reduced_search/`. Each record contains a retained winner
for each model and fold, the source counts and the planned count per fold.
A separate smoke run uses its own fold 0 only.

The worker checks that each model has valid scores for all eight budgets.
The source files must agree on the search settings. The ledger does not need
a numerical `reduced_search_cutoff`. Old values of that field are ignored.
The record identifier separates reduced results from the standard searches
and from results produced with earlier lists. The worker refuses to use a
changed record after dispatch. The dependent experiments retain their own
explicit restrictions, including the distance search's kNN evaluator.

## Reproduction

The full CSV contains 120 rules, with separate source and reference scores,
the best surviving settings, raw losses and counts. The workbook gives the
main comparisons and the four lists per dataset. Both files are on Seagate in
`/Volumes/seagate/paper3_impl_2026-12-16/` as `clean_cutoffs.csv` and
`clean_cutoffs.xlsx`. The independent audit enumerates tied winners and
checks both sets of counts and score differences.

```sh
python3 -B tests/experiments/framework/clean_reduction.py \
  /Volumes/seagate/slim_precompute \
  --baseline /Volumes/seagate/kirby_cache/baselines \
  > /Volumes/seagate/paper3_impl_2026-12-16/clean_cutoffs_repeat.csv
```
