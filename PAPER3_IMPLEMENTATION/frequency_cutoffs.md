# Frequency cutoffs for the clean reduced search

**Comparison only.** Adelaide selected the [earlier expansion up to three](clean_cutoffs.md).
The frequency thresholds below remain experimental.

## Count appearances within each budget

Rank configurations separately for every model and budget on the unrounded
mean clean score. Include every tie at the last qualifying place. Count each
appearance, so two configurations at one budget can give the same value two
votes. A value must meet the threshold for at least one model, except for the
evaluator where the model counts are added together.

| Setting | Count appearances in | Keep at least | Combine models |
|---|---:|---:|---|
| Importance method | Top 3 | 2 | Either model |
| Allocation method | Top 10 | 12 | Either model |
| Internal evaluator | Top 1 | 2 | Pooled |
| Representation count | Top 5 | 6 | Either model |

These are the smallest total planned counts I found for raw votes under the
requirement that all main and hand-source winners and all available full
winners in the main comparison remain reachable. This statement is confined
to the tested family, the recorded eligible settings and the 31 datasets.
The counts do not guarantee a winner on a new dataset.

## Weight appearances by budget performance

For each model on each fold, rank all eight budgets by the score of their best
hybrid. Give tied budgets the same rank. Count one appearance per qualifying
budget, even if a setting occurs twice in the top two.

| Setting | Qualifying place within budget | Keep when total reaches |
|---|---|---:|
| Importance method | Top 1 | 1 point |
| Allocation method | Top 2 | 1 point |
| Internal evaluator | Top 1 | 1 point |
| Representation count | Top 2 | 1 point |

A qualifying appearance earns 1 divided by the budget's rank. A value that
qualifies at the second, third and sixth best budgets gets 1/2 + 1/3 + 1/6 = 1
and stays. A value qualifying at just the second and third receives 5/6 and goes.
All eight budgets vote and all eight remain in the reduced search. The integer
weights for eight budgets are 840, 420, 280, 210, 168, 140, 120 and 105.
The threshold is 840. This avoids rounding an exact tie below the cutoff.

A model's best hybrid across budgets contributes one full point to each of its
settings. This guarantees that hybrid remains available on the same scores.
It does not guarantee that every budget retains its winner or that a setting
selected by averaging across outer folds survives. Apply the threshold
separately for each model and fold, then take the union for one dataset-wide
set of four lists. The historical files support one whole-dataset search per
dataset. More outer folds can expand the union. The savings below do not
measure a five-outer-fold search.

## Results and decision

Each row covers 31 datasets and 62 model comparisons. A configuration includes
its model and budget. Nine complete recorded searches allowed calibrated pruning
to be replayed. The other 22 were partial as recorded. The source contained
62,042 scored configurations. The full comparison covers the 18 model results
on those nine complete datasets. Hand cuts are a second replay on the same
datasets and are counted separately.

| Rule | Planned | Worse than source / 62 | Worse than full / 18 | Worse than hand source / 62 |
|---|---:|---:|---:|---:|
| Top 1 at least once | 47,016 | 0 | 0 | 0 |
| Top 2 at least twice | 42,120 | 2 | 1 | 0 |
| Top 4 at least five times | 32,384 | 6 | 3 | 4 |
| Top 4 at least eight times | 11,560 | 22 | 11 | 20 |
| Grouped comparisons with current pruning thresholds | 60,792 | 1 | 0 | 0 |
| Grouped comparisons with recalibrated thresholds | 47,960 | 0 | 0 | 0 |
| Plain counts in the first table | 39,880 | 0 | 0 | 0 |
| Thresholds on shares of appearances | 36,464 | 0 | 0 | 0 |
| Weighted, top 1 for every setting | 6,448 | 0 | 1 | 0 |
| Weighted, count every occurrence in qualifying places | 14,632 | 0 | 0 | 0 |
| **Weighted, one vote per qualifying budget** | **12,256** | **0** | **0** | **0** |
| Weighted, raise representation count threshold to 1.125 | 11,904 | 0 | 0 | 0 |
| Previous expansion up to three | 5,296 | 0 | 0 | 0 |
| Previous exact winners only | 2,928 | 0 | 1 | 0 |

The weighted rule saved 80.25% of planned configurations and reduced the search
for all 62 models. Raising one threshold to 1.125 saves another 352 but removes
the guarantee for a setting that appears only at the strongest budget. The
earlier expansion saves a further 6,960 configurations over the recommended
weighted rule. There is no measured score benefit for the weighted rule over
that earlier proposal. The weighted rule keeps more alternatives that repeatedly
perform well.

The plain count rule makes 43 model searches smaller, leaves 15 unchanged and
enlarges four. Those four are caco2 SVM, logd DNN and both abagym_EGFR models.
The expanded lists can include combinations that pruning had removed.
The nine complete datasets require 17,768 planned configurations for plain
counts, 5,632 for weighted votes and 2,080 for the earlier expansion, compared
with 26,480 scored after replaying pruning. These are counts, not timings.

All three retained the entire original advantage for all eight model cases
with verified bases. The other 54 had unknown base scores. The weighted rule
has 149 planned combinations with no saved score, all on partial datasets.
Plain counts have 1,136 and the earlier proposal has 619. A surviving recorded
winner is verifiable even when some additional combinations are unscored.

### What determined the cutoffs

- Top 2 at least twice lost adme_hlm SVM, from 0.420866 to 0.421658 RMSE,
  and flab_expression_koenig DNN, from 0.763931 to 0.760482 Spearman.
- Top 4 at least five times lost six best scores. The largest Spearman loss
  was abagym_Ang2 GP, from 0.534756 to 0.474679. On herg_ki DNN, RMSE went
  from 0.553718 to 0.559423 against a base of 0.608364, retaining 89.56%.
- Using top 4 at least five times just for representation count alongside
  the other plain cutoffs saved 2,616 more configurations. It lost a
  ginkgo_acsins GP hand-source winner, from 0.577358 to 0.575418 Spearman.
  The matched base is unknown. Top 5 at least six times preserved it.
- Weighted top 1 throughout preserved every source winner. On ginkgo_titer
  RF the source scored 0.405331 and full scored 0.428599 Spearman. Widening
  any single list to top 2 did not recover it. Widening allocation and
  representation count together did. This single case determined that
  distinction. It is in-sample evidence, not independent validation.
- The handwritten replay has four pre-existing gaps against broader searches.
  None of the three principal rules enlarged them. See the raw score pairs in
  the [earlier report](clean_cutoffs.md).

### Method and independent checks

The engine compares values with the other three settings fixed. The grouped
comparisons above reproduce that idea on all saved clean fold means. The
engine itself uses the first two folds for its votes and breaks ties by order.
The frequency study credits every boundary tie. The grouped comparisons are
additional reduction rules, not replacements for the initial pruning replay.

For configuration frequency, the sweep covered X from 1 to 240, capped by the
available configurations. For grouped comparisons it covered 1 to 5. We tried
pooled and separate models, raw counts, distinct budgets, shares, opportunity
adjustment, per-axis and common cutoffs and different budget weights. For fixed
X and a voting method, the weakest frequency among required winner settings
bounds the strictest lossless cutoff. The calibration tables had unique winners.
The search removed dominated per-axis options before comparing products across
axes. The workbook includes 24 comparisons selected to show the tradeoffs,
including thresholds that do lose winners. No original winner was added back
after counting votes.

A setting absent from every scored configuration after calibrated pruning
stays eligible. Earlier partial searches and handwritten replays are restricted
to their observed settings. Restoring everything absent from historical partial
searches would have made top 1 at least once require 76,128 configurations.
The same source, reference and prior results were checked row by row. The
earlier proposal keeps its original missing-setting policy. Counts for evaluated
configurations resolve the matched evaluator separately for each model.

## Ledger implementation

The [selected rule](clean_cutoffs.md) uses every registered model. Factor Xa and
Mpro currently have three each and had no earlier comparison here. Their
additional model is included in the implementation.

The detailed workbook and CSV are on Seagate in
`/Volumes/seagate/paper3_impl_2026-12-16/` as `frequency_comparison.xlsx`
and `frequency_final.csv`. The vote calculation, search over thresholds and
score replay are in `tests/experiments/framework/frequency_votes.py`,
`frequency_study.py` and `frequency_report.py`.
