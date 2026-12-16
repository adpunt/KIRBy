# Which settings can a dataset omit from repeated hybrid searches?

**Superseded.** Use [the same-data cutoff comparison](clean_cutoffs.md) for
the decision. The exploratory work below used a different objective.

**No universal cutoff established.** The separate rank thresholds preserved all
186 recorded noisy wins. When chosen without each family, they saved fit time on
one of nine complete datasets. No setting has been selected.

| Step | Work | Completion check | Status |
|---|---|---|---|
| 1 | Identify the evidence | Separate complete and partial searches. Match both models and every budget. | 9 complete datasets, 22 partial, 8 missing in the earlier searches. |
| 2 | Replay candidate rules | Compare absolute and relative score gaps, place among the best configurations and required budget count. Include all changes in the four lists. | 10,221 usable combinations of rule and cutoff |
| 3 | Inspect failures | For each rule, locate the largest loss for each dataset and model. Identify the setting responsible. Distinguish losing a budget winner from losing the best score across budgets. | First comparison complete |
| 4 | Test protection of the best hybrid | Compare each rule with and without retaining all settings used by each model's best clean hybrid. Check whether any hybrid still beats the best single view. | First comparison complete |
| 5 | Test transfer | Withhold each fold's scores in turn. Repeat pruning and selection without those scores. Measure the loss on the withheld scores. | First comparison complete |
| 6 | Revise and repeat | Change the rule in response to measured failures. Compare against earlier rules using the same scores, budgets and models. | Completed on 31 datasets in 15 groups |
| 7 | Present the tradeoff | Report score pairs, retained advantage over the best single view, and fit time saved by cutoff. Flag unknown comparisons. | Reported below |

## What counts as evidence

The four lists are shared across outer folds. Every model and budget remains eligible.
Each comparison uses the dataset's own metric. No acceptable score loss has been specified.
Where the best score stays identical, any existing advantage must survive.
Where the score changes, a missing single view score leaves the advantage unknown.

The earlier searches of the whole dataset support replay of the hand cuts and calibrated pruning.
The recorded fit times estimate savings. No model is refitted.
Withholding a score tests sensitivity to changes in ranking. Training samples overlap across folds.
Only matched searches with injected noise can establish what survives under that noise.

## Earlier comparison

Applying the recorded hand cuts across all eight budgets and requiring a win at any budget
changed the best score for one model on one of the nine complete datasets.
On adme_hlm, SVM changed from 0.420866 to 0.421658 RMSE.
The corresponding best single view score is unverified.

## What transferred across datasets

There are 31 earlier searches for both chosen models, nine complete and 22 partial.
The other eight datasets have no matching earlier search here. No model was fitted.
The complete searches have 34.82 recorded full-search fit hours. The time estimates
below exclude overhead and cannot establish a speedup over running pruning itself.

Each rule produces four lists for a dataset. A value qualifies if it appears in a
configuration among the top N at K distinct budgets for either model. Tied scores
share a rank. Every setting of each model's best clean hybrid survives, including
ties. A value never observed in the source stays eligible. Repeated observations of
one budget do not add votes. When replaying the hand cuts, the comparison keeps
every available budget. The complete searches also allow replay of calibrated
pruning. For the 22 partial searches only recorded configurations can be checked.

### Noise

These checks use the two selected hybrids and two bases for each model, fold and
draw in the earlier n15 results. The table uses calibrated pruning for complete
searches and the hand cuts for partial searches. It counts a miss only if all
recorded hybrids beating both bases disappear. A missing replacement score is
unknown. The final column gives the largest observed advantage of a missed hybrid
for top 4 at six budgets, in the metric shown. It does not estimate the loss after
searching again.

| Dataset | Search | Complete comparisons | Wins | Missed, top 4 at 6 | Missed, top 5 at 2 | Missed, top 9 at 3 | Largest missed advantage |
|---|---|---:|---:|---:|---:|---:|---|
| qm9 | partial | 18 | 17 | 0 | 0 | 0 | — |
| herg_ki | complete | 18 | 15 | 8 | 0 | 0 | 0.04962 RMSE |
| caco2 | partial | 89 | 78 | 28 | 0 | 0 | 0.03283 RMSE |
| logd | partial | 18 | 18 | 5 | 0 | 0 | 0.08649 RMSE |
| herg | partial | 18 | 18 | 2 | 2 | 0 | 0.00549 AUC |
| ddg_combined | partial | 30 | 16 | 3 | 0 | 0 | 0.59996 Spearman |
| ginkgo_colloidal | partial | 29 | 17 | 12 | 0 | 0 | 0.17462 Spearman |
| humanness_therapeutic | complete | 2 | 0 | 0 | 0 | 0 | — |
| buchwald_hartwig | complete | 18 | 7 | 5 | 0 | 0 | 1.12530 RMSE |
| Total | | 240 | 186 | 63 | 2 | 0 | |

There were 18 incomplete comparisons. The 186 wins come from eight datasets.
Draws and folds overlap. The earlier whole-dataset searches used different splits
from n15. A missing selected hybrid is evidence of risk. Keeping it does not prove
it would be selected again. For the aggressive rule, 17 of the 63 misses removed
the only recorded hybrid above both bases. The top 5 rule lost two wins through
the DNN internal evaluator on herg.

### Choosing the thresholds again with each family left out

The 15 groups keep the hERG endpoints together, the ADME datasets together,
and likewise for ABAGym, FLAb, Ginkgo, NT, the two TZ tasks and the two
Buchwald datasets. Other datasets are each their own group. These are groups
for sensitivity checks and do not establish independence.

For each budget count from one through eight, the strict comparison finds the
smallest threshold preserving every tied best configuration across budgets per
model, including the withheld scores, and every recorded noisy hybrid above
both bases in the training groups. It maximises the mean fraction of full fit
time saved per complete dataset. Separate cutoffs optimise each list alone,
then check the combined result. This does not search every joint combination.
A list stays unchanged if reducing it gives no measured benefit. This strict
comparison is a candidate test. It does not set an acceptable score loss.

The analysis repeats the entire choice excluding one group at a time. It then
uses the excluded datasets' own clean scores to derive their lists and checks
their outcomes. Withholding each of the five fold scores also removes it from
the pruning votes and list construction. Some training rows overlap. These
are internal sensitivity checks, not independent predictions for new datasets.

### How large were the losses?

When a single budget win qualified a setting, the calibrated replay changed 20
of 90 withheld best scores. Two of the 24 known advantages disappeared.

| Dataset | Model | Fold | Metric | Best available | Best retained | Best single view |
|---|---|---:|---|---:|---:|---:|
| humanness_therapeutic | XGBoost | 3 | AUC | 0.979088 | 0.974301 | 0.975813 |
| buchwald_hartwig | LightGBM | 0 | RMSE | 16.019919 | 16.871817 | 16.406637 |

Both configurations were available after pruning. The reduction removed the
advantage. The first case also failed when a common rank threshold was chosen
without the humanness dataset. Looking only at mean clean scores would miss both.

The separate rank thresholds learned on all datasets were top 57 at five
budgets for importance method and top 39 at seven budgets for representation
count. The allocation and evaluator lists stayed intact. The 6.347 hours came
from adme_mdr1 (3.728), adme_hlm (1.379), herg_ki (0.647) and abagym_Ang2
(0.593). Repeating the choice without each family left only the 0.593 hours
on abagym_Ang2. The held score for ginkgo_acsins LightGBM fell from 0.637760
to 0.626161 Spearman. Its matched single view score is missing.

A separate calculation selects the hybrid using only the remaining fold scores
and evaluates that choice on the withheld fold. For the separate rank thresholds
chosen without the family, the reduced and full choices had identical scores in
90 of 90 comparisons. The pruned choice differed in six. A different combination
can become available when the four lists are searched together.

### Allowing small losses

For each model, the comparison expresses a loss as a fraction of the distance
from its best score to its median score across the recorded configurations and
budgets. A zero distance permits only zero loss. The candidate limits were 0%,
1%, 5%, 10% and 25% of that distance. These are sensitivity checks. They are
not percentages of the metric or choices for the experiments. Each candidate
must also preserve every known advantage across budgets and at least one
recorded winning hybrid for every noisy win in the training families.

The score-based alternative uses the gap from the winner divided by the gap
between the winner and median **at the same budget for the same model**. With a
tied median only a tied winner qualifies on that budget. The rank alternative
uses place alone. Across the five loss limits, the common rank rule saved 0.543
hours when each family was excluded and still lost the known AUC advantage
above. The common scaled gap rule saved zero hours on the excluded families.

### Comparison across all available datasets

Each dataset appears once per comparison, using calibrated pruning where possible
and otherwise the partial hand search. The 62 model scores and 310 withheld scores
give 372 comparisons. Only eight of the 62 and 40 of the 310 have matched single
view scores. Of those, 42 were wins. The 186 noisy wins include 38 with a sole
winning hybrid. The first four rows use the stated fixed rule. The last two
repeat threshold selection with the evaluated family excluded.

| Rule | Full fit hours saved out of 34.82 | Complete datasets saving time | Best scores changed out of 372 | Changes without matched base | Known wins lost out of 42 | Noisy wins missed out of 186 | Sole noisy winners missed out of 38 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Top 1 at 1 | 6.504 | 7 | 37 | 32 | 2 | 4 | 3 |
| Top 4 at 6 | 30.200 | 9 | 148 | 114 | 4 | 63 | 17 |
| Top 5 at 2 | 4.290 | 3 | 16 | 15 | 0 | 2 | 2 |
| Top 9 at 3 | 1.906 | 2 | 15 | 15 | 0 | 0 | 0 |
| Common rank, family excluded | 0.543 | 1 | 3 | 0 | 1 | 0 | 0 |
| Separate ranks, family excluded | 0.593 | 1 | 1 | 1 | 0 | 0 | 0 |

Protecting a setting whenever a model observed it on fewer than K budgets
changed none of these totals. Separate ranks with the family excluded changed
nine individual budget scores, including eight on withheld folds. None lost a
known advantage. The top 4 rule lost 43 known advantages at individual budgets.

### Reproduction and limits

Run from the repository root with the earlier saved searches on Seagate.
The optional cache contains extracted scores only. Use a fresh output path
to preserve earlier comparisons.

```sh
python3 -B tests/experiments/framework/reduction_families.py \
  /Volumes/seagate/slim_precompute \
  /Volumes/seagate/kirby_cache/baselines \
  /Volumes/seagate/kirby_results_2026-10-10b/noise/n15_clean_vs_noisy_hybrid \
  --cache /Volumes/seagate/paper3_impl_2026-12-16/family_scores \
  > /Volumes/seagate/paper3_impl_2026-12-16/families_repeat.jsonl
```

The 12,000 records in families.jsonl contain the lists, scores, base comparisons,
changed budgets and timing for each comparison. Each rule pair gives budget count
then threshold. A zero pair leaves the list intact. The order is importance,
allocation, internal evaluator and representation count.

The main remaining uncertainty is how often a good hybrid survives a change in
training labels across datasets. To assess this directly requires matched
standard pruned searches across all folds and budgets, and scored alternatives
under the changed training conditions with their corresponding bases. A full
clean comparison on herg_ki alone cannot answer that question. The paired
score exporter and compare_reduction_rules.py --export support the clean
comparison when additional matched searches become available. No cutoff from
this analysis has been applied to experiments.
