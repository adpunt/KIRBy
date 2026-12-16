# Which settings can a dataset omit from repeated hybrid searches?

**Current step 2.** Compare automatic rules using saved scores. No cutoff selected.

| Step | Work | Completion check | Status |
|---|---|---|---|
| 1 | Identify the evidence | Separate complete and partial searches. Match both models and every budget. | 9 complete datasets, 22 partial, 8 missing in the earlier searches. |
| 2 | Replay candidate rules | Compare absolute and relative score gaps, place among the best configurations and required budget count. Include all changes in the four lists. | In progress |
| 3 | Inspect failures | For each rule, locate the largest loss for each dataset and model. Identify the setting responsible. Distinguish losing a budget winner from losing the best score across budgets. | Pending 2 |
| 4 | Test protection of the best hybrid | Compare each rule with and without retaining all settings used by each model's best clean hybrid. Check whether any hybrid still beats the best single view. | Pending 2 |
| 5 | Test transfer | Withhold each fold's scores in turn. Repeat pruning and selection without those scores. Measure the loss on the withheld scores. | Pending 2 |
| 6 | Revise and repeat | Change the rule in response to measured failures. Compare against earlier rules using the same scores, budgets and models. | Pending 3–5 |
| 7 | Present the tradeoff | Report score pairs, retained advantage over the best single view, and fit time saved by cutoff. Flag unknown comparisons. | Pending 6 |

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
