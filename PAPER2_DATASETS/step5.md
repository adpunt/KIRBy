# Step 5 · Review the initial sweep

Adelaide chooses whether to keep the task, which views to retain, which augmented features to use and which two downstream models to take forward. The [ledger](../tests/experiments/papers/sweep_selection.py) checks a proposed selection. It does not choose from scores.

## What Adelaide receives in chat

Write for an ML engineer who knows KIRBy and may be new to the subject. Use [KIRBy vocabulary](../VOCABULARY.md). Give enough context to understand what the model receives. Explain a domain detail only when it changes the recommendation or implementation.

1. Start with a recommendation to continue, cut the task or resolve a specific missing comparison. For a retained task, name the proposed two downstream models and why each earns a place.
2. Show one table for the task. Include every candidate view once, even when excluded. Name the metric and the models used for the average gap above the table.

| View | Width | Best validation score and model | Models this view won with | Average gap | Runtime (seconds) | Overlap | Recommendation and reason |
|---|---:|---|---|---:|---:|---|---|
| View name | Features | Score and model | Model names | Metric units | Time for the named fit | Shared features and view | Keep, exclude or defer, with evidence |

3. State which augmented features to keep or exclude using the paired results. Give the reason for each remaining downstream model exclusion. Keep shared reasons together and name each affected candidate.
4. For each dataset, [review C33 before the Pruned searches](#should-c33-run-upfront). Record the decision before requesting the hybrid searches. Check [an exact request for 5,000 features](#would-testing-5000-features-help) separately.
5. Ask Adelaide to confirm or adjust the proposed selection. Link the full measurements and technical notes. Skip the recap and any discussion of choices already settled.

A reason must connect evidence to an action. For example, if two audio views contain the same pitch measurements, name both and explain which measurements would be counted twice. If the overlap is only suspected, say what needs checking. Avoid claims of redundancy based on similar names or scores.

## Check the evidence

Use the [initial sweep](before_the_sweep.md#initial-sweep) report for one prediction task at a time. Keep different inputs, splits and benchmark reproductions identifiable. Compare validation results on the same samples, folds and metric. Reserve final test results for assessment. Check which samples a score covers before using a field named `heldout_score`.

Compare the requested fits with completed fits. Show failed, timed-out, unrequested and incompatible comparisons separately. Report missing compatible fits to the ledger chat. Never substitute a zero. A missing comparison that could change the decision needs resolving before final selection.

## Which views performed well?

Use all three criteria together. For each view show the best validation score and model, which models the view won with, and the average gap. Show which comparisons each view has. Give scores in the task metric and accuracy gaps in percentage points.

1. **Best performance.** Order views by their best score with any comparable downstream model. Respect whether higher or lower is better.
2. **Best view for each model.** Identify the winning view for every model. Show exact ties together.
3. **Smallest average gap.** For each model, measure how far each view falls short of that model’s best score. Average the gaps across the same models for every view being compared. Smaller is better.

For example, a model with 94% accuracy on its best view and 93% on another gives the second view a gap of one percentage point. For an error metric where lower is better, subtract the winning error from the view’s error.

Consider the union of views highlighted by the three criteria. Recommend a selection without fixed quotas or a combined score. Explain each inclusion and exclusion, especially when the criteria disagree. Keep restricted comparisons separate when the models do not cover the same views. A view tested with one model cannot establish consistency across six.

## What changed when features were added?

For each separate addition, report the starting view, model, score before and after, improvement in the task metric, features admitted and time in seconds. Verify identical samples, folds, preprocessing and settings. Distinguish a complete addition from a selected subset.

Keep standalone and paired evidence together for narrow views. Weak performance alone cannot establish usefulness as an addition. If a proposed pairing has no result, request a matched comparison through the ledger before claiming a benefit.

## What should continue?

Give a short recommendation for each task. Name the strongest observed model and view together. Compare possible second models on the same views. Explain any measured advantage, duplicate information, input restriction or runtime difference that changes the recommendation. Show measured times in seconds or “not measured”. A standalone score does not establish a hybrid gain.

Keep a view that wins for one model visible even if its average gap is large. Leave trade-offs to Adelaide. No automatic removal for cost or automatic promotion of weak views to augmented features.

## Do these views need smaller budgets?

Review per-series and per-time-step inputs separately from their vector conversions. For each training fold, count the available trajectories after preprocessing and the features available after conversion. A trajectory with 46 positions counts as one trajectory. The [ARC checks](interactive.md#rml22-and-tata) used five trajectories for one TATA fit and 85 features for its vector comparison. Those examples measure individual inputs. Check the full set of views before recommending budgets.

List the requested and actual feature counts, including any whole views and additions. If the smallest planned request already uses everything, show which smaller requests would give distinct feasible hybrids. Check that the model accepts them. Report any existing validation scores and measured times for those choices. Bring the proposed budgets to Adelaide before the hybrid searches. Leave the existing comparisons intact.

## Should C33 run upfront?

Adelaide, 29 December, on allowing every eligible C33 budget to win · “sure but this means it needs to be run upfront with the pruned searches, and this is a per-dataset question (something for the new datasets chat)”.

The new datasets chat should bring one recommendation per dataset to Step 5. List the prediction tasks covered, including any conversion to vectors. Record Adelaide’s answer and the affected tasks in the handoff. Leave a missing answer open. The initial sweep can finish before this decision.

- Report usable features, training samples per fold, eligible C33 requests, and evidence for a gain and its cost. Mark unmeasured gains or time explicitly. The current [C33 comparison](../tests/experiments/complexity/c33_budget_overfitting.py) uses vectors. Check compatibility separately for native inputs. A result on vectors cannot establish the native result.
- Where included, plan C33 with Pruned. Make its search available as soon as the required Pruned settings exist. For each prediction asking for the best hybrid, wait for the eligible searches on the same training fold. All eligible C33 budgets may win, including requests based on the training sample count. Keep C33’s overfitting comparison intact.
- Record any missing folds and any augmentation conditions C33 does not cover before release. Verify that settings learned from other folds cannot influence selection. Repeat selection on changed training labels where required. A missing comparison cannot be treated as a win for a smaller budget.

## Would testing 5,000 features help?

Adelaide asked on 29 December to discuss a larger budget per dataset if the models benefit from more features and the compute time looks reasonable. The review compares 2,000 and 5,000 requested features. The review authorises no new search.

- For each proposed downstream model, give the training sample count per fold, the usable width of the retained views and the actual features used. Count a complete trajectory once. Record when a larger request would use exactly the same inputs.
- With the same model, settings, samples and validation folds, compare the best smaller budget with 1,000 and 2,000. Include any available measurements above 2,000 at their actual budgets. Report scores in the task metric, how often a gain repeats across folds and measured seconds for the same work. Separate scoring time from the time for the whole search.
- The initial sweep compares standalone views and paired additions. A wider view can change the information as well as the width. If matched hybrid evidence is missing, say which scores and times are unmeasured. Return to the question when Pruned results are available. Step 5 can proceed without a hybrid search.

Adelaide, 29 December · “if those are winning I want the winning combinations used”. Keep the overfitting comparison intact. Where a larger budget is eligible, compare the whole blueprint with the smaller alternatives on the same training fold using inner validation. Record which blueprint reaches prediction, including the downstream model, budget, settings, augmentation and features actually used. Report any mismatch. Never select a budget from final test scores. Testing exactly 5,000 remains a separate decision for each dataset.

## Record Adelaide’s decision

Record the task, reviewed results, reasons and either a cut or the chosen views, augmented features and models. The current [selection check](../tests/experiments/papers/sweep_selection.py#L38) accepts one to ten standalone views and exactly two different models. Augmented features are recorded separately. Ten is a limit at this check only.

Before a hybrid search, have the ledger chat verify the approved model and view pairs, actual settings and matching fit keys. Return missing compatible comparisons to Step 4 and review any changed results. Keep hybrid searches closed until Adelaide confirms the selection.
