# Why 15 original antibody folds stopped

[Master list](../PAPERS_TONIGHT.md) · [ARC instructions](../PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits) · [Antibody chat](codex://threads/01a2aeb4-072b-7a23-9ebd-61a6b1a664a8)

**No cause has yet been verified on ARC.** Each failure used both automatic attempts. The 25 December report names 14 failures to produce a finite Spearman correlation and one failure during hybrid construction. Every reported configuration requested ten features. A missing correlation can come from constant predictions, constant validation labels or another problem. Reproduce the fit before attributing a cause.

## What happened on ARC?

The three jobs logged each failure on the last attempt. Each number below is an **outer fold**. The log message `fold-0 eval FAILED` refers to a pruning calculation inside that outer fold. The pruning calculation uses the first two inner folds here.

| Prediction task | Evidence | Check next |
|---|---|---|
| Ginkgo AC-SINS · 14323503 | GP with DeepLIFT. The DNN internal evaluator gave undefined scores on folds 0, 1, 2 and 4. Fold 1 used `softmax_T1`, the others `performance_weighted`. Fold 3 used the GP internal evaluator with `performance_weighted`. | On fold 3 read the earlier tracebacks. “All folds failed” alone does not identify the reason. Verify which views received a score on each inner fold. For GP check the fitted kernel and distinct predictions. |
| Ginkgo HIC · 14323506 | GP and DNN internal evaluator. Folds 0, 2 and 3 used `performance_weighted`. Folds 1 and 4 used `power_2`. All used DeepLIFT except fold 4, which used LightGBM gain. | Check GP predictions and the entropy features generated from the same training samples. |
| AbCoV KD · 14323500 | LightGBM, `wglobal_power2` and DeepLIFT. Fold 3 used the random forest internal evaluator. The others used DNN. | Check both inner folds used for pruning on folds 2 and 4. On folds 0, 1 and 3 check that the configuration survived pruning and inspect every saved inner fold. Verify the features selected from the global pool, fitted trees and distinct predictions. |

The separate **CDR flexibility H3** issue was a log-reading error. The four saved results passed independent checks. Recover them without another fit. See [all five AUROC scores](../PAPERS_TONIGHT.md#arc-progress).

## Which checks prevent a wasted retry?

1. **Find the correct files.** The earlier ARC check at `7359cb53` tested zero fits. Feature importance used the training part of an internal split. Scores for allocating features used both parts. The corrected [diagnostic](../tests/experiments/papers/check_ginkgo.py) uses the samples for each calculation in the order used by the search. Check the input record, view identities, groups, importance, evaluator, metric names and saved values. Keep validation labels out of feature importance.
2. **Reproduce the error.** The old log omitted the representation count. The saved settings include two, three, five and all views. Compare the earlier and corrected selections on the same training samples. Undefined scores could put a view ahead of a higher scoring view in the earlier ordering. That possibility alone does not explain the failures. Record whether the two selections differ and whether the error recurs. Keep missing scores distinct from zero.
3. **Check every requested fit.** The [retry preview](../tests/experiments/papers/retry_failed_searches.py) now derives the expected inner folds and representation counts from the search. With four counts, the pruning check needs eight current scores. A five-fold check needs twenty. It requires the same type of failure on the earlier selection and finite scores for all the required fits on the current selection. For the generic construction error, require tracebacks that agree on the same representation count. A check that cannot reproduce the previous failure cannot demonstrate a correction.
4. **Check saved work separately before any retry.** Compare the [saved selections](../src/kirby/_view_order.py) for every affected internal evaluator, representation count and inner fold. A changed selection can invalidate an earlier score or pruning decision. Keep the original files and attempts. Reuse only matching inputs, selected features and scores. Report incompatible saved work to the ledger chat before authorising any retry. A successful replay of one configuration cannot certify the remaining search.
5. **Verify the resumed search.** Check the new attempt, all required inner scores and the saved winner against the production inputs. Confirm the earlier attempt history is intact. Report unresolved folds and any affected capped or uncapped searches separately.

**Local evidence** · The old retry reader accepted an incomplete one-fit report. Twelve new cases exposed missing, repeated or incompatible fits. After correction, 100 local tests passed across the diagnostic, retry, saved results, view order and early checks. ARC confirmation is outstanding. The fixes do not change active jobs, enable retries or turn failed results into completed ones.
