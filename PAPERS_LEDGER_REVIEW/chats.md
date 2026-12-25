# Who is doing what for Papers 2 and 3?

Paths in backticks refer to the Mac checkout. Several of these files have yet to reach Git and ARC.

[Master list](../PAPERS_TONIGHT.md) · [Next ARC command](../PAPERS_ARC_NEXT.md) · [Search choices](searches.md)

**25 December 2026. Four separate Codex chats started in KIRBy.** Open a title below, or find the title in the project. Each chat has the relevant outline, files and first assignment. The short text below each assignment is a handoff for continuing the work. Nobody needs to start four more chats.

**Main ledger chat** · I own the live plan, dependencies, workers, installation instructions and joint checks. Only Adelaide runs server commands and chooses research settings. A local test, an ARC check in a separate directory, a recorded production result and a verified paper result are different milestones. Give the date and code revision with every ARC reading.

## Independent assignments

All four chats returned reviews on 25 December. The ledger chat tested their changes together with the relevant workers and reports. The local corrections keep the starting features in the single-view comparison, preserve sample groups in the Paper 2 meta-learner, verify the detector results in N45 and save the fourth comparison in N47. The five [HER2 comparisons](paper3.md#her2-by-mutation-count) now save the breakdown by number of mutations. The fixed-hybrid comparisons in C21 and checks on the training groups in Paper 3 still need work. The antibody chat still needs [evidence from the corrected ARC check](antibodies.md). The individual assignments below identify the remaining checks.

### [Antibody search failures](codex://threads/01a2aeb4-072b-7a23-9ebd-61a6b1a664a8)

**Why this matters** · Ginkgo AC-SINS, Ginkgo HIC and AbCoV KD each failed all five original folds twice. The 15 failures still need an explanation. The four CDR H3 results belong to the ledger correction, separately.

**Work** · The first ARC check stopped before a fit because the reader looked for importance scores on the wrong samples. On the corrected reader, check each earlier error against each changed fit with the original training data. Check the saved scores before any retry. See [the failure record](antibodies.md).

> Continue the 15 antibody failures from the latest ARC diagnostic. Identify which predictions or features explain each failure, preserve every earlier attempt and show which fits can resume safely. Report each unresolved fold separately. Give the main ledger chat the evidence before any retry.

### [Hybrid searches for Papers 2 and 3](codex://threads/01a2aeb6-051a-7b23-89df-5ebae458883d)

**Why this matters** · A comparison with Full answers a different question from selecting the best hybrid to predict a held-out sample. The comparisons must support both the scores and the computing costs reported in Paper 2.

**Work** · Match search inputs, common settings, budgets and inner scores. Check the source of each experiment’s blueprint. Verify that different numbers of features on different training folds do not invalidate legitimate comparisons. [What can share a result](searches.md).

> Trace the main prediction and each comparison through Full, Pruned, Fast and Reduced. Preserve original, capped and uncapped results. Identify where the score can be read, where the experiment needs its own fit and where a separate timing is essential. Do not change the search list or the winner rule.

### [Paper 2 experiments and missing results](codex://threads/01a2aeb6-1bca-7171-a3eb-ecd13c08dc2c)

**Why this matters** · The December plan omits four comparison types. Even an experiment with a ledger entry can fail to save what the outline asks.

**Work** · Establish which other views can contribute to a fixed hybrid in C21. Cover each remaining source comparison. Check C21 and C22 on a hybrid with known added features, the comparisons of samples with identical feature values and the missing S03 tasks. Reconcile all four absent comparisons with their data and settings. Coordinate with the Paper 2 analysis chat on [the result list](paper2.md).

> For every Paper 2 result, show what the experiment writes and what the analysis reads. Test the cases most likely to need new predictions. Preserve ordinary single views and the features the hybrid chose. Send the ledger chat a list of missing calculations and a check that each new result can be read.

### [Paper 3 similarity and noise experiments](codex://threads/01a2aebc-1397-7680-ad04-b1297dd1a60b)

**Why this matters** · The noise experiments need predictions, original and changed labels, and the identities of the selected features. A final score alone cannot reconstruct all the comparisons.

**Work** · Trace the [training groups](paper3.md#which-samples-stop-a-neural-network-from-training) through ordinary fits, changed samples and restarts. Check the fourth N47 fit and the HER2 breakdown on the first ARC results. Verify the binary similarity exclusion against the changed grouping rule, the three-class exclusions and how to recover S05 results by model. Review [each similarity and noise comparison](paper3.md) with the analysis chat. Leave the cliff criteria with the activity cliff chat.

> Trace each requested Paper 3 result to a saved field and a check on a small example. Identify changes needed before workers start. Verify what runs independently of cliff decisions. Keep the 124 first noise results and the later 800 separate.

## Existing chats

| Where to continue | Work before release | Evidence for the main ledger |
|---|---|---|
| [Report ARC run progress](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) | Check the production revision, active jobs and timeouts against Slurm. Reconcile the H3 correction, QM9, hERG blocking and FLAb. | Account for every fold once, confirm that retries resume and compare ready work to suitable waiting jobs after each change. Record slow jobs and remaining time. |
| [Review cliff coefficient results](codex://threads/01a284de-7051-7123-b6fc-e92c4ce7bcea) | Continue the nine items in the Mac copy of the activity cliff list (`PAPER3_IMPLEMENTATION/25_AC_completion.md`). Match the six criteria to the settings, the 40 extra comparisons and their outputs. | Show which of the 14 tasks each comparison uses and how missing coefficients, pairs and series are handled. Confirm MoleculeACE separately. Leave the stopped analysis chat stopped. |
| [Review pretraining handoff](codex://threads/01a29807-23ba-7ca0-94ae-4a83d9156b3a) | Reconcile the nine timed-out comparisons with saved progress. Check the five QM9 folds, exclusions and four input lists or targets. [Pretraining details](inputs.md#what-remains-before-pretraining). | Verify the 55 comparisons, exact selected features and a restart of each objective before relying on the 220 training results. Distinguish the recorded decisions from the remaining checks. |
| [Review F41 handoff](codex://threads/01a29802-c572-7ed0-bb45-cdd7941de271) | Verify the four lists of sequence models and the separate F44 work. Prefer ARC CPU when practical. | Report complete scores, timing, failure counts and which models still need HTC. Match approved choices to exact settings and code. |
| [Review Paper 2 dataset workflow](codex://threads/01a2871d-8352-7d22-b5bd-093c060eec7f) | Keep promotions and new sweeps on hold. LSST, Crop, FI-2010 and RoBo6 specialists have preserved their checks. [New task requirements](inputs.md). | For each task released later, verify the research comparison, views, independent folds, exact fits for model selection, the two chosen models where applicable and all dependent experiments. Preserve the existing six nucleotide vector searches. |
| [Prepare Paper 2 analysis handoff](codex://threads/01a2aa60-a36e-7582-b502-00caf14d869a) | Compare the Mac analysis register (`tests/analysis/paper2_figure_and_table_register.md`) to actual writer output. | Show each table or figure from checked results. Keep historical examples separate. List absent inputs and failed comparisons. |
| [Prepare Paper 3 analysis handoff](codex://threads/01a2aa60-f5d5-7d53-85b6-7c3a197ecf21) | Match the Mac results register (`PAPER3_IMPLEMENTATION/26_paper_3_results_register.md`) to similarity, noise and cliff outputs. | The [HER2 analysis](paper3.md#her2-by-mutation-count) passed 24 checks on artificial results for N43, N44, S05, S08 and S10. Match real task, fold, method and sample identities to the worker. Report missing predictions before large runs start. |

## How the reports come together

1. A specialist returns the affected outline question, evidence, changed files, test result, unresolved choice and the exact work that still has to wait. Record anything that would invalidate an existing result.
2. The ledger chat checks the combined code and plan on a separate copy. Reconcile expected tasks, folds and settings with the actual records. Preserve previous completions, claims, failures and timings. Keep unrelated work available.
3. Adelaide installs the checked revision. The ARC chat checks the version used by new workers and reports any still running earlier code. The ledger chat compares the first saved result and a resumed calculation with the analysis reader for each newly opened kind of work.
4. After any change to the plan, compare verified ready work with waiting jobs by time, memory and device. Record new job IDs only after Slurm accepts them. During monitoring, review the 124 standard noise calculations on the four representative tasks. Check which later calculations have already started. The ledger changes priorities and continues running.

A chat assignment is a place to continue the work. The [master list](../PAPERS_TONIGHT.md#what-has-to-be-true-before-only-monitoring-remains) records the evidence needed for completion. A chat title alone says nothing about whether a calculation has run.
