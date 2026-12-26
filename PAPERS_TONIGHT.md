# Papers 2 and 3 · master list

**Both papers still have work missing from the live ledger.** At the last ARC reading on 25 December, 43 of 195 original folds had verified search scores. Neither paper had a verified production experiment result. The separate hERG Ki checks passed. ARC still used `b0ea8b23` at 19:13 UK time.

**One action on ARC** · If installation still needs doing, [run the first block](PAPERS_ARC_NEXT.md) for `1e8bd145` on the login node. If `c37b1ad0` already installed, review that report first. Both preserve the local pretraining edits. The later version also shows how many pruning scores a retry used. Confirm `Installed`, the four H3 results and current queue coverage from the report. The [15 antibody failures](PAPERS_LEDGER_REVIEW/antibodies.md) have a separate check in the antibody chat.

**Before starting the final prediction fits** · [Which examples should the neural network use to decide when to stop training?](PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) This affects single views and hybrids in Paper 2 and several comparisons in Paper 3. The current searches can continue. [Compare the five QM9 folds in a browser](PAPERS_LEDGER_REVIEW/qm9_training.html).

**Four chats have started** · [Antibodies](codex://threads/01a2aeb4-072b-7a23-9ebd-61a6b1a664a8) · [Searches](codex://threads/01a2aeb6-051a-7b23-89df-5ebae458883d) · [Paper 2](codex://threads/01a2aeb6-1bca-7171-a3eb-ecd13c08dc2c) · [Paper 3](codex://threads/01a2aebc-1397-7680-ad04-b1297dd1a60b). The [handoffs](PAPERS_LEDGER_REVIEW/chats.md) include the existing specialist chats. The main ledger chat checks that the work fits together before giving ARC instructions.

## Where to resume

### Where are all 195 folds?

39 vector prediction tasks × five outer folds. Paper 3 shares 30 of the 39. Each fold appears once below. The count combines the [18:54 ledger, 19:11 score checks and 19:13 Slurm reading](#arc-progress).

| Original pruned folds | What is happening | Next action |
|---:|---|---|
| 43 | 39 marked complete and four more verified H3 results | Correct the four records without refitting. |
| 80 | Pending with the required inputs | Waiting jobs can take these. Check which ones they actually take. |
| 15 | Jobs reached the time limit | Check saved scores and pruning progress, then confirm where the next attempt resumes. |
| 40 | Waiting for views | 15 for the three QM9 properties, five for hERG blocking and 20 for the four FLAb tasks. Verify the builds. The rebuild requests already exist. |
| 15 | Failed twice | Five folds each for Ginkgo AC-SINS, Ginkgo HIC and AbCoV KD. Reproduce each failed fit and check the repair on the same training samples. |
| 2 | Running | AbAgym EGFR and Ang2, fold 3 on each task. Check saved results after completion. |

The ledger reported 120 pending. Subtracting the 40 waiting for views leaves 80. Of 17 marked running, two had active jobs. The separate Slurm check found 19 eligible timeouts across all work, including the four FLAb builds. The 105 calculations offered to 148 waiting jobs included six builds and four unnecessary H3 retries. The subtraction above assumes no intervening change between the three readings. The next [fold report](tests/experiments/papers/original_folds.py) checks each fold individually. Queue coverage will change when inputs finish or experiments open. A waiting job has no fixed prediction task.

### Work to do in parallel

[Chat assignments and handoffs](PAPERS_LEDGER_REVIEW/chats.md) · [Open scientific choices](PAPERS_LEDGER_BLOCKERS.md) · [Tests before monitoring](#what-has-to-be-true-before-only-monitoring-remains)

| Responsibility | First unfinished work | What counts as complete |
|---|---|---|
| Main ledger and ARC progress | Install verified changes, recover H3, follow interrupted searches and finish outstanding inputs. | A checked live plan, successful restart, and enough jobs of the right duration and memory for each release of work. |
| Antibody failures | The earlier check stopped before any fit. Check the corrected reader against the original training samples on ARC. | A cause and a checked remedy for each failure, then all 15 folds verified. Preserve attempts and scores. |
| [Search comparisons](PAPERS_LEDGER_REVIEW/searches.md) | Establish exactly which score each paper needs and which searches can share scores. | Each result has a source, matching inputs, a budget and a timing method. Adelaide settles choices that change what is measured. |
| [Paper 2 experiments](PAPERS_LEDGER_REVIEW/paper2.md) | Add the four [missing comparisons](#which-results-are-missing) once their inputs are ready. Resolve C21’s missing hybrid comparisons. Check C22 and the census with real added features. | Each planned result reads back correctly and reaches its table or figure on matching folds. Record still-conditional results separately. |
| [Paper 3 similarity and noise](PAPERS_LEDGER_REVIEW/paper3.md) | Check which [training groups](PAPERS_LEDGER_REVIEW/paper3.md#which-samples-stop-a-neural-network-from-training) reach neural networks and resolve N43’s tuning conflict. Verify N45 and N47 on ARC. [HER2 by mutation count](PAPERS_LEDGER_REVIEW/paper3.md#her2-by-mutation-count) passed 24 local analysis tests. Check production results and verify neighbours by model. | Match the outline to saved results. Review 124 of the first 800 noise calculations during monitoring. Check the separate 800 for folds 1–4. |
| [Activity cliffs](#activity-cliffs) | Reconcile the six criteria with the settings under review. Three comparisons are missing from the ARC plan. Check MoleculeACE independently. | Each agreed comparison is present, uses the intended definitions and has verifiable scores and counts. |
| [Pretraining](PAPERS_LEDGER_REVIEW/inputs.md) | 41 of 55 comparisons verified. Check nine timeouts and five waiting QM9 folds. Check the proposed dependency on Full before release. | Verified inputs, source search, training and restart for each objective. The 220 training calculations are closed. |
| [New datasets and sequence models](PAPERS_LEDGER_REVIEW/inputs.md) | Keep the additions on hold. Check the research-specific views, models, sequence searches and exact settings. | Each retained task has approved models and views from checked fits, registered searches, approved folds and applicable experiments. Verify the four F41 lists and F44 separately. |
| Paper 2 and Paper 3 analysis chats | Match every requested figure and table to fields the experiments actually save. | Reproduce results from the December files. Record unmeasured results and checks on artificial examples separately. |

### What can move forward without deciding a search setting?

- **Keep the original searches.** They supply the comparison without augmentation. Check the first resumed fold against its saved scores and pruning progress. Prioritise the outstanding QM9, hERG and FLAb builds when checking what workers actually take.
- **Check the missing comparisons now.** The [plan check](#which-results-are-missing) found four missing for Paper 2 and three for Paper 3. A named experiment can still lack a task, a fold or an output. Check each before counting it as covered.
- **Separate prediction from speed.** [The search review](PAPERS_LEDGER_REVIEW/searches.md) gives the purpose of each search. The preview adds 310 capped and uncapped searches to the original 195. The 400 Reduced comparisons ask a separate question. Fast and Reduced can wait while original folds finish. No search list has changed.
- **Protect the experiments from repeats.** Local checks cover the starting features, groups for the Paper 2 meta-learner, contributions by view and missing noise scores. Check the training groups separately in Paper 3. The [Paper 2](PAPERS_LEDGER_REVIEW/paper2.md) and [Paper 3](PAPERS_LEDGER_REVIEW/paper3.md) lists identify exactly where real scores and timing evidence are still needed.

**What about the order of work?** [Adelaide’s directions for the five sections](codex://threads/01a28030-3c9c-7dc3-a550-5303d17cd2f2) put the initial dataset work and main searches before Paper 3 and pretraining. Neither depends on Paper 2. The 26 December local checks confirmed that the ledger can open [C04 alone](PAPERS_ARC_NEXT.md#preview-c04-alone). It uses verified views and does not wait for Full. Keep the DNN decision for C01 separate. Confirm the timing of S01 and preserve the pretraining comparisons already under way. Installing the code leaves the switches unchanged.

**What could force a rerun?** Resolve the winner used by each experiment, changes in training samples, missing saved predictions and the use of added features before releasing dependent work. Preserve existing scores until a check shows why a particular result is unusable. See [the outstanding results](#which-results-are-missing) and [the evidence from each chat](#reports-from-each-chat).

<details>
<summary>Earlier checks, missing comparisons, detailed search choices and run history</summary>

### Current ARC checks

**hERG Ki passed.** The separate ARC run verified the views, two Paper 2 experiments and one Paper 3 experiment. The updated code can open each experiment separately. C01 includes final DNN predictions. Settle the [training split](PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) before opening C01. C04 and S01 use no such split. The live settings have not changed. [Scores and times for all four augmentation examples](#herg-ki-checks-on-25-december).

**After installation** the three experiments have a [separate opening procedure](PAPERS_ARC_NEXT.md#open-the-three-checked-experiments). Opening these experiments changes the ledger. The local rehearsal adding 310 searches preserved all 3,876 earlier records. An ARC preview does not add any searches.

**[Separate ARC check](PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits)** · Check only the 15 failed antibody folds with the corrected reader. The earlier attempt checked no fits. The separate MoleculeACE comparison still needs the result of its own retry. No earlier hERG Ki calculation needs repeating.

**25 December, 14:40 UK time · Keep the existing rebuild requests.** The ARC progress chat confirmed all three QM9 properties and hERG blocking were pending with two earlier attempts each. The production code at `b0ea8b23` accepted all four order records. No new attempt appeared. [Why four requests can mean two builds](#qm9-and-herg-blocking).

**Failures have different retry rules.** Ginkgo AC-SINS, Ginkgo HIC and AbCoV KD have used both attempts on all five folds. Four CDR flexibility H3 folds have used one attempt. A timeout has a separate limit of four attempts.

**All five CDR H3 folds passed on ARC.** The older worker looked only at the final 65,536 bytes. Before each traceback the four missed summaries were 68,585, 72,744, 68,036 and 72,666 bytes from the end. Only the summary for fold 2 appeared in the part of the log the worker read. [Check and recover the saved folds](PAPERS_ARC_NEXT.md#recover-the-four-h3-results) without repeating 15,027 seconds of work. The local recovery check passed 11 cases, including a copy of those log distances. It kept fold 2 unchanged.

**Keep the original searches.** The ledger can add capped and uncapped searches on the same folds. The approved search settings and the production preview must match before applying any change.

**Check before adding augmentation.** In a local copy with the reported failures, the ledger offered 20 more searches on the affected folds. Ginkgo AC-SINS and HIC each had five capped and five uncapped searches ready. AbCoV KD has no donors. The [report](tests/slurm_scripts/runbook/PAPERS.md#pause-searches-for-one-prediction-task) now shows the work available if the affected tasks pause. The pause is optional. All searches stay planned. No pause has been applied by this check.

| What happens next | Who can do it | What confirms it worked |
|---|---|---|
| [Read the ARC report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight) on the login node | ARC progress chat with Adelaide | Verified scores, retries, running job versions and how many ready calculations still need jobs |
| [Check the 15 antibody failures](PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits) on an allocated CPU | [Antibody chat](codex://threads/01a2aeb4-072b-7a23-9ebd-61a6b1a664a8) with Adelaide | The log records the previous and current fit on the same samples when the selected views change. |
| [Open the checked experiments](tests/slurm_scripts/runbook/PAPERS.md#open-just-the-checked-experiments) independently | Main ledger chat with Adelaide | Confirm the order of work. Check C04 and S01 separately. Settle early stopping before C01. Verify the MoleculeACE result against its 30 source files before releasing that comparison. |
| [Add capped and uncapped](tests/slurm_scripts/runbook/PAPERS.md#use-the-checked-revision-for-the-waiting-jobs) after the separate search check | Main ledger chat with Adelaide | 505 pruned searches across the same 195 folds, with the 195 originals preserved. Check the first verified winner before opening dependent experiments. |
| [Count the jobs needed](tests/slurm_scripts/runbook/PAPERS.md#top-up-general-arc-jobs) after each change | ARC progress chat with Adelaide | Every ready calculation has a suitable job or a recorded reason it must wait. |

**Do not repeat the December submissions or the QM9 and hERG rebuild requests.** Earlier queue estimates below predate the check that included retries. The 15 failed folds will not automatically restart. Review [how to pause one task](tests/slurm_scripts/runbook/PAPERS.md#pause-searches-for-one-prediction-task) before adding new searches for a task with an unresolved error.

**CPU or GPU?** General ledger jobs use ARC CPU. A view that can run on a GPU remains eligible on ARC. The GPU option is for a requested first build of missing neural views or a confirmed private rebuild on HTC. Searches, experiment fits and retries in this ledger run on CPU. The worker checks existing reservations on both clusters. It will not start a second build while a named job has reserved the same work. F41 has its own launcher. Confirm a working CPU fit and a practical runtime before moving a specialist model onto that path. The 58 local scheduling checks on 25 December changed no live jobs.

**After a retry** the [queue report](tests/slurm_scripts/runbook/PAPERS.md#what-happened-after-a-retry) keeps previous timeouts and errors separate from the current outcome. A completed retry counts once. Earlier jobs may have kept only the attempt count. New workers must be running the updated code to save these details.

**MoleculeACE progress** · The earlier 600-second timeout reappeared when the check read the saved record. The check did not start a second attempt in 0.7 seconds. The [updated report](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc) counts targets with all five training folds saved. A local test recovered 29 targets and calculated one. The number saved on ARC remains unknown.

**After a disconnect** the [ARC report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight) also shows the private experiment checks recorded for these settings and the last Ginkgo diagnostic. [Continue a timed-out check](tests/slurm_scripts/runbook/PAPERS.md#continue-after-an-interrupted-session) separately. A successful private check does not count as a paper result. Small local checks on 25 December confirmed that changing an input, losing the timeout evidence or exhausting the attempts prevents a retry. No ARC retry has been requested by this change.

**If the antibody check stops early**, the report names the missing tasks. Use `--only failed-searches --use-remaining` on an allocated ARC CPU to repeat the diagnostic fits alone. The check uses the saved inputs and leaves the attempt counts alone. A finite Spearman correlation for a diagnostic fit cannot certify an entire search. Earlier reports are labelled when the failed jobs have changed.

**Separate work.** New dataset promotions and sweeps are on hold for the design review, including LSST. Keep existing work. [Current decisions](#choices-still-needed) and [each chat’s work](#work-the-other-chats-can-do-at-the-same-time) are listed below. The 124 first noise results are a later review during monitoring.

**25 December · Keeping the December run usable.** The December plan has 1,040 initial Paper 3 calculations. Local work on activity cliffs adds 14 comparisons of coefficients, 13 substitution comparisons and 13 prediction interval comparisons. The expanded plan has 1,080 calculations before the later noise folds. Check the deployed revision before counting any addition on ARC.

The queue report and the independent S01 and MoleculeACE comparisons now accept the complete earlier plan while Paper 3 remains closed. Four local checks passed. A partial update still fails. The full audit still reports missing calculations. Preview `extend --all --dry-run` before opening all of Paper 3. No live settings changed.

**MoleculeACE** · The queue used to accept 30 files with the expected names even if the separate check had never verified them. A local example reproduced this with one artificial molecule in each file. The ledger now requires the saved input record. The worker compares all 30 files with that record before fitting and the audit checks the result against it. [Use the separate check](tests/slurm_scripts/runbook/PAPERS.md#open-just-the-checked-experiments) to verify files already present without overwriting them. ARC confirmation remains outstanding.

### Rehearsal of the December upgrade

**25 December · Recovery after a disconnect.** The earlier rehearsal used `4ef2554f`. [Use the current install instructions](PAPERS_ARC_NEXT.md). A local rehearsal stopped after C01 and C04 opened, then loaded the ledger again. Repeating both commands opened S01. All 3,876 earlier records were unchanged. In a separate preview and application on the local copy, 310 searches were added without losing any earlier scores or attempts. The counts below matched the earlier rehearsal. The five command checks used simulated ARC responses and confirmed that errors and earlier reports remain available. Six local checkout checks covered an earlier revision, a repeat, newer documentation, edits, different code and a different branch. The last three stopped before opening work. No production changes were made here.

**25 December · Local rehearsal at `4792ace7`.** A copy with the 14:48 counts and artificial search records had 37 completed original folds and 19 failed folds. The first change made 51 Paper 2 and 22 Paper 3 calculations available. The second change added 155 capped and 155 uncapped searches. All 3,876 earlier records were unchanged. The preview ID from before opening the experiments was rejected. Repeating the first change kept both new searches.

The 37 original folds remained complete. Of those, 16 had all the methods requested after the change. The other 21 needed their capped and uncapped results. The preview counted 179 ready calculations with the first experiments open and 409 with both new methods. The latter included 20 searches on failed Ginkgo folds. Seven timeout locations were simulated because the report supplied their count only. Use the [live counts](PAPERS_ARC_NEXT.md) for job requests.

**25 December · Local checks only.** The local copy used the plan from `6882e345`, artificial inputs and the counts from the 02:07 ARC report. It reproduced six ready builds and 117 ready searches. Opening C01, C04 and S01 on the copy added 73 calculations. Adding capped and uncapped searches preserved all 3,876 existing records, including attempts and errors. Of 310 additional searches, 230 had the inputs to start. With both changes the copy showed 426 calculations ready. Pausing the two Ginkgo searches with failed folds lowered that to 406. Resuming them restored 426. The separate preview for 400 reduced comparisons retired no work. These estimates describe the earlier snapshot. Check current coverage after a live change.

The [queue report](tests/slurm_scripts/runbook/PAPERS.md#pause-searches-for-one-prediction-task) now shows both estimates when the first experiments and a pause are previewed together. On the same local copy, 150 waiting jobs left 276 calculations uncovered with both augmentation methods and the first experiments. Pausing new searches for AC-SINS and HIC left 256 uncovered. Both estimates included the independent experiments. These are examples from the earlier counts. Use the live report before submitting jobs.

**Recovering the 15 failures.** The ordinary reset cleared the error and both attempts on the test copy. Use the [reviewed retry](tests/slurm_scripts/runbook/PAPERS.md#retry-a-corrected-antibody-search) for a confirmed correction. Keep the other failures closed. ARC has yet to confirm which failed fits the changed selection fixes. The updated retry preview can read the check from `7359cb53`. It distinguishes a missing Spearman score from a failure to allocate features and requires a finite score for the changed selection on the same training split.

## What still needs doing

| Work | What we have | What the ledger chat must deliver next |
|---|---|---|
| [The existing vector tasks](#arc-progress) | ARC recorded 31 of 39 completed builds. The score checks cover 43 of 195 original folds including the four missed H3 summaries. Preserve those four results. | Verify the resumed FLAb work, all three QM9 properties and hERG blocking. Verify recovered scores and pruning records on the interrupted folds. |
| [Hybrid searches](#four-ways-of-finding-a-hybrid) | The December run contains the original searches. Four hERG Ki augmentation examples passed. | Verify production winners on ARC. Preserve the original searches. Add both methods to the main search. Check full, fast, reduced and searches inside experiments separately. |
| [Paper 2](#paper-2) | The ledger lists 877 calculations for the existing tasks. It has no completed experiment results in the latest report. | Check each experiment against the [outline](PAPER_2_OUTLINE.md#experiments-to-run), including the four missing comparisons and two tentative ideas. Use checked views for C01 and C04. Before C01, review the [training split](PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) for the prediction network. Open each other calculation as its own requirements are met. |
| [Paper 3 similarity and noise](#paper-3-similarity-and-noise) | 30 tasks. The 1,040 calculations include cliff work. Another 800 cover later noise folds. | S01 uses the checked representations. Confirm when Paper 3 can start. Check the six similarity and five noise experiments and both comparisons of hybrid metrics. Monitor the first 124 noise results when they appear. |
| [Activity cliffs](#activity-cliffs) | The [revised outline](PAPER_3_OUTLINE.md#methods) describes six uses. The December plan has four cliff calculations per small-molecule task. | Match each result to the settings Adelaide is reviewing. Check the independent MoleculeACE result, the pair classifier and the ChEMBL comparison separately. Record any missing calculation before counting coverage. |
| [New datasets](#new-datasets) | The intake list covers 19 entries, often with several targets and inputs. No initial model fits are in the December plan. | Check each research-specific view and model, complete the initial single-view fits and show Adelaide the scores. Transfer her choice of two models and up to ten views for each retained task into its searches and experiments. |
| [Four lists of sequence models](#sequence-models-and-importance-methods) | F41 and F44 are separate framework experiments. Their results inform the models and importance methods to use on sequences. | Check the outstanding F41 results. Review the four lists with Adelaide, test the selected settings through KIRBy, then check F44. A default list and the two models for a particular dataset are separate choices. |
| [Pretraining](#pretraining) | 41 of 55 search comparisons recorded complete. Four objectives passed a small ARC check. No production training result yet. | Finish the input builds, confirm storage and restart, read the full DNN winner for each fold, then verify training and the comparison with training from scratch. |
| [Production and monitoring](#what-has-to-be-true-before-only-monitoring-remains) | The separate preview and the checkout used by waiting jobs differed. | Check the deployed code and run settings. Count genuinely available work, cover it with appropriate jobs, read the first saved results and report omissions, delays and failures. |

**The hERG Ki check on ARC is complete.** The separate run on 25 December verified [all four examples](#herg-ki-checks-on-25-december). Each kept zero augmentation features. The earlier timeout needs no further action. The production searches will show which hybrids use augmentation features. The four examples cannot establish the cost or benefit across the tasks.

The local checks distinguished an unsuccessful fit from a valid loss. If adding features gives a worse validation score, the hybrid may keep zero augmentation features. If a fit fails, the comparison is incomplete. The new checks apply to the augmented searches. They leave the 195 original searches and the separate pretraining searches unchanged. The separate check of saved work after twelve timeouts has finished. The [runbook](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc) separates checks from production. No new dataset, cliff choice or pretraining build needs to hold up an independent experiment.

## Which results are missing?

The ARC summary also compares the expected task and fold names with those actually in the plan. For a partly scheduled experiment it names the first missing calculation. Separate warnings identify work that no longer matches the plan. For example, a report with 26 C04 calculations could still omit QM9 and include the wrong task in its place.

The [report for each paper](tests/slurm_scripts/runbook/PAPERS.md#which-results-are-missing) compares the saved calculations with the outlines and the run settings. A check on a local copy of the December plan reproduced the counts in the last ARC report. It found the following omissions.

| Paper | Absent from the December plan | What needs to happen |
|---|---|---|
| [2](#paper-2) | C03, transfer between prediction tasks, reaction fingerprints and MODNet | Supply the groups, transfer directions, reaction views and Matbench inputs for the respective comparisons. Two further ideas in the outline are tentative. |
| [3](#activity-cliffs) | Overlap between coefficients, changes in potency after a substitution and prediction intervals | Compare the revised activity cliff plan with the active code and settings before adding these calculations. |

On 25 December the December plan and the [result list](tests/experiments/papers/paper_results.py) agreed on 21 of 25 Paper 2 experiment types and 19 of 22 Paper 3 types. This counts whether each type appears at least once. Check every expected task and fold as well. Two tentative Paper 2 ideas are listed separately [below](#paper-2).

The local Paper 3 records still list nine outstanding cliff items in `PAPER3_IMPLEMENTATION/25_AC_completion.md`. The 288,735 recovered measurements for criterion 4 contain no hybrid result. The N47 comparison at `faa85991` now fits damaged labels using features selected on the original labels. It needs a production result before counting it as measured.

An experiment can be present and still require a setting or an earlier result. For example, the December plan includes 195 calculations for the meta-learner. The list of tasks on which to use it is still open. Pretraining, new datasets and the four lists of sequence models have their own entries below.

## What the counts mean

| Count | What it counts |
|---|---|
| 39 | Prediction tasks using the current vector inputs. One dataset can have several prediction tasks. QM9 has three. |
| 195 | Five outer folds for each of those 39 tasks. Each fold has different test samples. |
| 505 | Planned main searches after adding augmentation. Each of the 31 tasks with donors gets three searches per fold. The other eight get one per fold. The number of folds is still 195. |
| 400 | One comparison per downstream model per fold. There are 80 task and model combinations. Factor Xa and Mpro each have three models. The other 37 tasks have two. Full and reduced each have 400 comparisons. |
| 148 | General ARC jobs waiting at 19:13 UK time on 25 December. A job takes available work when it starts and can take another calculation when it finishes. |

C01, C04 and S01 each cover many prediction tasks. The proposed installation lets them read the views before the searches finish. C01 also needs the decision about stopping training. The independent MoleculeACE check has separate inputs. Never divide a count of experiments, jobs, or local checks by the 195 folds.

## Four ways of finding a hybrid

Paper 2 asks how much time each search saves and how much prediction accuracy it gives up compared with full. A separate decision determines which hybrid supplies each paper’s prediction results.

At a budget of 500 features, **original** uses ordinary views, **capped** makes room for augmentation features within 500, and **uncapped** can exceed 500. Record the requested budget and the feature count actually used. [Earlier matched results and costs](AUGMENTATION.md#capped-and-uncapped-on-the-same-search-settings) are search scores. The December comparison still needs results.

| Search | What it changes | Where augmentation enters |
|---|---|---|
| Pruned | Tries eight budgets. Uses early inner folds to remove poorly performing settings. | Each approved method starts from the complete list and can win. The three methods have separate saved scores and pruning records. |
| Full | Tries all settings without pruning at the best pruned budget for that model on that fold. | All methods from that fold compete again inside the same comparison. This measures the effect of pruning at that budget. It cannot establish the best full result over all eight budgets. |
| Fast | Uses a fixed shorter list of settings at all eight budgets. | The December setting is original only. The new `--fast-uncapped` preview uses uncapped where available and original otherwise. It keeps 195 fast searches. No separate capped fast search. |
| Reduced | Learns shorter lists of importance methods, allocation methods, internal evaluators and representation counts from the task’s five pruned folds. Compares all eight budgets. | All approved methods contribute to those lists and compete in the comparison. This measures how much of the earlier result the lists retain on the same data. |

Use [`search-report logd --summary`](tests/slurm_scripts/runbook/PAPERS.md#compare-each-search-with-full) for how often each shorter search loses, the mean and largest loss in the task’s metric and a separate comparison of capped and uncapped in full. Full checks only the budget chosen by pruning for that model and fold. The summary sets aside pairs where shared settings gave different scores on any inner fold. If both searches saved individual feature counts, they must also agree on each fold. Use [`search-report logd --matched`](tests/slurm_scripts/runbook/PAPERS.md#compare-each-search-with-full) for differences in inner scores and time spent scoring saved configurations at the same budget and augmentation setting. New results give the range of feature counts across inner folds, including tied winners. When older searches give only a rounded mean, the report says so. A mean of 10 could hide a fold with 11 features. This is an example of how to read the report. No ARC result has established a breach of the cap. New pruned searches record the time for the early inner folds, including settings that were dropped. The summary shows both mean scores. If only some folds have times on both sides, it compares time on just those folds and names them. The other folds still count towards the score comparison. Whole search time still needs a comparison with the same amount of work. Keep this separate from the final held-out prediction. **Which result reaches the papers?** The December settings still use the pruned winner. The [full winner option](tests/slurm_scripts/runbook/PAPERS.md#choose-the-prediction-result) takes the best full result at the budget selected by pruning. The preview leaves all saved scores and jobs alone. Check this on ARC before starting experiments that use the winner.

The pruned and fast searches also include the kNN search and the similarity search where defined. The full and reduced comparisons concern the general search only. The pretraining comparisons have their own search. [Which searches run inside experiments](#which-searches-do-the-experiments-need) is a separate question.

### Where can two questions share a search?

**Which hybrid should supply a prediction?** On hERG Ki fold 0, the original pruned search chose 500 features for SVM and 2,000 for DNN. The inner RMSEs were 0.56546 and 0.56455. Each model keeps its own budget. The four isolated capped and uncapped fits all kept zero extra features. They tested one setting each, so they cannot tell us which budget would win a search.

- **If augmentation can change the budget**, keep the 195 original searches and let both alternatives compete during pruning on each of the 31 tasks with extra views. That adds 31 × 5 × 2 = 310 searches. All three compete again in Full at the chosen budget. Both papers can use that result on the 30 shared tasks.
- **If the original alone chooses the budget**, the two alternatives could first enter Full. That would leave 195 pruned searches. A capped SVM at 250 features could never replace the original SVM at 500 on this fold, even if it would have beaten it. This would change the question. Adelaide chose both alternatives in the main search on 24 December. No change has been made to that choice.

[Earlier results](AUGMENTATION.md#capped-and-uncapped-on-the-same-search-settings) show where the alternatives differed. Among the 32 matched task and model comparisons, capped had a better best score in 15, uncapped in 15 and two tied. On the QM9 gap with DNN, best RMSE was 0.31837 original, 0.31671 capped and 0.31998 uncapped. These are search scores. The 85% extra recorded time when uncapped was added to original and capped came from those earlier searches. It gives no ARC time estimate.

**Why use Fast instead of Full?** Full supplies the reference for prediction. The proposed Fast comparison uses uncapped where possible and the original elsewhere. It has one search per fold and never chooses the main winner. The following options answer different questions. The counts are planned combinations of settings, before any work is reused. They are neither jobs nor hours.

| What the user of KIRBy wants to know | Fast work across the 39 tasks | What we could report |
|---|---:|---|
| How does Fast perform when I give it the same budget as Full? | 8,040 prediction settings | Best score and time for the same budget. A separate timed search is needed for actual Fast runtime. |
| How does Fast perform if I let it choose a budget too? | 64,320 prediction settings across eight budgets | Best Fast budget and score. Full still checks just the budget chosen by pruning. |
| How does Fast perform for prediction, nearest neighbours and similarity? | 120,540 settings in the current plan | The extra 7,020 kNN and 49,200 similarity settings have no matching Full comparison here. Those two comparisons would need a stated reference. |

For hERG Ki that is 42 prediction settings at the matched budgets, 336 across all budgets, or 708 including the other two searches, per fold. The [Paper 2 comparison](PAPER_2_OUTLINE.md#experiments-to-run) uses the matched prediction scores. The existing pruned kNN and similarity searches also serve other experiments. Their role is unchanged whichever Fast comparison is chosen.

A local check on 25 December found every matched Fast prediction setting in the Full list across all 39 tasks. An independent SVM fit on artificial data matched all five inner RMSEs and feature counts with and without uncapped augmentation. This checks two examples only. Reading the common scores from Full would estimate the best score within Fast’s list, subject to identical inputs and fits. It would not measure Fast running independently. The current [report](tests/experiments/papers/matched_searches.py) checks independently saved results for disagreements.

**Why use Reduced when repeating an experiment?** Pruning supplies the shorter lists. The proposed 400 Reduced comparisons check what those lists retain when run across all eight budgets. The lists can already be used without those comparisons. The [ledger checks](tests/experiments/reduction_record.py) that the lists contain at least one best pruned setting for each model on each fold for each method. Checking that fact alone needs no new fits. Full may have found a better setting that pruning missed. Measuring the loss against that reference is a different question. Matching just the budget checked by Full would answer the narrower question of what the shorter list loses there. A score read from an existing fit can only be used when its inputs and settings match. Timing an independent search requires a run. Reusing the folds that supplied the lists describes retention on those data. The [agreed rule](PAPER3_IMPLEMENTATION/clean_cutoffs.md) uses one set of lists for the task. A molecule held out in one fold can have influenced those lists through a different training fold. Report that scope whenever an experiment uses the learned lists. The separate pretraining comparisons learn a list from the training data of one fold at a time.

**When is another search necessary?** The [experiment list](#which-searches-do-the-experiments-need) separates reading a result from fitting on changed training samples, views or labels. For example, noise injected into the training labels changes what the hybrid can learn. Those searches belong inside the experiment. C01, C04 and S01 need only verified views. Pretraining has its own comparison with three views left out. Check which source supplies its features before counting the older 55 searches as further work.

These are options for review. No settings, budgets or searches changed in this comparison.

### Earlier ARC report on 24 December at 20:32 UK time

| Work in the December run | Finished | What still needs to happen |
|---|---:|---|
| Build and check the views | 31 of 39 | Resume four FLAb builds after their time limits. Finish the private rebuilds for three QM9 properties and hERG blocking. |
| Main searches | 0 of 195 original folds | 7 confirmed running. Add 155 capped and 155 uncapped searches on the same folds. |
| Full comparisons | 0 of 400 | Check the full search at the selected budget for each model and fold. |
| Reduced comparisons | Absent from this run | Add 400 after checking compatibility with existing jobs. |
| Paper 2 | 0 of 877 | Open the experiments with checked inputs and settings. Six further comparisons from the outline are listed below. |
| Paper 3 | 0 of 1,040, plus 800 later noise calculations | Start the independent MoleculeACE check. Verify the other experiments and report the first noise results during monitoring. |
| Pretraining | 37 of 55 search comparisons recorded, 0 of 220 training calculations | Verify the three newest comparisons, the molecule lists and the training checks. |
| New datasets and sequence comparisons | No initial model sweeps registered in this run | Add the new work after the input and model checks. Keep the current 39 vector tasks. |

The two papers share 30 prediction tasks. Count their searches once. One ARC job can finish several calculations. The report compared the code in the separate check (`6dd51f30`) with the checkout used by waiting jobs (`b0ea8b23`). They differed in 69 files. Seven main searches and ten pretraining comparisons were running. **Update the checkout after the checks, then count again before submitting.** The run changed during the report.

On 24 December at 22:17, the local comparison of `b0ea8b23` with the later `9d9d663e` found 115 changed tracked files. This includes the model list, view builder and shared experiment scripts in the comparison. The 69 above came from an earlier revision and a shorter file list. Neither count measures errors. The ARC report needs to confirm which code the waiting jobs will load.

| Estimate with the checked code | Ready | Beyond 150 waiting ARC jobs |
|---|---:|---:|
| Current work including nine retries | 154 | 4 |
| After adding capped and uncapped searches | 384 | 234 |
| After also opening C01, C04 and S01 | 457 | 307 |

Use the line that matches the work actually open. These counts have no matching runtimes. The other three retries are pretraining comparisons waiting behind the main searches. MoleculeACE still needs the private files.

The [ARC queue preview](tests/slurm_scripts/runbook/PAPERS.md#top-up-general-arc-jobs) now subtracts existing waiting jobs. Check it again after adding the two searches. C03 needs at least 100G. The report matches those jobs separately from the usual 64G jobs. Work still closed needs a fresh count as it opens.

**What the 31 completed builds could support.** Of these, 23 have augmentation features. Five folds and two extra searches per fold give 230 searches after enabling augmentation. The eight unfinished tasks account for the other 80. Separately, the completed builds cover 31 C01, 20 C04 and 22 S01 calculations. These are potential counts based on the task list. The ARC report checks the files and the queue.

## One ARC report

**For a short update** use [the current work report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight) with `--summary --track`. Read **Now** for the queue gap. Timeouts marked **ready again** are already included. A failed fold with **no automatic retry** needs a correction. Each warning names the Slurm jobs. Add `--scores` to check completed searches and see any errors. The full report below also shows proposed changes.

The latest code separates the ready total into first attempts, calculations returned to pending, retries after timeouts and retries after failures. Count each once. A timeout with attempts left can still wait for other work. The report labels each timeout included in the total. On 24 December five local checks confirmed the counts and kept active jobs separate. Recheck on ARC before using the number beyond waiting jobs.

Add `--scores` to [the ARC report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight) to verify each completed pruned search separately. The report lists failed tasks and folds, the best inner validation scores for each model, all tied budgets and the time recorded for that attempt. Local examples with saved search databases showed two verified searches while the third was pending, then one complete fold once all three passed. On 25 December ARC verified all 17 original searches recorded complete.

The same report accepts `--details` for progress and time left on each active job. Add `--track` to save progress under `logs/progress` and see the change since the last reading. Both options work with `--scores`. Only jobs confirmed active by Slurm contribute to progress warnings.

On the login node use the [progress report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight). Compare **Now** with **First experiments with current searches** to see how much work could start while checking augmentation. **With both searches** adds capped and uncapped to the current plan. **Including those experiments** shows both changes together. These are alternative totals. Check the code used by [waiting jobs](tests/slurm_scripts/runbook/PAPERS.md#use-the-checked-revision-for-the-waiting-jobs). Changing the preview copy leaves those jobs on the original checkout. The number beyond waiting jobs estimates how many extra jobs could start distinct calculations today. Check again when more work opens.

**Paper 2 prediction intervals · [Question 18](PAPERS_LEDGER_QUESTIONS.md#18-prediction-intervals-on-factor-xa-and-mpro) closed.** Keep the same model for the hybrid and the best single view. Factor Xa and Mpro no longer need an extra choice. In the local December preview, 528 of 877 calculations need no further Paper 2 settings and 349 still need a choice or an earlier experiment. The ARC queue count is separate.

**25 December · Independent work.** Two local checks passed. In the example, one task with ready views added three calculations before any new search. A failed search preview left that count visible. The report withheld the command to change production. Recheck the count on ARC.

## What to do first

- [x] **ARC progress chat** · Read saved work after twelve timeouts. The counts are under ARC progress. Factor Xa folds 2 and 3 have pruning files. The updated `--only saved-work` check reports early scores separately. Their counts on ARC are still unknown.
- [ ] **ARC progress chat** · Check which calculations resumed, FLAb progress, hERG IC50 and the two private rebuilds. Report the new queue count here.
- [x] **Main ledger chat** · ARC verified the four [hERG Ki examples](#herg-ki-checks-on-25-december), the views and the independent C01, C04 and S01 results.
- [ ] **Main ledger chat** · Check that queued jobs will use the reviewed code. Preview C01, C04 and S01 separately from MoleculeACE. Confirm the order of work and settle the prediction split before opening C01. Preview the 310 added searches on 31 tasks. After opening, confirm 505 pruned searches across 195 folds, preserving all original scores and attempts.
- [x] **Local check** · A synthetic fold selected capped for DNN and uncapped for SVM. Both used the full result at the selected budget and kept scores at all eight budgets. A separate test confirmed that Paper 2 and Paper 3 can start on hERG Ki while LogD is still waiting. These checks provide no estimate of accuracy or ARC time.
- [ ] **Main ledger chat** · [Check the experiments against the searches they need](#which-searches-do-the-experiments-need). The full and reduced comparisons stay in the plan. ARC verification is separate.
- [ ] **Main ledger chat** · Check that the existing jobs can still take work after each change. Preview the extra calculations. Compare each job's remaining time and memory with the work available. Prefer ARC when the calculation runs reliably there in a practical time. Check exceptions requiring HTC. Submit general jobs to the ledger for any uncovered work.
- [ ] **Main ledger chat** · Check one saved result for each type of experiment on ARC, including recovery after a time limit. Open each verified route as soon as its requirements are met. Confirm that the ledger can read the saved results.

## Work the other chats can do at the same time

| Chat | Next work | Evidence to bring back |
|---|---|---|
| Paper 2 | Match the [outline](PAPER_2_OUTLINE.md) to the planned calculations. Check the separate augmentation experiment, the comparisons of identical samples, and transfer between tasks. | Which experiment produces each result, missing experiments, saved scores, and any setting still needed. |
| Paper 3 similarity and noise | Check the [outline](PAPER_3_OUTLINE.md), including experiments with their own searches. Check the neighbour comparison, feature weights, hybrid comparison, and noise settings. | An example score for each calculation, the 124 first noise results when ready, and what the review still needs. |
| Activity cliffs | Continue Adelaide’s settings work. Check the settings on ARC before opening each calculation. Keep the independent MoleculeACE check separate from the pair classifier. | Which similarity measures, detection and label handling methods, folds and repetitions are confirmed, which are open, and which results each one affects. |
| F41 and F44 | Reconcile default model scores, source metrics and missing fits. Check importance methods after the four lists are selected. | Four checked model lists and the supported importance methods for each input. |
| New datasets | Hold new dataset additions and model sweeps during review of the hybrid search. Keep all six existing nucleotide vector tasks. After review, add direct sequences and transformed sequences using the same samples and folds. Check every other new dataset against the intake list. | Exact registered names, sample counts, model sweep results, approved models, and what to add to the run. |
| Pretraining | Verify the ChEMBL and combined ChEMBL and ZINC15 lists, exclusions, repeated measurements, encoder files and training checks. | Actual input locations and counts, matched comparisons, and which calculations need CPU or GPU jobs. |

Use this file across chats. Record the time, what actually ran, the result and the next action under your heading. A local check, an ARC check and a completed paper result are different. Leave changes to the shared ledger and job submissions with one chat at a time. Adelaide decides the scientific settings.

## Choices still needed

**Which methods may compete?** Adelaide chose “both uncapped and capped” on 24 December. At a budget of 500, capped keeps the total within 500. Uncapped can go over 500. Both compete with the original on training data. A task without donors keeps the original search.

- **Paper 2** · [Questions and evidence](PAPERS_LEDGER_BLOCKERS.md#paper-2-decisions-after-the-main-search) cover C16 regularization, C17 feature selection, C19 multiclass weights, C21 augmentation of a fixed starting view or hybrid, combining predictions, Adams positions, transfer, and identifying and separating identical samples. Check existing results before asking for new runs.
- **Paper 3** · [Questions and evidence](PAPERS_LEDGER_BLOCKERS.md#paper-3-decisions-and-evidence) cover the neighbour comparison, feature weights, similarity measures, cliff cleanup, the separate pair classifier and the noise review. Bring each decision back with its effect on a named result.
- **New tasks** · Choose the sequence tasks, sample counts and final models from the initial results. Existing vector work continues.

</details>

## What has to be true before only monitoring remains

Check these separately for each group of experiments. Report the entire study as ready for monitoring only when every included group meets them. New datasets are on hold. After that hold ends, check each addition separately.

- [ ] Each result in the two outlines has a named calculation or a named analysis of an existing result. Each can be verified. List unresolved choices and any missing code separately.
- [ ] The approved settings and intended tasks are in the live plan. A job can take the next calculation as soon as its own inputs are ready. Check the first completed production result of each kind before relying on the rest.
- [ ] The updated code is installed where the waiting jobs start. The live ledger preserves the completed work and can resume interrupted work. Check job coverage by memory, time and device whenever work opens.
- [ ] The report distinguishes work awaiting inputs, a setting, a job or a retry. It identifies failed, slow, stalled and invalid results. The final audit reconciles the figures and tables to the saved scores.

**During monitoring** use [the four-task review](tests/experiments/papers/review_fold0.py) with `--representative-only`. The report covers 31 standard calculations for each of hERG Ki, Caco-2, QM9 HLG and LogD on fold 0. These 124 are part of the first 800. Changes in priority leave the queue running. Check which of the later 800 for folds 1–4 have already started before changing the plan. Resolve failures, respond to slow work and add jobs when needed. The review gives Adelaide evidence to make later cuts. [The instruction](PAPER3_IMPLEMENTATION/09_brief_for_codex.md#c1-representative-datasets-run-fold-0-first) leaves the queue running.

## Reports from each chat

These dated reports preserve earlier readings. [Current actions](#where-to-resume) and [parallel assignments](PAPERS_LEDGER_REVIEW/chats.md) come first.

<details>
<summary>Earlier readings, exact scores, job numbers and implementation checks</summary>

### Main ledger

**25 December · Work after the first installation.** The [HER2 checks](PAPERS_LEDGER_REVIEW/paper3.md#her2-by-mutation-count) found that the binary similarity search is excluded under the old grouping rule. All 25 inner validation folds in the local data now contain both classes and at least 399 sequence groups. Check whether the representations give usable scores before revisiting that choice. No search changed.

**26 December · Installation and H3 together.** The local rehearsal used the code at `1e8bd145`, the six edited pretraining files from the Mac, 122 deleted test logs, simulated Slurm responses and artificial H3 scores. The report found five verified folds. The test ledger had recorded only fold 2 as complete. Applying the report’s preview to the test ledger corrected folds 0, 1, 3 and 4. The next report counted all five as complete. The original attempts, times, settings and 25 checked files were unchanged. No fit ran. The ARC result still needs the [installation report](PAPERS_ARC_NEXT.md).

**26 December · Opening C04 independently.** The [check on the December plan](tests/test_papers_paper2_start.py) opened only C04 on artificial inputs. The worker accepted C04 and rejected C01. The full Paper 2 and Paper 3 switches stayed closed. With C04 marked running, both the preview of 310 capped and uncapped searches and the preview of Full still passed. All 45 installation, recovery and experiment checks passed. Three separate checks on the current Mac draft confirmed that the independent experiments can still use their own inputs. The earlier note saying all three have to wait for Full was incorrect. No ARC setting changed.

**26 December · What the next job actually reused.** The [detailed queue report](tests/slurm_scripts/runbook/PAPERS.md#reading-a-retry) separates scores found on disk from scores the new job used. Four local interruptions used simulated LogD and Factor Xa scores written by `6882e345` and `b0ea8b23`. The corrected reader reused 3,000 LogD scores and 2,500 Factor Xa scores in each case, preserved the configuration and every split score, and started at the next configuration. Neither count measures the ARC files. Check the live retry before counting any saved work as recovered.

**Compatibility with the six edits.** The Mac copies passed 186 pretraining checks with the installer release. They also passed 114 checks covering installation, H3, queue status and restarts with the new progress report. The separate clean copy passed 132 checks with two model warnings. These checks overlap. The edits on ARC may differ. The installer compares the server files before and after the update.

**26 December · Installation stopped on ARC.** Six local pretraining files had edits and 122 tracked Slurm logs had been deleted. None overlaps the change from `b0ea8b23` to [the new installer](PAPERS_ARC_NEXT.md) at `c37b1ad0`. It preserves those edits and checks the original folds before updating the checkout. All 121 local checks passed for installation, H3 recovery, interrupted searches, opening Paper 2 and queue coverage. The installation and the four H3 corrections still need confirmation on ARC.

This revision includes the [prediction fit support](PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) and HER2 changes. It leaves experiment choices unchanged. Before opening C01, C02 or the affected Paper 3 experiments, settle the choices they require and check the installed revision.

**25 December · Installation update.** `b1e0d0b2` fixes how the loader finds the dataset rules. It includes the QM9 split check. The 82 installation and progress checks passed on the reviewed code. The separate group support at `726ac0f0` passed 123 checks and is outside this installation. No experiment changed how it trains.

**25 December · Local checks.** The reviewed revision `b59491df` includes the [C09 correction](PAPERS_LEDGER_REVIEW/paper2.md), a [fold-by-fold report](tests/experiments/papers/original_folds.py), an [installer](tests/slurm_scripts/papers_install.sh) and [stricter checks before antibody retries](PAPERS_LEDGER_REVIEW/antibodies.md). Local tests passed for all four. Installation remains unconfirmed. This revision also includes the four-task noise report at `6bac642c`, contributions by view at `140f28f2`, the extra N43 search check at `20fd5373` and the C21 coverage report. The 82 local installation and progress checks passed. None of these checks ran on ARC.

#### ARC check history on 24 December

**24 December, 23:32 UK time.** A different job can retry a failed fit after its first attempt. The ARC report now shows each failed fold’s attempt count. The [optional AC-SINS pause](tests/slurm_scripts/runbook/PAPERS.md#pause-searches-for-one-prediction-task) keeps all its new searches on hold through a change to augmentation. Five local checks passed. No pause has been applied on ARC by this chat. The other Ginkgo tasks can continue.

**24 December, 23:24 UK time.** [Eight original pruned folds have saved scores](#arc-progress) across five prediction tasks. They await verification. All five Ginkgo AC-SINS folds have failed. It is a separate task from Ginkgo titer and colloidal stability. The ARC check below reads all five failures.

**24 December, 23:03 UK time.** Use [one ARC session](tests/slurm_scripts/runbook/PAPERS.md#check-ginkgo-and-the-first-experiments-in-one-arc-session) to check Ginkgo, C01, C04, S01, MoleculeACE and the four augmentation fits. The Ginkgo report and independent experiments go first. Augmentation can resume if interrupted. Keep each completed result. The 12 local checks covered the command, including a failure and a timeout. The combined command still needs an ARC run. No submission or change to the production ledger.

**24 December, 22:20 UK time.** ARC at `b0ea8b23` recorded its first three completed main folds. Their scores still need verification. Ginkgo AC-SINS folds 0, 1 and 2 stopped at ten features with the Gaussian process, DeepLIFT and the DNN internal evaluator. Fold 3 stopped because neither representation could be scored. Fold 4 was running. Check the predictions and labels on the training splits and the specific error before any retry. Do not replace an undefined correlation with zero. LogD reached two more time limits. [Latest job report](#arc-progress).

**24 December, 22:13 UK time.** ARC loaded the separate copy at `f51810ef` on `arc-login02`. No fit started there. Production jobs and settings are unchanged by that command. The next check needs an [interactive ARC CPU](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc). There is no reason to repeat the original pruned hERG Ki search.

**25 December · Checking the original fold.** Four saved hERG Ki scores could give a pass even if the final comparison with the original search failed. A local example reproduced the error after the original fold changed. The check now records the final comparison only after reading the original search again. The login report verifies the original fold, the four results and the recorded attempts. Three small restart checks passed. The ARC report will name the revision that ran the check. The four fits on ARC still need verification.

**25 December · hERG Ki restart.** The check now reports how many of the four scores it saved and how many corresponding feature checks still match. It reads the exact attempt that ran out of time. It suggests resuming only when it finds the original environment and a record for each started fit. An unfinished fit can still need repeating.

Four small local checks passed. The SVM example reused the score after interruption and rebuilt the missing features. A changed result failed verification even when the command reported success. An active check and an attempt without the required files gave no restart command. The synthetic data produced equal weights in some fits and some selected fewer features than requested. These are diagnostics. The ARC examples are outstanding.

The check uses the same 1,129 training molecules and keeps 283 out of selection. It tries the capped and uncapped versions of one DNN and one SVM hybrid. For each it records validation scores for the different amounts of augmentation, the inner RMSE and the final feature count. If none improves on the original features, zero added features is a valid result. An absent or invalid score cannot establish that.

The earlier change at `9d9d663e` is included in the current check. It rebuilds the hybrid using the same DNN or SVM, RMSE and training groups as the search. The earlier check could use a different model to decide how many augmentation features to keep. C02 already supplied these settings. Local checks on synthetic data covered SVM, interruption recovery, and rejecting a predictive rebuild with donors but no model. These checks supply no paper results. ARC still needs to run the four examples.

#### Searches and checks in the ledger

**24 December, 23:21 UK time. Restart after pruning.** The December search uses the first two inner folds for pruning. A database entry for a discarded configuration used to store their mean alone. New entries keep both scores and distinguish the model settings. An older average does not supply either individual score. The separate pruning file can still preserve work. A local example recovered the three saved scores when it returned to the same model. Another repeated two inconsistent or duplicate fits and retained the same settings as an uninterrupted search. Eight local checks passed. Check the saved work from Factor Xa folds 2 and 3 on ARC. The original jobs ran different code.

24 December, 20:16 · The independent MoleculeACE comparison could offer work before the data were available. It now waits for the private CSV files. The [ARC instructions](tests/slurm_scripts/runbook/PAPERS.md#open-just-the-checked-experiments) copy only checked inputs. S01 can start separately.

The December run is `/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7`. The separate hERG Ki run is for checking the code. Its scores stay out of both papers.

24 December, 17:40 · In `052f75bd`, three experiments can start after a task’s views are checked. The separate MoleculeACE check can run as soon as its own data are available. These routes still need checking on ARC. In `97433b79`, the ChEMBL comparison reads all the methods in the main search. No experiment has been opened on ARC by either change.

24 December, 22:37 · When an experiment changes the training samples or the feature budget, it can need another search. That search could use only the original features even when the experiment recorded capped and uncapped too. The fix checks the chosen methods and the views available for augmentation before fitting. Four small local checks passed for C02, C24, S05 and S08. They checked the training samples, models and budgets passed to each search. ARC still needs to verify the scores. This change leaves the original pruned searches intact.

24 December, 22:40 · A tie could give Paper 2 one hybrid in the reported importance method count and a different one in the prediction results. C02 now records the hybrid it tested and keeps the list of tied augmentation methods. If full scores are requested, a tied pruned score at another budget no longer displaces a full result in C24 or the shared selection code. Seven local checks passed. No production score or search setting changed.

**24 December, 23:42 UK time.** The cost comparison now includes early pruning evaluations. In a small example 1 second for the surviving configuration plus 2.5 seconds for early fits cost 0.5 seconds more than the 3 seconds for full. These are test values. The six checks also covered an interrupted search and missing timings. One test found that a rapid rewrite could leave the size and timestamps unchanged. Final verification now reads the current pruning record directly. ARC timing comparisons remain outstanding.

**24 December, 23:50 UK time.** The comparison with full can now detect different results on individual inner folds even when the means agree. Fourteen local checks passed. They include an example where the same configuration lost in both searches but its feature counts differed. This was a test, with no change to ARC scores.

**25 December · Counting features.** A local SVM fit requested five features from each of two views. Only one and two had positive importance. The search stored the correct total of three but assigned five to each view in the blueprint. Capped augmentation can also replace some of the original features.

New blueprints count the selected features by view after augmentation. Use `allocation_per_fold` for these counts only when `allocation_is_selected` is true. Read the donors from `kept_augmentations`. The comparison with full reads the measured totals in `features_by_fold` when available. Keep earlier scores. Their original allocation alone cannot establish which views contributed features.

Reversing the donors changed the input but could reuse a score within the same search. The search now preserves view, donor and feature order when deciding whether to reuse a score. Five small local checks passed, including a saved SVM comparison across all five inner folds for each of the three conditions. The December report still had only original pruned searches. No changed ARC winner has been established.

**25 December · C11 costs.** The comparison of hybrids and ensembles used the last fold’s hybrid width and counted ensemble members across all folds. It also compared a search count across models and folds with one retraining. The revised comparison uses each fold’s selected features and ensemble members. It includes the actual views used by the three best predictions when that rule wins. Eight small local checks passed. In one example the two folds used 12 and 16 bytes per sample for the hybrid and 20 for the ensemble. These are test values. Production costs are unmeasured. Only the final inner scores enter the count of search fits. The count excludes earlier pruning evaluations and interrupted attempts.

For analysis read `costs_per_fold[model][i]` in C11. Compare `hybrid` and `ensemble` on that fold. Hybrid `fit_s` includes `build_s`. Report the number of fits and measured seconds separately. `retrains_for_final_score_fits` covers only the final search scores. A model saving no fits per retraining has no finite repayment.

#### Which searches do the experiments need?

24 December, 22:45 · The combined local code passed the LogD checks for starting C01, C04 and S01 with only the views complete. The ledger and the job both kept C02 and S02 waiting for verified scores. The code checks dependencies for each experiment. Recheck these cases after any change to the order of work.

**96 calculations can run without a main search** once their own inputs pass and the experiments are opened. That covers C01, C04, S01 and the independent MoleculeACE check across all planned tasks. The live report counts how many are ready on ARC.

| What can run | What must finish first |
|---|---|
| Paper 2 · C01, the complexity and prediction score of each view · 39 tasks | The views for that task |
| Paper 2 · C04, feature importance and neighbours · 26 regression tasks | The views for that task |
| Paper 3 · S01, distances in each representation · 30 tasks | The representations for that task |
| Paper 3 · MoleculeACE cliff check · one comparison | Its 30 checked source files, copied into the run without the test scores |
| Full comparison for a model and fold | All approved pruned searches on that fold. Proposed with all three methods where available, the December plan covers 206,400 general configurations at the selected budgets across 400 comparisons. The original alone covers 80,400. |
| Reduced comparison | All approved pruned searches on all five folds of the task |
| Paper 2 · C02, C08, C11, C16 to C19, C22, S03 and the census of identical vectors | The main winners for that task. C08 compares the same model on the hybrid and its best single view. |
| Paper 2 · C03 and C09 | C03 reads C02 for the chosen groups. C09 needs C02 and C06. |
| Paper 2 · C21, the separate augmentation experiment | A fixed starting point needs no main search. Using the original winner needs the five original folds only. The choice is still open. |
| Paper 2 · C06, C23, C24, C33, combining predictions, scaffold comparisons, transfer, reaction fingerprints and separating identical vectors | The task’s main searches. Each experiment runs the additional searches it needs for the changed inputs or comparison. |
| Paper 3 · S02, S05 and S10 | The task’s main winners and each experiment’s own settings. |
| Paper 3 · S08 and S09 | S08 runs its additional searches at matched budgets. S09 reads the results of S02, S05, S08 and S10. |
| Paper 3 · noise, activity cliffs and the two comparisons of similarity measures | The relevant tasks’ main folds and the settings for that calculation. Run any searches needed for changed training samples, labels or features inside the experiment. |
| Paper 3 · 800 later noise calculations | Each needs its own fold 0 result. Run folds 1 to 4 behind earlier work. Notify Adelaide when the first 124 results from hERG Ki, Caco-2, LogD and QM9 are available for review. Keep other work running. |
| Pretraining | Its own matched searches, molecule lists, model files and training checks |

With full winners enabled, each model gets its own budget on each of the task’s five folds. A better full score at that budget changes the hybrid used for prediction. The other seven budgets keep their pruned scores. The kNN and similarity searches keep their own winners. A calculation that uses the full winners waits for the corresponding full comparisons. C01, C04, S01 and the independent MoleculeACE check can run before those comparisons. Experiments that change the training samples, labels or views run their own searches using the shorter lists from pruning where required. Fast measures the cost and accuracy of a shorter search. It does not select the main winner. For hERG IC50, a result based on individual measurements needs its own search when the main search used molecule means.

[Check augmentation and the first four experiments on ARC](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc). The combined command checks AC-SINS, Ginkgo HIC, AbCoV KD, S01, C04, C01 and MoleculeACE before trying capped and uncapped augmentation for the hERG Ki DNN and SVM. Each can proceed independently of augmentation. It leaves the December run alone. The local check used synthetic data. The first ARC augmentation attempt exceeded its time limit. See the saved work below.

### QM9 and hERG blocking

The three QM9 properties share the same 14 files. One job can build the files. Each property still gets a separate check and separate searches. Another job can build the hERG blocking views independently.

On 25 December, a local copy of the earlier plan gave three simulated CPU jobs only the four pending requests. The ledger from `6882e345` offered no builds. The ledger from `b0ea8b23` started `qm9_alpha` and `herg` and left the third job free. Only the two started builds advanced to a third attempt. The simulation stopped before computing any features. Other ready work and live priorities can change which task starts first on ARC.

The [queue reports](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight) now name pending rebuilds, previous attempts and which tasks share the files. Check the launch version of active jobs separately from the code waiting jobs will read.

### hERG Ki checks on 25 December

ARC ran revision `7359cb53` in a separate checkout. Each line compares one model at one requested budget on the same 1,129 training molecules. The 283 held-out molecules did not choose features. Five donor views were available.

| Model | Requested features | Features kept in each fit | Capped inner RMSE | Uncapped inner RMSE | Capped seconds | Uncapped seconds |
|---|---:|---:|---:|---:|---:|---:|
| DNN | 2,000 | 1,752 | 0.56837 | 0.56837 | 388.43 | 309.54 |
| SVM | 500 | 375 | 0.566121 | 0.566121 | 174.56 | 168.37 |

No example kept augmentation features. Equal scores here cannot answer whether capping helps when a donor contributes features. The times include checking scores and rebuilding features. The complete check took 1,058.3 seconds. The order was capped then uncapped for each model. A full search time and held-out RMSE remain unmeasured.

The four saved scores, four rebuilt feature sets and final comparison with the original search passed in `check_pruned_herg_ki_14327266/logs/check_augmentation_s_29utr1`. The isolated run `check_early_herg_ki_9c1f8ced1d448aab` verified C01 for single views, C04 for distances using feature importance and S01 for distance against absolute label difference. The verification times were 0.0, 0.1 and 1.7 seconds respectively. The views took 2.1 seconds to check. No paper result was added.

A local SVM check used artificial labels determined by a donor feature. At a budget of ten, capped used ten features including nine added. Uncapped used fifteen including five added. Inner RMSE was 0.513520 and 0.534180 respectively. Changing every held-out label left both scores and counts unchanged. The example checks how the code uses the budget. It cannot tell us which search is better on hERG Ki.

The isolated run `check_early_moleculeace_146f779549db216b` read a previous 600 second timeout in 0.7 seconds. No new calculation started during the read. Use only the separate retry for this comparison. Never repeat the whole block to recover a timeout.

### ARC progress

**25 December, 22:06 UK time · LogD.** The main searches for folds 0 and 1 ran out of time while pruning configurations. Both have saved pruning files and empty score databases. For fold 1, the last save was at 15:13:49, about four minutes before job 14323516 ended. The message about using 1,874 of 2,000 features explains the hybrid width. Slurm recorded a time limit. [Check the saved pruning scores](tests/experiments/papers/pruning_progress.py) and confirm that a retry can use them before estimating how much work remains. The latest queue reading remains 19:12:53.

**25 December, 19:12:53 UK time · Queue coverage.** ARC production at `b0ea8b23` counted 105 ready calculations including 19 retries after timeouts. The 148 waiting workers covered these by wall time. The remaining 43 had no distinct ready calculation then. This includes four H3 results in the work offered for retry. Recover those results first. LogD fold 1 reached its time limit on job 14323516 after 9 hours 11 minutes 42 seconds on that fold. Both LogD main folds 0 and 1 qualify for a retry after one attempt. Jobs 14381176 and 14381211 were running. [The breakdown by fold](#where-are-all-195-folds) combines the latest three readings. Reread the production report before changing the queue.

**25 December, 19:11 UK time · CDR flexibility H3.** All five original searches passed the saved input, pruning, score and winner checks. Mean inner AUROC was 0.73803 for XGBoost and 0.73247 for LightGBM. Higher is better. Each fold used training data for selection. Numbers in parentheses are requested features.

| Fold | LightGBM | XGBoost | Original ledger record |
|---|---:|---:|---|
| 0 | 0.73246128 (250) | 0.71166065 (25) | Missed summary |
| 1 | 0.74266199 (500) | 0.75120519 (50) | Missed summary |
| 2 | 0.73039261 (250) | 0.76018037 (250) | Complete |
| 3 | 0.72872291 (100) | 0.74409707 (50) | Missed summary |
| 4 | 0.72809482 (2,000) | 0.72301173 (2,000) | Missed summary |

All five came from job 14323504. Fold 2 had its summary 63,445 bytes from the end. The other four logs gained another 480 bytes each after verification failed. The first 39 recorded completions include fold 2. Count the other four exactly once after recovery.

Two further verified inner results since 14:48 brought the recorded count from 37 to 39. On hERG Ki fold 1, RMSE was 0.59335312 for SVM and 0.60324096 for DNN at 250 features each. On AbAgym Ang2 fold 2, Spearman correlation was 0.62364311 for SVM at 2,000 features and 0.59406261 for GP at 500 features.

**25 December, 14:48 UK time · The latest verified inner scores.** Five tasks had five complete original folds. Three more tasks had finished since the earlier report. Each mean below covers all five outer training folds for one model.

- Binding free energy had mean Spearman 0.39064 for SVM and 0.37099 for DNN.
- CDR flexibility L3 had mean AUROC 0.83573 for XGBoost and 0.82846 for LightGBM. Recorded attempts lasted 11.7 to 20 seconds, excluding earlier attempts.
- Therapeutic humanness had mean AUROC 0.96778 for random forest and 0.96753 for XGBoost.

hERG Ki fold 0 had inner RMSE 0.56454815 for DNN at 2,000 features and 0.56546173 for SVM at 500 features. AbAgym EGFR folds 0 to 2 and Ang2 folds 0 and 1 passed. CDR flexibility H3 fold 2 had AUROC 0.76018 for XGBoost and 0.73039 for LightGBM, both at 250 features. H3 folds 0, 1, 3 and 4 failed once. Their cause is unverified.

The 15 other failed folds had exhausted both attempts. On the earlier diagnostic `check_ginkgo_6lv931ci`, no fold reached the fit. The reader used all inner training samples for importance. The search had set aside internal validation samples first. Revision `11f124f1` reproduced and corrected the file lookup on a small local example. The production failures still need checking. Keep the saved searches and attempt counts.

Three active jobs were confirmed. LogD fold 1 was on job 14323516 from `6882e345`. hERG Ki fold 1 and Ang2 fold 2 were on 14381176 and 14381211 from `b0ea8b23`. No builds were active. Four FLAb builds could retry. There were 27 records of jobs that reached their time limit, 18 ready to retry. The nine waiting pretraining comparisons were hERG IC50 folds 0 to 4, LogD folds 2 and 3, D2 fold 4 and Factor Xa fold 1. Factor Xa main fold 0 reached a second time limit on job 14323503. The queue estimate came from the separate checkout `1cfca0d2`.

**25 December, earlier report · Verified inner validation scores.** The report from `1cfca0d2` verified all 17 original searches recorded complete. Ginkgo titer had a five-fold mean Spearman correlation of 0.4150 for random forest and 0.3974 for DNN. For colloidal stability, DNN gave 0.4119 and SVM gave 0.4011. The other three tasks have only two or three finished folds. Outer test scores are still needed.

Each line gives the best inner score for each model on one outer training fold. The numbers after “at” are requested feature budgets. The final time covers the recorded attempt for all models together. Earlier attempts are excluded.

| Prediction task | Fold | Metric | Model, score, budget | Other model, score, budget | Seconds |
|---|---:|---|---|---|---:|
| ADME RLM | 0 | RMSE ↓ | DNN 0.49186319 at 2000 | SVM 0.48826577 at 2000 | 71280.8 |
| ADME RLM | 1 | RMSE ↓ | DNN 0.50682998 at 2000 | SVM 0.49374627 at 2000 | 72211.5 |
| ADME RLM | 2 | RMSE ↓ | DNN 0.50057488 at 2000 | SVM 0.48826352 at 2000 | 66117.7 |
| ADME HLM | 1 | RMSE ↓ | DNN 0.43461024 at 2000 | SVM 0.43297031 at 1000 | 69348.4 |
| ADME HLM | 2 | RMSE ↓ | DNN 0.43502458 at 2000 | SVM 0.43007835 at 1000 | 82827.5 |
| Ginkgo titer | 0 | Spearman ↑ | DNN 0.40474621 at 500 | Random forest 0.3644055 at 100 | 1694.5 |
| Ginkgo titer | 1 | Spearman ↑ | DNN 0.42017052 at 250 | Random forest 0.40653476 at 250 | 1725.6 |
| Ginkgo titer | 2 | Spearman ↑ | DNN 0.34894754 at 500 | Random forest 0.35451437 at 250 | 1645.3 |
| Ginkgo titer | 3 | Spearman ↑ | DNN 0.36432369 at 250 | Random forest 0.45237223 at 2000 | 1706.7 |
| Ginkgo titer | 4 | Spearman ↑ | DNN 0.44859047 at 250 | Random forest 0.49738063 at 500, 1000, 2000 | 1586.5 |
| Ginkgo colloidal stability | 0 | Spearman ↑ | DNN 0.44648485 at 50 | SVM 0.46594528 at 2000 | 1967.5 |
| Ginkgo colloidal stability | 1 | Spearman ↑ | DNN 0.45145195 at 500 | SVM 0.40580277 at 2000 | 1638.9 |
| Ginkgo colloidal stability | 2 | Spearman ↑ | DNN 0.37944653 at 500 | SVM 0.37333062 at 1000 | 1630 |
| Ginkgo colloidal stability | 3 | Spearman ↑ | DNN 0.3843117 at 500 | SVM 0.36179118 at 2000 | 1370.9 |
| Ginkgo colloidal stability | 4 | Spearman ↑ | DNN 0.39795073 at 500 | SVM 0.39858336 at 2000 | 1526.4 |
| Therapeutic humanness | 0 | AUROC ↑ | Random forest 0.97645503 at 500 | XGBoost 0.97854109 at 500 | 7370.8 |
| Therapeutic humanness | 1 | AUROC ↑ | Random forest 0.96018455 at 100 | XGBoost 0.9585488 at 50 | 6417.1 |

**Failures and interruptions.** All five original folds on each of AC-SINS, Ginkgo HIC and `abcov_kd` failed twice. None can automatically retry. AC-SINS and HIC include GP. The models for `abcov_kd` are LightGBM and XGBoost. All three tasks use Spearman correlation. The last attempts in Adelaide’s logs all used a budget of ten features. Fourteen gave no finite score. AC-SINS fold 3 reported “All folds failed”. The cause still needs the saved inputs.

**25 December, 02:15 UK time · Last failed attempts.** The following list identifies the outer folds, model, allocation method, importance method and internal evaluator for each task.

- Ginkgo AC-SINS, job `14323503`. All five folds used a Gaussian process and DeepLIFT. Fold 1 used `softmax_T1`. Folds 0, 2, 3 and 4 used `performance_weighted`. The internal evaluator was a Gaussian process on fold 3 and DNN elsewhere. Earlier evidence on fold 3 reported that neither selected view had a usable score.
- Ginkgo HIC, job `14323506`. All five folds used a Gaussian process and a DNN internal evaluator. Folds 0, 2 and 3 used `performance_weighted` with DeepLIFT. Folds 1 and 4 used `power_2`, with DeepLIFT on fold 1 and LightGBM gain on fold 4.
- AbCoV KD, job `14323500`. All five folds used LightGBM, `wglobal_power2` and DeepLIFT. The internal evaluator was random forest on fold 3 and DNN elsewhere. Folds 2 and 4 stopped during pruning. Folds 0, 1 and 3 stopped later. Check every inner fold for the later errors.

The [ARC check](tests/slurm_scripts/runbook/PAPERS.md#check-ginkgo-and-the-first-experiments-in-one-arc-session) reads only failed searches and tests each possible representation count against the saved training splits. The check keeps an undefined correlation separate from a valid score. All 48 local checks passed in 15.90 seconds. No failed production search was reset.

**25 December, 02:30 UK time · LogD.** The ARC progress chat found 3,360 pruned scores and 180 full DNN scores for the interrupted pretraining comparison on fold 3, job `14323498`. No reduced DNN or SVM comparison files were listed. The 3,540 saved scores need verification. Main fold 0 on job `14323496` logged pruning configuration 3,056 of 3,360 and had no database scores. The checkpoint was 1,351,114 bytes at 21:15:14 on 24 December. The [saved work check](tests/experiments/papers/timeout_progress.py) reads the pruning scores separately. The number reusable on ARC remains unverified.

**25 December, 02:27 UK time · View builds.** ARC checked the files and headers of 31 completed builds. The three QM9 properties share 14 missing files. hERG blocking needs 13, including MolCLR. The four FLAb builds still need 11 and nine inputs for Koenig expression and binding, and five and four for Adams expression and binding.

Jobs launched at `6882e345` treat the private rebuild requests as unfinished checks of sample order. The code at `b0ea8b23` recognises the requests. Keep the existing QM9 and hERG rebuild records and attempt counts. Verify the first build in the next report. No build was active at 02:24.

**25 December, 02:24 UK time · Searches.** hERG Ki main fold 0 reached 200 of 3,360 configurations during pruning after the kNN search. hERG IC50 pretraining fold 3 reached 1,847 of 2,240 configurations. The current part was estimated at 14 h 49 min with 11 h available. Fold 4 reached 1,626 and the time warning cleared. LogD pretraining fold 4 reached 55 of 240. All active D2 searches advanced.

**25 December, 02:18 UK time · Saved progress.** Factor Xa main outer fold 1, job `14323499`, saved 3,925 of 4,736 general scores. The log reached 3,927. Another 811 scores are needed for that part. The separate pretraining comparison on job `14323472` had 75 of 180 LightGBM scores in the full comparison. hERG Ki main fold 0 reached 173 of 180 kNN configurations in the log. hERG IC50 pretraining fold 4 reached 1,598 of 2,240 configurations. At 11 hours 6 minutes left, the remaining 642 would need to average about 62 seconds before any later work. The latest took 166.5 seconds. LogD pretraining fold 4 advanced from 29 to 43 of 240.

The separate ARC progress reading at 02:07:33 confirmed 14 active jobs. In Adelaide’s full report, six jobs ran original searches and eight ran pretraining comparisons. The run recorded 38 of 55 pretraining comparisons complete. No build was running. Six builds and 117 searches were ready. Of the 123 calculations, 110 were first attempts, two had returned to pending and eleven could retry after timeouts. Four interrupted pretraining comparisons still waited for other work.

Six jobs had a ten-minute gap since the last update. The extra warnings were hERG IC50 fold 4, with an estimated 18 h 50 min for the current part and 11 h 22 min available, and LogD fold 4, slow but advancing. The four hERG IC50 jobs were `14323512` through `14323515`, LogD was `14323516` and D2 was `14323509`. D2 job `14323510` moved to main fold 0. hERG Ki fold 0 reached 3,344 of 3,344 configurations in one part. This does not establish a finished fold. Factor Xa fold 1 logged 3,927 of 4,736 configurations before timeout. Check how many were saved.

**What the preview would change.** The 14 active jobs started at `6882e345`. The checkout for waiting jobs was `b0ea8b23`. The report checked `1cfca0d2` and found 127 files differed. Verify the code before changing what those jobs can start. At this reading, 116 of 123 ready calculations lacked measured times. Coverage counts cannot guarantee completion within a job.

- The first experiments would add 31 C01, 20 C04 and 22 S01 calculations. MoleculeACE still needs the 30 checked files. The resulting 196 ready calculations exceed the 150 waiting jobs by 46.
- With augmentation alone the estimate was 353 ready, 203 beyond waiting jobs. With both changes the estimate was 426 ready, 276 beyond waiting jobs. These are alternative estimates. The ledger changed during the report. Recount after applying any change.
- Adding 310 searches would keep all 17 verified originals. Two outer folds would already have every requested search. The other 15 would need capped and uncapped results on the same samples.
- The old `check_augmentation_s0hc_orv` directory had one of four scores saved and no verified feature checks. The original inputs and environment were missing for resumption. Start a separate hERG Ki check. No production settings or jobs changed.

**25 December, 02:04:58 UK time · Queue and timeouts.** The ARC progress chat reported the production checkout at `b0ea8b23`. Matching the time requested by waiting jobs to the work ready at that reading left zero calculations uncovered. Of the 150 waiting jobs, 27 had no distinct calculation available. Later openings will change the count.

Eleven calculations could retry after reaching the time limit on their first attempt. The seven main pruned searches were Factor Xa folds 0 to 3, LogD fold 0, ADME HLM fold 0 and binary HER2 fold 0. The four FLAb builds were binding and expression for Adams and Koenig. Eligibility alone does not establish that a job has resumed.

Factor Xa main fold 1, job `14323499`, reached its time limit on 24 December at 23:07:08 after 45,341 seconds on the fold. Job `14323472` on Factor Xa fold 1 was the separate pretraining comparison. At least 15 timeouts have been confirmed across the run. The latest report did not update pretraining retries, QM9, hERG, slow jobs or saved scores.

**24 December, 23:37 UK time.** [The ARC report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight) checks running jobs separately from the checkout used by waiting jobs. At `b0ea8b23`, a job recognises only the original pruned search names. Check the revisions of running jobs before opening fast, full, reduced or an entire paper. The four independent experiments can open separately after their checks. Four local checks passed. The current ARC launch revisions are unverified.

**24 December, 23:24 UK time. Eight saved original searches.** The ARC progress chat read the best inner validation scores for each model. The 25 December report verified these searches. The feature counts are the requested budgets. These scores cannot establish performance on the outer test samples.

| Prediction task | Fold | Metric | Model, score, budget | Other model, score, budget |
|---|---:|---|---|---|
| ADME HLM | 1 | RMSE ↓ | SVM 0.43297 at 1,000 | DNN 0.43461 at 2,000 |
| ADME RLM | 0 | RMSE ↓ | SVM 0.48827 at 2,000 | DNN 0.49186 at 2,000 |
| ADME RLM | 1 | RMSE ↓ | SVM 0.49375 at 2,000 | DNN 0.50683 at 2,000 |
| ADME RLM | 2 | RMSE ↓ | SVM 0.48826 at 2,000 | DNN 0.50057 at 2,000 |
| Ginkgo colloidal stability | 0 | Spearman ↑ | DNN 0.44648 at 50 | SVM 0.46595 at 2,000 |
| Ginkgo colloidal stability | 1 | Spearman ↑ | DNN 0.45145 at 500 | SVM 0.40580 at 2,000 |
| Ginkgo titer | 0 | Spearman ↑ | DNN 0.40475 at 500 | Random forest 0.36441 at 100 |
| Therapeutic humanness | 0 | AUROC ↑ | XGBoost 0.97854 at 500 | Random forest 0.97646 at 500 |

**Ginkgo AC-SINS failed on all five folds.** Fold 4 on job `14323506` reported an undefined Gaussian process score, as did folds 0, 1 and 2. All four used DeepLIFT, ten features and the DNN internal evaluator. Fold 1 used `softmax_T1`. Folds 0, 2 and 4 used `performance_weighted`. Fold 3 could not score either selected view. The cause is still unknown. The check reads the first two inner folds separately, lists the views with undefined Spearman scores, and checks whether the Gaussian process predictions vary. Keep unrelated tasks running.

24 December, 22:20 · The ARC progress chat reported 31 of 39 builds and 37 of 55 pretraining comparisons complete. Three of 195 original pruned searches recorded complete. Slurm listed 15 active jobs and 150 waiting for 142 eligible calculations before counting retries. The 25 December count above includes retries. No new job was submitted here.

| Calculation | What ARC reported | Next check |
|---|---|---|
| Ginkgo AC-SINS original search | No finite Gaussian process score for folds 0 and 2 with `performance_weighted` or fold 1 with `softmax_T1`. All three used ten features, DeepLIFT and the DNN internal evaluator during adaptive pruning. | Identify the inner fold and representation count. Check whether labels, predictions or the fit prevented Spearman correlation. |
| Ginkgo AC-SINS fold 3 | Both representations lacked a score for `performance_weighted`. Fold 4 running in 14323506. | Check whether the same cause applies. A grouping problem has not been established. |
| LogD | Main fold 0 in 14323496 timed out at 21:18:21. Pretraining comparison fold 3 in 14323498 timed out at 21:37:28. 14 timeouts in total. | Check saved predictions and pruning progress before counting unfinished work. |

**What the local examples reproduced at 22:59.** The original search could select two views whose scores were undefined ahead of views scoring 0.8 and 0.5. The corrected search selects the highest finite scores first. The check on ARC now prints both selections when they differ. At 23:34, a small grouped example reproduced a failed fit with the two undefined scores. The two finite scores gave a defined Gaussian process Spearman correlation on the same split. Some features had zero importance and were left out. Six local checks passed. The ARC diagnostic now tries both selections wherever they differ, using the original training samples, feature importance and scores. Only the ARC results can show whether this explains Ginkgo. Check the attempt count and [pause AC-SINS](tests/slurm_scripts/runbook/PAPERS.md#pause-searches-for-one-prediction-task) to prevent another start while investigating.

A separate small Gaussian process fit gave one prediction value for 12 different validation labels. All 288 kernel values between training and validation samples were zero. Spearman correlation was undefined. No Gaussian process setting changed. Check the fitted kernel and predictions on ARC before choosing a response.

A separate issue concerned the fraction of the feature budget used for augmentation. The search could read saved scores from a different fraction. The correction checks the exact fraction, step size, model and views. The December main searches distinguish capped and uncapped by method. The local tests found no reason to repeat all original searches.

**Ginkgo AC-SINS.** The local file contained 242 samples in the saved local order. The 20 inner validation folds had 24 to 34 distinct labels each. The internal evaluator also had 32 to 34 distinct validation labels. Check ARC before concluding why Spearman was undefined. The old log blamed the groups without checking predictions.

Use [check_ginkgo.py](tests/experiments/papers/check_ginkgo.py) on an interactive ARC CPU in the separate copy of the code with setup complete. The command reads failed original folds only. Each fold needs the original training samples, views, groups, labels, feature importance and allocation scores. The old log omitted representation count, so each matching count is checked. Record which folds gave constant predictions and which views lacked a score. An error during these checks cannot complete an experiment or change the retry count.

```bash
python3 -Bu tests/experiments/papers/check_ginkgo.py --run /data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
```

Seven synthetic checks passed in 3.45 seconds with nine warnings. A further check in 2.97 seconds verified the separate view and search directories, refusal after a changed label and use of training samples only. No GP setting, scoring rule or grouping changed.

The progress chat reported hERG Ki main fold 0 active. Four D2 folds advanced. Factor Xa main fold 1 and hERG IC50 pretraining comparisons on folds 2 and 4 risk reaching the time limit. No builds were active for QM9, hERG blocking or FLAb. The 25 December reading supersedes the earlier queue estimate.

24 December, 20:54 · ARC checked all twelve timeouts in `logs/timeout_progress_zd66cyfn/check.log`. No job or attempt changed. The hERG Ki augmentation check in `logs/check_augmentation_s0hc_orv/check.log` reached its 600-second limit. Its last reported configuration took 91.1 seconds, including 84.6 building the hybrid. Check the separate fit files before repeating anything.

| Interrupted work | Saved on ARC | What remains |
|---|---|---|
| Main searches | HLM fold 0 has 4,880 scores, Factor Xa fold 0 has 2,560 and HER2 binary fold 0 has 2,975. | Finish and verify each fold. Factor Xa folds 2 and 3 have pruning files and no saved final scores. Check the pruning records at restart. |
| Pretraining comparisons | hERG IC50 fold 0 has 2,300 scores, LogD fold 2 has 3,200. Factor Xa fold 1 has 3,200, both DNN comparisons and 75 of 180 full LightGBM scores. | The first two have no comparison files yet. Factor Xa needs 105 more full LightGBM scores, its reduced comparison and both SVM comparisons. |
| FLAb expression and binding | Verified ProstT5 sequences for Adams leave 95 for expression and 98 for binding. Each Koenig check found 2,017 of 4,277. | The two tasks read a shared sequence cache. Do not add the Koenig counts. Verify the remaining sequences and the finished representation files independently. |


24 December, 20:57 · Slurm confirmed 17 active jobs and 150 waiting. Both Koenig tasks have 4,277 distinct sequences each. Binding already had 489 predictions at the start and needed 3,788. Expression started with none. The later check verified 2,017 for each task in the shared cache. These counts can overlap.

The time estimate and slow warning compare completed folds from the same search. The original, capped and uncapped methods each keep their own timings. Until the first fold of a method finishes for a task, the estimate for that method is unknown.

24 December, 20:38 · Factor Xa folds 2 and 3 both have records from adaptive pruning. Fold 3 logged 1,859 of 4,800 configurations. Check the records before counting saved scores. FLAb logs show 2,060 of 2,205 sequences for Adams binding, 2,300 of 2,401 for Adams expression, 1,220 of 3,788 for Koenig binding and 2,000 of 4,277 for Koenig expression. These positions still need checking against the saved predictions.

24 December, 20:36 · Five interrupted main searches held 10,415 scores in total. This includes scores from different searches and does not establish a completed fold. Two Factor Xa folds had no scores in the main table.

24 December, 20:32 · All twelve timeouts used the first of four attempts. Nine can resume now. The three pretraining comparisons wait behind the main searches. The six eligible builds cover the four FLAb tasks, one shared QM9 build and hERG blocking. HLM fold 0 and Factor Xa folds 0 and 3 are confirmed timeouts.

24 December, 20:22 · A general ARC job now considers its time left before resuming a timed-out calculation. If the previous attempt ran longer than that, the job tries other eligible work first. If there is no alternative it can still resume. This does not change the four-attempt limit. The previous attempt’s duration is not an estimate of the time left.

24 December, 20:05:55 · Eight main searches and ten pretraining comparisons were active. No build was running. All four FLAb builds reached their time limit. The three QM9 tasks and hERG blocking were waiting. Slurm accounting is still needed for Factor Xa main folds 0 and 3 (14323490 and 14323491). HLM fold 0 (14323492) had two minutes left. The four slow D2 folds advanced.

24 December, 18:13:51 · Slurm confirmed 11 main searches, 10 pretraining search comparisons and one build running. All seven missing jobs hit their time limit. The status command now uses the same timeout checks as submission. It reports the saved attempts and confirmed active jobs separately. The [interactive ARC command](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc) includes a read of the work each timed-out job saved. Keep finished files and attempt counts. The check ignores already resumed jobs.

| What timed out | Job numbers | Evidence so far |
|---|---|---|
| FLAb expression for Koenig | 14323488 | The log reached 2,000 of 4,277 sequences. Check the saved predictions. |
| Main search, HER2 binary fold 0 | 14323489 | 2,975 general search scores saved. The log reached 2,999 of 3,360 configurations. |
| Main search, Factor Xa fold 0 | 14323490 | 2,560 general search scores saved. The log reached 2,567 of 4,784. |
| Main search, Factor Xa folds 2 and 3 | 14323481 and 14323491 | Both main tables were empty. Both pruning files exist. Their contents still need checking. |
| Main search, HLM fold 0 | 14323492 | 3,360 general, 1,400 similarity and 120 kNN search scores saved. |
| Pretraining comparisons, hERG IC50 fold 0 and LogD fold 2 | 14323480 and 14323479 | Saved counts needed |
| Pretraining comparison, Factor Xa fold 1 | 14323472 | 75 of 180 LightGBM scores saved. Resume the remaining 105 in this comparison. The log reached 78. Verify the pruned search and DNN comparisons independently. |
| FLAb binding for Koenig, expression and binding for Adams | 14323474, 14323483 and 14323484 | Check finished views and saved ProstT5 predictions before estimating the remaining time. |

24 December, 17:14 · Revision `b0ea8b23` could read the December queue. Slurm confirmed 10 main searches, 11 pretraining comparisons and one FLAb build. The earlier verification read 34 completed search comparisons and checked all 31 completed builds.

### Paper 2

**Identical feature values · 25 December.** I checked the [earlier counts](PAPERS_LEDGER_QUESTIONS.md#21-which-tasks-still-need-the-count-of-identical-feature-values) against the 31 tasks in the plan. Eight have summaries across five folds. The older files cannot confirm a match to the December inputs. The proposed list of 31 remains open. This count reuses each task’s searches. The ledger now requires a list of exact task names so that selecting hERG Ki cannot also select hERG blocking.

**C33 · 25 December · Does feature selection overfit?** At the budget chosen by inner validation, the [Papers experiment](tests/experiments/complexity/c33_budget_overfitting.py) now saves scores on the outer training and held-out samples from the same fit. The random features use the same width and held-out samples. In `picks_per_fold`, `training_score` measures the fitted model on all outer training samples, including any used for early stopping. `search_score` is still inner validation. Earlier files without the measurement fail verification. The main searches are unchanged.

The local Paper 2 report now shows all four scores. The saved HTML, TSV and JSONL matched on 16 synthetic comparisons. The analysis files are still local to the Paper 2 checkout. Check the first production C33 result before reporting any overfitting. No production C33 result was available in the ARC report.

**25 December · Checking the comparison with full.** In a local test, two artificial search files contained scores from repeated fits on synthetic data. Both best values were 2.4980501441760055 RMSE. Of 460 shared scores, 53 differed by up to 8.88 × 10⁻¹⁶ RMSE. The [comparison](tests/slurm_scripts/runbook/PAPERS.md#compare-each-search-with-full) now shows the size of any disagreement and whether the best scores agree. The pair remains excluded. No tolerance or search setting changed.

All 89 local checks passed in 21 seconds. Two small examples each requested ten features. The first saved one feature from one view and two from the other. Only those three had positive importance. The second saved five from each. These checks measure what the report records. ARC still needs to establish why 15 antibody folds failed.

**25 December · Which hybrids count as different?** In a local example, capped augmentation replaced all five features from one view. The comparison counted two hybrids with the same ten features as different because one still named the empty view. It now checks only features actually used. C16 and C17 check the saved selections the same way.

When different budgets give the same best validation score and full results are used, C22 and the experiment combining models now follow the main selection. The full result at the budget chosen by pruning comes first. A better score still wins. Four small examples reproduced these errors before the correction. All eleven checks passed afterwards, including reading a saved fold. No ARC result has been shown to change. These changes do not require restarting the main searches.

**25 December · C33.** C33 tests whether feature selection overfits. Its comparison of two hybrids could stop after six configurations had selected identical features. A local example reproduced this with ten budgets. It now continues until it finds two distinct feature sets or exhausts the ranking. A single hybrid requires evidence covering all budgets. Four local checks passed, including a second distinct hybrid after the first six. The main searches are unaffected.

C06, C23, C24 and C33 use the shorter lists learned from the five pruned folds for their additional searches. They still need the main folds. C01 and C04 can start from the views alone.

**24 December, 23:59 UK time.** [C16](PAPERS_LEDGER_QUESTIONS.md#15-do-smaller-hybrids-still-need-regularization) now fixes the selected features before varying regularization. A setting could previously change the number of augmentation features as well. Eight local checks passed, including a restart. The four lists of settings remain open. [C17](PAPERS_LEDGER_QUESTIONS.md#20-feature-selection-limits) compares feature selection methods. The five test folds confirm that mRMR scored higher than the hybrid in nine of the 16 thesis comparisons. The outline now leaves the conclusion to the new results.

The [separate C21 comparison](PAPERS_LEDGER_QUESTIONS.md#16-which-comparisons-belong-in-the-separate-paper-2-augmentation-experiment) can use the other ordinary views on the eight antibody tasks with no engineered features. This needs an explicit choice. These eight already have their original main searches. The eight unfinished builds above concern different tasks.

S03 compares the label information in the features a hybrid took from each view with random features and principal components of the same size. The calculation now includes features added by augmentation. A small check passed for both methods and rejected a missing added view.

Local checks now cover training the features separately on each split in 12 more experiments. This affects the graph kernel for molecules, the ESM-2 entropy features for antibodies and the one-hot reaction features. Verify one task of each kind against the first completed searches on ARC. For hERG IC50, check the experiments that use individual measurements separately from the main search, which uses molecule means.

The census of identical vectors now separates the descriptive count over all samples from the counts made with each fold’s training features. The scaffold comparisons for Adams expression and Koenig binding also use ESM-2 features fitted on each training fold. The Adams position count is still open.

The December plan lacks four comparisons in the results list. Two other ideas from the outline remain tentative.

| Comparison | Next step |
|---|---|
| C03, how the number of features varies between groups of datasets | [Task counts per model](PAPERS_LEDGER_QUESTIONS.md#23-how-should-we-compare-feature-budgets-across-datasets) checked for all 39 tasks. Choose the groups and minimum. C03 reads C02. The local check now verifies that identical features never pair a sample with itself. |
| Transfer a hybrid from one prediction task to another | Local restart check passed. Confirm directions and check shared samples. Of 105 candidate pairs, 54 require nine additional QM9 properties. |
| Reaction fingerprints | Local check passed. Verify 62 B10 results per task and select the views for the two searches. |
| MODNet | The ledger now checks the published folds, saved features, selected hybrids and prediction errors. Register Matbench, choose the inputs and check the MODNet environment first. |
| Tentative · features used by a molecule generator | Check whether all four feature sets are distinct before deciding on a run. |
| Tentative · trastuzumab–HER2 | Confirm the zero-shot comparison. The existing script also runs other comparisons. |

### Paper 3 similarity and noise

**25 December · Progress during a noise experiment.** Updated workers report the first saved record and how many came from earlier attempts. Later updates follow new saves at five-minute intervals. The count includes cleanups that declined. A local restart with three earlier records and one new record preserved the saved file exactly. [Checks and limits](PAPER3_IMPLEMENTATION/07_progress.md#25-december-2026--progress-during-noise-experiments). ARC verification is still outstanding.

For MoleculeACE the ledger now checks each Matthews correlation, recall and precision against the counts of molecules. It checks the combined results over 30 targets and keeps the last complete file if one calculation fails. The isolated five-fold check is still needed on ARC.

S01 now checks the held-out Spearman correlation for each representation, distance and fold. It compares the mean and spread with the fold scores. Four local checks passed. [The separate ARC check](tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc) passed on hERG Ki on 25 December. The production result still needs verification.

Local examples for S02, S05, S08 and S10 now fit the features on the training samples and use the same features for prediction. S08 and S10 reject missing fits before completion or reuse. An undefined Spearman correlation due to constant predictions is recorded separately. Check the saved scores on ARC. S02 checks the winning single representation against the training scores. S05 checks the fixed and selected scores. S09 verifies the three input comparisons before it reports them. S05 now includes Tanimoto and Dice for binary features, plus Soergel for counts. No new search is needed.

24 December, 18:40 · The noise experiments now select graph and ESM-2 features from the training samples. When an experiment uses molecule means, the graph feature list is learned after grouping the measurements. Eleven local checks passed, including recovery from interrupted fits. The four first prediction tasks still need their ARC checks. Compare the graph features by name across folds. [Question 24](PAPERS_LEDGER_QUESTIONS.md#24-what-should-count-as-the-same-feature-across-folds) now covers the stability summaries in both papers.

S05 compares predictions from nearest neighbours in a hybrid and in a single representation. A choice from more settings can look better just by chance. Across five folds of 30 tasks, the ordinary distances alone give 10,320 single settings and up to 30,060 hybrid settings when both importance conditions are included. Choosing on training samples would add up to 40,380 training scores for those distances. On each fold add 24 settings per binary representation and 36 per count representation. The real counts depend on the features that win each fold. The competing approach would compare equal numbers of settings. No fixed pair of hybrids is available on all 30 tasks. Keep both original readings and their counts. The additional comparison is still open.

### Activity cliffs

The December plan lists four calculations for each of 14 small-molecule prediction tasks. Check the selected definitions and settings on ARC before opening each one. The [Paper 3 outline](PAPER_3_OUTLINE.md) is being revised. Keep the following results distinct.

- **Definitions and error.** Identify flagged molecules, compare agreement with each of four reference sets using Matthews correlation, and compare overlap between definitions. Report the number and RMSE of flagged and unflagged test molecules using the same predictions.
- **Noise mitigation.** Compare Cliff put-back, ordinary cleanup, Random put-back and untreated labels. Confirm the detection and label handling methods separately from the choice of similarity measures.
- **Feasibility still to check.** Count the substitutions shared by training and test pairs before comparing errors in predicted changes in potency. Separately check whether activity cliffs among training neighbours improve prediction interval coverage at comparable widths on the same test molecules. This proposal needs its own calibration data. Neither proposal is a prerequisite for the main searches. Paper 2 Question 18 is closed.

The independent MoleculeACE check reads 30 source files. The pair classifier is separate. The comparison across ChEMBL tasks needs D2, Factor Xa and Mpro. The two comparisons of similarity measures need hERG Ki, Caco-2, QM9 and LogD. Confirm the folds and repetitions. Recovery also needs its own number of inner folds.

### New datasets

**New dataset additions and sweeps are on hold.** The LSST chat reported the hold on 24 December during the hybrid search review. No new single-view fit has been confirmed in the live December ledger. The files named below are in `PAPER2_DATASETS/` on the Mac. The December ARC checkout does not need those files for the existing 39 vector tasks. The intake tracker (`README.md`) and task names (`tasks.md`) cover the work being prepared in the shared Mac checkout. On 24 December at 20:52, all 52 files of the LSST implementation and all 128 evidence files matched the review record before the shared registration changes. Those checks cover the reviewed revision. The new registration needs its own check.

**25 December · From the initial fits to a hybrid search.** The earlier check accepted two tested model names even when the search used different views. A local example reproduced the problem. The [selection check](tests/slurm_scripts/runbook/PAPERS.md#check-the-chosen-models-and-views) now compares the model settings, the ordered views and the augmentation donors with the actual fits. A change to a score or time requires review. Choosing the same settings and inputs again allows reuse. Choosing different settings under the same model names does not. The checks used examples with known answers. Each new dataset still needs the connection to its own model and view code, a check on ARC and Adelaide’s choices. No new dataset or sweep has been added to the December run.

For **each prediction task**, follow the same sequence.

1. Identify the target, metric and direction, source data, split, groups and any time gap. Check the published comparison on the authors’ split separately from the paper’s evaluation.
2. Match each proposed model and view to the research that motivated it. Record its exact settings, preprocessing, implementation, input shape and any incompatibility. Show which approaches have only been tried on the original input. Verify that each hybrid can use the selected features together.
3. Register the single-view fits, check the planned list against the request, and test a real fit through the ledger, saved output, audit and report. Check CPU commands on ARC and GPU commands on HTC. Keep direct sequences and their transformations separate, with identical samples, labels, groups and folds for matching comparisons.
4. Run the approved initial fits. Report the metric, held-out score, sample count, elapsed time and missing, invalid or timed-out fits for each setting. Preserve every fit after review. Adelaide selects two tested models and up to ten tested views per retained task. Only Adelaide can remove a task or condition.
5. Check the exact selected inputs and model settings against the running search. Register and verify each retained task’s folds and applicable experiments with the same metric and split. Recheck the selection after an input or setting changes. Confirm eligibility, job coverage and the first verified result separately.

| Dataset or set of tasks | Evidence or next check specific to this dataset |
|---|---|
| LSST (`lsst_handoff.md`) | Direct light curves and transformed vectors passed isolated fits. Reconcile the older flattened forest with the separate sequence and transformed implementations. Check scaling for the earlier Transformer results. |
| Crop (`crop_handoff.md`) | Both inputs passed isolated fits. Check the published split and the grouped comparison separately. 2,753 test samples match training samples in the archive. |
| RoBo6 (`robo6_deployment.md`) | Separate direct and transformed CPU checks passed. Verify source models and GPU requirements. Keep accuracy and the source macro F1 distinct. |
| FI-2010 (`fi2010_deployment.md`) | Five horizons with two inputs each passed isolated CPU checks. Verify model and view coverage, CUDA and memory on the approved requests. The diagnostic fits do not supply the paper scores. |
| BEANS bats (`beans.md`) | Check shared recording groups and distinguish the encoder from the classifier. |
| WiSig (`wisig.md`) | Check the receiver split and polar feature pairing. |
| RML22 (`rml22.md`) | Verify the release and class definitions before comparing ten-class and eleven-class results. |
| Speck (`speck.md`) | Treat each depth as a separate task. Check validation reuse and classification of individual pairs. |
| DroneRF (`dronerf.md`) | Check recording groups and frame alignment for the three targets. |
| LOBench (`lobench.md`) | Verify the source stock split, feature order, class labels and separate fits per stock. |
| Qlib CSI300 (`qlib.md`) | Align dates and stocks, verify the history used by each model and report daily Rank IC. |
| MASTER (`master.md`) | Check the universes and horizons separately. Dropping unlabelled stocks changes attention inputs. |
| Corporate bonds (`bonds.md`) | Check the source feature order, weights, date split, missing values and uncentred R². |
| Option returns (`options.md`) | Keep the ten targets separate. Check the monthly refits and the return units for each. |
| VOLARE (`volare.md`) | Distinguish a point forecast from an average over future dates. Check the source panel. |
| Daily yfinance (`yfinance.md`) | Specify the universe, dates and prediction target before comparing models. |
| Nucleotides (`nucleotide.md`) | Retain all six vector tasks, including LightGBM and DNN for vector TATA. Check the proposed sequence tasks and transformed vectors separately. Sequence subset and sample count still need Adelaide. |
| Matbench (`matbench.md`) | Check the six vector regression tasks and supplied folds. Distinguish models needing structures. MODNet needs the matching C02 results. |
| ProteinGym (`proteingym.md`) | Check mutation identities and supplied folds. Residue features need a distinct input for convolution. |

The local queue runs one heavy check at a time. On 24 December at 20:48, LSST was running and FI-2010, RoBo6 and Crop were waiting. That snapshot covers four implementation chats. Each dataset handoff must identify which fits actually passed. Registration and handoff (`before_the_sweep.md`).

### Sequence models and importance methods

[Framework experiment F41](tests/experiments/framework/F41_SERVER_RUN.md) supplies evidence for four default lists. Track each list through the model settings, selection by Adelaide and verification in KIRBy. The separate experiments remain outside the Papers job count. The ledger must check which actual models and settings reach each dataset.

| Input | Fast tier | Full tier |
|---|---|---|
| One label for a whole sequence | Review the per-series scores and time for the shorter list | Review the complete per-series candidates and their settings |
| One label at an ordered endpoint | Review the per-time-step scores and time for the shorter list | Review the complete per-time-step candidates and their settings |

The 24 December F41 snapshot on the Mac in `tests/experiments/framework/F41_VERIFICATION.md` contains 9,463 scored configurations. It also records 7,094 missing, 5,425 timed out, 229 errors and 142 LSST Transformer results needing verification. Reconcile the jobs and saved evidence before repeating work. F41 covers a subset of the new tasks. Transformed vectors use the vector defaults.

**What still needs checking in F41.** The 24 December HTC report for job `9758496` recorded different AUROCs on two uninterrupted FCN fits, 0.5531716554 and 0.5514075754. The CPU repeat and restart matched. The corresponding GPU check remains open. The Qlib report recorded 47 memory errors despite a completion message. Check individual saved scores before using either comparison to select default models.

[F44](tests/experiments/framework/F44.md) compares importance methods. It needs the selected fast models, tasks, endpoints, views and search settings. Check the paired held-out scores, agreement, timeouts and time per method. Carry only Adelaide’s choices into the sequence searches. Neither F41 nor F44 counts as a completed initial fit in the Papers run.

### Pretraining

The pretraining checks cover 11 prediction tasks. The Mac has the detailed log in `PRETRAINING_CHECKS_2026-12-23.md`. For each task and outer fold, the selected DNN blueprint comes from the **full** search at the best pruned budget for that training set. This is independent of the main augmentation decision. Do not add the 55 searches with views left out to the completed comparison count.

| Work | Evidence and next action |
|---|---|
| Molecule lists | ARC checked 35,734 exclusions, 1,059,058 ChEMBL molecules and 11,000,000 molecules in the combined list. Confirm the deployed paths, repeated measurement rule, labels, order and exclusions when production reads them. |
| Feature builds | Check quota, persistent storage, scratch matrices and the full 8,192-molecule GROVER block. Verify interruption and restart without losing completed blocks. Match the deployed builder and encoder files. |
| Search results | 38 of 55 comparisons recorded complete. The supplied verification covered 34. Check the remaining scores, including the interrupted hERG IC50, LogD and Factor Xa comparisons, before reusing them. |
| Training | 11 tasks × 5 folds × 4 objectives give 220 calculations. Activity and hidden features use ChEMBL. Descriptors and functional groups use the combined list. ARC job `14387563` checked the four objectives on 512 molecules per list with 998 selected features. Verify full-size inputs and the first production fit. |
| Paper 2 result | Compare further training with training from scratch on the same downstream folds. Check the training-only scaling, validation loss, checkpoint and test scores. Follow the [conditional section](PAPER_2_OUTLINE.md#if-the-hybrid-pretraining-works--conditional-nothing-assumed) for published checkpoints and any later retraining. |

### Opening experiments as they become ready

[Preview just the first experiments](tests/slurm_scripts/runbook/PAPERS.md#open-just-the-checked-experiments) after the ARC checks. The two papers can stay closed to older jobs that used only the original search. Jobs started on updated code can take the named experiments. Tests using the December plan confirmed that the other experiments remained closed. No production setting changed here.

</details>
