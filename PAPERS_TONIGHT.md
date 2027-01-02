# Papers 2 and 3 · master list

ARC on 29 December at 15:56 UTC. Individual fold records only. The later totals are separate.
Saved plan                    2 January, 19:00 UTC · 83 of 505 Pruned searches recorded complete. 83 verified, 0 awaiting score checks.
Score checks                  80 originals, 2 capped and 1 uncapped verified. All required methods verified on 25 of 195 folds.
Queue                         2 January, 19:57 UTC · 0 active. 377 waiting jobs cover 319 ready calculations.
Individual fold table         29 December at 15:56 UTC
Original Pruned searches      62 of 195 folds recorded complete. 62 verified, 0 awaiting score checks.
Waiting for views             15 FLAb folds. Adams binding advanced to its first search.
Ginkgo                        Four tasks paused. Nine failures with added features matched the split error.
Pretraining searches          41 of 55 recorded complete. All 14 remaining comparisons are eligible.
First paper experiments       Paper 2 closed at the preview. C01 and C04 passed private checks.
Paper 3                       S01, MoleculeACE and all other experiments wait for the Cliff settings review.
Initial sweeps                Crop matched the earlier ARC predictions. Zero live fits. Initial selection held.
Next on ARC                   Keep queued jobs. Use --next open-paper2 once. Check with --next paper2-status.

**You only need [the main ledger chat](codex://threads/01a27ea6-ed61-7941-8e52-e7602e6f134d) and [the ARC progress chat](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed).** The main chat owns this list, checks how the work fits together and raises one scientific choice at a time. ARC progress covers the running jobs and saved results. The other [reviews](PAPERS_LEDGER_REVIEW/chats.md) are available as evidence. No need to reopen them or relay messages. Reports are dated. The list does not update itself.

**On the Mac** run `python3 -B /Users/apunt/repos/KIRBy/tests/experiments/papers/master_list.py`. The summary shows the date of the ARC reading. Use `--next` for the [ARC command that prints each next step](PAPERS_ARC_NEXT.md#run-without-the-chat) or `--next status` for [current coverage](PAPERS_ARC_NEXT.md#check-the-queue-after-submission). Use `--folds` for the 195 original folds, `--folds failed` for original failures or `--folds pretraining` for the 55 pretraining comparisons. Use `--next sessions` for a dated ARC copy of the list. Use `--next worker` for the same ARC command as `--next`, or `--next scores` for [Pruned scores and timings](PAPERS_ARC_NEXT.md#verify-pruned-scores-and-times). The list only prints commands. Add `--topic queue` for the dated counts, `--topic remaining` for unfinished work or `--topic folds` for all 195 folds. Use `--topic budgets` for the [5,000-feature review](PAPERS_LEDGER_REVIEW/budgets.md). Use `--budget-times adme_rlm` to see scores and seconds for one task. Use `--budget-times` alone for all 39. Use `--budget-winners` for the October folds and `--budget-winners abagym_EGFR` for the exact settings. Use `--topic distances` for the private C04 and S01 scores. Use `--choices` for the [index of decisions](PAPERS_LEDGER_QUESTIONS.md#what-still-needs-a-decision). Use `--choices c21` for one question, `--task qm9` for one task or `--result c21` for the planned experiment. [All Terminal options](PAPERS_LEDGER_REVIEW/results.md#checks-on-the-list).

The [queue check](#are-enough-jobs-waiting) separates the work a job can start today from the rest of the ledger. Count waiting jobs again after a submission or a change in eligible work. Paper 2 and Paper 3 still need checks and decisions before they can run through to the results. New dataset intake can follow separately.

[Current searches](#where-are-all-195-folds) · [What needs doing](#where-to-resume) · [Decisions](#choices-still-needed) · [Result checklist](PAPERS_LEDGER_REVIEW/results.md) · [New datasets](#new-datasets) · [ARC](PAPERS_ARC_NEXT.md) · [What remains before monitoring](#what-has-to-be-true-before-only-monitoring-remains)

## Where to resume

**2 January · [open C01 and C04](PAPERS_ARC_NEXT.md#open-the-checked-paper-2-experiments).** The earlier ARC worker is still at `1e8bd145` in the supplied report. The command waits for active workers and preserves waiting jobs. The preview found 12 tasks ready for C01 without a DNN and 23 for C04. The live opening needs [confirmation](PAPERS_ARC_NEXT.md#check-paper-2-progress).
**31 December · keep the four Ginkgo pauses.** The [ARC check](PAPERS_LEDGER_REVIEW/antibodies.md#capped-and-uncapped-searches-on-30-december) matched the first nine Ginkgo failures with added features against the saved group splits. Four can retry automatically after resuming. Five need a reviewed retry. No retry was released. The 16 failed original antibody searches require a separate review.

**[Continue from ARC without the chat](PAPERS_ARC_NEXT.md#run-without-the-chat).** ARC added 155 capped and 155 uncapped Pruned searches across 31 tasks. Keep all 195 originals. The 19:57 UTC report on 2 January matched all 319 ready calculations. Use the [Paper 2 preview](PAPERS_ARC_NEXT.md#preview-paper-2-on-arc) for current eligibility. Existing jobs read the plan again between calculations. On ARC login the reader checks whether waiting jobs cover ready work. When jobs are missing it previews the extra request. Only the printed command ending in `--preview-id` and its code submits jobs. Recheck after a release, a failed submission or a change in the waiting jobs.

**ARC login**

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show d6e526436811:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L"
```

**[The three ARC checks passed](PAPERS_ARC_NEXT.md#check-crop-c01-and-pruned-scores-together).** Crop scored 1,046 correct out of 1,439 again. C01 verified ten CDR L3 views on five folds. The score check verified all 78 finished Pruned searches. Neither these checks nor the [first Crop preview](PAPERS_LEDGER_REVIEW/crop.md#adding-the-first-checked-crop-request) opened work. The earlier worker cannot read a ledger containing Crop. When it finishes, use `--next crop` for the verified request.

**[Use free ARC sessions](PAPERS_ARC_NEXT.md#concurrent-interactive-work).** Run `python3 -B /Users/apunt/repos/KIRBy/tests/experiments/papers/master_list.py --next live` on the Mac for the two commands. Each interactive allocation runs the same general worker as the batch jobs. It can take further eligible calculations until time runs out. The private Crop and C01 checks passed. Keep the general workers running.

**29 December · [5,000 features](PAPERS_LEDGER_REVIEW/budgets.md).** A request above 2,000 won on 13 of 61 October folds across models. The two fixed budgets beat the best smaller option on eight folds. All larger budgets together won five more on LogD and hERG blocking. Choose C33 per dataset before the searches. The proposed worker compares C33 with Pruned on the same training fold before prediction. The live ARC worker is unchanged. [Preview the 39 tasks](PAPERS_ARC_NEXT.md#preview-c33-before-prediction) with `--next c33`. No exact 5,000 request was measured.

**Paper 3 is on hold.** [Cliff settings](codex://threads/01a284de-7051-7123-b6fc-e92c4ce7bcea) is reviewing similarity and distance coefficients throughout the calculations. Preserve all saved checks. [New datasets](#new-datasets) can proceed to initial sweeps for reviewed S tasks only. T waits for the defaults.

**The [saved results check](PAPERS_ARC_NEXT.md#check-added-features-on-herg-ki) passed.** Both [hERG Ki fits](PAPERS_LEDGER_REVIEW/searches.md#added-features-on-herg-ki) matched the original fold. Capped kept the ten original features. Uncapped added ten. [MoleculeACE](PAPERS_LEDGER_REVIEW/paper3.md#resuming-the-independent-moleculeace-comparison) passed on all 30 targets. The five training folds gave Matthews correlations from 0.934817 to 0.940739 against the supplied flags. These were private checks.

**[Keep the running jobs and all waiting jobs](#are-enough-jobs-waiting).** The [ARC preview](PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) includes the [four-hour session changes](PAPERS_LEDGER_REVIEW/results.md#what-is-in-the-proposed-worker). The [new worker](https://github.com/adpunt/KIRBy/commit/c9547b2583a91ce9dcc743997d6ec72b9fd46394) supports a separate C01 check and verifies missing memory limits for interactive ARC jobs. The [Mac checks](PAPERS_LEDGER_REVIEW/antibodies.md#capped-and-uncapped-searches-on-30-december) preserved the live checkout. The private ARC check preserved nine local files, including the queue order. The 31 December report had ten active calculations. Replacing files during an earlier search cost hERG Ki a retry. Leave the checkout unchanged while a job is using it.

**[The 16 original antibody failures have an explanation](PAPERS_LEDGER_REVIEW/antibodies.md#checking-ang2-separately).** The check found constant predictions and alternatives with finite Spearman scores on Ang2 fold 4 and on all 15 earlier folds. No retry is open. After installation, match each report to its latest attempt before release. Verify all 16 searches after the retries.

**[C04 and S01](PAPERS_LEDGER_REVIEW/results.md#herg-ki-distances-on-arc) ran on hERG Ki.** The private experiments and all five original Pruned searches agreed on the ARC inputs. The Mac had different folds and [different representation records](PAPERS_LEDGER_REVIEW/paper3.md#which-distance-results-can-be-compared). Changing the order of equal-sized scaffolds on the Mac [reproduced 23 of the 30 printed ARC means](PAPERS_LEDGER_REVIEW/results.md#how-much-did-the-order-of-the-scaffolds-change). The [new Mac check](PAPERS_LEDGER_REVIEW/results.md#which-calculation-checks-the-folds-first) stops different folds before fitting, whichever calculation starts first. Compare the exact ARC records. Keep both sets of results. No repeat needed.

**[Restart check on the Mac](PAPERS_LEDGER_REVIEW/results.md#can-the-independent-experiments-start-before-the-new-pruned-searches).** C04 ran on 26 tasks and S01 on 30 with artificial data. All 56 results passed on restart. On the real hERG Ki fold 0 a changed partial score made the revised S01 repeat just Avalon. All 30 correlations then matched the original Mac result. This later change still needs checking on ARC.

**[MoleculeACE on the Mac](PAPERS_LEDGER_REVIEW/paper3.md#which-molecules-were-in-each-training-fold).** The report can now use the exact training molecules saved with each score. An interrupted test kept 57 completed folds and finished the remaining 93. The earlier ARC example stays separate. This change and the S01 restart change are outside the two earlier worker proposals.

**[First experiments](PAPERS_ARC_NEXT.md#run-without-the-chat)** · The C04 check compares the saved distance for each method with the installed worker. The review leaves all experiments closed until explicitly selected. [C01 can be checked separately](PAPERS_LEDGER_REVIEW/paper2.md#which-c01-tasks-can-start-before-the-dnn-choice) on tasks without a DNN. Keep S01 and MoleculeACE private while Paper 3 is on hold.

[Two simultaneous sessions](PAPERS_LEDGER_REVIEW/results.md#what-did-two-sessions-finish) took different work on a test copy. The [interactive production command](tests/slurm_scripts/runbook/PAPERS.md#one-open-distance-calculation-per-interactive-session) needs the updated worker.

**[What changes](PAPERS_LEDGER_REVIEW/antibodies.md#what-the-latest-arc-check-found).** Record a failed hybrid and keep testing the others when every selected view gives constant predictions. No score is assigned. All models and feature budgets stay in the search. On artificial data the [Mac check](PAPERS_LEDGER_REVIEW/antibodies.md#checking-the-changes-together) verified both prediction models at every budget even when the GP failed to divide the budget in all 480 configurations that asked it to.

**[Installation rehearsal](PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes).** A simulated job starting during the check stopped the installation. With only waiting jobs, the Mac test preserved all nine files on two successive installations. The private ARC check covered the earlier copy. Installation and verification of the revised worker remain outstanding.

**Protect the saved work.** The 29 December worker check used `1e8bd145`. All five CDR flexibility H3 folds are recorded complete. Leave the existing results and jobs in place. No repeat installation, H3 recovery or resubmission of the QM9 and hERG rebuild requests.

| Work that can progress together | What needs doing next | How to tell it worked |
|---|---|---|
| ARC and restarts | Reconcile claims with Slurm. Check order and values at the first QM9 and hERG blocking fits. Check that FLAb retries reuse the 4,746 verified ProstT5 predictions. | Correct sample order and features, previous attempts intact, saved work actually reused and results verified. |
| [Antibody failures](PAPERS_LEDGER_REVIEW/antibodies.md) | Check the installation and all 16 reports against their attempts. Ang2 has a separate report. | Verify each original fold after the whole search finishes. |
| [Hybrid searches](#four-ways-of-finding-a-hybrid) | The Mac now checks for all three choices before opening either paper. Verify the ARC plan and both sets of noise folds. Full and Fast are comparisons. ARC verified ten uncapped additions. Check the first capped replacement on ARC. The Mac check verified five replacements. | Each paper reads the intended blueprint. Matched scores, budgets and times answer each comparison without unnecessary reruns. |
| [Paper 2](#paper-2) | Verify which work can start alone. Check the five-model training change before use. Resolve the missing comparisons and check what each experiment saves. | The first prediction comparison reads C01 and C02 on matching folds. Each remaining result passes its own checks. |
| [Paper 3](#paper-3-similarity-and-noise) | Hold production for the coefficient review. Check similarity, noise, the [six activity cliff criteria](#activity-cliffs) and 40 local additions. | Verify any affected calculations and keep the review of the first 124 before the remaining 800. |
| [Pretraining](#pretraining) | Check the nine interrupted comparisons, QM9, molecule lists, input features and recovery after interruption. | Every training result has the correct training molecules, features and matched comparison from scratch. |
| [New datasets](#new-datasets) and [sequence models](#sequence-models-and-importance-methods) | Keep the research, code and checks. Review each new task when its inputs are ready. | Only individually reviewed tasks enter the ledger. Recheck every affected comparison when they join. |

## ARC progress

Snapshot from the [ARC reports](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) for `run_2026_12_18_72fe9ec7`. The 26 December 11:24 UTC report verified all 46 completed original searches and found no completed experiments in either paper. The ledger changed during verification. A checkout version cannot establish what a running job loaded or which settings are active.

### Are enough jobs waiting?

**2 January 2027 · 19:57:24 UTC.** Keep the current jobs.

377 waiting jobs covered 319 ready calculations, leaving 58 spare. No active workers. Six claims still said running after Slurm confirmed failure.

Use `--next status` for queue totals and `--next paper2-status` for Paper 2.

### What did the earlier ARC reports show?

**2 January 2027 · 19:57:24 UTC.** The 319 ready calculations included 239 first attempts, 70 timeout retries and 10 failure retries. Six [failed allocations](PAPERS_LEDGER_REVIEW/searches.md#claims-after-the-arc-outage) were excluded. The earlier Paper 2 preview counted 12 C01 and 23 C04 calculations before time and memory checks. The live settings need checking after opening.

**2 January 2027 · 19:00:06 UTC.** ARC reported 239 first attempts, 70 timeout retries and 11 failure retries ready. No claim was unconfirmed. All 83 recorded Pruned searches passed the [individual score checks](#later-pruned-scores) by 19:08:41 UTC. Of 39 builds, 36 were complete. Of 55 pretraining comparisons, 41 were complete.

At the 1 January check, 377 jobs covered 322 ready calculations, leaving 55 spare. The counts changed during the report.
**1 January 2027 · exact time omitted.** ARC recorded 160 of 4,186 calculations complete and 4,026 remaining. Eleven were active and 322 ready. The 322 comprised 306 Pruned searches, 14 pretraining searches and two builds. No Paper 2 calculation appeared in ready work. The summary did not name the active calculations. Of the 322 ready calculations, 288 had no matching times. The report changed during the check.

Of the 3,693 calculations unable to start, 3,587 were closed, 45 lacked views, 31 had other requirements, 29 were failed and one claim needed checking.

**31 December, 20:33 UTC.** The 377 waiting jobs covered all 331 ready calculations, leaving 46 spare. Twelve workers were active. Of the ready calculations, 300 had no matching times.

**Which five calculations finished?** The previous breakdown had 36 builds, 78 Pruned searches and 41 pretraining comparisons, totalling 155. The 2 January check identified four original Pruned searches and one capped search. The [Paper 2 check](PAPERS_LEDGER_REVIEW/paper2.md#which-tasks-have-enough-pruned-results-for-paper-2) accounts for all 3,587 closed calculations.

The 45 searches waiting for views require at least three unfinished builds because each build supplies at most 15 Pruned searches. The 14 ready pretraining comparisons account for all 55 alongside the 41 completed. Subtracting 36 builds and 41 comparisons from 160 leaves 83 Pruned searches. The later report identified Caco-2 folds 3 and 4, Buchwald–Hartwig fold 2, FLAb Adams binding fold 2 and hERG Ki capped fold 0.

**31 December · check begun at 20:33:42 UTC.** The 57 confirmed retries after time limits are already included. The shorter queue check reported four active calculations needing attention, three at risk of reaching the time limit. The separate progress report found five at risk as the estimates changed. The earlier warnings about job status on the six medium workers cleared. ADME HLM capped fold 0 had reached 668 of 3,360 pruning configurations with 23 h 31 min left.

**Earlier report received 31 December at 20:25 UTC.** The exact time of that reading was unavailable. The 377 waiting jobs covered 338 ready calculations. Of those, 306 lacked matching times.

The 321 ready Pruned searches comprised 86 original, 116 capped and 119 uncapped. Fourteen pretraining searches and three FLAb builds brought the total to 338. The same total includes 275 first attempts, 58 timeout retries and five retries after failure. Each FLAb build can make 15 searches eligible, a net increase of 14 calculations. Check the counts again as builds finish.

Six active searches had recent log progress. The earlier worker can report stale updates after a long score check. On ADME HLM capped fold 0, the recent pace suggested another 120 hours 39 minutes for pruning, against 24 hours 32 minutes left. The [restart check](PAPERS_ARC_NEXT.md#concurrent-interactive-work) used synthetic samples. The number of HLM scores saved on ARC still needs checking.

**31 December, 00:52:10 UTC · no extra submission needed.** Slurm showed 10 active jobs and 378 waiting jobs, 377 medium and one long. All 336 ready calculations had a match by memory and wall time. ARC lacked matching times for 305 calculations. The 42 spare jobs by count cannot guarantee all searches will finish.

Of 336 ready calculations, 281 were first attempts, 54 followed timeouts and one followed a failure. Those 54 timeouts also explain why 64 ledger entries still said running. Interactive job `14441923` independently showed the same coverage.

**30 December, 16:14:53 UTC · after submission.** The 383 waiting jobs covered all 343 ready calculations. ARC identified 293 first attempts, 49 timeout retries and one retry after failure. The report changed during verification. The 248-job shortage below predates submission.

**30 December, 01:28:08 UTC · after opening the additional Pruned searches.** The [ARC reader](PAPERS_ARC_NEXT.md#run-without-the-chat) and progress check agreed. 135 waiting jobs covered 135 of 383 ready calculations by requested time. The preview called for **248 more 48-hour jobs** with eight CPUs and 64G each. The existing 72-hour job covers the longer request. There were no matching times for 366 calculations. Confirm submissions from the returned job numbers and a fresh queue reading.

The 383 ready calculations included 366 Pruned searches, 14 pretraining comparisons and 3 builds. The same total comprises 343 first attempts and 40 retries after time limits. Of the 505 Pruned searches, ARC recorded 65 complete, 41 running, 16 failed and 383 pending. Slurm confirmed 13 active jobs overall. That distinction matters because the ledger retains claims after a time limit. The number pending and the total ready happen to be the same. Neither paper nor any initial model sweep was open.

Three original searches finished on 29 December after the [individual fold list](#where-are-all-195-folds). They were Mpro fold 2 at 21:19:24 UTC, Doyle plates fold 1 at 22:15:12 and H3K27me3 fold 0 at 22:46:38. The last individual score report verified 62 original folds. The total of 142 completed calculations also includes 36 builds and 41 pretraining comparisons.

**30 December · before opening the additional searches.** The 103 ready calculations included 86 Pruned searches, 14 pretraining comparisons and three view builds. They covered 63 first attempts and 40 confirmed timeouts. Of 53 marked running, 13 were active and the other 40 were the same timeout retries. The 135 waiting jobs comprised 134 medium and one long. Slurm gave no start estimates. There were no matching times for 86 ready calculations.

**One hour later.** No new completion or change in queue counts. ARC reported a risk of running out of time for `14433610`, `14433609`, `14433607` and `14433611`. The first and last were also slow, along with `14428433`. The report showed no new failure. The [terminal reader](PAPERS_ARC_NEXT.md#run-without-the-chat) now prints current progress for affected jobs.

**Pruned preview.** The preview found all 310 additions on 31 tasks. The later report above confirms that ARC added them.

The saved plan counted 142 complete and 3,734 outstanding. Of the outstanding calculations, 13 were active, 103 ready, 3,587 closed, 16 failed and 15 waiting for views. The 142 include three completions beyond the last separate report. The queue summary gave no names or scores for the three. The dated fold list retains the 62 verified results. The private examples remain separate.

**29 December · 18:52:57 UTC.** Seven medium and seven interactive jobs were active. The 135 waiting jobs covered 105 ready calculations by requested time. These were 88 original Pruned searches, three FLAb builds and 14 pretraining searches. The 36 retries after time limits are already included. Keep the 30 spare jobs. All 16 failed searches, including Ang2, matched the private checks. None were released.

**QM9 dipole.** At 15:56:26 job `14432122` was still running. Slurm listed the fold 2 worker but the fold 1 worker had exited after a `KeyboardInterrupt` during import. Fourteen claims across thirteen allocations therefore represented thirteen ongoing searches. All six earlier interactive allocations reached their time limits. Fold 1 had already stopped. The new worker started fold 1 on `14433131`. hERG IC50 fold 1 reused 300 pruning scores. FLAb Adams binding fold 0 reused 100. Its 12 views for 5,000 samples passed the build record and header checks.

**Before the additional Pruned searches.** Each estimate starts with 103 ready calculations and 135 waiting jobs. The number of eligible additions needs a fresh check after the ledger changes. C04 is a Paper 2 comparison. S01 and MoleculeACE wait for the Paper 3 coefficient review.

| Work available | Calculations ready | Beyond waiting jobs |
|---|---:|---:|
| Current work | 103 | 0 |
| Current work and 16 retries | 119 | 0 |
| Current work and C04 | 126 | 0 |
| Current work, 16 retries and C04 | 142 | 7 |
| Also including the 28 held Paper 3 calculations | 170 | 35 |

The [private report](PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) on 29 December found 23 C04, 27 S01 and one MoleculeACE calculation. The estimates above use those counts with the later queue. Only the 103 ready were checked against the later waiting jobs. A job can complete more than one calculation. Use `--next status` for fresh coverage.

**Earlier readings.** At 14:11:20 UTC, 135 waiting covered 103 ready. At 05:51 UTC the check found 131 with 16 retries and 181 with all three experiments. Matching times were missing for 167 of the 181. Those estimates predate the Paper 3 hold.

[Mac check with the seven searches still running](PAPERS_LEDGER_REVIEW/results.md#can-the-first-experiments-start-while-searches-are-running) · In the test copy the first 135 jobs took 43 of the 50 early experiments alongside searches and builds. This tests which calculations a worker can take. It does not predict their start times.

### Earlier queue examples and timing

The 16 accepted jobs were general jobs. There is no guarantee which calculation an individual job will take or that a calculation will finish on its next attempt.

- **Longer job.** Slurm confirmed `14428598` waiting for 72 hours of wall time. D2 pretraining search fold 4 needs more than 205,391 seconds including setup under the current rule. The [worker change](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan) gave D2 priority in three local checks. ARC still uses the earlier assignment order, so this job could take a shorter calculation.
- **Advance jobs.** Slurm accepted `14428599` through `14428613` for 48 hours each. Each job can take other work or finish without a calculation. Once all 15 retries can start, use `--ahead 0` so they count once.
- **Timing before submission.** Of the 125 ready calculations, 113 lacked matching times. The three remaining first attempts on Mpro have only a retry time for comparison. At submission, ARC estimated 5 January 2027 at 12:03:29 for 48 hours and 4 February at 23:35:38 for 72 hours. Both estimates can change.

**What changed from 01:55 to 16:28 UTC before submission?** The 109 original searches and four FLAb builds were already eligible. The change to the queue order let all 14 remaining pretraining comparisons start too. Of the 48 [timeouts](PAPERS_LEDGER_REVIEW/timeouts_28_dec.tsv), 47 still awaited a retry. Together with 78 first attempts this gives 125 ready. Two searches had started. The earlier report counted only 39 eligible retries.

**What could open next?** In a simulation using the counts before submission, the [Mac check](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan) matched all 140 waiting jobs to distinct calculations if all 15 reviewed retries opened. With the same counts, opening C04 and S01 could add 49 calculations. Adding C01 as well brings the increase to 84. Opening capped and uncapped Pruned searches could add another 270 immediately. Each estimate needs a live check before requesting jobs.

**How much remains in the saved plan?** At 15:56 UTC on 29 December, 36 builds, 62 original searches and 41 pretraining comparisons were recorded complete. Of the **3,737 remaining**, 3,587 were in closed steps, 15 needed FLAb views, 16 had failed, 13 were running, one worker had stopped during import and 105 could start. Another 750 [reference entries](#which-results-are-missing) are absent. Some depend on decisions.

**[Sharing work across FLAb builds](PAPERS_LEDGER_REVIEW/inputs.md#how-much-flab-work-overlaps)** · Four builds request 13,317 predictions for 7,020 distinct sequences. The Mac check now covers simultaneous requests and a worker stopping midway. On ARC, 4,746 saved predictions passed. Of the 2,274 still missing, 2,260 are needed by both Koenig tasks. Reuse across nodes still needs checking.

**Recheck when each FLAb build finishes.** Each one makes five original searches possible, or 15 with both extra Pruned searches open. Subtract the finished build itself. [With everything else fixed](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan), that gives four or 14 more ready calculations per build.

**How far could the 119 jobs at 04:27 UTC go?** If they each still have 48 hours, their limits add up to 5,712 job-hours before setup and checks. Covering 3,750 calculations with those jobs alone would require an average of about 91 minutes per calculation or less, even if work were always available. The real average is unknown. Workers can finish and leave while later experiments are still closed.

**Which hours can we trust?** The hERG Ki fold 3 retry took 215.7 seconds after reusing all 4,868 scores. The first attempt took 29,971.2 seconds. The Mac [hours report](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan) excludes retry times from estimates for new work. The matching report warns if a retry is the only timing the worker has. The worker rules and ARC remain unchanged.

**Local example with 119 waiting jobs.** I tested the changed queue order against 3,876 artificial ledger entries. I assumed all 14 unfinished pretraining comparisons could start, no running jobs and no measured times. Each alternative below uses the same 119 jobs once. The estimates are separate.

| Work available in the example | Calculations ready | Beyond waiting jobs |
|---|---:|---:|
| Existing searches and builds | 127 | 8 |
| Also release the 15 reviewed retries | 142 | 23 |
| C04 and S01 without releasing the 15 retries | 176 | 57 |
| Retries, C04 and S01 | 191 | 72 |
| Retries, C01, C04 and S01 | 226 | 107 |
| Retries and capped and uncapped Pruned searches | 412 | 293 |
| Retries, both additional searches, C04 and S01 | 461 | 342 |
| Retries, both additional searches, C01, C04 and S01 | 496 | 377 |

**[Before reusing C01, C04 or S01](PAPERS_LEDGER_REVIEW/paper2.md#can-a-restart-detect-changed-views).** The Mac now checks whether feature values or fold assignments changed even when the number of features stayed the same. The [hERG Ki check](PAPERS_LEDGER_REVIEW/paper3.md#which-s01-results-can-a-retry-keep) matched all ten views and five folds across the two papers and the main search. The [ledger check](PAPERS_LEDGER_REVIEW/results.md#checking-saved-results-when-a-pruned-fold-finishes-later) caught all 26 changed copies of S01, including changes to labels and groups. Check the first production files on ARC.

**C04 and S01 can start separately.** The DNN training choice affects 26 C01 tasks. Paper 3 remains on hold. The [Mac command](PAPERS_LEDGER_REVIEW/results.md#what-can-the-command-open) checks the experiments you name before changing either paper. The earlier script on ARC could open all three before a check failed. Avoid its `--apply` option.

The [proposed worker and the Mac code](PAPERS_LEDGER_REVIEW/results.md#can-the-independent-experiments-start-before-the-new-pruned-searches) both ran these two experiments on 64 artificial samples with all five searches pending. Each read the other’s files. Only the timestamps differed. Both private checks passed on ARC. The proposed worker read the two private ARC results and checked their inputs against all five Pruned folds. The [six local checks](PAPERS_LEDGER_REVIEW/results.md#can-c04-and-s01-proceed-while-the-main-searches-are-changing) gave the same final list whether we opened these two experiments first, added the Pruned searches first or extended the list first. In the local example 23 C04 and 26 S01 calculations had their inputs. The 35 possible C01 calculations still need the training decision. The examples with C04 and S01 used the worker’s assignment checks for every proposed calculation. The four FLAb builds held 40 of the 310 additional searches. No MoleculeACE files were assumed available. The [check](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan) used artificial results and file checks. It cannot tell us the actual number of jobs to submit.

### Later Pruned scores

ARC · report received 2027-01-02 19:08:41 UTC

Each line gives one finished attempt after the 29 December fold table. Times cover the last attempt only. Each model has its best inner validation score and requested feature count. Lower RMSE, higher MCC, higher AUROC or higher Spearman wins. The ARC `events.jsonl` record confirms the finish time for Caco-2 fold 2. A pending score cannot enter a comparison. Failed attempts appear separately below.

| Task | Fold | Method | Finished UTC | Seconds | Metric | Score at requested features |
|---|---:|---|---|---:|---|---|
| chembl_qsar_mpro | 2 | Original | 2026-12-29 21:19:24 | 53753.2 | rmse | dnn 0.65965071 at 1000, lightgbm 0.64289304 at 1000, rf 0.65597783 at 250 |
| bh_doyle_plates | 1 | Original | 2026-12-29 22:15:12 | 52218.2 | rmse | lightgbm 16.645043 at 100, rf 15.997781 at 250 |
| nt_H3K27me3 | 0 | Original | 2026-12-29 22:46:38 | 27913.2 | mcc | dnn 0.54356112 at 500, lightgbm 0.53690455 at 1000 |
| nt_H3K9me3 | 0 | Original | 2026-12-30 02:55:16 | 40792.2 | mcc | dnn 0.29660515 at 500, lightgbm 0.29367538 at 1000 |
| buchwald_hartwig | 1 | Original | 2026-12-30 05:37:27 | 92303 | rmse | lightgbm 15.502253 at 100, rf 15.508835 at 100 |
| chembl_qsar_fxa | 1 | Original | 2026-12-30 07:04:56 | 82254.3 | rmse | dnn 0.92462090 at 1000, lightgbm 0.92583710 at 2000, svm 0.91014938 at 2000 |
| adme_hlm | 4 | Original | 2026-12-30 08:10:37 | 69110.1 | rmse | dnn 0.44337833 at 2000, svm 0.43954140 at 500 |
| bh_doyle_plates | 2 | Original | 2026-12-30 10:26:17 | 43859 | rmse | lightgbm 15.231732 at 250, rf 15.332104 at 500 |
| chembl_qsar_mpro | 3 | Original | 2026-12-30 11:08:21 | 49734.8 | rmse | dnn 0.66940584 at 2000, lightgbm 0.63848622 at 2000, rf 0.66205795 at 100 |
| ddg_combined | 0 | Uncapped | 2026-12-30 17:36:52 | 9937.7 | spearman | dnn 0.29446723 at 1000, svm 0.45456611 at 500 |
| caco2 | 0 | Original | 2026-12-30 22:01:41 | 3197.7 | rmse | dnn 0.28857781 at 2000, svm 0.29466878 at 1000 |
| caco2 | 1 | Original | 2026-12-30 22:49:02 | 2838.7 | rmse | dnn 0.27907284 at 2000, svm 0.28984808 at 1000 |
| ddg_combined | 0 | Capped | 2026-12-30 23:11:27 | 12344.7 | spearman | dnn 0.39020954 at 25, svm 0.45159044 at 500 |
| flab_binding_adams | 0 | Original | 2026-12-31 08:07:38 | 34128.1 | auc | lightgbm 0.92447807 at 1000, xgboost 0.92504697 at 500 |
| caco2 | 2 | Original | 2026-12-31 10:35:01 | 42355.5 | rmse | dnn 0.28074213 at 2000, svm 0.28717723 at 250 |
| flab_binding_adams | 1 | Original | 2026-12-31 20:21:48 | 44045.2 | auc | lightgbm 0.92487585 at 2000, xgboost 0.92430961 at 2000 |
| caco2 | 3 | Original | 2026-12-31 22:10:53 | 41749.9 | rmse | dnn 0.27271750 at 2000, svm 0.28030449 at 500 |
| buchwald_hartwig | 2 | Original | 2026-12-31 23:36:11 | 70637 | rmse | lightgbm 14.75893869 at 1000, rf 14.34774404 at 100 |
| herg_ki | 0 | Capped | 2027-01-01 02:07:51 | 109331.2 | rmse | dnn 0.56238741 at 2000, svm 0.56523691 at 2000 |
| caco2 | 4 | Original | 2027-01-01 09:37:04 | 41166.8 | rmse | dnn 0.28148073 at 1000, svm 0.29147053 at 1000 |
| flab_binding_adams | 2 | Original | 2027-01-01 10:24:37 | 50566 | auc | lightgbm 0.93004194 at 500, xgboost 0.92920225 at 1000 |

Other original searches with individual ARC reports since the earlier table follow. This is a partial list.

| Task | Fold | Latest observation |
|---|---:|---|
| nt_H3K27me3 | 1 | failed |

### Saved results on ARC

**29 December, 15:55–15:56 UTC.** [Budget outcomes](PAPERS_LEDGER_REVIEW/budget_outcomes.tsv) include the previous 60 verified folds plus RLM fold 3 and MDR1 fold 4. On RLM, 2,000 won by 0.00121919 RMSE over the best smaller budget. That accounts for the increase from 17 to 18 outright wins. MDR1 fold 4 therefore accounts for the increase from 42 to 43 smaller wins. The 18:46 UTC report confirmed the individual scores. RLM fold 3 gave SVM 0.49664786 RMSE at 2,000 and DNN 0.50673858 at 1,000. MDR1 fold 4 gave SVM 0.43391400 at 500 and DNN 0.43524823 at 2,000. See [the task averages and timings](PAPERS_LEDGER_REVIEW/budgets.md).

**Worker check `saved_check_M3LownU3`.** All nine local edits were preserved. The private input checks refused nine deliberate changes. Of 55 pretraining comparisons, 36 had matching original and pretraining input records, one had only the original, 14 only the pretraining records and four neither. None of the comparable inputs differed. The capped hERG Ki SVM used five added features on one inner fold and none on the others, then kept no additions on all training molecules. Uncapped used 5, 20, 10, 40 and 40, then kept ten. No settings, retries or jobs changed.

**29 December, 15:38:32 UTC.** ADME HLM fold 3 passed verification. The DNN improved from 0.42993625 inner RMSE at 1,000 features to 0.42978804 at 2,000. The SVM went from 0.42981307 to 0.43180535. The whole successful attempt took 68,254.7 seconds. This verifies all 60 original folds recorded complete at 14:11. The other counts still describe the 14:11 reading.

**29 December, 14:11:20 UTC.** Factor Xa fold 1 reused 3,925 of 4,736 general scores and 4,768 pruning scores. That fold's separate pretraining comparison is eligible to retry.

Two interactive jobs risk reaching the time limit, QM9 polarizability `14432130` and D2 `14432131`. hERG IC50 and the Adams binding build used CPU time without recent output. Check the [two QM9 dipole claims](#are-enough-jobs-waiting) separately. No retry was released.

**29 December, 12:11:52 UTC.** All four new original Pruned results passed the [ARC checks](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed). That brings the verified count to 59. These are inner validation RMSE values with the requested budgets. Lower is better. Full comparisons are pending.

- **Mpro fold 1.** LightGBM 0.61026302 at 1,000 features, random forest 0.61579481 at 100 and DNN 0.64060900 at 2,000. Two of five folds verified.
- **Doyle plates fold 0.** LightGBM 14.75976731 at 100 features and random forest 15.10589073 at 500. One of five folds verified.
- **Factor Xa fold 0.** SVM 0.91144973, DNN 0.92274024 and LightGBM 0.92372107, all at 2,000 features. One of five folds verified.
- **ADME MDR1 fold 3.** SVM 0.44314814 and DNN 0.44369087, both at 2,000 features. Four of five folds verified.

**29 December, 12:03:09 UTC.** Four more original folds were recorded complete. Mpro fold 1 finished at 06:23 in 53,119 seconds. Doyle plates fold 0 finished at 07:44 in 52,192.7 seconds. Factor Xa fold 0 finished on attempt 4 at 08:14 in 59,490.7 seconds. ADME MDR1 fold 3 finished at 09:43 in 20,400.7 seconds. Each duration covers the latest attempt. The 12:11 check verified all four.

Factor Xa original fold 1 reached 4,338 of 4,736 configurations on `14428432`. The separate pretraining comparison on fold 1 is still eligible after `14323472` timed out. Buchwald–Hartwig fold 1 reached 2,044 of 2,496. It was the only slow job. There was no active work on QM9, hERG or FLAb.

**29 December, 05:37:46 UTC.** All seven jobs advanced. Factor Xa outer fold 0 reached 2,279 of 2,520 settings in the similarity search. The report flagged a slow search on this fold and gave no warning about reaching the time limit. The 115 ready calculations include 40 retries after time limits. None of the four FLAb builds had started again.

**29 December, 04:42:49 UTC.** ARC verified both new original Pruned folds. The scores below are inner RMSE. Lower is better. The Full comparisons are still pending.

**Buchwald–Hartwig fold 0.** Random forest 12.02450943 at 100 features and LightGBM 12.29144028 at 2,000. One of five folds verified. The attempt finished at 03:59:01 UTC in 38,641.6 seconds. Fold 1 was running at 04:15 UTC.

**ADME MDR1 fold 2.** SVM 0.44135891 at 1,000 features and DNN 0.44763348 at 2,000. Three of five folds verified. The attempt finished at 04:03:50 UTC in 14,714.2 seconds. Fold 3 was running at 04:15 UTC.

**29 December, 04:15:36 UTC.** Seven jobs ran without warnings. The 135 waiting jobs covered 115 ready calculations, including 40 retries after time limits. No QM9, hERG or FLAb work was running. Factor Xa original fold 0 reached 2,135 of 2,520 similarity configurations. Its pretraining comparison on fold 1 still awaits a retry.

**Private MoleculeACE result.** In job `14430600`, `interactive_papers_tINK2OnL/report.log` showed 11 of 30 targets saved. The continuation in `interactive_papers_t0CtjGiL/report.log` finished in 475.0 seconds and verified all 30 targets on five training folds each. Keep `check_early_moleculeace_146f779549db216b`. The output did not report individual Matthews correlations. No production results or jobs changed.

**29 December · `worker_check_MJ5v4XBw`.** The private worker checked 177 files before copying the nine local changes. All four checks finished. All 53 recorded original Pruned folds and 41 pretraining comparisons passed. The 35 completed builds passed the file and header checks. All 16 jobs requested on 28 December were still waiting at 03:53:33 UTC. They count within the 135 waiting jobs.

On 29 December the saved plan had 3,876 of 4,626 names and none outside the reference. The 30 December check confirmed the 310 additional searches. Repeat the comparison for an exact count of remaining names. C03, blueprint transfer, reaction fingerprints and MODNet still have no separate entries. Only original Pruned and pretraining searches were open alongside the builds. Seven active workers prevented installation. No settings, attempts or jobs changed.

At 03:53:47 UTC the separate ARC report still showed two verified MDR1 folds and no verified Buchwald–Hartwig folds. Neither task had a failed or invalid result.

**29 December, 03:29:26 UTC.** All seven active jobs advanced. All warnings cleared. The 135 waiting jobs covered the 117 ready calculations including 41 retries after time limits. Neither Buchwald–Hartwig fold 0 nor MDR1 fold 2 had a finish event. No QM9, hERG or FLAb calculation was active.

The similarity searches reached 1,131 of 1,152 configurations on Buchwald–Hartwig fold 0 and 919 of 960 on MDR1 fold 2. Factor Xa fold 0 reached 2,081 of 2,520 with 36 hours and 11 minutes left. Mpro fold 1 reached 965 of 2,160. The separate Factor Xa pretraining comparison on fold 1 remained eligible to retry.

**29 December · private checks in ARC session `14430600`.** The [two experiments](PAPERS_LEDGER_REVIEW/results.md#herg-ki-distances-on-arc) agreed on the hERG Ki inputs and all five original folds. C04 took 535.9 seconds. S01 took 123.4 seconds. The separate worker check at `worker_check_HfbeWkl8` stopped on the new pretraining file before installation or retries.

**29 December, 02:57:30 UTC.** Seven jobs were active. The 135 waiting jobs covered 117 ready calculations, including 41 retries. No new finish or warning about reaching a time limit. Mpro fold 1 reached 416 of 2,160 similarity configurations. Factor Xa fold 0 reached 2,031 of 2,520 and MDR1 fold 2 reached 857 of 960. The separate Factor Xa pretraining fold 1 remained eligible to retry.

Job `14428436` on Doyle plates fold 0 was the only job marked slow. The log advanced from 1,493 to 1,543 of 1,872 configurations with 38 hours and 15 minutes left. Buchwald–Hartwig fold 0 reached 1,108 of 1,152. HLM fold 3 took 119 seconds per configuration at the latest reading.

**29 December, 02:25:04 UTC.** ADME MDR1 fold 1 passed verification. SVM had inner RMSE 0.44029455 at 1,000 features and the DNN had 0.44972887 at 2,000. Attempt 2 took 11,938.6 seconds and finished on 28 December at 23:58:32 UTC. MDR1 now has two verified folds. Fold 2 reached 810 of 960 configurations.

The same reading showed seven active jobs. Mpro fold 1 was the only slow calculation, at 3,800 of 4,320 pruning configurations with 37 hours and 11 minutes left. Factor Xa fold 0 reached 1,963 of 2,520 similarity configurations. The separate pretraining search on fold 1 could retry. No QM9, hERG or FLAb calculation was active. The queue covered 117 ready calculations including 41 retries after time limits. No new job requested.

**28 December, 23:10:19 UTC.** All seven jobs advanced without warnings. Factor Xa original fold 0 passed similarity pruning and reached 590 of 2,520 configurations across the five inner folds. ADME MDR1 fold 1 reached 1,380 of 1,440. The separate Factor Xa pretraining comparison on fold 1 can still retry. No new completion since ADME MDR1 fold 0. No QM9, hERG or FLAb calculation was active. The 135 waiting jobs still covered all 118 eligible calculations, including 42 confirmed retries after time limits.

**28 December, 21:34:12 UTC.** All seven jobs advanced. The warning for Doyle plates cleared. Factor Xa fold 0 reached 4,631 of 4,800 similarity pruning configurations. No more completions since MDR1 fold 0. The 118 ready calculations comprise 100 original Pruned folds, 14 pretraining searches and four FLAb builds. The 42 timeouts eligible to retry are included.

**28 December, 21:25:43 UTC.** ADME MDR1 fold 0 passed verification. Inner RMSE was 0.43584372 for the DNN and 0.43879712 for the SVM, both at 2,000 features. The third attempt took 12,271.1 seconds, ending at 20:39:30 UTC. Job `14428437` advanced to fold 1, reusing all 2,520 general scores, all 240 kNN scores and 750 of 1,440 similarity scores across inner folds. It reached 1,187 of 1,440. Factor Xa fold 0 reached 4,559 of 4,800 similarity pruning configurations. Only Doyle plates fold 0 was flagged slow, at 2,600 of 2,880. Seven jobs active, 135 waiting for 118 ready, 42 eligible timeout retries.

**28 December, 20:11:45 UTC.** Seven active jobs. The 135 waiting jobs covered 119 calculations including 43 timeout retries. Slurm confirmed MDR1 folds 1 to 4 timed out once each. Fold 0 on job `14428437` reached 1,411 of 1,440 similarity configurations on attempt 3. That attempt reused all 3,352 general scores, all 240 kNN scores and 600 similarity scores across the inner folds. The separate pruning counts reused were 3,356, 342 and 2,828. Only ADME RLM fold 3 was flagged slow, at 2,826 of 3,360 pruning configurations with 45 hours and one minute left.

**28 December, 19:54:57 UTC.** Seven active jobs, 135 waiting, 119 ready including 43 retries after time limits. ADME MDR1 showed five running in the ledger. Slurm confirmed only fold 0 running, at 1,382 of 1,440 similarity configurations. No MDR1 fold had a verified result. ADME HLM fold 3 was slow at 2,098 of 3,360 pruning configurations. Factor Xa fold 0 advanced to 3,659 of 4,800.

**28 December, 19:47:08 UTC.** Seven active jobs, 135 waiting and 119 ready. The 43 retries include all five hERG IC50 pretraining searches and the D2 comparison that needs the longer job. No wall warning. ADME RLM fold 3 reached 2,600 of 3,360 pruning configurations. Buchwald–Hartwig fold 0 reached 2,000 of 2,880. Both continued despite slow warnings. Factor Xa main fold 0 reached 3,600 of 4,800. [FLAb progress](#qm9-and-herg-blocking) still needs a check of saved files.

**ADME HLM fold 0, 28 December at 19:36:19 UTC.** The third verified fold for this task brought the total to 51. Inner RMSE was 0.43439063 for DNN at 2,000 features and 0.43627840 for SVM at 1,000 features. Lower is better. The retry reused all 3,360 general and 120 kNN scores, plus 1,400 of 1,440 similarity scores. Only 40 similarity scores were new. Earlier pruning results reused were 3,360, 342 and 2,940 respectively. The successful attempt finished at 18:01:08 and took 3,171.2 seconds, excluding the earlier timeout. One other fold was running. Full comparisons are pending.

**28 December, 19:28:20 UTC.** The 72-hour job was waiting on long. Factor Xa main fold 0 confirmed reuse of 4,792 general pruning scores in addition to the counts below. It had reached 3,400 of 4,800 similarity pruning configurations with 44 hours 12 minutes left. The report marked this job slow.

**28 December, 19:11:43 UTC.** Factor Xa main fold 0 on `14428432` had reused 4,784 general scores, 360 kNN scores and 770 similarity pruning scores. On attempt 4 it reached pruning configuration 3,200 of 4,800. The recent rate was 12.41 seconds per configuration compared with 3.19 earlier, with 44 hours 29 minutes left. The separate Factor Xa pretraining comparison on fold 1 was still eligible. Mpro main fold 1 reached pruning configuration 4,099 of 4,320. Neither progress count establishes a finished search. The log changed during the check.

**28 December, submission confirmed.** Slurm accepted all 16 requests from preview `435cfaf7880a4056`. The [job numbers and limits](#are-enough-jobs-waiting) are recorded above. No retry was released by this command.

**28 December at 16:28:10 UTC.** Both job warnings cleared. Slurm confirmed Mpro fold 1 on `14428431` and Factor Xa fold 0 on `14428432`. Mpro had reached pruning configuration 1,600 of 4,320 and Factor Xa 1,264 of 4,800. The latter was slower than before with 47 hours 12 minutes still available. The separate Factor Xa pretraining comparison on fold 1 remained eligible after job `14323472` timed out.

**28 December at 15:54:42 UTC.** All 50 original folds passed verification. Jobs `14428431` and `14428432` used `1e8bd145`. The report requested a fresh check on both jobs while the ledger changed. The original searches accounted for 107 ready calculations, the four FLAb builds and 14 pretraining comparisons for 18 more. The queue preview then returned 16 proposed jobs. No ledger steps opened.

**28 December at 15:40:39 UTC.** Job `14428431` had 47 hours 56 minutes left for Mpro fold 1 and any later work, with no warnings. The 108 ready original searches, four builds and 14 pretraining comparisons included all 48 timeout retries. The queue edit still matched `a572004b…ef8c` at `1e8bd145`. [Ang2 fold 4](PAPERS_LEDGER_REVIEW/antibodies.md#checking-ang2-separately) needs a fresh check of alternatives.

**[28 December at 15:37:13 UTC](#qm9-and-herg-blocking).** The three QM9 searches had saved 3,098 scores, hERG blocking 281. Check hERG IC50 pruning separately.

**[28 December at 15:34:23 UTC](#qm9-and-herg-blocking).** The last log entries locate the five interrupted first folds. They do not update the queue counts or confirm how many scores were saved.

**28 December at 04:27:11 UTC and follow-up received at 14:18 UTC.** Slurm confirmed all 48 claims marked running had timed out. The [48 separate attempts](PAPERS_LEDGER_REVIEW/timeouts_28_dec.tsv) include 35 original searches, nine pretraining comparisons and all four FLAb builds. The queue preview lists them twice because the submission check repeats. The only third timeout was Factor Xa original fold 0 on `14381177`. Check saved work before the next attempt. Factor Xa pretraining fold 1 is a separate timeout on `14323472`. The FLAb sequence counts still need verification.

**28 December, worker preview `worker_check_FiKJVCUD`.** The saved plan matched 3,876 of 4,626 names. No other names appeared. Only the original Pruned searches and pretraining comparisons were open, alongside the builds. Neither paper had an individually opened experiment. The preview verified 50 original folds and 41 pretraining comparisons. The final check caught the change to `plan.py`. No worker was installed.

**28 December at 04:19:46 UTC.** All five hERG Ki original folds passed verification. The [build audit](#qm9-and-herg-blocking) confirmed all three QM9 tasks and hERG blocking. Only the four FLAb builds remain incomplete. The separate queue count below is from 01:55 UTC.

**hERG Ki fold 3 retry.** Attempt 2 took 215.7 seconds. The search reused 3,248 general search scores, 180 kNN search scores and 1,440 similarity search scores. Inner RMSE matched the independent 26 December check exactly. SVM scored 0.5950398818653314 at 500 features and DNN scored 0.5962536956651749 at 2,000 features. Count the fold once. No recovery is needed.

**28 December at 01:55 UTC.** Slurm confirmed no active jobs for the run at `1e8bd145`. All 119 waiting jobs were on ARC medium, waiting for priority. Their requested times covered all 113 eligible calculations, leaving six jobs without distinct work. The ledger still showed 48 running claims. Of the 48, 39 could retry and nine needed separate checks. No extra submission was indicated at this reading.

**Mpro fold 0 result.** Attempt 3 passed verification in 44,831.7 seconds. LightGBM had the lowest inner RMSE, 0.60547487 at 500 features. Random forest scored 0.61393730 at 500 features and DNN scored 0.63345423 at 1,000 features. The time covers attempt 3 only. The scores measure inner validation.

**Builds.** The ledger recorded 35 of 39 builds complete, up from 31. hERG blocking finished in 5,950.4 seconds. The later audit identified the other three completed builds as the QM9 tasks. Job `14381211` reached its time limit on 27 December at 12:27:22 UTC during attempt 2 of FLAb Adams binding. Mpro fold 0 had already finished.

**Pretraining searches at 01:55 UTC.** The total stayed at 41 of 55 complete. Factor Xa fold 1 from job `14323472` became eligible by 04:27 UTC.

**Earlier breakdown on 27 December.** The following counts belong to the earlier [ARC report](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed). See [the current totals](#where-are-all-195-folds) for 28 December.

| 27 December at 00:17 UTC | Original folds |
|---|---:|
| Verified, including all five AbAgym EGFR folds | 48 |
| Running on ARC, Mpro fold 0 | 1 |
| Ready for a first attempt or after a time limit | 89 |
| Ready after a failure, Ang2 fold 4 and hERG Ki fold 3 | 2 |
| Waiting for inputs from QM9 (15), hERG blocking (5) and FLAb (20) | 40 |
| Failed twice with no automatic retry | 15 |
| **Total** | **195** |

**27 December at 00:17:56 UTC.** All five AbAgym EGFR folds are verified. The last one finished on 26 December at 21:33:05 UTC. Outer fold 4 took 9,633.7 seconds. Its inner Spearman scores were 0.4167469851 for SVM at 2,000 features and 0.4121607686 for DNN at 25. This brings the total to 48 original folds and seven tasks with all five folds. These are inner validation scores.

**Mpro fold 0 progress.** Attempt 3 began on 26 December at 21:33:14 UTC on job `14381211`. It reused all 4,016 saved pruning scores and all 2,750 scores saved across the inner folds. The general search advanced from 3,382 to 3,445 of 3,712 configurations between 00:17:56 and 00:46:25 UTC on 27 December. There were 267 left in that part. It reached 3,513 by 01:05:25 UTC and 3,544 by 01:11:29 UTC. That left 168 in the general search. At 01:11:29 UTC the job had 11 h 15 min left. The 28 December report confirmed the completed fold and the later timeout on a different task.

**Queue on 27 December at 01:11:29 UTC.** The 148 waiting jobs still covered 97 eligible calculations, leaving 51 jobs without distinct work. At 00:17:56 UTC these were 91 searches and six builds. Of 28 running claims, one was active and 18 were eligible to retry. At that reading nine others still needed checking. The 01:11:29 UTC report confirmed that Factor Xa pretraining fold 1 still waited after its first timeout. No further submission was indicated at that reading.

**26 December, follow-up after 19:11 UTC.** The audit at `1e8bd145` verified all 47 original searches recorded complete. Six of 39 prediction tasks had all five folds. The report gave no exact time. The ledger changed during verification.

**26 December at 20:08:41 UTC.** Slurm confirmed job `14381211` was running. The earlier `CHECK JOB` warning cleared. The last ledger event was the start of AbAgym EGFR fold 4 on attempt 1. No new attempts or completions were reported.

**26 December at 19:11:58 UTC.** ARC verified hERG Ki fold 4. The first attempt finished at 18:52:26 UTC after 26,364.5 seconds. Four of five hERG Ki folds are verified. [Fold 3](PAPERS_ARC_NEXT.md#herg-ki-fold-3) had no retry yet.

**hERG Ki fold 4, inner validation.** SVM achieved RMSE 0.5743567038117173 and DNN achieved RMSE 0.6054427002101062. Both models selected 500 features. SVM had lower RMSE at all eight budgets. Held-out test scores were not reported.

**hERG Ki fold 4, similarity search.** The highest logged Spearman correlation was 0.6357 at 50 features under both model labels. The [search](src/kirby/find_best_hybrid.py) predicts activity from up to five nearest neighbors using distance weighting and keeps scaffolds together. The log shows one similarity score under both model names. Neither downstream model predicts activity in this comparison.

**AbAgym EGFR fold 4 on 26 December.** Job `14381211` started the first attempt at 18:52:30 UTC. Adaptive pruning reached 2,000 of 3,360 configurations at 19:11:58 UTC. By 20:08:41 UTC the general search had reached 2,859 of 2,896 configurations, up 142 in six minutes. The general search had 37 configurations left. The job had 16 h 18 min left and no warnings. The next report verified the fold.

**Queue on 26 December.** The 148 waiting jobs covered 92 ready searches and six builds. That left 50 jobs without distinct work at this reading. There were no measured times for 91 of the 98 ready calculations. Of 28 earlier timeouts, 19 were eligible to retry and nine still needed other work to finish. No build or pretraining search had resumed. Check coverage again when eligibility changes.

**26 December at 17:43:05 UTC.** The search report verified three of five hERG Ki folds. Fold 3 still showed as failed. Fold 4 was the only calculation running. No invalid results were reported.

Job `14381211` advanced from 851 to 1,073 of 1,440 similarity configurations since about 17:36 UTC. The similarity search had 367 configurations left. The job had 18 h 43 min left and no warnings. The 148 waiting jobs covered all 99 ready calculations. No further submission was needed.

At about 17:36 UTC, estimated from elapsed time, 119 medium jobs and 29 short jobs were waiting for priority. The ledger recorded 46 of 195 original folds and 41 of 55 pretraining searches complete.

**The follow-up after 13:13 UTC accounted for all 195 original folds.** The 148 waiting jobs covered 93 ready searches and six builds by requested time. The 93 searches included 76 first attempts, 15 retries after time limits and two after failures. No extra submission was needed. Of the 99 calculations, 91 lacked measured times, so coverage does not guarantee completion before the time limits. Recheck after more work opens.

The ledger changed during the report. The totals describe the start of the check. A running job can update its progress without finishing a search.

**hERG Ki fold 4 earlier on 26 December.** Job `14381211` had finished pruning for the general search. The general search advanced from 119 configurations at 13:13 UTC to 1,161 at 13:40 and 2,302 of 2,360 at 15:13. At 15:55 UTC the log showed the general search and kNN had finished. Pruning had started for similarity. The job had 20 h 31 min left and no warnings.

**Earlier kNN log for fold 4.** The logged kNN inner RMSE was 0.6128 at 100 features. The 19:11 UTC report gave verified scores for SVM and DNN only.

**hERG Ki at 12:25 UTC.** Fold 3 passed the score checks for the general, kNN and similarity searches. SVM inner RMSE was 0.595040 at 500 features and DNN was 0.596254 at 2,000. Job `14381211` loaded two versions of the code and failed while writing the [winning settings](PAPERS_ARC_NEXT.md#herg-ki-fold-3). Count fold 3 only after the ledger verifies the saved report. Preserve the 29,962 seconds of searches. Fold 4 started in a new Python process.

**Local recovery check.** The preview verifies the saved inputs, settings and scores before reconstructing a missing winner. All 92 local recovery and retry checks passed. All 43 checks of the terminal report, recovery and search scores passed too. The report can show the verified scores for a missing winner without counting the fold as complete. [A separate Mac check against the ARC revision](PAPERS_ARC_NEXT.md#herg-ki-fold-3) passed all 32 recovery and reporting tests on synthetic ledgers. The test omitted the seven local ARC edits. The 98 checks on timed jobs and restarts also passed. A deliberately interrupted search retained all 27 completed scores in the last five minutes before its deadline. Previously it retained 25. These changes still need checking on ARC.

**Code on ARC.** The worker started at `b0ea8b23`. The report and waiting jobs used checkout `1e8bd145` with seven edited pretraining files. The installation check recognised only six, so the job estimate was conditional. The Mac installer now checks `pretraining_encoders.py` as well. It still stops if an update would overwrite an edit. Verify the installation on ARC before relying on it.

**Prevent a repeat of the fold 3 error.** The revised installer checks Slurm again immediately before replacing worker files. A simulated worker starting during an installation waited and reloaded the new version. The [combined Mac check](PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes) passed 323 tests on a copy of the ARC revision. Older jobs cannot use the new lock. Keep the production checkout unchanged while they run.

**10:51 UTC.** All 148 waiting jobs showed Priority. Job `14381211` on hERG Ki fold 3 advanced from 1,238 to 1,288 of 1,440 configurations in this part of the search in 16 min 45 s. It had 25 h 34 min left and no warnings.

**Why the ledger showed 29 running at 04:42 UTC.** Slurm confirmed just one, job `14381211` on hERG Ki fold 3. Its next reading reached 3,200 of 3,360 configurations in one part with 31 h 37 min left. Of the other 28, 19 had timed out and could retry. All nine remaining claims were [pretraining comparisons](PAPERS_LEDGER_REVIEW/results.md#pretraining) that timed out on the first attempt. Those nine were still waiting for earlier work. This accounts for all 29.

### Where are all 195 folds?

**1 January 2027, 16:48:31 UTC · DDG combined only.** ARC counted [17,021 saved scores across seven failed first attempts](PAPERS_LEDGER_REVIEW/searches.md#ddg-combined-failed-attempts). Capped failed on folds 1–4 and uncapped on 1–3. Only capped fold 4 confirmed identical predictions. Uncapped fold 4 was marked running in the ledger. Reuse of the saved scores remains unverified.

**2 January · verification at 19:08:41 UTC.** [Later scores](#later-pruned-scores) supplement the 29 December fold table. The 19:00 report counted 46 failed Pruned searches. The split by method below follows the named failures since 31 December. A failed attempt can still be eligible for retry.

| Pruned method | Planned | Recorded complete | Verified | Awaiting checks | Failed | Unnamed |
|---|---:|---:|---:|---:|---:|---:|
| Original | 195 | 80 | 80 | 0 | 17 | 0 |
| Capped | 155 | 2 | 2 | 0 | 15 | 0 |
| Uncapped | 155 | 1 | 1 | 0 | 14 | 0 |

**All required methods.** ARC verified every required method on 25 of 195 outer folds. AbAgym EGFR, CDR H3, CDR L3 and therapeutic humanness passed on all five folds. On DDG combined fold 0 the original SVM scored best across methods at 0.459054 inner Spearman. The capped DNN improved on the original DNN. [Scores and attempt times](PAPERS_LEDGER_REVIEW/searches.md#which-pruned-scores-are-available-before-a-fold-finishes).

**2 January failures.** The 16 additional failures include five capped and five uncapped searches for FLAb Adams binding. DDG added capped folds 3 and 4 and uncapped fold 3. hERG Ki added capped fold 1 and uncapped fold 0. Mpro uncapped fold 0 had no duration or exit code. Two separate FLAb builds failed on Koenig binding and Adams expression.

**31 December failures.** Of 30 failed searches, 16 were original antibody searches and one was [H3K27me3 fold 1](PAPERS_LEDGER_REVIEW/searches.md#nucleotide-similarity-searches). Of the 13 failures with added features, nine matched the Ginkgo split error. The other four were both methods on DDG combined folds 1 and 2. All four returned non-finite predictive scores for added features. The cause is still being checked.

**29 December, 18:52:57 UTC · earlier Slurm check.** Of 195 original folds, 62 passed verification, 14 were active on different jobs, 88 were ready, 15 needed FLAb views and 16 needed a reviewed retry. The detailed table below predates the new interactive jobs.

**29 December, 15:56:26 UTC.** The 39 prediction tasks have five original outer folds each. Paper 3 shares 30 tasks with Paper 2. Each fold counts once. The [budget report](PAPERS_LEDGER_REVIEW/budgets.md) verified 62 folds. The [ARC report](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) confirmed the same number recorded.

| Status | Original folds |
|---|---:|
| Verified | 62 |
| Recorded complete, score check pending | 0 |
| Running on ARC | 13 |
| Interrupted worker on a running allocation | 1 |
| Ready for a first attempt | 67 |
| Ready after a time limit | 21 |
| Waiting for FLAb views | 15 |
| Failed with no automatic retry | 16 |
| **Total** | **195** |

**[Each task and its five original folds](PAPERS_LEDGER_REVIEW/original_folds.tsv)** · Nine tasks account for 45 verified folds. Seven more account for the other 17. The workers moved from RLM fold 3 and MDR1 fold 4 to the first H3K9me3 and H3K27me3 folds respectively. Adams binding advanced to fold 0. The two QM9 dipole claims shared job `14432122`.

**At the 29 December check, 133 folds still needed a result.** The 33 eligible retries after time limits included nine pretraining comparisons, three FLAb builds and 21 original folds. The [28 December time limits](PAPERS_LEDGER_REVIEW/timeouts_28_dec.tsv) are the starting list. The 88 ready original folds plus three builds and 14 pretraining comparisons gave [105 ready calculations](#are-enough-jobs-waiting).

**15 failed twice** across Ginkgo AC-SINS, Ginkgo HIC and AbCoV KD. The two diagnostic reports match those 15 failures. AbAgym Ang2 fold 4 accounts for the sixteenth. All 76 predictions were identical after restoring the training scale. The separate Ang2 report confirmed finite alternatives for the latest attempt. All 16 retries still need release and verification.

**Why AC-SINS is separate.** The [ARC check](PAPERS_LEDGER_REVIEW/antibodies.md) found no usable GP score for any of ten views on at least one pruning fold in every outer fold. The live worker stopped before building the hybrid. Two private ARC checks found valid alternatives on the original training samples. Keep the two reports for the 15 failures separate when verifying eligibility.

### QM9 and hERG blocking

**28 December at 04:19:46 UTC.** The ARC file and header checks passed for 35 of 39 builds. The loader checks sample order and feature values before fitting. The header checks alone do not verify either.

- **QM9.** The HOMO–LUMO gap, dipole moment and polarizability tasks all passed. They share 14 representations for the same 4,992 molecules. All three tasks are in Paper 3. The 26 December Mac check confirmed 5,000 conversions with stereochemistry preserved. The same 4,992 distinct molecules matched their source labels for each property. No test molecule had a scaffold in training. Check the first ARC fits, including the SELFormer features for the corrected molecules. Leave all three build requests alone.
- **hERG blocking.** The rebuilt 13 representations for 7,772 molecules passed the file and header checks. The rebuild took 5,950.4 seconds. The 26 December Mac check matched ordered molecules, labels and scaffold memberships on ARC. At least 204 molecules change numbered test fold on the Mac. The Mac worker refused the mismatch and accepted matching inputs. Keep the ARC folds. The Mac check verified MolCLR atom indices for every molecule with explicit hydrogens. The hERG Ki and IC50 tasks are separate.

**Fold 0 scores checked at 15:37:13 UTC on 28 December.** The three QM9 general searches had saved 3,098 of 3,360 scores, nine fewer than the log positions at 15:34:23 UTC. The counts below cover the interrupted general searches. The next attempt must confirm which scores it reuses.

| Prediction task | Last configuration logged | Scores saved | Remaining in this search |
|---|---:|---:|---:|
| QM9 gap | 1,001 | 1,000 of 1,152 | 152 |
| QM9 dipole moment | 1,344 | 1,342 of 1,440 | 98 |
| QM9 polarizability | 762 | 756 of 768 | 12 |
| hERG blocking | 281 | 281 of 3,360 | 3,079 |

**29 December at 03:58:56 UTC.** The independent read of `worker_check_MJ5v4XBw/saved.log` confirmed the four general counts above. It also counted the saved pruning scores separately. The three QM9 searches had 2,452, 2,672 and 2,444 of 2,880 each, in the same order as the table. hERG blocking had 3,360 of 3,360. hERG IC50 had 2,709 of 3,360, three fewer than the last log position, and no scores across all inner folds. The next attempt needs to confirm reuse. See [the separate pretraining comparisons](PAPERS_LEDGER_REVIEW/results.md#what-has-to-work-before-training).

**FLAb is the only input work left among these 39 builds.** Each task still needs the files below. The four tasks account for 20 original folds.

| FLAb task | Missing inputs |
|---|---:|
| Koenig expression | 11 |
| Koenig binding, including entropy inputs | 9 |
| Adams expression | 5 |
| Adams binding | 4 |

**How much work can the four builds share?** The Mac inputs contain [7,020 distinct sequences across 13,317 requests](PAPERS_LEDGER_REVIEW/inputs.md#how-much-flab-work-overlaps). The two Koenig tasks share all 4,277. The two Adams tasks share 2,020. On 29 December ARC verified 4,746 distinct sequences. Of the 2,274 still needed, 2,260 occur in both Koenig builds and 14 in Adams expression. Keep all four builds in the ledger.

**Adams binding at 19:51:13 UTC.** Attempt 2 started with 8 of 12 representations and 2,264 of 2,362 unique ProstT5 sequences saved. The log accounted for the remaining 98 predictions before the time limit. The log reached SaProt loading. The 29 December check verified every Adams binding ProstT5 prediction. The full build still lacks four inputs.

[Earlier QM9 checks](PAPERS_LEDGER_QUESTIONS.md#qm9-selfies-conversion) · [hERG inputs](PAPERS_LEDGER_QUESTIONS.md#herg-blocking-molclr-inputs) · [ARC history](PAPERS_LEDGER_NOTES_2026-12-25.md#arc-progress)

### Current ARC checks

1. Read the full plan, active selections, job versions, attempts, saved searches and verified experiment files together. The short queue report omits the Paper 2 and Paper 3 selections. Confirm whether the changed five-model training code or either augmentation comparison has run. Preserve any result for review.
2. Confirm the resumed calculations read valid saved progress. On their second attempts, Factor Xa fold 0 reused 2,560 of 4,784 scores and Mpro fold 0 reused 1,650 of 3,712. The 04:58 UTC reading found 3,960 saved on Factor Xa, up 1,400, with 824 still missing by count. Mpro also resumed 4,016 pruning results. At the next timeout it had saved 2,750 scores, leaving 962 in that part. Attempt 3 confirmed reuse of both sets of scores. Check the separate pruning files on both LogD folds and Factor Xa folds 2 and 3 before inferring lost work from an empty score table.
3. Compare the actual December entries to the full proposed list. Preserve completed files, active claims, attempts, settings and local pretraining changes. Check startup, interruption, resumption and independent reading of each new result on the same inputs. An isolated check does not count as a production score.
4. Recount capacity after each change, using the actual running jobs, eligible retries, memory, device and time left. Prefer ARC CPU where practical. Verify any GPU requirement separately. A count of waiting jobs cannot guarantee that a long calculation fits. The [ARC record](PAPERS_ARC_NEXT.md) replaces earlier commands.

### hERG Ki checks on 25 December

The separate C01, C04 and S01 checks passed under the code used on 25 December. That version did not record the feature values and folds needed for the newer check. Keep the earlier files. The four capped and uncapped examples also passed. **All four selected zero augmentation features.** DNN used 1,752 features and had inner RMSE 0.56837 in both examples. SVM used 375 features and had inner RMSE 0.566121 in both. They show that zero additions were handled consistently. Both approaches retained added features in a [separate artificial example](PAPERS_LEDGER_REVIEW/results.md#checks-on-the-list). The four ARC examples leave the effect of selecting added features unmeasured. [Earlier checks](PAPERS_LEDGER_NOTES_2026-12-25.md#herg-ki-checks-on-25-december).

### hERG Ki check on the Mac on 26 December

One SVM configuration on outer fold 0 used a budget of 10. **Original, capped and uncapped gave inner RMSE of 0.74306, 0.74091 and 0.66127.** Lower is better. Capped kept five original features and added five. Uncapped kept ten and added twenty. Changing all 283 held-out labels left the scores and counts unchanged. This [check](PAPERS_LEDGER_REVIEW/searches.md#added-features-on-herg-ki) used real training data. It does not rank the search methods or measure test error.

**28 December, Mac verification.** The rebuild matched all 10 capped and all 30 uncapped features selected in training, including the five and twenty added features respectively. Both score files were unchanged. The [restart check](PAPERS_LEDGER_REVIEW/searches.md#added-features-on-herg-ki) used the same hERG Ki example. The [private ARC check](PAPERS_ARC_NEXT.md#check-added-features-on-herg-ki) used the same setting. The Mac and ARC inputs differed in the separate distance checks. Compare scores within each machine.

**29 December, ARC.** The SVM requested ten features in both cases. Both scores and selections matched the original training fold. Five-fold inner RMSE was 0.71710814 with the cap and 0.65674751 without. The latter included ten added features. The selection scores [explain why](PAPERS_LEDGER_REVIEW/searches.md#added-features-on-herg-ki). No held-out score or winner for the dataset follows from these two examples.

## Which results are missing?

**30 December · [ARC](#are-enough-jobs-waiting) now has all 505 Pruned searches.** Adding 310 to the earlier 3,876 would give 4,186 planned calculations if the rest was unchanged. The expected difference from 4,626 is then 440, comprising 400 Reduced comparisons and 40 Paper 3 calculations. Check the individual names before treating that as verified. The four separate Paper 2 comparisons still need their own decisions.

**28 December, ARC plan checked.** The preview confirmed exactly 750 absent entries. These are 155 capped and 155 uncapped Pruned searches, 400 Reduced comparisons and 40 Paper 3 calculations. The four conditional Paper 2 comparisons had no entries. They are separate from the 750.

**27 December, local check.** A copy of the December plan kept all 3,876 entries and their example attempts, results and claims. Extending it added 400 Reduced comparisons and 40 Paper 3 calculations. Reduced stayed closed. Adding augmentation separately gave 155 capped and 155 uncapped Pruned searches. That makes **505 searches on the same 195 outer folds**, or 4,626 calculations across all steps. Repeating the extension added nothing. The four Paper 2 omissions below remained. ARC was unchanged.

**How to check ARC.** The preview lists the name, prediction task and step of every difference in `plan.log`. Counts alone can hide a substitution. The [check on the Mac](PAPERS_LEDGER_REVIEW/results.md#checks-on-the-list) caught a missing fold even when the total stayed the same.

**Local checks on 27 December.** The [programs and result locations](PAPERS_LEDGER_REVIEW/results.md#where-each-result-goes) matched for all 2,757 planned calculations in the two papers. The Mac ledger now catches a backup and a current result with the same name. Check this change separately when updating the papers on ARC.

The new [terminal report](PAPERS_LEDGER_REVIEW/results.md#what-is-each-calculation-waiting-for) shows which results are missing, which have been planned and what each calculation needs, even with the paper closed. It is available in the Mac checkout.

I compared the [Paper 2 list](PAPER_2_OUTLINE.md#experiments-to-run), [Paper 3 list](PAPER_3_OUTLINE.md#experiments-to-run) and noise work with [the ledger report](tests/experiments/papers/paper_results.py) and both versions of the [plan](tests/experiments/papers/plan.py). The [result checklist](PAPERS_LEDGER_REVIEW/results.md) gives the required evidence and next check for each comparison. Presence in the plan says nothing about which results have passed.

| Missing in the December plan | Where it stands | What can proceed |
|---|---|---|
| Paper 2 · budget comparisons across datasets, transferring a blueprint between prediction tasks, reaction fingerprints, MODNet | 21 of 25 comparison types have entries. The four omissions persist in both versions with no task selections. | Check C03 inputs on existing tasks, investigate transfer directions and review the two reaction screens. MODNet requires the Matbench tasks and their C02 results. |
| Paper 3 · overlap between coefficients, substitutions, prediction intervals | 19 of 22 types have entries in the ARC revision. The Mac plan adds 14, 13 and 13 calculations respectively. | Check the exact task lists and settings. All 40 additions use existing molecular tasks. |
| Extra searches | ARC added all 310 Pruned searches with augmentation. The plan still lacks 400 Reduced comparisons. | Check the first capped and uncapped results on the original folds. Review the Reduced comparisons separately. |

The last detailed paper reports showed no verified production experiment results for either paper. **877 for Paper 2 and 1,040 for Paper 3 count planned calculations.** The additional 800 in Paper 3 cover later noise folds. Recheck the live plan separately from the Mac total of 1,080. The 195 possible five-model calculations in Paper 2 are placeholders until tasks are selected. The two tentative Paper 2 studies and conditional pretraining work are tracked [separately](PAPERS_LEDGER_REVIEW/results.md#conditional-and-existing-results).

## Four ways of finding a hybrid

[Budgets above 2,000](#which-searches-went-above-2000-features) · In Terminal on the Mac use `--topic budgets`.

**Which hybrid predicts best?** On each outer fold, choose using only the training samples. The held-out score is the result for the paper. “And yes it seems like I need both uncapped and capped.” Where donors exist, the original, capped and uncapped versions must each be able to win. A cap can replace features to stay within the requested budget. Uncapped can exceed it. Save the actual feature counts and identities.

**Decision on 26 December.** Both papers select the best hybrid by inner validation score from Pruned, or from the experiment’s Reduced search when a new search is needed. Reduced takes its settings from Pruned. Keep specific exceptions in the experiment. Full and Fast measure the cost and performance of shorter searches. Neither supplies a replacement prediction. [Decision and exceptions](PAPERS_LEDGER_REVIEW/searches.md#which-hybrid-supplies-the-prediction)

**[Keep all three](PAPERS_LEDGER_REVIEW/searches.md#should-augmentation-be-the-default)** · On 26 December Adelaide wrote “Okay yea just keep all of them, including the non-augmented too bc its quick”. In 32 earlier comparisons, dropping the original saved 5.0% of recorded evaluation time and lost the best score six times. Use the original, capped and uncapped hybrids wherever augmentation features are available, including when noise experiments search again. ARC activation still needs checking.

**[Does one method win for a whole dataset?](PAPERS_LEDGER_REVIEW/searches.md#does-one-method-win-for-a-whole-dataset)** Both downstream models favoured capped on Ginkgo HIC, Ginkgo colloidal stability and promoter TATA. Both favoured uncapped on hERG blocking, H3K27me3 and H3K9me3. On seven tasks the models disagreed. On two tasks one model tied. On two more only one model had paired scores. Fourteen of the 31 tasks with donors had no matched comparison. These earlier scores used unchanged labels.

**What the earlier searches found.** Across [32 matched comparisons](PAPERS_LEDGER_REVIEW/searches.md#why-try-capped-and-uncapped), capped beat uncapped 15 times, lost 15 and tied twice. On QM9 the best inner DNN RMSE was 0.31837 original, 0.31671 capped and 0.31998 uncapped. Lower is better. Across 20,542 matched settings the recorded calculation times summed to 11.00, 107.46 and 100.86 hours respectively. The December test scores and elapsed times for this comparison remain unmeasured.

**What do I gain by using a shorter search?** “I just wanted to compare everything against full”. Compare the same task, model, metric, folds, augmentation and budget. Report the change in score and time saved for equivalent work. A saved score cannot supply the time a shorter search would have taken.

| Search | Why use it | What remains to check |
|---|---|---|
| Full | Establish the reference. | The current code checks one budget. On Ginkgo titer fold 4, random forest would need [180 settings at the smallest tied budget or 540 at all three](PAPERS_LEDGER_REVIEW/searches.md#when-pruned-ties) with the original views. |
| Pruned | Stop trying unpromising settings early. | Measure the loss against Full and whether the hybrid still beats the best single view. Retain existing original scores. |
| Fast | Get a first answer quickly. | The proposed comparison uses uncapped where available and original elsewhere. Match the shorter list to Full. A second capped Fast search would measure a separate cost. The scope remains open. |
| Reduced | Reuse a short list of settings for repeated experiments. | Check what it loses against Full and Pruned. Keep the procedure in the project instructions. Verify that a held-out label never informs selection for its own prediction. |

**[Mac check on 27 December](PAPERS_LEDGER_REVIEW/results.md#checks-on-the-list).** The worker prepared the expected commands for all 505 Pruned searches. The master list now detects a missing capped fold, an uncapped search read as capped and a missing method in a Reduced request. No searches ran in this check.

**Mac check on 26 December.** The [ledger audit](PAPERS_LEDGER_REVIEW/searches.md#which-hybrid-supplies-the-prediction) passed with 505 synthetic searches and left all saved scores intact. The additional searches still need a production check.

**Counts.** There are 195 original outer folds. Adding two searches on each of five folds for 31 tasks with donors adds 310 searches, giving 505 on the same 195 folds. The eight tasks with no registered donors are the two AbAgym tasks, both CDR flexibility tasks, AbCoV KD, both HER2 tasks and therapeutic humanness. The 400 Full comparisons count model and fold combinations. Factor Xa and Mpro have three models each. The other 37 have two each. The proposed Reduced comparison uses that same counting method. The 195 Fast entries count folds. Neither comparison count is a number of jobs to submit.

### Which searches went above 2,000 features?

**2 January · original Pruned.** 2,000 won outright on 25 of 80 verified folds. One more fold tied. Smaller budgets won on 54. All five Caco-2 folds favoured the DNN. A request for 2,000 won on four folds and 1,000 won on fold 4. These scores do not measure 5,000 features.

**31 December · original Pruned.** 2,000 won outright on 24 of 76 verified folds. One more fold tied. Smaller budgets won on 51. Six wins came after the earlier 62-fold check, on Factor Xa fold 1, Mpro fold 3, Caco-2 folds 0–2 and FLAb Adams binding fold 1. Across the 25 folds with all methods verified, 2,000 won four times and never tied. A smaller request won on 21.

**29 December, 15:55 UTC · original Pruned.** 2,000 won outright on 18 of 62 verified folds. One more fold tied. Smaller budgets won on 43. Count the best inner score across models once per fold.

**Which larger requests won?** On October inner validation across models, a budget above 2,000 won on 13 of 61 folds. LogD won four, hERG blocking three, AbAgym EGFR three, Caco-2 two and hERG Ki one. One further fold tied at the logged precision. Use `--budget-winners` for each fold or `--budget-winners logd` for all LogD settings. Exact 5,000-feature scores and times are unmeasured.

**[Held-out predictions](PAPERS_LEDGER_REVIEW/budgets.md#did-larger-requests-improve-held-out-predictions).** Of those 13 larger wins, eight improved in the separate fits at each budget. Seven folds also saved the winning smaller request as the second hybrid. Four of those seven improved. The comparisons disagree on LogD fold 1. Only training scores may choose the hybrid.

**AbAgym EGFR.** The December SVM gained 0.01125 Spearman from 1,000 to 2,000. Across five folds the same settings took 264 extra seconds. Three October folds selected 4,000 or 8,000. Ginkgo Colloidal gained 0.00564 Spearman at an additional 64 seconds in December. Its October SVM at 4,000 lost to the DNN at 142 on fold 4.

**RLM.** The SVM improved on four of four folds. Mean RMSE fell by 0.00122 (0.25%). Scoring the same SVM settings took an extra 1 h 29 min. Check C33 at 4,884 before considering an exact 5,000 request.

**Features used in October.** Of 122 selected hybrids requesting 8,000 in C33, 44 actually used 5,000 or more. Of those 44, 27 beat the held-out score at 2,000. On AbCoV KD, LightGBM did both on 4/5 folds. Check the current scores after the retries. Buchwald–Hartwig used 910–963. [The earlier records](PAPERS_LEDGER_REVIEW/budgets.md#can-the-two-october-records-be-combined) sometimes disagree on the rebuilt features.

**All 39 tasks.** [Paired times](PAPERS_LEDGER_REVIEW/budgets.md) cover 16 tasks. The other 23 lack comparable times. Later scores bring the number of named tasks to 20. Use `--budget-times caco2` to see each new score and attempt time beside the October results. No exact 5,000-feature gain or time has been measured.

**Main Pruned searches.** All 39 stop at 2,000 requested features in the general search and 500 for kNN. An uncapped hybrid can include more features than requested.

**Before prediction.** On allowing all eligible C33 budgets to win, Adelaide wrote on 29 December, “sure but this means it needs to be run upfront with the pruned searches, and this is a per-dataset question (something for the new datasets chat)”. Use `--c33` for all 39 tasks or `--c33 logd` for one. Ten named tasks have five verified original Pruned folds. Seven of those also have five C33 folds planned. The [new dataset decision](PAPER2_DATASETS/step5.md#should-c33-run-upfront) belongs in Step 5. The [per-dataset command](PAPERS_ARC_NEXT.md#after-a-dataset-decision) passed a local check on a temporary ledger. No C33 task has been selected on ARC.

**Paper 2 · C33.** This experiment runs a separate Reduced search. Pruned supplies a shorter list of settings. C33 adds its own budgets of 4,000 and 8,000 features on all 39 tasks and others based on the training sample count. The [current plan](PAPERS_LEDGER_REVIEW/budgets.md#which-folds-can-supply-a-winner) covers 141 of 195 outer folds. Twelve tasks have all five and 27 have only folds 0–2. The LogD DNN selected 5,028 on outer fold 3 in October. The December plan omits that comparison.

**LogD example.** The smallest training set had 4,022 samples. C33 multiplied 4,022 by 1.25 and rounded the result to 5,028. On outer fold 3 the best DNN inner RMSE was 0.4358 at 2,000, 0.4363 at 4,000, 0.4338 at 5,028 and 0.4429 at 8,000. Only 5,028 improved on 2,000 among these requests. The first hybrid used 3,580 features. A separate fit at the same budget used 3,453. Passing the budget alone cannot guarantee the same prediction.

**Prediction checked locally.** Adelaide wrote “if those are winning I want the winning combinations used”. The [proposed worker](PAPERS_LEDGER_REVIEW/budgets.md#can-the-exact-winning-hybrid-be-recovered) can use the winning hybrid on the same training fold in both papers. A fresh Python process reproduced all 80 SVM predictions on artificial data without repeating any of 50 search configurations. EGFR is the first suggested check. The task list, remaining folds, Reduced settings and larger augmented searches need review. On ARC, C33 remains closed and the usual predictions still read a different search, Pruned.

**4 November · financial prediction.** The separate list for t0, t1 and their mean went up to 3,000 features. I found no result confirming that search ran.

**18 November · Paper 3.** The comparison across similarity metrics stops at 1,000 features for the general search and 500 for kNN.

**5,000 samples.** The 5k requests on 4 November and 9 December referred to QM9 molecules and nucleotide sequences. I found no request to raise the main Pruned budget to 5,000.

### What do the messages and code show?

The eight main general budgets are 10, 25, 50, 100, 250, 500, 1,000 and 2,000. The [C33 overfitting experiment](tests/experiments/complexity/c33_budget_overfitting.py) already requested 4,000 and 8,000 as well on 10 September (`37a2f66d`). Those settings appear in the code. I found no message from Adelaide specifying them since 1 November.

- **1 November, 19:21 UTC · earlier results.** The archived Claude exchange `3544bfe` pointed to the 9 October results for therapeutic humanness. The file contains three C33 folds. In the same folder, the [LogD result](PAPERS_LEDGER_REVIEW/paper2.md#which-budgets-did-c33-actually-test) records a budget of 5,028 on all five folds for DNN and SVM. The smallest training sample count was 4,022. Multiplying by 1.25 and rounding gave 5,028.
- **2, 9 and 16 November · Paper 2.** The 2 November list in `af12897` listed C33 with its own search. A 9 November test on therapeutic humanness stopped after 10.1 minutes. The 16 November review left the comparison with random features open. These records describe different runs.

- **4 November, 11:54 UTC · financial prediction for t0, t1 and their mean.** The proposal at 11:40 was 100, 200, 500, 1,000, 2,000 and 3,000 features. Adelaide wrote “I like that budget set” and “if it looks like the optimum budget lies between a range I may re-run the search in the middle of that range”. The six budgets were for the separate financial predictions.
- **8–12 November · follow-up.** On 8 November Claude reported that `tune_then_kirby.py` still listed budgets up to 3,000 and `APPROVED = False` on the Mac. On 9 November Adelaide wrote “I'll have to modify n_reps and the budgets accordingly” if using more than 200 small views. The summary still listed the same six budgets. On 12 November Claude reported fixing a slow metric calculation in `ccd56dd4` and said no search had yet run with that fix. Claude suggested going up to the combined width of the views. I found no later number from Adelaide or result confirming a search at 3,000.
- **4 November, 00:13 UTC · QM9.** “Let's reduce qm9 to 5k” refers to molecules. See [the loader](src/kirby/datasets/qm9.py) and revision `06e65da8`. The ARC check found 4,992 molecules for each property.
- **18 November, 19:16 UTC · hERG Ki, Caco-2, QM9 gap and LogD.** “Let's cut the 2K runs for this set of experiments” followed the list of budgets in Claude chat `1388316`. [The comparison](tests/experiments/cliffs/hybrid_metric_scores.py) uses [the seven general budgets through 1,000](tests/experiments/papers/metric_source.py). The main Pruned searches on the same four tasks still include 2,000.
- **1 December, 16:01 UTC · filtering one view.** In `811b8dd` Adelaide asked whether the importance methods should filter features the same way as the single-view comparison. Claude compared the 5,000-feature threshold for [scoring a single view](src/kirby/find_best_hybrid.py) to the 2,000-feature limit used by [three importance methods](src/kirby/hybrid.py). Both apply to one view before selection. Neither sets the budget for a hybrid.
- **9 December, 23:44 UTC · nucleotide tasks.** “lets do 5k going forward for all nuclceotides” followed a comparison of sample sizes. [The loader](tests/experiments/_shared.py) selects up to 5,000 sequences.

I checked the available KIRBy prompts and saved Claude transcripts from 1 November. The 4 November budget exchange is in session `31c97d1a`. The 8–12 November updates are in `5ba0a20`. The sequence comparison is in `1184a0d`. The QM9 request survives in prompt history under `c75742b8`. Some early replies and pasted text are missing. The available messages contain no request to add a fixed 5,000-feature budget to the main Pruned searches.

The lists in [`_shared.py`](tests/experiments/_shared.py) agree at `1735bf0f`, the last revision before November, and `1e8bd145` on ARC. The local check `budgets111a.log` compared the [expected settings](tests/experiments/papers/search_inputs.py) with the [actual lists](tests/experiments/decided_grid.py) for all 39 tasks. The same limits applied to Fast. A request for 5,000 as an environment override was rejected. On 25 December `4792ace7` added training and held-out scores from the same fitted model to C33. The 4,000 and 8,000 budgets stayed in place. The Mac `--check` now compares the [dated lists](tests/experiments/papers/master_check.py) with the code without changing any settings.

### Where can two questions share a search?

The [search review](PAPERS_LEDGER_REVIEW/searches.md) gives matched score examples, historical time and possible Fast comparisons. Reuse requires the same ordered inputs, labels, groups, training split, model settings, views, augmentation, feature selection, budget, metric and scored configuration. Check the actual features and a saved result against the worker that will use them. Keep any separate timing measurement independent.

### Which searches do the experiments need?

- C01, C04 and S01 can read verified inputs directly. MoleculeACE checks its own source files. The order in which the ledger opens them is a separate issue.
- C02 and many follow-up comparisons use a saved blueprint. Check whether the experiment needs one budget or the whole curve. A Full result at one budget cannot replace the curve. C21 can need the original hybrid as its fixed starting point.
- Changes to the training samples, labels, permitted views, downstream model or internal evaluator can require a search **inside the experiment**. Examples include C06, C23, C24, transferring between tasks, the five-model experiment and noise experiments. A changed fit alone does not always need another search.
- [C06, C23 and C33](PAPERS_LEDGER_REVIEW/paper2.md#how-many-searches-run-inside-c06-c23-and-c33) account for 2,255 searches across 117 calculations before sample limits. Their current comparisons use the original features. Keep these counts separate from ARC jobs and from the three choices for the main search and changed training labels.
- [S08](PAPERS_LEDGER_REVIEW/searches.md#the-extra-knn-search-in-s08) runs an extra Reduced kNN search inside the experiment. It covers all eight budgets together through 2,000 features. The main kNN search stops at 500. Confirm the binary HER2 similarity eligibility, the special treatment of repeated measurements and the additional DNN for N43. The [actual requests](tests/experiments/papers/additional_search.py) and the [results checklist](PAPERS_LEDGER_REVIEW/results.md) distinguish those cases.

**[Paper 3 noise](PAPERS_LEDGER_REVIEW/searches.md#what-happens-when-paper-3-changes-training-labels)** · A new Reduced search fits and compares candidates on the changed training labels. It uses the original test labels only for evaluation. On the Mac, 23 of 30 tasks requested all three alternatives and seven had no donor features. In one hERG Ki example the uncapped winner supplied ten original and ten added features for prediction. Across all eight budgets in the earlier SVM check the original won at 500 features. The antibody update alone does not enable all three choices for changed labels on ARC. Check the first ARC result against its saved settings and actual features.

## Choices still needed

**These stay open.** Bring each comparison here with a real example, what it changes, the available scores and the computing cost or “unmeasured”. The [index](PAPERS_LEDGER_QUESTIONS.md#what-still-needs-a-decision) separates choices by when they matter. On the Mac, `--choices reduced` explains the first one. The choices below could change which scores are usable. Other questions belong to their individual experiments. No decision is needed to keep monitoring the original searches.

1. **How to compare the shortcuts.** The prediction source is settled. Separate the cost and score of Fast and Reduced from the main experiments. The [Reduced list check](PAPERS_LEDGER_REVIEW/searches.md#can-another-fold-affect-the-list-of-settings) showed that another fold can change the settings available for a prediction. The ARC lists differed on all 40 verified folds across eight complete tasks. The effect on held-out prediction remains unmeasured. Keep the Full comparison at the stated budget and report what the comparison can establish.
2. **When the prediction network stops training.** The training samples are split again to tell the network when to stop. On QM9, [individual selection](PAPERS_LEDGER_REVIEW/qm9_training.html) put 3,000 of 3,995 stopping samples on scaffolds also used to fit it. Keeping groups together gave 0 of 3,861. The outer test folds are unchanged. In a [training check on ECFP4 alone](PAPERS_LEDGER_QUESTIONS.md#qm9-training-check), mean validation RMSE was 0.60064 eV with random splits and 0.60722 eV with grouped splits. The five checks took 35.82 and 38.75 seconds on the Mac. Final test error remains unknown. The installed code already groups samples in the five-model experiment. Keep that use under review separately from final prediction fits, the network scoring views and Adams random folds.
3. **C21.** When adding features to an existing hybrid, can a view already used supply unused features? The [Mac code supports either answer](PAPERS_LEDGER_REVIEW/paper2.md#what-do-extra-features-add-to-the-same-starting-point). On one hERG Ki example, excluding whole views left no candidates. Removing just the selected features allowed 90 offers. A restart recovered all ten rankings. The separate C21 settings remain open, including how to treat replacements under a cap. This leaves the main searches unchanged.
4. **Noise-aware training.** The brief specifies fixed model settings. Two comparisons choose settings again using either original or damaged labels. [One local example](PAPERS_LEDGER_REVIEW/paper3.md#how-many-fits-do-the-two-model-comparisons-add) used 63 fits per selection even with tuning switched off. Resolve the conflict before opening N43 on 24 regression tasks. Keep the main Pruned searches moving.

**C22 needs no decision on joint shuffling for the current 39 tasks.** No task lists the same view as both an original and an engineered donor. The [local check](PAPERS_LEDGER_REVIEW/paper2.md#added-features-and-contributions-by-view) followed all 101 task and method combinations through the analysis with artificial inputs. The [hERG Ki example](PAPERS_LEDGER_REVIEW/paper2.md#added-features-and-contributions-by-view) also matched the selected features to their source arrays. Verify the first ARC result. The separate C21 choice above still matters.

The [experiment checklist](PAPERS_LEDGER_REVIEW/results.md) also tracks choices specific to individual comparisons, activity cliffs, noise and pretraining. A technical check proves what code does. It cannot settle a scientific choice.

## What still needs doing

The [17 December instruction](codex://threads/01a28030-3c9c-7dc3-a550-5303d17cd2f2) says “sections 4 and 3 don't wait on 2, but they wait on 0 and 1”. On 26 December Adelaide added “the new dataset intakes may fall behind everyhing because it requires substantial work on my end”. Keep the responsibilities below separate. Check the prerequisites for each contributing task. An unfinished proposal outside the ledger does not need to be in the current run.

### New datasets

**29 December · S only.** Adelaide wrote “only run the S ones as I'm waiting on T default models”. Only reviewed per-series tasks can proceed to an initial non-hybrid sweep. Per-time-step tasks wait for the default models even when the input is converted to a table. Existing vector searches continue. Check [5,000 features at Step 5](PAPER2_DATASETS/step5.md#would-testing-5000-features-help). Individual holds and checks still apply.

**[Crop per-series fits](PAPERS_LEDGER_REVIEW/crop.md#first-10800-second-key-on-arc).** Job 14441923 checked 660 proposed CPU requests and all five training-only splits. The raw 200-tree QUANT fit classified 1,046 of 1,439 validation samples correctly in 25.84 seconds. The [ordinary worker](PAPERS_LEDGER_REVIEW/crop.md#ordinary-crop-fit-with-the-39-existing-tasks) repeated that one fit privately in 58.77 seconds. Inputs, predictions and probabilities matched. The 330 additions need starting fits. No production results follow from this check.

**[Interactive checks](PAPER2_DATASETS/interactive.md) before Step 4.** Only the interactive chat sends a task to the ledger after reviewing ARC results and any required HTC results for the exact work proposed. [DroneRF](PAPERS_LEDGER_REVIEW/inputs.md#dronerf-on-arc) reached Step 4 review on 29 December. The 14 CPU fits and two checks on saved results used diagnostic inputs and temporary registration. Only detection had both standalone and combined views tested. [RML22 and the six nucleotide tasks](PAPERS_LEDGER_REVIEW/inputs.md#rml22-and-promoter-tata-on-arc) added three and twelve diagnostic CPU fits respectively. The [Crop, RoBo6 and BEANS bats handoffs](PAPERS_LEDGER_REVIEW/inputs.md#crop-robo6-and-beans-bats-on-arc) also reached Step 4 review. Start with the Crop sequences. No new sweep has opened.

**29 December · [Step 3 records](PAPERS_LEDGER_REVIEW/results.md#intake-by-dataset).** [LSST](PAPERS_LEDGER_REVIEW/lsst.md), [UCR Crop](PAPERS_LEDGER_REVIEW/crop.md), [RoBo6](PAPER2_DATASETS/robo6_step3.md) and [BEANS bats](PAPER2_DATASETS/beans_handoff.md) have isolated CPU checks. The earlier Crop vector split repeated 1,227 of 4,800 held-out samples. Keep that result diagnostic. RoBo6 still needs the matching 21-feature starting fit. BEANS bats used temporary registration. All four still await release. [FI-2010](PAPER2_DATASETS/fi2010_step3.md) has ten T tasks, all held. Existing tasks continue while new inputs wait.

**[Initial sweep](PAPER2_DATASETS/before_the_sweep.md#initial-sweep).** Test each standalone view with all compatible Full defaults. List every compatible comparison with additional research models. Propose all feasible pairs. Validation selects the starting view for an addition. A low score does not exclude a view from the sweep. Preserve earlier fits. Adelaide reviews the results and chooses the views and two downstream models to retain, or drops the task.

**[Narrow views](PAPERS_LEDGER_REVIEW/inputs.md#per-series-work-on-28-december).** For each compatible model and split the first sweep needs the narrow view alone, the starting view alone and the same starting view with the narrow view added in full. Widths one and two require both uses. The Mac checks catch missing comparisons. Local checks of LSST and Crop also compare the inputs and predictions supplied with each result. [The check](PAPERS_LEDGER_REVIEW/inputs.md#per-series-work-on-28-december) rejected an addition that left out one feature. The wider cutoff and the starting views remain open. These tasks can wait without delaying the December calculations.

**[Earlier per-series checks](PAPERS_LEDGER_REVIEW/inputs.md#per-series-work-on-28-december).** The direct and transformed inputs for LSST, UCR Crop and RoBo6 passed local CPU checks with the shared registration. Keep the current vector tasks running. Preserve existing jobs, candidate lists, source reproductions and local fits. The hold on enrolling new tasks and launching new sweeps includes LSST. A task stays on the intake list until its results and choices are recorded.

The [28 December archive checks](PAPERS_LEDGER_REVIEW/inputs.md#per-series-work-on-28-december) matched six LSST fits to three comparisons. The separate [29 December validation checks](PAPERS_LEDGER_REVIEW/lsst.md#what-step-5-can-use) matched nine fits on the same 14 validation objects. Adding visit spacing changed two QUANT predictions, leaving five correct. These checks cannot establish which view to use. The new `sweep-report TASK --pairs` command shows the starting input and the additional fit separately. No LSST fit has been released.

**LSST values · 28 December.** At reference distances of 1 and 10 Mpc the added features differed from the originals at 9,364 and 23 positions respectively. The [Mac check](PAPERS_LEDGER_REVIEW/inputs.md#per-series-work-on-28-december) now gives identical values for every object at both distances. Verify on ARC before using this code. Choice of views and selection of individual trajectories remain open.

- **Work for the ledger and dataset reviews.** For each problem, use the source research to propose complementary views and models. Explain what information each adds and how it would be available at prediction time. Include custom features, learned representations and training-only predictions from other models where appropriate. Generic transformations alone do not establish that a useful set of views exists.
- **Where Adelaide’s input matters.** Present the target, evaluation split, evidence behind each view and model, the role of augmentation, settings still open and actual quality and timing measurements. After the initial fits, bring back the comparison for that task. Leave the choice of the views, the top two downstream models where applicable, exceptions and entry into the papers with Adelaide.
- **What depends on late arrivals.** A new task needs its own initial fits, searches and applicable Paper 2 results. Revisit C03 groups, transfer pairs, cross-task summaries and counts, and Matbench before MODNet. Update the final list in both outline and analysis. Only revisit an existing result when its inputs or comparison actually change.
- **What can continue.** Existing searches, repairs and checks on the 39 tasks, Paper 3 on its 30 tasks and the separate 11-task pretraining work can progress subject to their own prerequisites. Keep the six nucleotide vector tasks. Direct sequence inputs and vectors made from transformed sequences get separate names, checks and searches.

[Task-by-task work](PAPERS_LEDGER_REVIEW/results.md#intake-by-dataset) · [Source register](PAPER2_DATASETS/README.md) · [What each initial fit needs](PAPER2_DATASETS/before_the_sweep.md#record-for-each-prediction-task)

### Sequence models and importance methods

**29 December · [training only](PAPERS_LEDGER_REVIEW/inputs.md#who-chooses-the-sequence-models).** The same artificial series gave probabilities of 0.55, 0.51 and 0.65 with different held-out samples. The corrected Mac model gave 0.60 each time. Only model 622 needs a different LSST fit key. The Mac now checks the version of model 622 when it scores views inside a search. The 39 current vector tasks are unaffected. New intakes remain on hold.

**F41.** The [28 December comparison](tests/experiments/framework/F41_MODEL_SELECTION.md) records three per-series Fast models and six Full models. The [Mac checks](PAPERS_LEDGER_REVIEW/inputs.md#per-series-work-on-28-december) matched the three shared settings for downstream models and internal evaluators. The initial comparison on one view still lacks two direct random forest fits on each of Crop and RoBo6. The two per-time-step lists remain open. Keep the [initial dataset fits](PAPERS_LEDGER_REVIEW/inputs.md#per-series-work-on-28-december) separate. The F41 tests used the archive test splits to compare candidates, so those same splits cannot independently measure a gain from using the selected models. F41 runs outside this ledger.

**F44** checks the importance methods. Verify the eligible inputs, times and failed comparisons for both kinds of sequence data. Check the selected models and internal evaluators in the actual search. Neither the F41 scores nor F44 comparisons replace a new task’s own initial model fits. [F44 requirements](tests/experiments/framework/F44.md) · [Separate F41 failures](PAPERS_LEDGER_REVIEW/chats.md#f41-gpu-failures).

### Initial searches

**Section 1** covers the builds, Pruned and Full. Follow [the 195 folds](#where-are-all-195-folds). Preserve earlier results when adding approved conditions. Check the actual search grid, view order, donor identities, models, training labels, groups, all expected budgets and ties. Record when a search has no valid configuration and why. Check both the selected features and the individual validation scores when restarting.

**Which calculation would start first?** In the [hERG Ki checks on 28 December](PAPERS_LEDGER_REVIEW/inputs.md#which-pretraining-work-can-start), Pruned was still first with the ARC edit. All five pretraining comparisons were available to other workers. Only one of ten examples changed the first choice, when an unrelated model sweep could start. ARC subsequently confirmed all 14 remaining pretraining comparisons were eligible.

### Paper 2

**1 January · [check eligibility on ARC](PAPERS_ARC_NEXT.md#preview-paper-2-on-arc).** [Four tasks](PAPERS_LEDGER_REVIEW/paper2.md#which-tasks-have-enough-pruned-results-for-paper-2) passed every required Pruned search on all five folds by 31 December. C01 and C04 can use the views directly. Before opening C02, check which datasets need C33 to supply larger budgets.

**29 December · [C04 on the Mac](PAPERS_LEDGER_REVIEW/paper2.md#c04-before-the-hybrid-searches).** Two weighting methods on one hERG Ki fold took 35.37 seconds for the distance comparisons, down from 55.73. All nine predictions for each held-out molecule were unchanged. A retry kept the six completed calculations and ran only the remaining three. The ARC worker is unchanged.

**Section 2.** For the first prediction table verify individual views and the selected hybrid on the same outer folds. Keep training scores, prediction scores and costs separate. Confirm how augmentation entered the winning blueprint. Include negative results. Resolve the [missing four comparisons](#which-results-are-missing) and [checks on every other result](PAPERS_LEDGER_REVIEW/results.md#paper-2). Preserve the decision against adding cross-model comparisons to C08. Check the analysis on real results before counting tables or figures as done.

**C02 · 28 December.** The [prediction check](PAPERS_LEDGER_REVIEW/paper2.md#does-c02-use-the-selected-features) caught a different feature replacing a selected one even when the counts matched. Original, capped and uncapped each won at least one artificial example. Changing all the held-out labels preserved the selections. A real ARC example that adds features still needs checking.

**C09 · 28 December.** The [Mac check of agreement between models](PAPERS_LEDGER_REVIEW/paper2.md) now includes all the configurations at each budget. Verify the first ARC summary against the saved inner scores. The correction leaves the searches unchanged.

**C22 with added features.** The [hERG Ki check](PAPERS_LEDGER_REVIEW/paper2.md#added-features-and-contributions-by-view) followed each feature through the prediction and the analysis on the Mac. All 158 checks passed, including examples with five and twenty added features. Verify the first actual test scores on ARC.

**[Added features · hERG Ki](PAPERS_LEDGER_REVIEW/results.md#how-often-did-the-search-add-features).** The ARC readback confirmed all ten inner counts. Capped used five added features on one inner fold and zero on the other four. The final rebuild retained all ten original features. Uncapped used ten added features in the final rebuild.

**[Distance calculations · Mac](PAPERS_LEDGER_REVIEW/paper3.md#can-the-distances-run-faster).** On one hERG Ki fold, finding neighbors for the held-out molecules in ECFP4 took 0.25 s, down from 5.65 s. The results matched. ARC time is unknown. The optional S05 comparison now catches 45 requests for unavailable hybrids. The choice of comparison remains open.

**[First experiments · 29 December](PAPERS_LEDGER_REVIEW/results.md#which-files-do-the-first-experiments-need).** Six local datasets passed the input checks for C01, C04 and S01 on all five folds. The Mac code now avoids 250 unnecessary requests for donor files across the 84 calculations with completed builds. The three artificial examples kept their scores. No ARC change or measured time saving.

**[C04 before the hybrid searches](PAPERS_LEDGER_REVIEW/paper2.md#c04-before-the-hybrid-searches).** The Mac keeps fractional weights for binary features, checks the number of weights from each view and reuses the unweighted prediction across methods. The [private ARC check](PAPERS_LEDGER_REVIEW/results.md#herg-ki-distances-on-arc) returned held-out errors for all three methods. Check the first production result when available.

**Budget comparisons across datasets · 27 December.** C03 could wait indefinitely for Full while Paper 2 used Pruned. On the Mac, [C03 can now start](PAPERS_LEDGER_REVIEW/paper2.md#what-could-force-new-fits) once the selected tasks have the required Pruned searches and C02 results. We still need the groups, the minimum number of tasks and an ARC check.

**Transfer between tasks · 27 December.** The [list of 105 directions](PAPERS_LEDGER_REVIEW/transfer.tsv) records shared samples in 21, a smaller source in 12 and 36 more that need additional QM9 properties. The remaining 36 need feature checks. [Exact transfer](PAPERS_LEDGER_REVIEW/paper2.md#what-could-force-new-fits) now applies ESM-2 entropy from the source on the Mac. The [Mac review](PAPERS_LEDGER_REVIEW/paper2.md#how-to-check-the-proposed-transfers-before-choosing-them) now checks for shared samples and compares the views with saved Pruned inputs. Verify the inputs on ARC before selecting directions.

**Additional checks on 28 December.** The [transfer check](PAPERS_LEDGER_REVIEW/paper2.md#how-to-check-the-proposed-transfers-before-choosing-them) reproduced 18 shared views across nine proposed directions. The [reaction check](PAPERS_LEDGER_REVIEW/paper2.md#reaction-yields) now checks that both models used the same number of features and recalculates overlap on all five folds. Both need the ARC files. No transfer or reaction views were selected.

**Previously identical molecules · 28 December.** The [Paper 2 report](PAPERS_LEDGER_REVIEW/paper2.md#does-the-prediction-improve-for-the-molecules-the-hybrid-tells-apart) checks the change in RMSE on the same held-out molecules the new features tell apart. It uses the existing fits. Local checks passed on artificial data. LogD, Caco-2 and hERG Ki still need the choice of partner features and the real results.

**Reaction prediction · 28 December.** The [Mac test](PAPERS_LEDGER_REVIEW/paper2.md#reaction-yields) detected changes to four saved RMSEs that previously passed. A restart repeated only the affected fold. These checks used artificial yields. No production comparison was opened.

### Paper 3 similarity and noise

**29 December · on hold.** Wait for the [Cliff settings review](PAPERS_LEDGER_REVIEW/paper3.md#coefficient-review-before-production) of all similarity and distance coefficients. Check the effect on saved results and on shared Paper 2 calculations before release. The hold includes S01 and MoleculeACE. Keep the existing private results.

**29 December · [Reviewing the first 124 calculations](PAPERS_LEDGER_REVIEW/paper3.md#can-the-fold-0-review-miss-a-gain).** The Mac report now shows where a setting helped even if the gain appears after a recommendation to consider removing it. It checks the saved work again before printing. No decision or change to the queue follows from the report.

**29 December · [Noise searches and repeat measurements](PAPERS_LEDGER_REVIEW/paper3.md#did-the-prediction-use-the-features-the-search-selected).** On the Mac, all three searches now match a fresh fit when training features change. All five hERG IC50 experiments kept scaffolds together and both selected models met the sample limits. The Mac check verified the graph kernel in ten outer and 50 inner folds, all 12,008 measurements and 301 curator flags. ARC still needs a check of all ten representations and five views for augmentation together. The local worker now checks the split for the molecule means before fitting the later folds. No noise jobs were opened.

**28 December · Mac.** The [prediction check](PAPERS_LEDGER_REVIEW/paper3.md#did-the-prediction-use-the-features-the-search-selected) now follows all seven selected hybrids through to the features used by the models on an artificial example. Previously the SVM lost four features in one hybrid and changed features at the same width in another. The kNN hybrid is now built with kNN for both models. ARC verification is still outstanding.

**28 December · [Which hybrid reaches the comparison?](PAPERS_LEDGER_REVIEW/paper3.md#which-hybrid-captures-similarity)** The Mac now tries all requested methods in the two unrestricted searches on hERG Ki, Caco-2, QM9 gap and LogD. On artificial data, one winner changed from 15 features to 11 when rebuilt. The repair restored all 15. This comparison is still closed on ARC.

**Section 3.** Check the 30 prediction tasks, including all three QM9 properties, separately from Paper 2. Verify the six similarity comparisons, the two comparisons of similarity measures, the separate ChEMBL and MoleculeACE results and the five experiments on noise. Check the settings, actual outputs and [result readers](PAPERS_LEDGER_REVIEW/results.md#paper-3). A missing score must remain distinguishable from a measured zero.

**Resuming C04 and S01.** The [hERG Ki check](PAPERS_LEDGER_REVIEW/paper3.md#which-s01-results-can-a-retry-keep) reused all 24 saved S01 results on the Mac. After C04 reached its limit during feature importance, I added [recovery by method and fold](PAPERS_LEDGER_REVIEW/paper2.md#c04-before-the-hybrid-searches) on the Mac. The [ARC checks](PAPERS_LEDGER_REVIEW/results.md#herg-ki-distances-on-arc) finished both experiments. The second command verified C04 without repeating it. Neither experiment has a production score.

**S01 can run before the hybrid searches.** The [two historical questions](PAPERS_LEDGER_REVIEW/paper3.md#which-distance-results-can-be-compared) are resolved. The Mac check on hERG Ki reused all 44 saved measurements after interruption, completed the remaining six and verified the final comparison. S01 still needs production scores on ARC.

**Before reading the similarity results.** The [Mac report](PAPERS_LEDGER_REVIEW/paper3.md#distance-and-prediction) now shows the nearest-neighbor setting chosen on the other folds, the option counts and which model selected the features. It checks the actual feature weighting against the request. Check these on the first ARC output. The extra selection rule for S05 and the weighting settings for S10 are still open.

**Checking the scores · 27 December.** The [Mac check](PAPERS_LEDGER_REVIEW/paper3.md#can-the-summary-reproduce-each-score) now checks the prediction metric across all 30 tasks. S09 recalculates the comparisons from the saved S02, S05 and S08 results. The ledger and analysis agreed on 422 comparisons in an artificial LogD example. S02, S05, S08 and S10 also check the actual counts against the cap and the available donor features. Verify the first ARC result separately.

**Waiting for Full · 27 December.** The [Mac check](PAPERS_LEDGER_REVIEW/paper3.md#checks-before-starting-the-noise-experiments) removed an unnecessary wait for Full from the ChEMBL activity cliffs, both similarity measure comparisons and the later noise calculations. Verify the same order on ARC with Pruned selected.

**Checking the DNN on the Mac · 28 December.** The [separate DNN search](PAPERS_LEDGER_REVIEW/paper3.md#did-the-prediction-use-the-features-the-search-selected) now keeps the features selected with the requested internal evaluator. The binary prediction check also passed across all eight budgets. Both checks used artificial data. Verify the same comparisons on ARC before opening noise experiments.

**Before using the noise scores · 28 December.** The [Mac checks](PAPER3_IMPLEMENTATION/07_progress.md#28-december-2026--verifying-n43-and-n44-scores) rejected 18 altered copies of artificial training and cleanup results. Verify the actual scores on ARC. The two N43 comparisons that can tune model settings still need a decision.

**During monitoring.** Verify the 124 standard noise calculations on fold 0 of hERG Ki, Caco-2, QM9 gap and LogD. They are part of the 800 initial noise calculations. Bring these results here for review as soon as they pass. The [later 800 calculations](PAPERS_LEDGER_REVIEW/results.md#can-we-detect-and-correct-noisy-labels) can start automatically once the matching results and other requirements pass. The queue order gives the earlier work priority. There is no separate switch that waits for Adelaide to read the results.

**Recovering a missing fit · 27 December.** [Four artificial examples](PAPERS_LEDGER_REVIEW/paper3.md#missing-fits-and-scores) covered the cutoff sweep, both kinds of clipping and repeated measurements. Each restart restored only the missing fit. The [additional checks](PAPERS_LEDGER_REVIEW/paper3.md#what-can-go-wrong-even-when-the-total-matches) rejected 25 damaged copies, including comparisons removed from the scores and the list of expected work. Check these on ARC when the first results arrive.

**Fold 0 review on the Mac.** The report and the ledger now agree on when a changed or missing record prevents a score from being used. On a temporary LogD example, both require the search to use the matching training labels, the same uses for the hybrids and the same augmentation choices. The [review checks](PAPERS_LEDGER_REVIEW/results.md#can-we-detect-and-correct-noisy-labels) passed locally. The live results still need checking.

### Activity cliffs

**The [separate activity-cliff comparison](PAPERS_LEDGER_REVIEW/paper3.md#activity-cliffs) has 27 assignments on ARC.** Slurm accepted array `14413218` for nine folds across hERG Ki, ADME RLM and ADME HLM. The 28 December report showed three main calculations finished interactively on hERG Ki and all 27 assignments still waiting. Keep their jobs separate from the 135 waiting Papers jobs. [Check the original results before a spare job takes Papers work](PAPERS_LEDGER_REVIEW/results.md#how-can-a-spare-allocation-reach-papers).

**The cleanup comparison can be reviewed separately.** The [26 December record](PAPER3_IMPLEMENTATION/25_AC_completion.md) lists all 24 standard N44 calculations as pending. Once verified, the six results on each of the four representative tasks are enough to review the detector and cleanup for criterion 4. These 24 already count towards the 124. The [separate review](PAPER3_IMPLEMENTATION/23_AC_ledger_checks.md#standard-cleanup-review-for-criterion-4--26-december-2026) makes no choice of detector or cleanup.

**Prediction intervals.** The [26 December record](PAPER3_IMPLEMENTATION/07_progress.md#26-december-2026--criterion-6-local-settings-complete) and [local file](tests/experiments/cliffs/CLIFF_SETTINGS.json) now agree on ten calibration folds, two groups per measure, seed 42 and the three prediction inputs used for the cleanup comparison. Each definition supplies its own similarity criterion. Withhold unsupported intervals and report how often intervals were available. Check coverage and width at 80%, 90% and 95% on the same eligible molecules.

**What remains.** The [combined review](PAPER3_IMPLEMENTATION/23_AC_ledger_checks.md#joint-review-on-26-december-2026) reports 306 local tests passed. Review the shared coefficients and hybrids when the F42 results are available. The local settings for substitutions and intervals still require the shared coefficients and verification on ARC. For intervals, check both molecule lists and the identity of the training pairs. Test the final settings and saved results on ARC. Keep the interval comparison in Paper 2 separate.

**[MoleculeACE restart](PAPERS_LEDGER_REVIEW/paper3.md#resuming-the-independent-moleculeace-comparison).** The Mac kept all 650 comparisons on one real target and repeated only the damaged target in the retry tests. On ARC the private comparison passed on all 30 targets. The separate hybrid and model checks remain outstanding.

The [AC checklist](PAPER3_IMPLEMENTATION/25_AC_completion.md) records the decisions and evidence. The main ledger must match the same coefficients, representations, folds and output definitions. The [six comparisons](PAPERS_LEDGER_REVIEW/results.md#activity-cliffs) include the three additions absent from the ARC revision. Keep the independent MoleculeACE benchmark distinct from the framework checks. Check recovered measurements and the standard cleanup results before using Cliff put-back.

### Pretraining

**Section 4.** At 05:37 UTC on 29 December, 41 of 55 comparisons were verified. All 14 unfinished comparisons were eligible. Use `--folds pretraining` to see [every task and fold](PAPERS_LEDGER_REVIEW/pretraining_folds.tsv) or `--task chembl_qsar_fxa` to see both searches on Factor Xa. The nine timeouts cover hERG IC50 folds 0–4, LogD folds 2 and 3, D2 fold 4 and Factor Xa fold 1. All five first attempts are for the QM9 gap. The 220 planned training calculations have no verified production results in the reports reviewed. Reconcile the separate older 55 searches before treating any of them as additional work. Keep [the four objectives, input checks, recovery and conditional paper comparison](PAPERS_LEDGER_REVIEW/results.md#pretraining) together.

**[Restart check on the Mac](PAPERS_ARC_NEXT.md#concurrent-interactive-work).** The Reduced comparison reused all 14 saved scores and ran the two missing settings. The real ARC retries still need checking.

**Checking the predictions · 27 December.** The earlier reports lacked individual predictions. The Mac worker now saves them and checks RMSE. The [local check](PAPERS_LEDGER_REVIEW/inputs.md#can-the-saved-predictions-reproduce-each-score) reproduced all 35 scores across four artificial examples and rejected 105 damaged copies. Check the first real result after reconciling the separate pretraining changes on ARC.

## What has to be true before only monitoring remains

**The production plan has now been compared with the list. The new priority order made all 14 remaining pretraining comparisons eligible.** Check the following separately for each group of results. Work that has passed can proceed independently where the ledger allows. A late dataset only delays comparisons that use it.

- [x] **Identify the results.** Match [25 Paper 2 and 22 Paper 3 comparisons](PAPERS_LEDGER_REVIEW/results.md) against both versions of the plan. List tentative studies, analysis of earlier results, pretraining, sequence models and all 18 Step 2 briefs separately.
- [x] **Match the analysis plans.** Both Mac readers expect [all 2,757 planned calculations](PAPERS_LEDGER_REVIEW/results.md#checks-on-the-list). Four Paper 2 comparisons still lack planned calculations. The live plan and actual results need separate verification.
- [x] **Count the [195 original folds](#where-are-all-195-folds).** The dated count separates verified folds, running searches, first attempts, retries after time limits, missing views and failed searches.
- [x] **Check earlier results.** The first 55 original Pruned folds passed, including Mpro fold 0 and all five hERG Ki folds. The three QM9 builds and hERG blocking passed file and header checks.
- [x] **Check the four finishes since 05:37 UTC.** Mpro fold 1, Doyle plates fold 0, Factor Xa fold 0 and MDR1 fold 3 [passed at 12:11 UTC](#saved-results-on-arc).
- [x] **Reconcile the 48 claims with Slurm.** At 04:27 UTC all 48 were eligible after timeouts. For subsequent starts, see [the latest counts](#are-enough-jobs-waiting).
- [x] **Include every Pruned method.** All 505 searches are in the December plan. The first capped and uncapped results passed the score check on DDG combined fold 0.
- [x] **Check waiting jobs after submission.** The [latest report](#are-enough-jobs-waiting) matched 322 ready calculations to 377 waiting jobs. Recheck as more work opens.
- [ ] **Check the similarity and distance coefficients across Paper 3.** Receive the Cliff settings review. Compare saved inputs and outputs before opening any affected calculation. Check C04 separately.
- [x] **Compare the available budgets.** Account for [all 39 tasks](PAPERS_LEDGER_REVIEW/budgets.md) and add the budget review to Step 5. December timings cover 16 tasks.
- [ ] **Check larger winners in prediction.** Compare on each task’s own training folds. Plan C33 with Pruned for each selected dataset. The [four recommendations](PAPERS_LEDGER_REVIEW/budgets.md#first-recommendations-for-the-39-current-tasks) would need six more comparisons, two each for Caco-2, LogD and hERG blocking. EGFR has all five. Review augmentation separately. Keep the exact 5,000 score and time open. Revisit the 23 tasks awaiting December timings.
- [ ] **Keep new initial sweeps to reviewed S tasks.** Wait for the T defaults and a separate release. Confirm the approved inventory and a real isolated fit before deployment.
- [x] **Identify alternatives for all 16 failed antibody folds.** The ARC checks matched the latest attempts and found finite alternatives. This is diagnostic evidence only.
- [x] **Check the proposed worker with the nine local ARC changes.** The private copy read all 129 completed calculations and matched the 16 failures.
- [x] **Verify saved FLAb predictions.** ARC found 4,746 of the 7,020 distinct sequences in the 03:58 UTC check on 29 December. Adams binding subsequently finished. Three builds remain.
- [ ] **Remove known causes of lost work.** Check the [revised worker](PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes) separately on ARC. Install only when no active or unconfirmed Papers job uses the checkout. Confirm the installed code. Check complete antibody searches, the first QM9 and hERG blocking fits and FLAb restarts. Confirm that retries resume the right saved work and keep the previous attempts.
- [ ] **Resolve choices that can change results first.** Verify that both papers read Pruned and Reduced as specified. Use all three agreed methods wherever donors are available. Check which training samples determine the Reduced settings and when fitting the networks stops. Check the separate choices for each affected experiment. Leave everything else running where possible.
- [x] **Compare the live plan with the list.** All 3,876 saved names matched. The report identified 750 missing entries and the four conditional Paper 2 omissions.
- [ ] **Check the additions before opening work.** Review the [missing calculations](#which-results-are-missing). Keep prior scores, inputs, attempts and unfinished work. Confirm that the code used by existing and new workers matches the approved work.
- [x] **Verify Crop and C01 on ARC.** The first ordinary Crop fit and C01 on CDR L3 passed in [the private check](PAPERS_ARC_NEXT.md#check-crop-c01-and-pruned-scores-together). Live release remains separate.
- [x] **Check C04 and S01 on hERG Ki.** Both private results passed on the same five folds. The worker confirmed the Mac used different folds. Keep the results separate.
- [x] **Verify the private MoleculeACE comparison.** All 30 targets passed after the earlier time limit. Preserve the 30 input files and the separate private result.
- [ ] **Verify each kind of work on ARC.** Check the first real result, a restart and the corresponding analysis against the correct samples, settings, scores and times. On hERG Ki, uncapped selected ten added features and capped correctly kept zero. A capped example with positive additions passed on the Mac. The same check on ARC remains open. Keep examples separate from paper results.
- [ ] **Check what workers can take next.** Check each dependency, the order of work and coverage after each opening. Verify the memory, time and device each calculation needs. A job must be able to take the intended work. Recalculate the shortfall before adding jobs.

**During monitoring.** Read completed results, track whether slow jobs are progressing, check saves before timeouts and check retries. Bring the [124 initial noise results](PAPER3_IMPLEMENTATION/09_brief_for_codex.md#c1-representative-datasets-run-fold-0-first) here for review when available. Continue checking the queue. Revisit late datasets when their inputs are available. Before publication, reproduce the tables and figures on the final task lists.

[How this list was checked](PAPERS_LEDGER_REVIEW/results.md#checks-on-the-list) · [Where the evidence came from](PAPERS_LEDGER_REVIEW/chats.md) · [Earlier notes, preserved for reference](PAPERS_LEDGER_NOTES_2026-12-25.md)
