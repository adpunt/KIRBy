# 07. Progress

## 2 January 2027 · Six failed ARC allocations before opening Paper 2

A2 and G in progress. At 19:57:24 UTC Slurm confirmed no active Papers workers. Six earlier allocations had failed. The ledger still marked the six searches running. The 377 waiting jobs covered all 319 ready calculations. The [updated command](../PAPERS_ARC_NEXT.md#inside-the-arc-session-for-paper-2) at `cc1e95d9` reads the separate Slurm counts before asking the installer to check actual jobs again. The [status test](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx383f.log) allowed FAILED and TIMEOUT and stopped for a running worker or absent confirmation.

The [eight local checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx387d.log) used the command at `cc1e95d9`, the worker at `86bad413` and the progress reader at `f60bfb6d`. With six simulated ended claims, the ledger offered 12 C01 calculations and 23 C04 calculations. General workers took both experiments. Repeating the opening preserved the settings and all attempts. No live opening is confirmed. The [master list tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx386a.log) include refusal on login nodes before claiming work. All 70 checks passed.

The earlier [group check](../PAPERS_LEDGER_REVIEW/antibodies.md#flab-adams-binding-on-2-january) missed all ten reported Adams binding failures. The comparison now uses the complete search name including the AUROC suffix. The [25 private tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx385b.log) preserved the installed checks before a worker takes a retry. The [December commands](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx385a.log) passed 161 checks. Current ARC samples and predictions still need verification. No retry, change to job order or Paper 3 release.

## 2 January 2027 · Opening C01 and C04 in the December ledger

A2 and G in progress. Adelaide asked to open Paper 2 and keep the existing general workers. At 19:00 UTC, ARC had six active workers, 320 ready calculations and 377 waiting jobs. The [Paper 2 preview](../PAPERS_LEDGER_REVIEW/paper2.md#which-tasks-have-enough-pruned-results-for-paper-2) reported no live Paper 2 work. All 83 recorded Pruned searches passed individual checks by 19:08:41 UTC. Four tasks had every required method on all five folds.

The [opening command](../PAPERS_ARC_NEXT.md#open-the-checked-paper-2-experiments) at `21358d32` waits in the interactive session for earlier workers to finish. The installer checks the local edits, jobs and saved scores before updating `1e8bd145` to `86bad413`. The command then checks CDR L3 for C01 and hERG Ki for C04 separately. The [progress reader](../PAPERS_ARC_NEXT.md#check-paper-2-progress) at `f60bfb6d` distinguishes individual openings from opening the whole paper. The ARC result of the opening is still needed. No change to the queue, C02, C33, Paper 3, initial sweeps or retries was requested by these commands.

The [local example](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx380b.log) offered C01 on 12 tasks without a DNN and C04 on 23 regression tasks. General workers claimed each experiment without naming a task. The saved attempts and four Ginkgo pauses stayed unchanged. A combined test run hit the local time limit. The [117 worker checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx379c.log) and [112 other checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx379e.log) passed in separate runs. All [63 master list checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx381d.log) passed after updating the scores.

The [private DDG check](../PAPERS_LEDGER_REVIEW/searches.md#ddg-combined-failed-attempts) reads only failed comparisons with the original code. [Seventeen local tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx381a.log) passed. Constant predictions and fit exceptions gave the same earlier error in artificial examples. The two repeated errors on ARC still need a diagnosis. A general worker started on a login node for DDG fold 1. [The updated launcher](../tests/slurm_scripts/papers_worker.sh) stopped all three simulated login hosts and kept the compute hosts working. [All 24 checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx382c.log) passed. The launcher change at `64af230a` is separate from the earlier worker in the Paper 2 command.

## 1 January 2027 · Paper 2 eligibility with other searches still running

A2 and G in progress. Adelaide asked “can paper 2 experiments be run for the datasets with pruned results?” The [ARC preview](../PAPERS_ARC_NEXT.md#preview-paper-2-on-arc) reads the installed ledger. The saved switches and the preview use the same ledger reading. No settings, attempts, results or jobs change.

At `1e8bd145`, C01 and C04 can read the views before Pruned finishes. C02 needs all five folds of every required method on the same task. [Six local checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx375oldb.log) passed in 16.28 seconds. A fresh process using artificial scores offered C02 and C33 together for the four tasks with complete Pruned results on 31 December. [The task report](../PAPERS_LEDGER_REVIEW/paper2.md#which-tasks-have-enough-pruned-results-for-paper-2) distinguishes a preview from approval for prediction. The current ARC reading is still needed.

The [December and master list checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx375b.log) passed 215 tests in 32.92 seconds. The [shared checkout](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx375repo.log) passed 240 reader tests in 25.17 seconds. The checks overlap. The 1 January queue reading changed during reporting and showed no uncovered work. Paper 3 remains closed pending the coefficient review.

## 31 December 2026 · One general worker for queued jobs and interactive sessions

A2 and G in progress. The earlier proposed Crop addition could start a worker with a named fit. [Enrolment](../PAPERS_LEDGER_REVIEW/crop_arc/enrol.py) at `7a050fbd` leaves the fit pending and rejects preview IDs from the earlier command. The [short ARC reader](../tests/slurm_scripts/papers_december.py) at `d6e52643` keeps detailed output in private reports. The earlier `crop-status` was a read-only check. The interruption leaves package availability unconfirmed. [Tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx372d.log) passed for the reader, general claims, interruption and repeated requests. The [master list](../PAPERS_TONIGHT.md) at `45c8a9fa` gives both kinds of worker only the run directory. [Batch arguments](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx370d.log) in a private ledger with simulated Slurm and 64 GiB took Crop once. QUANT classified 1,046 of 1,439 correctly in 12.84 seconds. [The interactive command](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx372e.log) took the same fit once in a separate private ledger. It gave the same score in 13.42 seconds. The earlier 39 tasks were unchanged.

ARC reported 12 active workers and 377 waiting for 331 ready calculations. Keep every job. ARC verified all 78 completed Pruned searches. Private Crop and C01 checks passed. No live Crop fit was enrolled. Let the earlier workers finish before changing the checkout. Then check the worker and review the proposed settings before adding any work. Keep Paper 3 closed during the coefficient review.

## 31 December 2026 · C01 scores in the combined ARC report

A2 and G in progress. The [combined command](../PAPERS_ARC_NEXT.md#check-crop-c01-and-pruned-scores-together) at `47af556e` reports the range of mean held-out AUROC across CDR L3 views for each model. In a [simulated failure](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx362a.log) of the Pruned check, the earlier report omitted both the scores and the way to check Crop separately. [Repeating the check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx362b.log) showed both and kept the error visible. [232 local tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx362d.log). Both commands passed Bash syntax checks. ARC verification is pending. No change to the deployed worker or ledger.

## 31 December 2026 · Added features on each inner fold and Crop queue coverage

A2 and G in progress. The [December reader](../PAPERS_ARC_NEXT.md#verify-pruned-scores-and-times) at `054ce5b4` includes verified feature counts for every tied capped and uncapped winner. The [two hERG Ki examples](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx360c.log) gave counts on all ten inner fits. In [simulated results from the earlier worker](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx360e.log), all 320 counts matched and all 29 files were unchanged. The [private Crop queue check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx359a.log) counted one pending fit, none after a pause or completion. [221 tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx361c.log). The combined ARC check and the live worker update remain pending. No production fit opened.

## 31 December 2026 · Crop inputs for the additional classifiers

A2 and G in progress. [The independent check](../PAPERS_LEDGER_REVIEW/crop.md#which-additional-sequence-comparisons-are-compatible) at `c9f85632` preserved all 660 Full requests and checked each possible starting view with each compatible complete addition on the proposed splits. [The Mac check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx358c.log) kept F41 alternatives and source comparisons separate. [58 tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx358e.log). The ordinary ARC check remains pending. No production fit opened.

## 31 December 2026 · Larger training winners and held-out scores

A2 and G in progress. The [October comparison](../PAPERS_LEDGER_REVIEW/budgets.md#did-larger-requests-improve-held-out-predictions) at `7bd9689e` checks the two sets of fits separately. [All 13 source files matched](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/oc356.log). Of 13 wins above 2,000 across models, eight improved on held-out samples at the requested budgets. Seven had matching first and second hybrids and four improved. The two comparisons disagreed on LogD fold 1. The [173 Mac tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx357b.log) include changing a held-out score without changing the winner. No new fit or setting. Each selected task still needs a check on the current training samples.

## 31 December 2026 · One ARC session for Crop, C01 and saved scores

A2 and G in progress. In [one private Mac ledger](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx353b.log), the ARC code at `1e8bd145` rejected the ledger with one Crop fit. The proposed `86bad413` verified the fit, leaving all 11 files untouched. Keep the active checkout unchanged. The [combined command](../PAPERS_ARC_NEXT.md#check-crop-c01-and-pruned-scores-together) checks the first ordinary Crop request, C01 on CDR L3 and the saved Pruned scores in separate copies. [212 local tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx353d.log), including independent failures and interruption. The printed commands match the guide and passed Bash syntax checks. ARC verification remains pending. No release, settings change or submission.

## 31 December 2026 · Pruned scores by method

A2 and G in progress. The [00:52 UTC count](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ag351.log) gives 75 of 505 searches recorded complete, with every required method recorded on 25 of 195 folds. The previous ARC check verified 24 folds. The [score check](../PAPERS_ARC_NEXT.md#verify-pruned-scores-and-times) reads each completed search, including results on folds with other methods still pending. Only matching folds can supply a winner across methods. A [local test](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx352c.log) used five synthetic results from the ARC version of KIRBy. Only the DDG example qualified for comparison. All 29 files were unchanged. [186 tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx352e.log). The recent DDG additions and Caco-2 originals still need verification on ARC. No live changes or submissions.

## 31 December 2026 · Similarity in two nucleotide training folds

A2 and G in progress. [H3K27me3 and promoter TATA](../PAPERS_LEDGER_REVIEW/searches.md#nucleotide-similarity-searches) each had one training split where the first part contained only one chromosome. All 19 similarity scores were undefined there. On the first part with at least two chromosomes, all 19 scores were finite and all 81 pairs could divide ten features. These Mac checks address feature allocation only. The [ARC reader](../PAPERS_ARC_NEXT.md#run-without-the-chat) compares the saved labels, groups, folds and ordered features. [149 tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx350d.log) passed. Only H3K27me3 has a reported failure on ARC. The split choice remains open. No change to search settings or retries.

## 31 December 2026 · BEANS CPU checks

A2 and G in progress. [Registration](../PAPERS_LEDGER_REVIEW/beans.md) now covers both BEANS tasks. The seven diagnostic fits passed with simulated job and memory on the Mac. A repeat read the saved fits without altering any of the 102 files. The [141 tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx349f.log) covered interactive work, private ledgers, BEANS and installation. [100 checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx349g.log) covered the December commands and diagnostic requests. The [ARC command](../PAPERS_LEDGER_REVIEW/beans.md#arc-interactive-check) uses the archived calls in an isolated checkout. The live installation choices are unchanged. Both tasks await ARC verification. No server commands or live changes.

## 31 December 2026 · Crop packages and completed fits

A2 and G in progress. The [optional ARC check](../PAPERS_LEDGER_REVIEW/crop.md#optional-crop-status-on-arc) separates live fits from proposed fits. All six imports passed on the Mac. In a separate Mac ledger with the required packages, 540 of the 660 proposals could run without external encoder files and all 660 with those files. The [143 tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx347h.log) passed. The status check uses an isolated copy of `4d274f9d`. The proposed first worker remains `86bad413`. ARC confirmation is pending. No live changes or submissions.

## 31 December 2026 · Crop validation inputs

A2 and G in progress. [The Mac check](../PAPERS_LEDGER_REVIEW/crop.md#which-crop-fits-can-be-compared) at `d04153d6` built 18 of 22 Crop inputs and matched 34 of 53 possible additions on each of five training folds. Four settings require trained encoders. Of the 660 proposed fits, the separate local trial had one verified result. The [117 tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx346g.log) passed. ARC verification of the ordinary request remains pending. No production settings, attempts or jobs changed.

## 31 December 2026 · RoBo6 comparisons in the initial sweep

A2 and G in progress. [The shared checks](../PAPERS_LEDGER_REVIEW/inputs.md) verify the required additions on each training fold and keep published test results separate. [117 tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx345i.log) at `2cd2b6ae`. The [private audit, report and preview](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx345j.log) verified three local fits on the same 23 validation samples and kept all 39 existing tasks. The worker classified 9 correctly from 21 features, 9 from mean phase and 10 from their combination. These are diagnostic results. The corresponding ARC fits are unverified. The ordinary Crop check remains first. The pinned Crop worker, December ledger and queue are unchanged.

## 31 December 2026 · First Crop fit in the December ledger

A2 and G in progress. [The proposed first request](../PAPERS_LEDGER_REVIEW/crop.md#adding-the-first-checked-crop-request) has a 10,800-second fit limit. A separate Mac ledger kept all 39 existing tasks, added one CPU fit and verified 1,046 of 1,439 validation predictions correct in 10.15 seconds. Running the command again read the one saved attempt. The [128 checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx344b.log) of the master list and December commands passed with simulated job reports. [Reader `7838b9f4`](../PAPERS_ARC_NEXT.md#first-crop-check-on-arc) checks the ordinary ARC fit before offering installation or a preview. The first ARC result on job 14441923 used the diagnostic fit. Verification of the ordinary fit on ARC remains pending. No production fit, experiment, retry or new job was released here. Paper 3 stays closed for the coefficient review.

## 31 December 2026 · ARC folds, first experiments and CPU checks

A1, A2 and G in progress. [ARC at 00:52 UTC](../PAPERS_TONIGHT.md#arc-progress) recorded 75 complete Pruned searches out of 505 planned. All 71 previously checked originals passed. Two other originals on Caco-2 and both DDG additions on fold 0 still need score checks. Ten jobs were active. All 336 ready calculations matched waiting jobs by memory and time limit. Of 378 waiting jobs, 42 had no separate calculation yet.

- [Grouped prediction](../PAPERS_LEDGER_REVIEW/antibodies.md#capped-and-uncapped-searches-on-30-december) on ARC job 14441923 confirmed the split error in all nine Ginkgo searches with added features. Four can retry automatically after resuming. Five need another attempt approved. All four tasks stay paused. ARC still used `1e8bd145`. The 16 original failures remain separate.
- [Chromosome groups](../PAPERS_LEDGER_REVIEW/searches.md#nucleotide-similarity-searches) in the six existing vector tasks. In 2 of 150 inner training sets, similarity used samples from just one chromosome. H3K27me3 failed on fold 1. The risk on promoter TATA fold 2 remains unconfirmed on ARC. The [reader](../tests/slurm_scripts/papers_december.py) compares five checksums per task. The choice of another part of the training split remains open. No changes to scores or splits.
- [C01 on CDR L3](../PAPERS_ARC_NEXT.md#check-c01-on-cdr-l3) can run privately with four CPUs and 16 GiB. ARC verification remains pending. The other experiments keep their existing resource checks. Paper 3 remains closed for the coefficient review.
- [Crop](../PAPERS_LEDGER_REVIEW/crop.md#first-10800-second-key-on-arc) used the private CPU worker on job 14441923. The raw QUANT example with 200 trees classified 1,046 of 1,439 validation samples correctly in 25.84 seconds. Only one of 660 checked requests ran. No new initial fits opened. The Mac preview checked the 10,800-second time limit and the separate time needed for setup and readback.

[Local checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac27/verification.log) include `gx332a–d`, `pr331b`, `gx333b`, `nc31a,b` and `gx334a,b`. No job, attempt or shared setting changed.

## 30 December 2026 · Grouped prediction during augmentation

A1 and G in progress. At 08:34 UTC, two capped searches stopped on 92 training samples in two groups. [Diagnosis and checks](../PAPERS_LEDGER_REVIEW/antibodies.md#capped-and-uncapped-searches-on-30-december) cover Ginkgo HIC and AC-SINS, including four small local searches that resumed from saved scores. Worker `f7c4936a` uses one fold per available group up to the existing limit. [ARC verification](../PAPERS_ARC_NEXT.md#check-the-augmentation-split) is pending. Reader `42e3db32` can check the inputs while older workers are busy. The 16 original failures remain separate. Paper 3 stays closed for the coefficient review.

ARC confirmed pauses on HIC, AC-SINS, colloidal stability and titer. Their 60 Pruned searches included 10 complete, 31 pending and 19 failed. Ten failures were original searches. The two logs above establish the cause for two of the other nine. The first ARC check stopped at the CPU requirement. Worker `d3ae8fcd` checks one job with Slurm and uses one CPU for the grouped predictions. Reader `02a61936` prints counts by task and the waiting jobs. Mac checks passed for missing shell CPU counts and a simulated 16G session. [Verify on ARC](../PAPERS_ARC_NEXT.md#check-the-augmentation-split) before resuming. No change here to jobs, attempts, live code or settings.

All 120 local checks produced finite out-of-fold predictions with the training groups intact. [Checks by task](../PAPERS_LEDGER_REVIEW/antibodies.md#capped-and-uncapped-searches-on-30-december) cover five outer folds and four inner folds on each Ginkgo and Adams task. Local augmentation features were available on five tasks. Adams expression still needs the check with augmentation features on ARC. No additional ARC failure has been attributed to the split.

The [interactive worker](../tests/experiments/papers/arc_allocation.py) can read the current ARC job's memory when the shell omits both Slurm memory limits. A private check with a simulated 64 GiB job confirmed the same limit in the worker and the code that checks fit memory. The isolated worker passed 188 checks (`gx324b.log`). The updated reader passed 52 checks (`gx325a.log`). The reader keeps tasks with unexplained augmentation errors out of the suggested resume command. The Mac tests overlap. ARC installation and verification remain pending.

## 25 December 2026 · Ledger and comparison checks

**HER2 by mutation count.** The [five comparisons](../PAPERS_LEDGER_REVIEW/paper3.md#her2-by-mutation-count) reuse the held-out predictions. N43 and N44 at `17c9bbdf` passed 223 local checks with the surrounding noise experiments. S05, S08 and S10 at `52d81a0f` passed 182 checks with the similarity experiments. Two separate checks of the local HER2 files found 43 test groups by fold and mutation count per task. Six binary groups held one class each and have no defined AUROC. The 25 binary inner folds all had both classes and many sequence groups. The existing exclusion cites a different grouping rule. Verify actual representation scores and resolve this discrepancy before changing the search. Match the saved results to the analysis and the first ARC examples.

**Training groups.** [The choice for prediction fits](../PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training) remains open. Shared code at `726ac0f0` can pass groups through removals and restorations. The 123 local checks passed. N43 to N47 still need [checks of each fit and the saved scores](../PAPERS_LEDGER_REVIEW/paper3.md#which-samples-stop-a-neural-network-from-training). The prediction fits on ARC have not changed.

**In progress.** [Full list for Paper 3](../PAPERS_LEDGER_REVIEW/paper3.md) · [ARC instructions](../PAPERS_ARC_NEXT.md) · [Chat assignments](../PAPERS_LEDGER_REVIEW/chats.md). These are local implementation checks. The last confirmed production code was `b0ea8b23` at 19:13 UK time, with no Paper 3 production result verified.

- **N43.** The regression comparisons still call the tuner on the original and damaged labels. The preview identifies the 24 regression tasks. Resolve this conflict with fixed settings before release. The extra DNN search can also have no importance method in common with Reduced. At `20fd5373` the worker and preview check the available methods before an attempt. The ordinary Reduced checks remain separate. The two groups of queue tests passed 24 and 21 checks. The combined worker and search checks passed 54.
- **N43 to N45.** The ledger keeps the six two-class noise calculations visible and waiting on three-class HER2 (`7737385f`). N45 saves detector decisions for the three two-learner settings and checks sample identity and grades (`cedee9ed`). Check the first real detector result and its restart.
- **N47.** The fit on damaged labels with the original selected features completes the four combinations where all fits exist (`faa85991`). Local checks passed for the writer and Mac reader. Earlier results missing the fourth fit stay incomplete.
- **Training groups.** The audit found neural network fits that can separate related training samples for early stopping. Trace each changed sample set and the [saved evidence](../PAPERS_LEDGER_REVIEW/paper3.md#which-samples-stop-a-neural-network-from-training) before opening the noise experiments. The effect on scores is unmeasured.
- **Still separate.** HER2 reporting on ARC, similarity by model, the activity cliff decisions and three comparisons absent from the ARC plan remain open. Review the first 124 standard results during monitoring. The separate 800 calculations on folds 1 to 4 still wait for that review.

The implementing chat's own record. Updated after each finished piece of code, so a summary of the
chat loses nothing. One line per item of `06_brief_for_the_implementing_chat.md`.

Status words: not started / in progress / done. Done means the code was run and checked against the
brief, not only written.


## 25 December 2026 · Check saved inputs and recover original scores

- **H3 search summaries.** The old reader inspected only the last 65,536 bytes. Job 14323504 had valid summaries outside that window on folds 0, 1, 3 and 4. All five passed the ARC input, score and winner checks. [Recovery](../tests/experiments/papers/recover_search_summary.py) previews only this error after exit zero and verifies the saved scores again before writing. A reviewed correction retains the attempts, timings and previous error. The local example with all five measured log distances recovered four and left fold 2 unchanged. Fourteen focused checks passed against the submitted code. No ARC ledger change confirmed.
- **Paper 3 similarity.** S02, S05, S08 and S10 check the values and order of the views, labels, groups, splits and augmentation inputs on restart. S08 also checks the stored means and scores by budget against the saved fits. S09 refuses to summarise mismatched search choices and unreadable inputs.
- **Paper 2.** C01 checks training features and view statistics when reading completed results. C04 checks the reported means against held-out scores on every fold and rejects missing methods. A missing mutual information estimate or maximum likelihood estimate can still be recorded as unavailable.
- **Local checks.** The combined saved result and restart tests passed 120 cases in 16.08 seconds. The warning for a constant input came from the example testing undefined Spearman correlation. The checks used artificial data. They supplied no scores for either paper.
- **Plan coverage.** The final 24 local plan, launch and restart checks passed in 13.85 seconds. Moving C04 from QM9 to another task kept the count unchanged. The report detected both the missing QM9 result and the unexpected calculation. It also caught individual missing folds, distinguished the later noise calculations and reported a wholly absent experiment once.
- **Scheduling.** All 58 local tests of shared builds and scheduling passed. General CPU work uses ARC. A GPU allocation on HTC is an explicit choice for a suitable first view build. A shared build has only one writer. Keep earlier attempts and claims. No server commands or job changes.

## 25 December 2026 · Repeat the opening after a disconnect

A2 and A3 in progress. The [first ARC command](../PAPERS_ARC_NEXT.md) opens C01, C04 and S01 with `tests/slurm_scripts/papers_first_experiments.sh`. It preserves the complete report in a new file each time. Without `--apply` it only runs the report. The five checks in `tests/test_papers_first_experiments.py` used simulated responses and passed, including interruptions during each command.

The ledger code on `4ef2554f` was also checked with the 14:48 counts on synthetic data. A new ledger reader after the Paper 2 change found C01 and C04 open. Repetition opened S01. There were 179 ready calculations, including 73 independent ones. A separate application of both search methods preserved the 3,876 earlier records and brought the total to 4,186. The simulated preview counted 409 ready. The actual queue still requires the ARC report.

## 25 December 2026 · Paper 2 budget comparison

C03 in progress. [The 39 prediction tasks](../PAPERS_LEDGER_QUESTIONS.md#23-how-should-we-compare-feature-budgets-across-datasets) cover 80 combinations of task and model. Groups and the minimum per model remain open. The December plan has no C03 result.

The S3 measurement in `tests/experiments/_shared.py` compared six of twelve synthetic samples with themselves when each had an identical partner. The mean label difference divided by the label range was 0.5 instead of 1. Distinct pairs gave 1 with floating point labels, 128 with unsigned integers and a subtraction error with booleans. The nearest neighbour calculation now excludes each sample by index and uses signed differences. All six examples gave 1. The earlier analysis retains its dimension estimate. The seven C03 descriptors are unchanged on the distinct floating point example.

The result in `tests/experiments/papers/c03.py` identifies the corrected comparison. Readback rejects a file without it. The 24 checks of C03, scheduling and Paper 2 opening passed without warnings. The main searches never call this calculation.

## 25 December 2026 · S01 after a restart

A2 and E2 in progress. Two older examples failed on `1d4a0f10`. One expected S01 to wait for a hybrid. The other counted empty measurements as complete. In `tests/test_papers_task_guards.py` the S01 writer used synthetic data on five tasks. On restart the ledger accepted the two complete files. It rejected a wrong prediction task, a repeated fold and a missing measurement. Before the chosen search, the worker offered S01 once the representations were ready and withheld S02. No change to S01 or its verification.

The separate Paper 2 count of identical vectors could start hERG blocking as well as hERG Ki from a single string. The same error occurred for QM9 and QM9 alpha. `paper2.py` now checks the exact list when scheduling and dispatching, while keeping finished counts readable. The [earlier counts](../PAPERS_LEDGER_QUESTIONS.md#21-which-tasks-still-need-the-count-of-identical-feature-values) inform the open setting. No tasks were selected.

The 71 checks across task selection, restart, Paper 2 opening and Paper 3 inputs passed in 25.17 seconds. The 21 reduced-search checks passed in 51.67 seconds. ARC deployment and the first production results still need confirmation.

## 25 December 2026 · Repeat the December upgrade with the first experiments

A2 and A3 in progress. The local rehearsal at `4792ace7` used the reported counts at 14:48 and artificial inputs. The first attempt wrongly marked the five pending QM9 pretraining comparisons complete. The count check stopped that rehearsal. The corrected example included 41 of 55 pretraining comparisons, 37 of 195 original searches and 31 of 39 builds. Opening only C01, C04 and S01 gave 179 ready including 73 independent calculations. Adding both methods gave 409 ready including 20 on Ginkgo folds with a failed original. The report and repeated settings checks confirmed all 3,876 earlier records unchanged. Seven timeout locations were artificial. No production change was made.

## 25 December 2026 · Paper 2 training and held-out scores from one fit

Cross-paper checks in progress. The [overfitting question](../PAPER_2_OUTLINE.md) needs fitted training scores. C33 saved inner validation, held-out and random-feature scores. The Papers version of `c33_budget_overfitting.py` now requests training predictions for the selected budget from `find_best_hybrid.py`. Prediction uses the model already fitted to give the held-out score. The samples are the entire outer training fold. No additional fit or search is needed. `budget_results.py` checks all four scores against the selected budget and rejects an earlier result without training scores. Other experiments and the main searches retain their original behaviour.

One synthetic outer fold used 64 training samples and 16 held-out samples. With ten budgets, the SVM selected 25 and built 14 features. The saved report reproduced RMSE 0.253864 on training, 0.640903 held out and 0.686010 held out for 14 random features. Inner validation RMSE was 1.428571. In a separate comparison with two budgets all five held-out scores matched the earlier code. The 46 checks for C33 and nested searches passed in 6.88 seconds.

The local Paper 2 analysis previously printed a blank even when given the fitting score. The local writer and review now agree for 16 synthetic comparisons across RMSE and AUROC. The exported HTML, TSV and JSONL retained the four measurements. All 39 report checks passed in 6.38 seconds. The analysis is local to the Mac. No C33 result on ARC is claimed. Check the first production file after its searches finish.

## 25 December 2026 · Reduced searches with both augmentation methods

A2 in progress. The verification test still expected one saved search per fold. The reader now asks for the method to check each database. The updated test checks each request. Five synthetic LogD folds gave the best RMSE to the original search on one fold, capped on two and uncapped on two. Verification retained the best score on each fold for both models with all eight budgets. Marking one uncapped search pending held the comparison at 14 of 15 searches. Neither check changed a score file.

The 23 checks for reduced searches inside and outside experiments passed in 52.22 seconds. The 28 checks for augmentation, full comparisons, Paper 2 inputs and reports passed in 22.73 seconds. The test for features added on artificial hERG Ki inputs now changes the 16 outer test labels and checks both methods against separate fits. The earlier four ARC examples remain the only real hERG Ki augmentation evidence here.

## 25 December 2026 · Checking the MoleculeACE result after reconnecting

A3 and E2 in progress. On a synthetic comparison the login report offered a saved result with zero completed targets. The production preview rejected the same result. The report in `papers_early_checks.py` and the preview now both use `moleculeace_check.verified_comparison`. The same example reported the missing 30 targets and printed no path for production. The ledger and result file stayed unchanged. The report did not import PyTorch.

All 89 local checks passed in 27.75 seconds. The tests include a complete example with 30 targets and a changed input after an interruption. ARC has yet to confirm the real result.

## 25 December 2026 · MoleculeACE progress after an interruption

A3 and E2 in progress. The earlier report printed only the timeout on an artificial example with two usable targets. The same example now reports two targets saved on five training folds and 28 left. The saved comparison and ledger did not change. In a separate test 29 targets were reusable. Only the missing target ran. All 126 local checks passed in 31.64 seconds.

`opig_moleculeace_cliff_check.py` and `papers/moleculeace_check.py` use the same records for progress and restart. Each target needs the matching input file, five folds and valid agreement scores. A duplicate target, changed file or interrupted write cannot increase the count. The final comparison still needs verification after all 30 targets are saved. `papers_early_checks.py`, `timeout_progress.py` and `job_progress.py` show saved targets separately from completed experiments. Target sizes differ, so the log count supplies no time estimate. The ARC count and final comparison remain unverified.

## 25 December 2026 · Opening the three checked experiments

A2, A3 and E2 in progress. On a separate local copy of the earlier 39-task plan, both `--only` commands opened C01, C04 and S01. The preview had 31, 20 and 22 ready respectively, matching the earlier ARC preview. A second call made no changes. Both whole papers stayed closed. The earlier augmentation preview ID stopped working as expected. Adding both methods using a fresh ID kept all 3,876 earlier records unchanged and gave 4,186 records. Repeating the two commands after the addition kept every record. These are synthetic checks with simulated jobs.

The four real hERG Ki examples kept no augmentation features. For a separate local check with an artificial signal in one donor view, the SVM requested ten features on 64 training samples. Capped kept ten including nine added. Uncapped kept fifteen including five added. Inner RMSE was 0.513520 and 0.534180 respectively. Changing all sixteen held-out labels left both inner scores, the validation scores used to admit features and the counts unchanged. Reading back both checks returned the same records. This checks the two possible feature counts. It says nothing about the relative performance on real data.

The [ARC command](../PAPERS_ARC_NEXT.md) uses the checked production paths on `c96e3e59`. The search, C01, C04 and S01 implementations match `7359cb53` on that revision. The production opening and new queue count on ARC still require confirmation.

## 25 December 2026 · Finding the same checks after opening searches

A3 in progress. A small December example lost both the hERG Ki check and the MoleculeACE timeout after adding capped and uncapped. The production search settings changed each directory name. Both separate checks run with the searches closed.

`papers_early_checks.py` keeps the earlier directory if present. For new checks the name is independent of these two additions and of pausing or resuming tasks in the same list. The source directory, other settings and all MoleculeACE file identities still matter. The same example found both directories and the previous timeout. The saved ledger was unchanged.

All 146 local checks passed in 58 seconds. The 61 warnings include artificial fits with equal allocations or unused features. The first production opening on ARC remains to be confirmed.

## 25 December 2026 · Previous timeouts in isolated checks

A3 in progress. On ARC the earlier MoleculeACE result appeared to time out after 0.7 seconds. A synthetic run reproduced the report in 0.004 seconds without calling a worker. The comparison had reached its 600 second limit on the earlier attempt.

`see_every_kind.py` and `papers_early_checks.py` now identify previous timeouts and verified saved results. Both record the previous status and whether the check called a worker. A requested retry without a new attempt reports the worker error. The local repeat left all attempt records unchanged.

Two older examples also failed on the earlier code. The comparison was missing its list of datasets and the LogD S01 example lacked the distances and fold scores. After correcting the examples, all 93 checks passed. Missing representations still fail verification. A comparison still waits for its required search folds. The separate MoleculeACE results on ARC remain unverified.

## 25 December 2026 · Antibody importance files and the hERG Ki checks

A2 and A3 in progress. On ARC at `7359cb53`, `check_ginkgo_6lv931ci` could not read any of the 15 failed outer folds. The allocation scores use both parts of the internal split. The importance scores use only the training samples. The diagnostic had used the larger sample list for both. The search itself already used the training part.

In a small local example the search from `6882e345` wrote 15 files on five inner folds. The earlier check missed the DeepLIFT and LightGBM gain files on the first fold. With the corrected reader both methods completed all five fits. Mean Spearman was 0.986957 and 0.986087 respectively, matching the original artificial example. All 15 files stayed byte for byte unchanged. The 62 local checks passed, including a test using the search itself to write scores. Read the failed fits again on ARC. The file error alone cannot explain any failed prediction or justify a retry.

ARC verified the saved hERG Ki views, C01, C04 and S01 in `check_early_herg_ki_9c1f8ced1d448aab`. The separate `check_augmentation_s_29utr1` verified both methods with the DNN and SVM, with zero augmentation features kept in each example. The original successful comparison is separate from production. The independent MoleculeACE check read a previous 600 second timeout. A targeted retry is outstanding.

## 25 December 2026 · Pending QM9 and hERG rebuilds

A2 in progress. At 14:40 UK time the ARC progress chat confirmed four pending requests with two previous attempts each. Version `b0ea8b23` accepted all four records. The last full queue count was from 02:04.

A local check used the earlier ledger and three simulated CPU jobs. The four requests were the only work. Version `6882e345` held all four. Version `b0ea8b23` started `qm9_alpha` and `herg` on attempt three, kept the earlier failures and left the third job free. No features were built. The three QM9 tasks share the files. Live priorities can put a different property first.

`queue_ledgers.py status` and `papers_tonight.py` now name the pending rebuilds and explain shared files, reserved jobs and claims. Both use the same choices from `resources.py`. An invalid QM9 or hERG request no longer suggests a command that cannot check the task.

The combined check stopped at 105 seconds. Separate groups passed 146 checks on requests, progress and ledger calculations, 50 on view jobs and 45 on queue commands. The test with a different QM9 priority allowed only one QM9 build and hERG. The next ARC report needs to confirm the jobs that actually started, their launch versions and current coverage. Preserve the four requests.

## 25 December 2026 · What counts as a corrected antibody fit

A2 in progress. The diagnostic accepted an unrelated input error followed by a finite Spearman correlation as evidence that the previous problem was corrected. `check_ginkgo.py` now distinguishes an undefined score from a failure to allocate features. `retry_failed_searches.py` also checks the earlier configuration, fold and paired score in reports from `7359cb53`. One test that named the wrong fold tried to open the wrong file first. Moving the fold check before the read resolved it. All 77 selected tests passed.

On an artificial grouped example the check from `7359cb53` reproduced a failure to allocate features on both inner folds. Four fits with the revised selection gave finite scores. The new review accepted the matching error and declined the same evidence for a different error. No production failure was retried. The corresponding checks on ARC are outstanding.

## 25 December 2026 · Comparing augmented searches and earlier saved work

A2 in progress. In a local example one missing time hid a measured two-second difference on the other fold. `matched_searches.py` and `search_report.py` now show both mean inner scores, the timing coverage and, where recorded, the actual range of winning feature counts for full capped and full uncapped. Early evaluation counts cannot exceed the number of full configurations for the same model, budget and condition. All 92 checks of comparisons, pruning recovery, full and augmented searches passed. Production results still need the matching full searches.

One artificial SVM fit used 80 training samples, four views and two inner folds. With unequal view scores, passing the old RMSE function to the current search changed the selected features. The current code identifies its own function by identity. With each version's own function the search from `6882e345` and the current search chose the same five features from each of two views and produced identical RMSE on both folds. The current reader recovered the saved early score and timing from one artificial checkpoint without changing the file. This checks compatibility for one example. Actual ARC checkpoints still need verification.

## 25 December 2026 · Current queue and progress

A2 in progress. `papers_tonight.py --summary` shows the present workload and queue gap, groups failures by task and retry status, and separates confirmed timeouts. `job_progress.py` saves the same progress when tracking and groups warnings by job. `search_report.py` still verifies each completed search with `--scores`, including compatibility between augmentation methods, and reports every verification error. The forecasts remain in the full report.

Three initial checks and the 61 checks on the proposed revision passed. The December example used artificial Slurm replies. The short report reproduced 123 ready calculations, including 11 eligible timeouts, while four other timed-out calculations had outstanding requirements. The report left the run settings and ledger unchanged. No ARC reading was made locally.

## 25 December 2026 · Queue coverage for S01 and the other independent experiments

A2 in progress. The last estimate in `papers_tonight.py` used all new searches even when the previous estimate showed a pause. The report now recalculates both alternatives with the first experiments open. The 39-task example in `test_papers_paper2_start.py` checks both a proposed addition and an existing plan. All 105 local checks passed. On the simulated December run, both augmentation methods and the independent experiments gave 426 ready calculations. Pausing new searches on the two affected Ginkgo tasks gave 406. Both preserved the saved settings and ledger. The shared checkout separately preserved all 3,876 earlier records and previewed 400 reduced comparisons and 40 further cliff calculations.

The three-worker check passed using one revision throughout. A previous run mixed the tracked parent with workers reading local edits. Two artificial reaction arrays also acquired new file identifiers on the external disk. Recreating those test arrays reproduced the expected 123 ready calculations. No ARC files, attempts or settings changed.

## 25 December 2026 · MoleculeACE input verification

A2, A3 and D3 in progress. The ledger and the production command both accepted 30 unverified files containing one artificial molecule each. In `moleculeace_check.py` the ledger and queue preview now check the 30 recorded digests before offering the comparison. The worker checks the file contents outside the lock. `paper3_results.py` also checks the digests against the result. After a successful separate check, matching files in an older private directory can gain the missing record without replacing the CSVs.

The original example now stays closed until its input record is present. A changed file stopped the worker. All 50 selected checks passed on the proposed files, including the two corrected ledger tests. The older Paper 2 test needed a completed view build with its files and properly closed search folds. The drive cannot create hard links, so one test uses a simulated link count and another uses a real symbolic link. Verify the separate five-fold comparison on ARC before opening it in production.

## 25 December 2026 · Reviewed retries and the earlier ledger

A2 in progress. The synthetic copy of the December plan matched the 123 ready calculations from ARC. In the local copy the first three independent experiments and both augmentation methods raised the ready count to 426. All 3,876 earlier records survived. Pausing the two affected Ginkgo tasks left 406 ready and did not change the independent experiments. The reduced comparison preview added 400 and changed no earlier calculation.

The old reset removed the earlier failure details. In `check_ginkgo.py` and `antibody_diagnostic.py` a paired check now records which changed fits corrected a reproducible failure. `retry_failed_searches.py` previews only those original folds. The ledger keeps the failure until a worker starts and saves the review with the earlier error. The queue and the private checks report the difference between review and completion. The worker checks the same saved inputs at dispatch. Thirteen synthetic retry checks passed. The broader tests exposed two stale expectations on the earlier revision. C01 and C04 can start without winners. MoleculeACE needs its inputs before dispatch. Both corrected checks passed with the committed dependencies and in the shared checkout. The two checks, the 13 retry tests and nine MoleculeACE tests passed together. Confirm the fits on ARC before reviewing any production retries.

## 25 December 2026 · December queue and the activity cliff comparisons

The local addition of 40 calculations to the December plan stopped the queue report and the separate S01 preview.
`early_experiments.py`, `audit.py`, `paper_start.py` and `queue_ledgers.py` now recognise the exact earlier plan while Paper 3 is closed.
Four small checks passed. S01 and the independent MoleculeACE comparison can open separately.
A partly extended plan, a missing earlier calculation or a selected cliff experiment still requires the regular checks.
Full verification reports missing work. The full opening still requires the plan to match.
ARC verification is outstanding. No switches changed.

## 24 December 2026 · Working towards the two papers

In progress. [Tonight’s shared list](../PAPERS_TONIGHT.md) records the outstanding steps for all chats.
Adelaide chose both capped and uncapped alongside no augmentation in the main pruned search.
The main search settings on ARC still need updating after the isolated check. The two papers share the results.
At 20:32 ARC confirmed seven main searches running, 37 of 55 pretraining comparisons recorded complete and 31 completed builds. Twelve jobs reached their time limit. The [recovery check](../tests/experiments/papers/timeout_progress.py) counts saved scores and verifies the sequence predictions needed for FLAb. A saved score does not certify the whole search.

General ARC jobs now try other eligible work before retrying a calculation whose last attempt lasted longer than the remaining time. This keeps the original attempt counts. Nine checks passed locally. The next ARC report needs to confirm which attempts resumed.

The independent MoleculeACE comparison now checks the Matthews correlation and the two directions of agreement against the molecule counts. It recomputes the combined results before accepting them. The local check rejected a combined correlation of 10 and repeated only the target with missing scores. ARC scores are outstanding.

MoleculeACE now waits for the 30 private source files. The production comparison uses the files from the separate five-fold check. It reads no scores from that check and needs no download. On synthetic data, changed files stopped reuse. A missing file held only this comparison. Production still needs ARC verification.

S01 now requires the Spearman correlation or an explanation for every representation, distance and fold. The ledger reconstructs the mean and spread from the saved scores. Four local checks passed, including repair of a single incomplete comparison. The first production scores still need checking on ARC.

The independent S01 and MoleculeACE checks can start before the main searches finish. The [ARC command](../tests/slurm_scripts/runbook/PAPERS.md#first-experiments-on-arc) checks both and keeps their output separate. The local checks of capped and uncapped scoring passed. ARC checks are outstanding. The waiting job estimate and slow warning now use completed folds of the same method.

## 24 December 2026 · Papers ledger checks

ARC recorded six main pruned folds running, with no completed main fold in the December run.
The verified hERG Ki fold is from a separate check.
HER2 binary reached 1,400 of 3,360 configurations during pruning after its earlier quiet period.

The [per-task check](../tests/experiments/papers/verify_reduced.py) checks all five saved pruned folds for one prediction task.
It compares the original inputs and winning scores with the reduced search settings used by noise and similarity experiments.
The local check with synthetic scores for ChEMBL FXa passed while LogD had no completed folds. No models ran.

The [Paper 3 preview](../tests/experiments/papers/paper_start.py) uses the ledger's scheduling checks.
It reports work that would become eligible on the current plan, including the independent comparison with published MoleculeACE labels.
The December plan can use that preview before it adds the separate reduced comparisons.
The local check preserved the running search and active pretraining settings. The November searches remain for inspection only.
The Paper 2 preview now shares those checks. All nine local checks passed, including protection against concurrent edits and opening one paper while the other stays closed.

ARC still needs to verify the comparison and the first completed production folds.
The review of standard noise results on fold 0 still covers hERG Ki, Caco-2, QM9 HOMO–LUMO gap and LogD.
No experiment setting or noise condition changed.

## Section A, Before any Paper 3 work can start

| item | what it is | status | files changed | notes |
|---|---|---|---|---|
| A1 | The search settings | done | papers/worker.py | Verified pruned and the required search input. Search count open. |
| A2 | How jobs reach the queue | in progress | queue_ledgers.py, test_queue_ledgers.py | Live partition limits and start estimates. Local simulation passed. Server limits unverified. |
| A3 | The crash check | in progress | see_every_kind.py | Manual paper3 command uses worker commands. Server check pending. |
| A4 | Thirty datasets, not twenty-eight | done | papers/plan.py | Checked both Adams scans among 30 datasets. |

## Section B, The noise grid changes

| item | what it is | status | files changed | notes |
|---|---|---|---|---|
| B1 | The outlier-only condition | done | plan.py, noise_helpers.py, n45 | Ledger coverage and condition checks passed. |
| B2 | The three noise experiments the outline does not name | done | plan.py, test_papers_ledger.py | Only n43 to n47 planned. |
| B3 | The cut that stays cut | in progress | n44, n45, smoke tests | Removed grading. Local n44 check time boxed. |
| B4 | `weighted_hybrid` stays | done | n43 | weighted_hybrid retained. |
| B5 | Her three unreachable hybrids | in progress | similarity_space.py, n07, noise_helpers.py | KIRBY_NOISE_HYBRID_ROLES. Roles open. |
| B6 | The classification grid | in progress | plan.py, noise_helpers.py | Classification checks include grouped_flip. |
| B7 | `hetero_seen` is cut, and the code still carries it in prose and in a branch | done | n43, n44 | Removed branches and checked cut list. |
| B8 | `base_2` as a space where neighbours are found | done | similarity_space.py | Decision 11 in 02 applies. |
| B9 | The conformal flag arm: cut in one file, still graded in another | in progress | n45 | Detector list checked locally. |
| B10 | `grouped_flip` is built and is in no run list | in progress | noise_spec.py, noise_helpers.py | Local grouped_flip check passed. No paper score depends on grouped_flip yet. |
| B11 | The cutoff sweep's portion of the grid | in progress | n44 | KIRBY_N44_CUTOFF_SWEEP requires fold, conditions, levels and cleanups. |
| B12 | What is already built, and gets verified not rewritten | in progress | n43 to n47 | Current Paper 3 results use a separate suffix. Condition and resume tests passed. n43 to n45 reached local limits. |

## Section C, The queue and the fold-0 checkpoint

| item | what it is | status | files changed | notes |
|---|---|---|---|---|
| C1 | Representative datasets run fold 0 first | in progress | papers/ledger.py, worker.py | Four datasets first, then least progress. Synthetic checkpoint test passed. |
| C2 | What the review at that checkpoint reads, and what it produces | in progress | papers/review_fold0.py | Only current fold 0. Checks compare top untreated score per repetition and keep settings separate. |

## Section D, The activity cliff work

| item | what it is | status | files changed | notes |
|---|---|---|---|---|
| D1 | The cliff settings file, as she closed it | in progress | CLIFF_SETTINGS.json, definitions.py, cliff_classifier_sweep.py | TBD2 representations set. Both training scopes wired. Combined fits unverified. |
| D2 | The support vector machine on MoleculeACE's flags | in progress | moleculeace_cliff_model.py | Untuned SVM added. |
| D3 | The 30 targets, and the hybrid that never built on any of them | in progress | decided_grid.py, moleculeace_agreement.py | The 4 December reading behind 25, 35 and 45 percent had no hybrid on any of the 30 datasets. Model pair is a required input. |
| D4 | A potency difference of exactly 2.000 | done | chembl_qsar.py | Synthetic pair at 2.000 changed from one cliff pair to zero. |
| D5 | mmpdb, and which published work Paper 3 compares against | in progress | definition_agreement.py | mmpdb test produced a pair. Full pair lists unverified. |
| D6 | The producer crashes on its own argument | in progress | cliff_sets.py | Five-fold split with fold selection. |
| D7 | M and L are named inputs with no default | in progress | cliff_aware_cleanup.py | M and L open. |
| D8 | The coefficient lists | in progress | settings.py, hybrid_metric_scores.py | Old list applied five coefficients without the size rule and overlap on eligible 0/1 and count features. New list required. |
| D9 | The binary search, and the duplicate on QM9 and LogD | in progress | definitions.py | Synthetic search count verified. Dataset searches pending. |
| D10 | The row goal 2 needs | in progress | hybrid_metric_scores.py | Single representations added. |
| D11 | S04's question, whose script has never run | in progress | error_by_cliff_status.py | Synthetic fold 0 read 20 held-out molecules under 12 definitions. |
| D12 | What is already built, and gets verified not rewritten | in progress | cliff_sets.py | Earlier 13-coefficient check gave 7980 definitions on herg_ki, 8232 on caco2 and 7728 on logd. Current count depends on coefficients. |

## Section E, The outline's nine experiments

| item | what it is | status | files changed | notes |
|---|---|---|---|---|
| E1 | The four with no ledger entry | in progress | papers/plan.py, ledger.py, worker.py | Dispatch tests cover all nine experiments. Server checks pending. |
| E2 | s01 | done | s01 | Synthetic check passed. |
| E3 | s02 | done | s02 | Training correlation and pairings checked on synthetic data. |
| E4 | s05 | in progress | s05 | Both settings checked on synthetic data. Selection open. |
| E5 | s08 | done | s08 | Same budgets on both sides, union of existing lists. Supersedes 6 October. Exact ties labelled. |
| E5b | The bug that costs every experiment its similarity hybrid | done | _shared.py, s02 | Duplicate argument error did not reproduce. Removed workaround and checked similarity hybrid. |
| E6 | s09 | done | s09 | Synthetic pairing and optional inputs checked. |
| E7 | s10 | in progress | s10 | Real fits on synthetic features. Weight settings open. refs.bib contains q-RASAR. |
| E8 | The hybrid comparison across the metrics | in progress | hybrid_metric_scores.py, simeval.py | Local metric checks passed. Recovery with M and L unverified. |
| E9 | The metrics against each other | in progress | hybrid_metric_scores.py | No analysis before results. |
| E10 | Two counts in the outline she has already settled | done | n43, n46 | Nine methods and five under clipping retained. |
| E11 | One dataset the outline asks for and the code cannot build a hybrid for | in progress | noise_helpers.py, cliffs_helpers.py, similarity_helpers.py | herg_ic50 uses herg_ki representations. Models svm and dnn resolved. |

## Section G, Smoke tests and the one message

| item | what it is | status | files changed | notes |
|---|---|---|---|---|
| G1 | Local smoke tests | in progress | test_papers_ledger.py, test_queue_ledgers.py, test_paper3_similarity.py | 58 baseline tests passed. 72 after changes in 56.52 seconds, including the current layout and n46 index checks. Eight similarity checks passed. No replan or unrelated meta-learner fit. |
| G2 | Server smoke tests | in progress | papers/ledger.py, worker.py | Separate smoke run with fold 0 of five checked locally. Live pointer unchanged. No server submission. |
| G3 | The one message | in progress | 07_progress.md | Questions sent. No answers recorded. |

## Section F, the cliff work the outline does not name

| item | what it is | status | files changed | notes |
|---|---|---|---|---|
| F | which two of the four the outline means | in progress | papers/ledger.py | Selection through paper3.cliff_experiments. Choice open. |

## Reading, step 1 of the workflow

Read in full by this chat on 2026-12-16: `CLAUDE.md`, `VOCABULARY.md`, `00_her_documentation.md`
(her outline verbatim included), `01_her_prompts_verbatim.md`, `02_her_decisions.md`,
`04_gaps_and_open_settings.md`, `06_brief_for_the_implementing_chat.md`,
`HANDOFF_PAPER3_LEDGER_2026-12-15.md`, `NOISE_GRID_CUT_WALKTHROUGH.md`,
`PAPER_3_NOISE_EXPERIMENTS.md` sections 1 to 18, `AC_GRID_TEST_PLAN.md` Part 1 and Part 2.

## Facts the code needs, found while reading

<!-- One line each, by file name. Never line numbers. -->

### `tests/experiments/orchestrate/plan.py`, the priority mechanism C1 ports

`default_priority(ds)`: lower runs first. A dataset on `SMALL_FIRST` gets 10 plus its place on
that list, 16 entries. One on `LARGE_LAST` gets 300 plus its place, 14 entries. Everything else
gets 100 plus its molecule count divided by 100, and 150 when the registry has no count. Those
two lists are the thesis ledger's own datasets and are not ported; the mechanism is.

Other fixed priorities in the same file, for scale: the herg_ic50 row 250, an OPIG row 500, a
cross-dataset row 600.

`Ledger.claim` sorts rows by priority then by name, ascending, and makes two passes: first the
rows no live job holds, then rows a live job holds that still have work.

### `tests/experiments/orchestrate/plan.py`, the cross-dataset rows E1 copies

`build_cross_rows` makes one row per experiment that reads several datasets, keyed `cross:<name>`.
The row carries `kind` `cross`, `dataset` set to the experiment's own name, `datasets` set to the
list it reads, `priority` 600, and exactly one stage named `cross` holding one unit, the
experiment's name. The wait on per-dataset work is the stage's `after` list: one `(dataset, step)`
pair per dataset it reads.

`opig_table` parses the `OPIG_JOBS` block of `tests/slurm_scripts/submit_everything.sh` as text,
giving name, memory class, command and dataset list; `build_opig_rows` makes one `opig:<name>` row
each, priority 500, one stage named `opig`, with `after` pairs on the complexity step.

How the ledger knows a cross row is ready: `Ledger.runnable_units` calls `after_satisfied(stage)`,
which is every `(dataset, step)` pair's step being done, absent or empty. `deps_state` is only
consulted on a row whose kind is `dataset`, so a cross row's unit dependencies are always
satisfied.

`runner.command_for` sends a cross row to `runbook/cross_one.sh` with the row's dataset list as
arguments, and an opig row to `runbook/opig_one.sh`.

### What the experiments ledger has to gain for C1 and E1

The claim, lock, retry and heartbeat code is inherited: `papers/ledger.py` subclasses
`orchestrate/ledger.py`, and `papers/plan.py` already imports `orchestrate/plan.py` and calls its
`default_priority` and `mem_class`. So the gap is narrower than it looks.

- Every `after` list in `papers/plan.py` is empty today, so the inherited `after_satisfied` and
  `stage_done` are there and inert. Cross-dataset waits need only be written into the plan.
- `papers/plan.build_rows` makes rows of one kind, `dataset`. The `cross` and `opig` kinds, and
  `build_cross_rows`, `opig_table` and the `opig:`/`cross:` branch of `mem_class`, have no
  counterpart there.
- `papers/ledger.finish_unit` overrides the parent and does its own result-file check, so it has
  no branch for a row that is not a dataset.
- The papers command line offers no priority command beyond `set-priority` on one row by hand, and
  nothing favours the least-progressed dataset.
- `papers/plan.py` reads no environment variable at all; the fold restriction is set by the worker.

## Where the brief and 02 disagree, and what wins

**B8, `base_2` as a space where neighbours are found. The brief calls it open; 02 records it
decided, and 02 wins.** The brief's section B8 says to build `base_2` as a named input covering
both values and to put it in the one message of section G. Item 11 of `02_her_decisions.md`,
dated 2026-12-16, records her sentence "cut it", and her next message that day "11 - cut it
properly, it should be best base and ecfp4". `01_her_prompts_verbatim.md` carries the same
sentence: "On the smaller datasets the second base representation is still a place neighbors are
looked up - cut it". She retracted only the "best base and ecfp4" half of it the same day: "that
was something I said when I thought you were talking aobut something else ... ignore it". The
brief's own rule is that the later dated line in 02 wins. So `base_2` and `base_2_aug_uncapped`
come out of `similarity_space.GROUP_SPACES['full_knn']`, `GROUP_SPACES['fast_knn']` already has
neither, and this is not a question for the one message of section G.

### A2, what the Oxford ARC documentation publishes about the three partitions

Read on the web 2026-12-16. The ARC user guide gives `short` a 1-hour default and a 12-hour
maximum, `medium` a 12-hour default and a 48-hour maximum, and `long` a 24-hour default and no
published maximum, on both clusters. The newer ARC/HTC environment page repeats only that `long`
defaults to one day and that a longer `--time` has to be set explicitly. The htc cluster also has
a `legacy` partition whose limits are not published.

So today's three shapes in `queue_ledgers.py` are exactly the two documented maxima and a `long`
left at its default: `short` 11:59:00 is just inside short's 12 hours, and `medium,long` 47:59:00
is just inside medium's 48. Nothing in the documentation caps `long`, which is the shape her
sentence "48 hours is not necessary either ... Don't limit yourself here" is about. The real
ceiling is a per-cluster Slurm setting, so it is read off the clusters with a read-only command
she runs on each login node, not off the guide.

### D5, mmpdb is installed on the laptop

Installed 2026-12-16, version 2.1, and its command line runs. It was not installed before, on her
laptop or the server, which `04_gaps_and_open_settings.md` records.

The version matters and is a decision taken here. mmpdb 3.1.6, the current release, requires
rdkit 2025.3 or newer and would have upgraded the installed rdkit from 2022.09.5 to 2025.9.3.
rdkit is what builds every fingerprint representation in her pipeline, so that upgrade could
change a score and is not a package decision to take alone. mmpdb 2.1 installs with no dependency
change of any kind and works with the installed rdkit, so that is the version in place. If the
pair lists it builds turn out to need a 3.x feature, that is a question for her, because of the
rdkit upgrade behind it.

### A1 is already built, and here is the measurement that shows it

Checked by running the papers ledger in a throwaway run under
`/Volumes/seagate/paper3_impl_2026-12-16/a1/`, not by reading the code alone.

`ledger.default_settings` writes `experiments_search: None`. While it has no value, a `paper3`
unit cannot build a command at all: `worker.command_for` raises "experiments_search is not set in
RUN_SETTINGS.json", and `ledger.hold_reason` holds the step. So the search the noise experiments
run is already a named input with no default, which is what A1 asks for. No code change.

With `experiments_search` set to `pruned`, the `paper3` unit `n44__gaussian` on logd runs with
`KIRBY_SEARCH_SPACE=full`, `KIRBY_SEARCH_PRUNING=calibrated`, `KIRBY_NOISE_PROMOTE=n44`,
`KIRBY_NOISE_ONLY_FOLDS=0`, in the cache folder `cache_pruned`. Those two variables reach the
search inside the noise experiment through `fold_configurations` to `_shared.
fold_neighbour_space_recipes` to `decided_grid.decided_search`, which reads `search_space_mode()`.

What the two settings mean for the size of one search on logd, counted from `decided_search`:

one row is one search setting on logd

| setting | budgets it searches | importance methods it searches |
|---|---|---|
| `experiments_search: pruned` | 8 | 3 |
| neither variable set (today's fallback) | 3 | 1 |

The eight budgets are 10, 25, 50, 100, 250, 500, 1000 and 2000 features; the three are 500, 1000
and 2000. So the fallback her sentence "well this was a quick patch for the thesis NOT the papers"
is about searches 3 of the 8 budgets and 1 of the 3 importance methods.

Her count for the searches inside the noise experiments stays open and is in section G's message.

### Two other Claude sessions are working in this same repo, measured 2026-12-16 05:21

Found from the process list, not from a document. One session has
`python3 tests/experiments/cliffs/cliff_sets.py caco2 --folds 0 --output /Volumes/seagate/kirby_f42`
running, 2 hours 47 minutes in at the time of the check, under a script that exports
`KIRBY_CLIFF_SETTINGS=tests/experiments/framework/f42_cliff_coefficient_candidates.json` and
`KIRBY_NOISE_N_FOLDS=5` and walks herg_ki, caco2 and logd. A second session is editing
`src/kirby/find_best_hybrid.py`, whose last write was 05:18:25.

Two consequences for this work, both measured. `src/kirby/find_best_hybrid.py` was mid-write when
the baseline imported it at 05:18:16, which is why `_smoke_n43.py` failed with
`SyntaxError: unterminated string literal` and why one of the papers ledger tests failed in the
same minute; the file parses now, and both have to be re-run before the baseline is real. And
section D changes `tests/experiments/cliffs/cliff_sets.py`, which is the file that live run is
executing.

## Decisions taken here that cannot change a score

<!-- One line each: what was chosen and why. -->

- mmpdb pinned to 2.1 rather than 3.1.6, because 3.1.6 would upgrade rdkit and 2.1 changes no
  other package. Recorded above in full, since the reason touches scores even though the choice
  taken does not.
- The baseline and smoke driver gets its time box from a watchdog that kills the child, because
  macOS ships no `timeout` command. `scratchpad/paper3_impl/baseline_smokes.sh`.

## Her answers

<!-- One line each: the date, her sentence, and what it closed. -->

## What failed, and what was done about it

<!-- One line each. -->


## 16 December implementation checks

- A and C. The original ledger and queue checks passed on rerun after the syntax error cleared. The new checks cover the four representative datasets, keeping the same five-fold split, later noise folds waiting, current fold 0 scores, n44 result paths, cross-dataset dependencies and a separate smoke run. The smoke run leaves the live pointer alone. Live ARC and HTC limits and queue estimates still need the login node output.
- B. The separate condition checks and grouped_flip checks passed. The plan has 24 regression datasets and six classification datasets. No result used grouped_flip to make a decision. Numeric corrections that do not apply to classification record why they are skipped. n46 finished in 80.8 seconds and n47 in 24.8 seconds. n43 reached the 150-second limit after writing 100 score pairs. n44 reached 120 seconds during fits. n45 reached 150 seconds and then 180 seconds grading detectors. These are local crash checks only.
- D. Synthetic checks covered 1,188 definitions, fold 0 of five, binary search reuse, the five test configurations, and the error split over 20 held-out molecules under 12 definitions. The combined cleanup and error check reached 120 seconds during cleanup. mmpdb produced a test pair. The dataset pair lists, classifier fits across targets, and recovery with M and L still need checking. Record the new definition count after the coefficients are supplied and before fitting per definition.
- D3. The stored all-30 reading contains no hybrid. There were 15 explicit search refusals and 15 representation files on disk. The separate smoke run checks the 30 input files and rebuilds missing or incomplete files. The synthetic restart test rebuilt only the damaged file. A refused hybrid must not resume as a completed target.
- E. Eight similarity checks passed with nine Gaussian process warnings. The support vector regressor and Gaussian process ran on synthetic data. Some checks supplied synthetic search outputs. The hybrid metric checks passed locally. The Gaussian process count on a paper dataset still needs the server. herg_ic50 inherits the herg_ki representation list. The full repeat-measurement fits have not been verified.
- F. Formal selection comes from paper3.cliff_experiments. definition_agreement includes its required cliff_sets producer. All four scripts are included in the separate smoke plan.
- G1. Compared work names with the saved plan across 39 datasets. No differences in Paper 2, pretraining or searches. Paper 3 adds s09 on 30 datasets, five outlier_only_p05 entries on each regression dataset and five grouped_flip entries on each classification dataset, including the later folds, and three comparisons across datasets. Equality of untouched scores has not been verified.
- G2. No server jobs submitted. Awaiting the server checks. One local import put a transient Matplotlib cache under /tmp. Subsequent checks set MPLCONFIGDIR on Seagate.
- G3. Sent the search count, three hybrid roles and two cliff experiments together with the correction about the December reading. B8 and E11 needed no new decision.
- A2 and G2, 16 December. Adelaide's server check showed short 12 hours, medium 48 hours and long 30 days on both clusters. ARC estimated the earliest start on short. The 8 CPU, 64G request used the memory equivalent of 9 cores. The server printed three estimates per cluster. Replaying those limits locally produced 20 requests per cluster including 30 days. Check which code is on the server before submitting. No jobs released.

## Reduced search, 16 December 2026

Adelaide wrote “Those pruned searches should be used to determine the settings of the reduced search used in smaller experiments.”
Adelaide specified “no added noise, no weird training, nothing else going on, just the main searches”.

- Adelaide chose the [expansion up to three](clean_cutoffs.md) after the [frequency comparison](frequency_cutoffs.md). The Papers worker derives shared lists from completed clean pruned folds at first use. The old numeric cutoff field is no longer required.
- The implementation in `tests/experiments/reduced_space.py` and `reduction_record.py` checks all registered models, including three for Factor Xa and Mpro. The ledger waits for the clean searches and their files. The worker verifies source scores before dispatch. No live settings were changed.
- Historical replay reproduced all 124 model grids in the main and handwritten comparisons. A same-size SQLite update exposed a stale record on Seagate. The record now checks the SQLite change counter too. Live multi-fold ARC verification remains outstanding.

## ARC interactive checks reported by Adelaide, 16 December 2026

- Noise and cliff checks passed on synthetic data. All 12 definitions carried across fold 0. The noise check deliberately recomputed an older result. Its temporary output went to /tmp on ARC. Use the project temporary directory for subsequent checks.
- Restoring the repository paths to PYTHONPATH fixed the experiments import. mmpdb 2.1 produced the expected (0, 1, 3.0) pair. The eight similarity tests passed in 5 seconds. Two optimiser warnings, four constant-value warnings and four noise-level warnings occurred on synthetic data. None establishes the length-scale count on a paper dataset.
- The live settings supplied by Adelaide have five folds, the three searches open, experiments_search unset and both papers closed. Real fold 0 work through the server ledger remains unverified.
- On server commit 56693826 all 13 selected Paper 3 ledger tests passed in 5.49 seconds. The selection excluded 49 other tests. No live experiment ran in this check.

- 16 December 2026. Replayed the recorded hand cuts on 31 earlier searches of the whole dataset. Nine datasets covered the full search grid for both models. The tables in `/Volumes/seagate/paper3_impl_2026-12-16/` are `reduced_search_hand_cuts.tsv` and `reduced_search_all_budgets.tsv`. The second table keeps all eight budgets. Both tables mark partial results. No fits. The ledger and replay checks passed locally, 81 tests passed and two deselected. Server checks pending.
- ARC pruned ledger snapshot. herg_ki all five folds ok. caco2 folds 0 to 2 ok, 3 running and 4 pending. qm9 and logd each have fold 0 running and folds 1 to 4 pending. File sizes alone do not verify scores. No running database inspected.
- ARC herg_ki. pruned_gaps passed on all five clean outer folds for svm and dnn at 10, 25, 50, 100, 250, 500, 1000 and 2000 features. Each model and budget had a completed score on every fold. This does not establish that every configuration finished. No cutoff selected.
- ARC snapshot. herg_ki has five folds marked ok in each of pruned, fast and full. caco2, qm9 and logd have no fast or full folds marked complete. Full comparisons on those three datasets are unavailable in this run at this check.

## Checklist 10 and handoff to the Papers 2 and 3 ledger chat, 16 December 2026

Adelaide requested local checks here and more intensive server checks in the ledger chat.
This record supersedes the earlier D4 entry and the earlier count of missing MoleculeACE files.
No server submission, run settings change, search cache change, commit or push in this pass.

| Entry | Local finding and implementation | Remaining check |
|---|---|---|
| A1 | Paper 3 rejects whole-dataset cliff settings. The standalone historical option remains available. Definitions carry scope and whether the similarity used labels. The two MoleculeACE checks now compute the rules on each training fold. The classifier baselines read the existing held-out rule setting. Fold summaries count each target once. | Verify the five folds in the server outputs. The published flag remains the supplied benchmark label. |
| A2 and A7 | The 30 local CSVs matched all 30 representation files by SMILES in the same order, covering 48,714 molecules. The general search resolves to svm and rf on all 30 with an explicit search space. The default agreement command refuses an incomplete target directory. | Real per-fold hybrid fits on all 30 remain unverified. The agreement and classifier scripts are in the separate smoke plan. The outline's opig_moleculeace_cliff_check is in the formal plan. |
| A3 | The fold 0 review reports ever_raised_top with every recommendation. A duplicate that raised the top score was still marked for review in the test. The review changes no settings. | Use current results only. |
| A4 | Adelaide answered “in”. The loader, direct calculation, sorted gap calculations, masks and held-out comparisons now include equality. Ties enter together. Saved counts from the strict comparison cannot resume as inclusive counts. | Recompute earlier strict results before reuse. Only the three ChEMBL counts below were checked on their original data. |
| A5, addendum, C7 and C8 | Adelaide answered “yea that should 100% be added”. The worker passes neighbours for hybrid_bits and one hybrid_counts per recorded model. Factor Xa and Mpro have three models each. All 30 datasets passed the role check. Tanimoto and Dice use raw 0/1 features in neighbour lists and distance blocks. Invalid values raise. Ordinary distances retain the 5,000 molecule rule. | No additional model input chosen. No change to the base representation scaling. Check actual hybrid availability in the server output. |
| A6 and C4 | mmpdb 2.1 works with both RDKit atom order formats through mmpdb_fragment.py. Structural pairs are saved separately from activity gaps. The comparison matches unordered SMILES pairs within each training fold. Missing predictions and unmatched pairs are reported separately. | Build remaining structural lists on the server. Dablander 2023 and Cuccarese 2026 prediction files are absent. No published comparison score has been established. |
| B1 | The per-molecule classifiers remain rf, lightgbm and svm. Corrected the comment. | Check actual fits and timings. |
| B2 | The sweep saves each completed fold. Each fitted model scores all three groups. Combined training keeps separate predictions by target. The report prints neither seen first, then one seen and both seen, with lowest, median and highest Matthews correlations across targets. | Read the live sweep first. Its earlier implementation saved completed targets only. Refusals, finish time and scores are unknown here. Old combined scores without target names require a new combined fit. Completed individual target results remain reusable. |
| C1, C2, C5 and C6 | Reserved for the other chat. The representation list stays unchanged. No held-out rule chosen. The earlier cliff list ignored the size restriction and allowed overlap formulas beyond fixed ECFP4. The coefficient setting remains null. | The coefficient-dependent work stays closed. The earlier hybrid ranking is provisional. No changes to CLIFF_SETTINGS.json, distance_config.py, simeval.py or hybrid_metric_scores.py. |
| C9 | The supplied Slurm output confirmed short 12 hours, medium 48 hours and long 30 days on both clusters. The queue code already probes the advertised maxima and shorter requests. | Check current start estimates on the server before submitting. |
| C10 and E1 to E3 | Adelaide assigned the reduced search, cutoff investigation and rule selection to the other chat. Paper 2 work is outside this change. ARC_SEARCH_LOCATIONS.md gives the saved searches and matching base file locations. | No fallback or cutoff selected here. The earlier live settings still had experiments_search unset. |
| D | Adelaide answered “okay then half”. Paper 3 grouped_flip uses a family share of 0.5. All seven conditions reuse a complete classification draw across folds. The five-fold check calibrated once per condition and preserved the original labels. The family ceiling still raises for unreachable rates. | Check the server's active noiseInject copy supports grouped_flip before starting. The local nested checkout contains uncommitted changes from elsewhere. |
| F | The outline still lists the same nine experiments. No additional experiment was put in the formal plan. | The other chat is reorganising the outlines. |

### Local verification

- The ChEMBL loader and cliff calculation agreed. D2 had 460 cliff pairs among 35,484 matched pairs, up from 456. Factor Xa had 1,896 among 21,292, up from 1,865. Mpro had 521 among 12,594, unchanged.
- The synthetic checks matched the direct count for 1,188 definitions. All 12 synthetic definitions carried across the fold boundary in the error check. The standalone noise and agreement checks passed.
- CHEMBL1862_Ki had 15,679 mmpdb pairs over 632 of 794 molecules. The file is /Volumes/seagate/paper3_impl_2026-12-16/a6/cliff_sets/CHEMBL1862_Ki__matched_pairs.npz. The separate classifier sweep uses RDKit single cuts and reported 20,234 pairs over 635 molecules. Keep the two lists separate.
- On the same target, the Paper 3 benchmark checked 130 rule combinations on 635 training molecules in fold 0 without errors. Among 159 held-out molecules, the current test setting flagged 53 under n01 and 69 under the MoleculeACE rule. These are smoke checks. The held-out rule remains with the other chat.
- The expanded local run passed 100 tests with nine warnings. The prohibited ledger rewrite and the unrelated meta-learner fit were excluded. After the final benchmark changes all 20 focused tests passed, including the new five-fold count check. These runs overlap.

### First server reading after transfer

The pair sweep report is read-only. Run from the repository on ARC after the changed script arrives.

```bash
python3 tests/experiments/cliffs/cliff_run_progress.py --pairs-only --root /data/stat-ecr/scat9264/results
```

Compare the three held-out groups first. Report the number and names of refused targets.
Verify elapsed time and completion against the 11 hour 59 minute allocation in Slurm.
The final file's seconds cover the latest invocation only.
The 30-target combined kernel's memory requirement remains unverified.

The ledger uses cliff_sets.prepare_matched_pairs for the per-dataset cliff work.
The standalone cliff_sets.py --matched-pairs-only option builds structural pairs without a hybrid search.
The external prediction format is documented in definition_agreement.read_external_pairs.
Each file names a source and contains fold, both SMILES and a boolean cliff_pair per prediction.
KIRBY_EXTERNAL_CLIFF_FLAGS supplies the directory. The two source names are dablander_2023 and cuccarese_2026.

## 24 December · main pruned search and recovery

Adelaide wrote “Yes, I recommend letting augmentation compete during the main pruned search - then this needs to be fixed asap”.
This applies to both papers. See [question 22](../PAPERS_LEDGER_QUESTIONS.md#22-can-augmentation-change-which-hybrid-wins).
The previous searches on ARC excluded augmentation. Preserve their scores and check each condition before selecting winners.

The recovery check on an external Mac disk found that a metadata file starting with `._` was read as a batch of scores.
Recovery now skips those metadata files. It still checks every batch of scores and rejects conflicting values.
[Local checks](../PAPERS_LEDGER_CHECKS.md) include the interrupted write and restart. All 200 checks in the second group passed.

### 24 December 2026 · Main pruned search for both papers

Adelaide wants augmentation to compete in the main pruned search. On 24 December Adelaide chose both capped and uncapped.
Keep the original folds and their attempts. Each extra condition searches all registered budgets on the same training samples.
There are 155 folds with augmentation features and 40 without them. The search selects by the original metric after checking all required scores. Pretraining has separate searches.

[Local checks](../PAPERS_LEDGER_CHECKS.md) covered adding conditions to a copy of a running ledger, passing training samples to the search, verifying saved scores, comparing exact ties and reading an augmented winner for both papers. With artificial scores the augmented hybrid had RMSE 0.125 and the original had 0.25.
These numbers test the code. No prediction task was measured.
Check individual experiments that rebuild the winner and check a fit on ARC before using the new conditions for results. The [handoff](../PAPERS_LEDGER_BLOCKERS.md) records the last ARC counts and the remaining decisions.

### 25 December 2026 · After an interrupted antibody check

A local example stopped during Ginkgo HIC. Only the five checked Ginkgo AC-SINS folds appeared in the earlier report. `antibody_diagnostic.py`, `check_ginkgo.py`, `papers_early_checks.py` and `papers_tonight.py` now identify missing checks and changed attempts. The report can still show the partial observations. The separate antibody check can use the rest of the allocation apart from the five minutes reserved to finish. The 105 local checks passed in 36.69 seconds. Some artificial fits used fewer features than requested when the remaining importance scores were zero. The reason for the 15 failures on ARC remains unverified.

### 25 December 2026 · Attempts and time limits

In a small Caco-2 ledger a second attempt inherited the previous 23 seconds and lost the first error. `PapersLedger.start_unit` now saves the previous job and clears the new time only on a successful start. A confirmed Slurm timeout uses elapsed time from the start of the calculation. The queue and task reports distinguish missing older information from saved attempts. This preserves the existing limits, completed results and the separate pending QM9 and hERG records. The production workers need the new revision to retain future attempts.

Two queue tests used older examples without the settings and job checks used for the December report. Both failed on the previous revision. The updated examples use the ledger settings and simulated Slurm replies. The 124 local queue checks passed. After putting the retry counts in both reports, all 47 focused checks passed. No ARC settings or jobs changed.

### 25 December 2026 · Checking failed searches before opening augmentation

In a local test with all 15 reported original failures, 20 new Ginkgo searches were still available on the failed folds. The queue report now identifies these by task, method and fold. The optional pause command checks all named tasks before writing. The test preserved attempts, restored the original settings and kept all 15 Ginkgo titer searches available. The 56 local checks passed in 22.71 seconds. The [ARC record](../PAPERS_TONIGHT.md#arc-progress) includes the separate LogD pruning and comparison files. Production fits, saved pruning counts and recovery remain to be checked.

### 24 December 2026 · Selecting the similarity hybrid

The shared similarity comparison, s02 and s08 now compare the original and requested conditions on the fold's training scores.
They keep the winning condition when rebuilding the hybrid for neighbours. A check using artificial scores selected capped at 10 features and uncapped at 25. All 31 checks passed, including the s08 and hERG checks. The server still needs to verify a real fit.

### 24 December 2026 · Reusing similarity results

For s02, s05, s08, s09 and s10, the requested augmentation conditions now travel with the result.
A result saved for the original search alone cannot pass as a comparison of all requested conditions.
The 49 local checks include the saved similarity inputs and their summary. The ARC run still needs a check on an allocated node.

### 24 December 2026 · Checking the similarity scores before combining them

S02 checks the best single representation against the training scores. S05 checks each comparison against its saved scores. Failed fits keep a fold incomplete. S09 reads S02, S05 and S08 and runs last as requested in E6. Five artificial examples passed in 10.64 seconds. They do not determine which further S05 comparison to use. Checking the saved scores on ARC is still outstanding.

### 25 December 2026 · Progress during noise experiments

A synthetic restart wrote four records while the ledger still showed configuration 7 of 10 from the preceding search. The writer in `n07_remediation.py` now reports the first successful append for Papers noise work and the next successful append after each five-minute interval. The report in `progress_log.py` and `job_progress.py` shows the fold, noise level, repetition and configuration, including how many records were already present. Declined methods count as saved records. The report gives no estimate of remaining work from this count.

The repeated check with `test_papers_job_progress.py` and the noise tests passed 123 checks in 26.27 seconds. The four saved records were byte-for-byte identical before and after. Duplicate saves and failed writes did not advance the count. A quiet log still triggered a warning.

The local `_smoke_n44.py` used the n42 name and allowed three errors. The check now uses the same experiment name and error handling as the Papers cleanup worker. Both 140-second runs on 160 synthetic molecules wrote 462 records. A restart recognized all 462 original records without fitting again. The 460 paired RMSE values after cleanup agreed within 9 × 10⁻¹⁶. No repeated measurement counts were available for inverse variance weighting. Only one of 128 training labels reached the maximum, so the correction for a shared upper limit also declined. The second run reached a Gaussian process fit before the time limit. The complete local cleanup check has not passed. The full check still needs ARC. No paper result or setting changed.

### 25 December 2026 · Failed antibody searches shared by Papers 2 and 3

The [saved errors](../PAPERS_TONIGHT.md#arc-progress) cover the 15 original pruned folds on AC-SINS, Ginkgo HIC and AbCoV KD. All 15 used ten features. Twelve stopped during pruning. The other three AbCoV folds need checks across all inner folds. The training-only check compares the recorded and current selections and counts predictions without replacing an undefined Spearman correlation. The ledger report groups saved errors by fold. All 48 local checks passed in 15.90 seconds on synthetic inputs and saved examples. The ARC diagnostic and a verified search on each task are outstanding.

### 24 December 2026 · Neighbour distances on binary and count features

S05 uses Tanimoto and Dice on binary inputs and also Soergel on counts. Each training split determines which distances apply before scaling or weighting. The definitions match F18. For counts [2, 0] and [1, 0], the three distances are 1/3, 1/5 and 1/2 respectively. The added distances use the selected features and require no extra searches. S09 reports the observed option counts. Asking for equal numbers of settings when the counts differ gives an explicit reason the comparison is unavailable. Neither this change nor the five local examples selects the further S05 comparison.
