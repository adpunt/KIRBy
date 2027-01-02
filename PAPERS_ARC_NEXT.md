# ARC · December ledger

[Master list](PAPERS_TONIGHT.md) · [ARC evidence](PAPERS_TONIGHT.md#arc-progress) · [Failed antibody searches](PAPERS_LEDGER_REVIEW/antibodies.md)

**2 January · Paper 2.** [Open C01 and C04](#open-the-checked-paper-2-experiments) in one interactive terminal. [Read current eligibility](#check-paper-2-progress) on ARC login. Keep all waiting jobs.

## Run without the chat

**ARC login · general status.** Paste the line below. Git downloads the reviewed version and extracts one [terminal reader](https://github.com/adpunt/KIRBy/blob/aaf2ce00d2ee83406280147f2482a2bc0f30c93e/tests/slurm_scripts/papers_december.py) outside the checkout. The reader records queue counts and prints the commands that apply to this run. Running the reader alone leaves settings, attempts, results and jobs unchanged.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L"
```

Save the line under **To repeat this check**. The full file path works in other ARC sessions. If the file is missing, repeat the command above. The master list prints the same line with `--next` or `--next worker`. The reader shows [Crop](#first-crop-check-on-arc) separately. A private result leaves the count of live fits at zero.

1. **Keep all 505 Pruned searches.** ARC confirmed the 195 originals plus 155 capped and 155 uncapped searches on 30 December. The reader prints `searches` only for a plan that still needs the additional methods. Existing jobs read the plan again between calculations.
2. **Cover ready work.** On ARC login the reader matches waiting jobs to ready calculations by time and memory. If all are covered, no submission is needed. When it finds a gap it previews the extra jobs. Run the printed line ending in `--preview-id` and its code once to submit. If the count changes, the request only partly succeeds or you are unsure what went through, use `queue` to check again.
3. **Keep the [four Ginkgo pauses](#check-the-augmentation-split) until the worker update.** [Crop, C01 and the saved scores](#check-crop-c01-and-pruned-scores-together) passed their private checks.
4. **Keep the waiting jobs.** The earlier worker cannot read a plan containing Crop. Allow active workers to finish before installing the [verified version](#first-crop-check-on-arc). The installer rechecks for active or unconfirmed work, preserves reviewed local edits and checks the saved Pruned folds.
5. **Run `review` inside the allocation.** Each printed command changes only the work named. `retries` with the current ID permits one attempt on each of the 16 matching failures. `c04` opens the comparison with and without feature weighting after the hERG Ki inputs and distances match. `c01` opens [single views on 13 tasks](PAPERS_LEDGER_REVIEW/paper2.md#which-c01-tasks-can-start-before-the-dnn-choice) after the private CDR L3 check passes. The other 26 tasks wait for the DNN training choice.
6. **Return to ARC login and recheck coverage.** Workers continue to take eligible calculations without the chat. Run `queue` after each change. Additional submissions require the command from the preview.

Paper 3 waits for the coefficient review. Selecting larger C33 budgets for prediction needs the dataset list. [Crop](PAPERS_LEDGER_REVIEW/crop.md#first-10800-second-key-on-arc) passed the private 200-tree check on fold 0. No production fit opened. Per-time-step fits remain on hold.

The [two chromosome checks](PAPERS_LEDGER_REVIEW/searches.md#nucleotide-similarity-searches) compare the stored labels, chromosome groups, folds and all 19 ordered feature arrays with the Mac. They cannot release a retry.

**2 January 2027 · 19:57:24 UTC.** Slurm confirmed all six earlier workers had failed. The ledger still showed six running claims. No Papers worker was active. The 377 waiting jobs covered all 319 ready calculations. The [opening command](#inside-the-arc-session-for-paper-2) checks Slurm again. Keep all waiting jobs.

**2 January 2027 · 19:00:06 UTC.** Six workers were active. The 377 waiting jobs covered all 320 ready calculations. Of the 320, 239 were first attempts, 70 were eligible after a timeout and 11 were eligible after a failure. Recheck coverage after opening work.

**1 January 2027 · exact time omitted.** Eleven workers were active. The 377 waiting jobs covered all 322 ready calculations. Of these calculations, 288 lacked matching times. Keep all existing jobs. Work changed during the report. Recheck after opening work or completing a build.

**30 December · last report before adding searches.** The 135 waiting jobs covered all 103 ready calculations. The 40 eligible timeout retries are included. Thirteen calculations were active. Slurm gave no start estimates. The report lacked measured times for 86 calculations. The 142 completions include three beyond the dated fold report. The queue report supplied no individual scores.

**Short queue checks.** Use [counts](#check-the-queue-after-submission) to see demand, coverage and warnings. The reader keeps individual jobs off screen even if an older Slurm report lists every ID. `details` now gives the same short output. For the resources of the current shell, add `allocation` to the saved reader command. Outside an interactive session the check stops before asking Slurm.

## Open the checked Paper 2 experiments

**2 January 2027 · ARC login.** Use one free interactive allocation. Keep existing general jobs. Run only one opening command. Leave the terminal open once worker verification starts.

```bash
srun --clusters=arc -p interactive --time=04:00:00 --cpus-per-task=4 --mem=16G --pty /bin/bash
```

## Inside the ARC session for Paper 2

Wait for the compute node prompt. Paste once and leave the session open.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show cc1e95d93254:tests/slurm_scripts/papers_december.py > "$L" && python3 -Bu "$L" open-paper2 --wait
```

The [command](https://github.com/adpunt/KIRBy/blob/cc1e95d93254c5d3a384389291feb476a08d9d82/tests/slurm_scripts/papers_december.py) waits in the foreground while earlier workers are active. The installer checks the saved searches, local edits and active jobs again before updating the checkout to `86bad413`. No Slurm job is submitted, cancelled or held.

- **C01 | open** means individual views are enabled for the 13 tasks whose selected models exclude DNNs. C01 uses every selected model on each task. Twelve tasks had the required views at the 2 January preview.
- **C04 | open** means the comparison with and without feature weighting is enabled for regression. Twenty-three tasks had the required views.
- **Worker unchanged** leaves the settings alone. If workers are still active with less than 30 minutes to spare, repeat in a new session. If one comparison fails its check, read the short error and retain any verified opening.

The two experiments use the existing December ledger and general workers. Opening a comparison makes the calculation available when the prerequisites are met. A Slurm start can come later. No C02, C33, initial sweep, retry or Paper 3 setting changes.

## Check Paper 2 progress

**ARC login · read only.** The [reader](https://github.com/adpunt/KIRBy/blob/f60bfb6d072257fd77fdbaacb452fc673f202983/PAPERS_LEDGER_REVIEW/paper2_arc.py) prints six lines when the ledger is stable. The counts distinguish eligible work, claims, recorded completions and failures. A running claim needs Slurm confirmation.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && git --no-pager show f60bfb6d0722:PAPERS_LEDGER_REVIEW/paper2_arc.py | /data/stat-cadd/scat9264/py311-kirby/bin/python3 -B - --progress
```

## Preview Paper 2 on ARC

**ARC login · read only.** The [preview](PAPERS_LEDGER_REVIEW/paper2_arc.py) reads the current settings, then checks the same saved plan with Paper 2 open in memory. The master list prints the command with `--next paper2`.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && git --no-pager show 0ee3470aaaa5:PAPERS_LEDGER_REVIEW/paper2_arc.py | /data/stat-cadd/scat9264/py311-kirby/bin/python3 -B -
```

**Eligible now** uses the saved settings. The preview counts tasks that could start before time and memory checks. A running entry is a ledger claim. The command does not consult Slurm or verify scores. A final warning appears if work changed while the command ran.

When the same task offers C02 and C33 together, the ledger could assign the hybrid prediction before the larger budgets have been compared. [Check the task and folds first](PAPERS_LEDGER_REVIEW/paper2.md#which-tasks-have-enough-pruned-results-for-paper-2). Keep all ordinary workers.

## Check Crop, C01 and Pruned scores together

**Passed on 31 December.** No repeat needed. The private report is in `/data/stat-ecr/scat9264/papers/papers_checks.ccx06vub`. The score tables are in `/data/stat-ecr/scat9264/papers/pruned_scores.qm_e9_tp`. ARC verified all 78 recorded Pruned searches. [C01](PAPERS_LEDGER_REVIEW/paper2.md#what-has-arc-verified) and [Crop](#first-crop-check-on-arc) passed. These checks released no production work.

For reference, `--next checks` prints the command for a four-hour ARC interactive session with 4 CPUs and 16 GiB.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" checks
```

Crop runs first because a new fit needs over 3 hours 5 minutes available. The [ordinary Crop fit](#first-crop-check-on-arc) must match the earlier ARC diagnostic. [C01](#check-c01-on-cdr-l3) checks single views on CDR L3. [Pruned](#verify-pruned-scores-and-times) reads saved scores and timings.

The terminal shows the range of mean held-out AUROC across the individual CDR L3 views for each model. The separate `c01-check.log` gives each score. If the Crop check passed and another check failed, use the printed `crop` command to review Crop separately. No fit opens during this review.

A failed check leaves the other checks available. Each check saves a separate log under `papers_checks.*`. Repeating the command reads successful fits. A timed-out C01 check needs the printed retry command after review.

After all three checks pass, the reader checks whether the December ledger can take the first Crop fit. Keep the current jobs if earlier workers are active. Only a separate command can update the checkout or open work.

## Verify Pruned scores and times

In a free ARC interactive CPU session with at least 4 CPUs and 16 GiB, paste the command once. The check reads saved results without fitting models, changing settings or submitting jobs.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" scores
```

The [reader](https://github.com/adpunt/KIRBy/blob/4f5283f3b85f864a40f38e30d1a97b9ca934b87c/tests/slurm_scripts/papers_saved_scores.py) checks each completed search separately. An original result remains visible while additions are pending. A fold gets a winner across methods only after every required method passes the input checks.

For each capped or uncapped winner, including ties, `scores.json` records the original and added feature counts on each inner fold. Missing counts are marked unavailable. The rebuild on the whole training fold can choose different features. The [private hERG Ki check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx360c.log) recovered counts for both methods on five inner folds. The [test with the earlier worker](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx360e.log) recovered all 320 counts from 64 tied winners in simulated results. The live counts still need verification.

The terminal shows up to eight recent finishes since 30 December at 16:14 UTC. The check saves all verified scores and [timings](PAPERS_LEDGER_REVIEW/budgets.md#how-to-read-the-results-in-terminal) in a new `pruned_scores.*` directory alongside the December run.

## Check C01 on CDR L3

Inside one free ARC interactive session with at least 4 CPUs and 16 GiB, paste this line once. Keep any active workers running.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" c01-check
```

The private check fits LightGBM and XGBoost on each view. It checks the inputs against all five original Pruned folds. Running it again reads the verified results. If it times out, use the printed retry command after checking the saved attempt. The command cannot open experiments or submit jobs.

## Check the augmentation split

**2 January · FLAb Adams binding.** The [updated check](PAPERS_LEDGER_REVIEW/antibodies.md#flab-adams-binding-on-2-january) recognizes the AUROC suffix in the ten reported failures. Keep the original attempts. The current ARC check must verify the samples and predictions before offering a retry.

**31 December · private check complete.** Job `14441923` matched all nine failures with added features. Keep all four pauses until the update. The five reviewed retries need a fresh preview after installation. Four other searches can retry automatically after resuming.

**After the earlier workers finish**, use a free ARC interactive CPU session with at least 16G. The [check](PAPERS_LEDGER_REVIEW/antibodies.md#capped-and-uncapped-searches-on-30-december) reads the current allocation, checks the predictions on one CPU and prints the totals for each affected task and the queue. It leaves the running jobs and ledger alone.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" groups
```

**ARC confirmed all four Ginkgo pauses.** Keep the existing jobs. While the earlier worker is active, the check uses a private copy. Once the earlier workers finish, the printed installation command checks current jobs again before updating and repeats the split check. Use only the fresh retry command, if offered. The resume command omits tasks with other augmentation failures. The check prints one summary per affected task. Keep the current jobs. No list of job IDs is needed. Original antibody retries remain under `review`.

## Previous ARC checks

**[Two commands for interactive sessions](#concurrent-interactive-work)** · On the Mac, `python3 -B /Users/apunt/repos/KIRBy/tests/experiments/papers/master_list.py --next live` prints both.

**29 December, 18:52:57 UTC.** Fourteen active jobs, 135 waiting and 105 ready. The 36 timeout retries are included. All six earlier interactive sessions timed out. The interrupted QM9 dipole fold 1 started again under `14433131`. The 12 Adams binding views passed file and header checks for 5,000 samples. At that check 62 original folds were verified. Keep the active checkout unchanged. [Paper 3 is on hold](PAPERS_LEDGER_REVIEW/paper3.md#coefficient-review-before-production). [Initial sweeps](PAPER2_DATASETS/interactive.md) require reviewed server checks first. No task cleared.

**29 December, 12:11:52 UTC.** All 59 original Pruned folds recorded complete have [verified scores](PAPERS_TONIGHT.md#saved-results-on-arc). The last four were Mpro fold 1, Doyle plates fold 0, Factor Xa fold 0 and MDR1 fold 3.

**29 December, 14:11:20 UTC.** Thirteen active jobs had 14 claims. Job `14432122` had QM9 dipole folds 1 and 2. Fold 2 advanced. The 135 waiting jobs covered 103 ready. At 15:38 UTC the fold 1 log showed an interruption during import, while fold 2 was still active. The same allocation can therefore have two claims with different outcomes. HLM fold 3 passed verification, bringing the total to 60. The [budget report](PAPERS_LEDGER_REVIEW/paper2.md#how-often-did-2000-win) counts verified scores only.

**29 December, 12:03:09 UTC.** Seven running jobs and 135 waiting. All [111 ready calculations](PAPERS_TONIGHT.md#are-enough-jobs-waiting) fit the waiting jobs. With the same 16 retries and 50 additional calculations the gap would be 42. Check the current preview first.

**29 December, earlier · [the combined ARC check](#check-added-features-on-herg-ki) passed.** All 16 retries and the 115 ready calculations fit the 135 waiting jobs. With 50 more calculations for C04, S01 and MoleculeACE the gap is 46. [Preview jobs on ARC login](#queue-ahead-on-arc). No retries or experiments have opened.

**29 December · [the worker and Ang2 checks passed](#check-the-worker-without-changing-arc).** `worker_check_MJ5v4XBw` preserved all nine local files and left the live checkout unchanged. The seven running jobs still use that checkout. All 16 failed antibody folds now have matching reports. No retry was released.

**29 December, 04:15:36 UTC.** Seven jobs were running without warnings. All 115 ready calculations fit the 135 waiting jobs by wall time. The new results for Buchwald–Hartwig fold 0 and MDR1 fold 2 passed verification at 04:42 UTC. The [55 verified folds](PAPERS_TONIGHT.md#where-are-all-195-folds) include both.

**29 December, 05:37:46 UTC.** Seven jobs advanced. The 135 waiting jobs still cover the 115 ready calculations, including 40 retries after time limits. Keep all waiting jobs queued. No extra jobs requested.

**The two hERG Ki fits and [all 30 MoleculeACE targets](#check-distances-in-parallel-on-arc) finished.** The [saved results](#check-added-features-on-herg-ki) passed together. Neither example needs a repeat.

**29 December at 03:29:26 UTC.** All seven jobs advanced. No warnings remained. The 135 waiting jobs still covered all 117 ready calculations, including 41 timeouts eligible to retry. Keep the 18 spare jobs queued. No new completion recorded.

**29 December at 02:57:30 UTC.** Seven jobs were active. The 135 waiting jobs covered all 117 ready calculations, leaving 18 spare. No new finish after ADME MDR1 fold 1. Doyle plates fold 0 advanced despite a slow warning. No warning about running out of time. Keep the waiting jobs.

**28 December at 23:10:19 UTC.** The 135 waiting jobs covered all 118 ready calculations, with 17 spare. ADME MDR1 fold 0 passed verification. The next step is the [private check](#check-the-worker-without-changing-arc). Keep the jobs waiting. The 15 reviewed retries remain closed.

**28 December at 20:11:45 UTC.** Slurm confirmed seven active jobs and 135 waiting for 119 ready calculations, including 43 timeout retries. No extra jobs needed at this reading. The next step is the [private check](#check-the-worker-without-changing-arc). Keep the 16 spare jobs for the reviewed retries.

**28 December at 19:54:57 UTC · [Queue after submission](#check-the-queue-after-submission).** Slurm accepted all 16 jobs from preview `435cfaf7880a4056`. Seven jobs were running. Slurm confirmed the 72-hour job `14428598` waiting at 19:28 UTC. The 135 waiting jobs covered 101 original searches, four FLAb builds and 14 pretraining comparisons by requested wall time. Keep the spare jobs for the reviewed retries. No need to submit or hold jobs at this reading. The next action is the [private worker check](#check-the-worker-without-changing-arc), which leaves the live checkout and all attempts alone.

**28 December at 15:40:39 UTC.** Job `14428431` started Mpro fold 1. Of 126 ready calculations, 125 could fit the 125 waiting medium jobs. Allowing for the 15 reviewed retries gives 15 medium jobs and one long job to request. The earlier request and the second preview both stopped. Neither submitted jobs. The [subsequent submission](#check-the-queue-after-submission) succeeded.

**28 December, 15:37:13 UTC.** The [saved scores](PAPERS_TONIGHT.md#qm9-and-herg-blocking) for QM9 totalled 3,098 of 3,360 across the three general searches. hERG blocking had 281 saved. hERG IC50 still needs its pruning record checked.

**28 December, 15:34:23 UTC.** The [five fold 0 logs](PAPERS_TONIGHT.md#qm9-and-herg-blocking) reached 1,001 of 1,152 configurations on QM9 gap, 1,344 of 1,440 on dipole, 762 of 768 on polarizability, 281 of 3,360 on hERG blocking and 2,712 of 3,360 during hERG IC50 pruning. The separate worker check reads saved work. Use the next attempt to confirm actual reuse.

**28 December, 04:27:11 UTC.** Slurm confirmed all [48 timeouts](PAPERS_LEDGER_REVIEW/timeouts_28_dec.tsv) could retry. No job was active. The 119 waiting jobs covered 119 of 127 calculations. Seven more fit 48 hours and one needs longer. A follow-up received at 14:18 UTC confirmed the same counts. Interactive sessions `14425460` and `14425475` ended at 05:17:42 and 07:21:35 UTC. The saved FLAb counts still need verification. No further submission confirmed.

**Mac Terminal · any folder with Seagate connected.** `python3 -B /Users/apunt/repos/KIRBy/tests/experiments/papers/master_list.py --next` prints the [ARC reader command](#run-without-the-chat). To preview a fixed number of advance jobs, use `--next ahead`. Use `--next sessions` to include a dated ARC copy of the list. The Mac path is unavailable on ARC.

**Keep spare jobs queued.** [Array `14413218`](PAPERS_LEDGER_REVIEW/results.md#how-can-a-spare-allocation-reach-papers) has its own assignments. Verify the original calculation and the worker taking over before counting any of those allocations for Papers. No such transfer was confirmed on ARC. The extra Mac checks for these jobs were added after the private worker file was prepared.

**The [private antibody checks](#check-only-the-failed-antibody-fits) covered all 16 failed folds.** The 29 December worker review passed. Keep the reports. Before installation, check again for active jobs and changes to the checkout. The Mac path `~/repos/KIRBy` resolves to a different directory inside the ARC session.

**28 December, worker preview `worker_check_FiKJVCUD`.** The file `tests/experiments/papers/plan.py` changed after the preview copied seven pretraining files. The final comparison stopped. No update, retry or submission took place. The edit lets pretraining comparisons start alongside main searches. It leaves pretraining itself behind the other work.

**The updated preview checks nine files.** The new `tests/experiments/papers/pretraining_selformer.py` matched the Mac file exactly at SHA256 `1f59e22d534340bced8f3f5c9c8ce94d0a8ebb2bf6caba8da69434f4b4b085ee`. The check preserves seven tracked pretraining edits as they stand on ARC. The two separate scripts `pretraining26_views.sh` and `pretraining_dispatch.sh` stay outside the update. The private copy must match the queue edit for `1e8bd145`, with SHA256 `a572004b05a1eed221f241f342ce215ae57a8e2aac70b59a1ce1955eec38ef8c`. A different queue change or an edit during verification stops the check. Keep the local files and the earlier report. The separate Ang2 check matched the second failed attempt.

**Previous counts.** The initial reading verified 50 of 195 original folds, 41 pretraining comparisons and 35 build records and headers. Of 145 outstanding original folds, 74 were ready for a first attempt, 35 could retry after a time limit, 20 were waiting for FLAb and 16 had no automatic retry. The report matched 15 of those failures.

**28 December, 04:19:46 UTC.** All five hERG Ki folds passed verification. No further recovery is needed. The [build audit](PAPERS_TONIGHT.md#qm9-and-herg-blocking) passed for all three QM9 properties and hERG blocking. Only the four FLAb builds remain. Sample order and feature values still need checks during loading. The 01:55 UTC queue report below predates the change to the queue order.

**28 December, 01:55 UTC.** ARC reported `1e8bd145`. The 119 medium jobs waiting for priority covered 113 ready calculations by requested time. Slurm confirmed no active job. The ledger still showed 48 running claims, including 39 eligible retries. The nine other claims were eligible by 04:27 UTC. Recheck jobs before installation. No additional jobs were needed at this reading.

**Saved work.** The ledger recorded 50 of 195 original folds complete and 16 failed. [Mpro fold 0](PAPERS_TONIGHT.md#arc-progress) passed verification on attempt 3 in 44,831.7 seconds. The ledger recorded 35 of 39 builds complete, up from 31. The hERG blocking build finished in 5,950.4 seconds. The subsequent audit confirmed QM9 accounted for the other three. Pretraining comparisons remained at 41 of 55. Factor Xa fold 1 from job `14323472` was still excluded.

**Job `14381211`.** Slurm recorded a timeout at 12:27:22 UTC on 27 December during attempt 2 of FLAb Adams binding. The earlier completed Mpro search on the same job counts once.

**27 December, 01:11:29 UTC.** Mpro fold 0 was still running at 3,544 of 3,712 general configurations. Job `14381211` had 11 h 15 min left without a warning. The queue still covered all 97 ready calculations. Factor Xa pretraining fold 1 remained held after its first timeout. At 01:05:25 UTC there were 31 of 39 builds, 48 of 195 original searches and 41 of 55 pretraining searches complete.

**27 December, 00:46:25 UTC.** Mpro fold 0 reused all 4,016 saved pruning scores and all 2,750 saved scores across inner folds. Attempt 3 on job `14381211` reached 3,445 of 3,712 general configurations. The job had 11 h 40 min left with no warnings. The 148 waiting jobs covered all 97 eligible calculations. The earlier [00:17:56 UTC reading](PAPERS_TONIGHT.md#arc-progress) confirmed all five AbAgym EGFR folds and 48 verified original folds in total.

**26 December, 20:08:41 UTC.** Slurm confirmed job `14381211` was running. The `CHECK JOB` warning cleared. AbAgym EGFR fold 4 was still on attempt 1 and had reached 2,859 of 2,896 general search configurations. The ledger still had 47 verified original folds. The 148 waiting jobs covered all 98 eligible calculations.

**26 December, after 19:11 UTC.** The audit verified all 47 original searches recorded complete. The report gave no exact time. The ledger changed during the report, which showed a warning for job `14381211`. The 20:08 UTC check resolved the warning. The report still showed enough waiting jobs, with measured times missing for 91 of 98 ready calculations.

**26 December, 19:11:58 UTC.** The [verified hERG Ki fold 4 result](PAPERS_TONIGHT.md#arc-progress) brings the total to 47 of 195 original folds. Fold 3 remains failed with no retry. Job `14381211` moved to AbAgym EGFR fold 4. The 148 waiting jobs covered 92 searches and six builds. No more jobs were needed. Check the worker version before any installation.

**26 December, 17:43:05 UTC.** [ARC progress](PAPERS_TONIGHT.md#arc-progress) confirmed three of five hERG Ki folds verified. Fold 3 still showed as failed. Job `14381211` on fold 4 had 367 similarity configurations left and no warnings. No build was active. The 148 waiting jobs covered all 99 ready calculations. No additional submission was needed.

**26 December, after 11:24 UTC.** The ARC checkout at `1e8bd145` has seven edited pretraining files. The earlier installer knew six. The Mac update preserves `pretraining_encoders.py` too, copies each edit to a separate checkout and checks that the reviewed contents are unchanged before and after the update. The 36 local installation and classification checks passed. The new installer has yet to run on ARC.

**26 December, follow-up after 13:13 UTC.** The [breakdown of all 195 folds](PAPERS_TONIGHT.md#where-are-all-195-folds) confirmed 93 ready original searches and six builds. The 148 waiting jobs covered all 99 by requested time. Of the 99, 91 had no measured time. The ledger changed while the report ran, so the figures describe the initial reading.

Only hERG Ki fold 4 was running. From 13:13 to 15:13 UTC job `14381211` advanced from 119 to 2,302 of 2,360 configurations in the general search. At 15:55 UTC the log showed the general and kNN searches had finished and pruning had begun for similarity. The log preceded verification of the [inner scores](PAPERS_TONIGHT.md#arc-progress). No warning remained. Check the installation before opening more work.

## Concurrent interactive work

**ARC login · one tab per allocation.** Skip this line in a free ARC session with 8 CPUs and 64G. Keep sessions doing cliff calculations separate.

```bash
srun --clusters=arc -p interactive --time=04:00:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

**Inside each allocation · run once after the compute node prompt appears.** Use the same general worker and run directory as the queued jobs. The ledger chooses each calculation. The command checks the allocation and stops on a login node before the worker can claim work. A time limit still uses an attempt.

```bash
cd /data/stat-ecr/scat9264/KIRBy && [[ ${SLURM_JOB_ID:?Use an ARC interactive session} =~ ^[1-9][0-9]*$ && ${SLURM_CLUSTER_NAME:-} = arc && ${SLURM_JOB_PARTITION:-} = interactive && $(hostname -s) != *login* ]] && bash tests/slurm_scripts/papers_worker.sh --run /data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
```

The worker checks the result and can take more work in the same session. If it finds nothing eligible, it exits. The worker can use saved work and its usual checks of memory, time and settings still apply. It can also take a calculation with no measured time. On 29 December at 05:37 UTC there were 102 such calculations among the 115 ready. A four-hour finish is uncertain.

The ledger checks ownership under a lock. In a Mac check of `1e8bd145` with the ARC queue order, two interactive sessions and one batch job took three different Pruned folds of one task. Each finished one calculation. The check used simulated jobs, views and scores. See `race110c.log`. The local ARC pretraining changes were unavailable. A general worker defers retries that previously ran longer than the time left while it can take other work. Naming a step bypasses that preference.

**Pruning.** Outer fold 1 can start before outer fold 0. Each outer fold sets its test samples aside and uses its own inner folds 0 and 1 to decide which settings to keep. The saved work for that outer fold has a separate name. The Paper 3 review of the first 124 noise results still comes before the later 800.

**Four-hour sessions.** On `1e8bd145`, the active search checks whether to save [between configurations](src/kirby/find_best_hybrid.py). During pruning it writes a checkpoint every 100 configurations. Across all inner folds it saves groups of 25 scores. Both also check for five elapsed minutes. A long fit can go past five minutes. A time limit counts towards the four attempts. A retry needs the same inputs and settings. Read the log for `CHECKPOINT NOT WRITTEN` if the saved count looks low.

**Restart check, 29 December.** On the Mac an isolated copy of `1e8bd145` ran outer fold 1 alone on 120 synthetic samples. Only 96 training samples reached the search. I stopped the process twice without cleanup. The first restart reused 99 of 103 evaluated settings during pruning. The second reused 25 of 28 scores across all five inner folds. The database matched an uninterrupted search on all 156 scores and saved blueprints, excluding timing. This checks a Pruned search. Builds and pretraining comparisons save work separately.

**Capped search, 31 December.** In an isolated Mac check on 120 synthetic samples, outer fold 1 restarted with 100 of 103 pruning scores. A separate 24-configuration test used a simulated clock to check the five-minute saves. After two abrupt stops, it reused three of four pruning scores, then three of four scores across the inner folds. The [uninterrupted check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/cap365c.log) matched all 24 scores, the scores on each inner fold, the saved blueprints and the winner. These checks used `1e8bd145` and the ARC queue order. The actual HLM checkpoint contents remain unverified.

**Pretraining comparisons.** On 96 synthetic training samples, a small Reduced comparison for LogD ran 16 SVM configurations. Reopening the complete comparison repeated none. With 14 saved, the search ran just the two missing configurations. All five inner folds reused their feature importance and allocation scores. All inner scores matched the uninterrupted comparison. Some budgets had fewer useful features than requested. The checks used `1e8bd145` with the reviewed queue order and the current Mac code separately. The other ARC edits were unavailable. See `again117olda.log` and `again117a.log`.

**Saving before the four hours end.** The local worker now passes the end time to the search even when Slurm gives only the time left. During pruning the search saves again once the time since the last save reaches the time remaining. In the final five minutes the later search saves each finished score. At the same two simulated stops, the Mac code reused all 103 pruning scores and all 28 later scores. ARC code `1e8bd145` repeated seven. All 156 saved scores and blueprints matched. This check cannot guarantee that a fit in progress will finish. See `prune113olda.log`, `prune113a.log` and `prune114a.log`. The proposed worker `45cb90cc6f4b` predates the new pruning checks and the change to pass on the time left.

**C33 restart, 29 December.** In a local test on 80 artificial samples I stopped the process after 27 of 50 configurations with fewer than five minutes left. Revision `fe026d6c` repeated seven. The [new worker](src/kirby/find_best_hybrid.py) at `e4d65505` kept all 27 and evaluated the remaining 23. Both runs matched all 80 predictions from an uninterrupted SVM run. A fresh process repeated no configurations. See `before258.log` and `after259.log`. ARC run time remains unmeasured.

**Combined check on the Mac.** The separate copy passed [1,344 tests in 51 files](PAPERS_LEDGER_REVIEW/results.md#what-is-in-the-proposed-worker). I repeated the two interruptions with the proposed worker and the changes for four-hour sessions together in a separate copy (`13d6cb8ce913`). All 103 and 28 scores were reused. The 156 scores and blueprints matched the uninterrupted search. Three simultaneous workers took distinct folds, 1, 0 and 2. Each finished one calculation. The times, samples and Slurm jobs were simulated. The [private ARC check](#check-the-worker-without-changing-arc) now includes these changes. They are not installed.

**View count on restart.** The saved blueprint and the database both kept the requested number of views. Python omitted that number from the returned results for 13 of 32 surviving settings. The [ARC winner check](tests/experiments/papers/pruned_winners.py) reads directly from the database. The local reader fix restored all 32 counts, with identical scores. See `pruning111b.log` and `prune112a.log`. The change has not been installed on ARC.

This general worker reads the current settings. [Opening C01 and C04](#open-the-checked-paper-2-experiments) uses the same workers. Paper 3 stays closed.

## Preview C33 before prediction

In a free ARC interactive session, paste this once. It reads the saved Pruned results for all 39 tasks using a private copy. The working checkout, results and queue stay unchanged.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --no-tags origin similarity-metrics-study && git --no-pager show 52c4258b3009:tests/slurm_scripts/papers_c33.sh | bash -s -- 52c4258b3009 /data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
```

The terminal reader prints this command with `--next c33`. For the three recommended tasks, append `logd herg abagym_EGFR`. The reader also accepts `--c33 logd herg abagym_EGFR` to see the historical results without reading the live ledger. The report lists the eligible settings, the feature budgets and the seconds spent on matching Pruned settings where recorded. It shows which earlier budgets would change if C33 used five folds instead of three. [How to read the comparison](PAPERS_LEDGER_REVIEW/budgets.md#which-datasets-should-run-c33-upfront).

**For current scores and times on unfinished tasks**, append `--budget-times` to the command above. The terminal reader also prints the complete command with `--next times`. The check covers every task with a verified original Pruned fold. A task with missing evidence is listed separately. A waiting C33 comparison does not block this check. The 81 Mac tests used a separate copy and synthetic scores. Current ARC timings still require the ARC check.

### After a dataset decision

The [ledger command](tests/experiments/papers/budget_start.py) in `457ba0929349` still needs installation on ARC. Keep the [active checkout unchanged](#protect-a-running-search-when-the-code-changes). No dataset has been selected.

After agreement on a dataset and installation, `ledger.py c33-start` previews the choice. Supply `--run`, `--task` and `--folds` with the agreed values. The currently implemented comparison requires `--settings-from training_fold` and `--augmentation none`. Each outer fold uses its own Pruned settings. C33 uses original views. Pruned keeps its approved augmentation choices.

For a named task with three C33 folds, the extra comparison requires `--folds 0 1 2 --add-folds 3 4`. This applies only when the task is first selected. It leaves previous choices and attempts unchanged. Tasks already covering all five use `--folds 0 1 2 3 4`. Review the optional fold times and any changed feature counts before choosing. Neither form changes Pruned.

Only a matching `--apply` value saves the named choices. The ledger checks for competing attempts before saving. Neither paper opens as a whole. Existing workers with the updated code can take the named C33 calculations when the required Pruned searches finish. No new job is submitted. A plan with only folds 0–2 leaves predictions waiting for folds 3 and 4.

## Check how many jobs are needed now

**ARC login.** To refresh an existing forecast, run the `queue` line printed by the reader. To start from another terminal, use this one command. On the Mac, `master_list.py --next queue` prints the same line.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" queue
```

The preview covers ready calculations only. It counts waiting jobs by memory and time, requests 48 hours for ordinary work and allows 72 hours when needed. It submits nothing. To request the extra jobs, use the command ending with `--preview-id` and its code once. If Slurm gives an uncertain reply, check the queue for newly accepted jobs before requesting more.

## First Crop check on ARC

**31 December.** The [first check](PAPERS_LEDGER_REVIEW/crop.md#first-10800-second-key-on-arc) and the ordinary request in a second private ledger both gave 1,046 correct out of 1,439. Zero Crop fits were in the December ledger. After earlier workers finish, use `--next crop` in an interactive ARC session with four CPUs and 16 GiB to check readiness.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" crop
```

The [private ledger](PAPERS_LEDGER_REVIEW/crop.md#ordinary-crop-fit-with-the-39-existing-tasks) checked all 660 requests and ran one fit. The reader reuses that evidence and checks the installed worker. This preview leaves the live ledger and jobs unchanged.

**Keep active and waiting jobs.** At zero active workers and with no unconfirmed claims, the reader can offer installation followed by a [preview of one Crop fit](PAPERS_LEDGER_REVIEW/crop.md#adding-the-first-checked-crop-request). Only the command with that preview ID adds the pending fit. The ledger decides which general CPU worker takes it. The command starts no worker.

## Crop counts and imports on ARC

Optional check inside an ARC interactive CPU session. The [report](PAPERS_LEDGER_REVIEW/crop.md#optional-crop-status-on-arc) checks saved fits and packages. A notice and report path appear immediately. The terminal shows totals when it finishes. Interrupting it leaves ledger jobs and settings alone.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" crop-status
```

## Check the queue after submission

**ARC login.** The queue check below prints counts only. No settings, jobs or attempts change. A job can take another calculation after finishing the current one.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" counts
```

On the Mac, `master_list.py --next status` prints the same command. With the new reader, `queue` previews the time and memory needed. Only the separate `queue --preview-id` command requests jobs. The terminal shows the number of confirmations, any failures and the private log path. If a submission stops, check current counts before requesting more.

## Queue ahead on ARC

**The preview accounts for any jobs already added.** Use the most recent count alone. The D2 pretraining comparison on fold 4 needs more than 205,391 seconds including setup under the current rule. The 72-hour request can accommodate it. New jobs take available work when they start. No retry is released by a submission.

**Check what the longer job takes.** On ARC a 72-hour job could take a shorter calculation first. The [proposed worker](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan) gave D2 priority in three local checks. The queue command alone does not install that change.

**Already on ARC.** Skip this transfer unless the queue file is missing. On the Mac, `master_list.py --next ahead` checks the local copy and prints both commands.

Queue preview SHA256 `9438890b11b86ffb44b64ad3abb5edf2be59cb2ebd090bbc0146f6739c1c5f3d`

```bash
scp /Volumes/seagate/papers_ledger_20261216/papers_queue_9438890b11b8.pyz scat9264@arc-login.arc.ox.ac.uk:/data/stat-ecr/scat9264/papers/
```

**Optional advance preview.** On 31 December, 46 more jobs were waiting than the number of ready calculations. No additional submission was needed. The 16 antibody retries and 23 C04 calculations account for the earlier `--ahead 39` example. The preview counts jobs already waiting and excludes Paper 3. Check [current demand](#check-how-many-jobs-are-needed-now) before any submission.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" queue --ahead 39
```

Only the command with a matching preview ID can submit jobs. Accepted job numbers go into the saved report. For an interrupted or partial submission use the [queue totals](#check-the-queue-after-submission) first.

**As work opens**, reduce the advance count to avoid counting the same calculations twice. If only the 16 reviewed retries open, use `--ahead 23`. If only C04 opens, use `--ahead 16`. Once both open, use `--ahead 0`. Subtract work already running or finished.

Keep the waiting jobs. All use the same general worker. The ledger assigns eligible work when the worker asks for it. Neither check holds, cancels or changes existing jobs.

The copy runs beside the production checkout. Batch jobs still use the installed worker. In the [Mac checks](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan), the scheduler and durations were simulated. The seven pretraining file edits on ARC were unavailable locally. No queues, switches or attempts changed.

## Protect a running search when the code changes

**29 December · Mac only.** The [combined test](PAPERS_LEDGER_REVIEW/results.md#what-did-two-sessions-finish) covered the worker, the first experiments and shared ProstT5 predictions. The installer preserved the supplied queue change and seven simulated pretraining edits. It stopped when a job started during the check. It also detected a later change to a preserved file.

**29 December · checking the nine local files.** The revised [installer](tests/slurm_scripts/papers_install.py) and [status report](tests/slurm_scripts/papers_tonight.py) passed 56 local tests with the Paper 2 start checks. The test copy preserved the exact queue and SELFormer files and seven simulated pretraining edits across two installations. An unexpected file, changed SELFormer file or changed queue edit stops installation. Keep the live checkout unchanged while any worker uses it.

**29 December · before releasing retries.** The [retry command](tests/experiments/papers/retry_failed_searches.py) now checks the installed worker and active jobs. The [earlier private ARC check](#check-added-features-on-herg-ki) verified the saved results on the previous copy. The 74 proposed file changes include the later worker checks. The [local checks](PAPERS_LEDGER_REVIEW/antibodies.md#what-the-latest-arc-check-found) passed. Check the revised copy on ARC before use. Leave the existing workers and all 16 failed folds as they are.

**Earlier Mac review.** The 53 proposed changes passed 938 distinct tests in 34 files. Only `papers_install.py` and `papers_tonight.py` differ from the previous proposal. The 14 additional tests are included in the 938. See `/Volumes/seagate/papers_ledger_20261216/papers_worker_review_45bd89aaebb7` for the patch, both starting revisions, exact files, tests and evidence. Keep this folder on the Mac. Only [the private check](#check-the-worker-without-changing-arc) needs transferring.

**Earlier Mac review.** The previous 53 proposed changes passed 924 distinct checks in 34 test files. The folder `/Volumes/seagate/papers_ledger_20261216/papers_worker_review_36bfa32d9041` contains the patch, exact file list, starting revisions, checks and references to the logs. The earlier set of 51 changes passed 893 checks. Keep the older folder for comparison. The current preview includes the [tests for spare allocations](PAPERS_LEDGER_REVIEW/results.md#how-can-a-spare-allocation-reach-papers). The initial model fits on new datasets remain separate and closed.

**Local checks on 26 December.** Replacing worker files while a job was running cost hERG Ki fold 3 its saved blueprint. The [installer](tests/slurm_scripts/papers_install.py) now repeats the Slurm check after verifying the scores. An active job, an unconfirmed claim, or a job starting up on this run stops a change to the worker files. Pending jobs and confirmed timeouts allow the update. An unchanged revision can still be checked.

The revised worker holds a shared lock for its checkout while running. A worker arriving during the installer’s update waits, then reloads the entry point. The protection requires the revised installer and worker. Older workers and direct Git updates do not participate in the lock. Confirm the older jobs have ended before the first installation. Leave running jobs alone and use a separate checkout for diagnosis.

**One file can change a result.** A local test changed only the QM9 structures, the activity cliff settings, the list of transfer directions or the code for the similarity coefficients. The previous installer missed all four changes. The revised installer detected each one. It refused the update while a job used the checkout. The same check now covers code for sequence inputs. No new dataset has been opened.

The 36 temporary checkout and reporting checks passed in 38.64 seconds. The [combined check](PAPERS_LEDGER_REVIEW/antibodies.md#checking-the-changes-together) also included recovery and the search code. The seven ARC pretraining edits were simulated in the installation tests. The actual edited contents and the filesystem locks between ARC nodes still need checking. No production update was run.

**28 December · combined update.** In the [41-file check](PAPERS_LEDGER_REVIEW/antibodies.md#checking-the-changes-together), a simulated job started between checks and prevented the installation. With only waiting jobs, two successive installations preserved all eight changes in the test copy, including the queue edit with the exact digest supplied from ARC. The report rejected a subsequent change to the simulated pretraining code and accepted the original contents when restored. The actual seven pretraining edits and the shared lock across nodes still need testing on ARC.

**28 December · rechecking the proposed update.** The [combined tests](PAPERS_LEDGER_REVIEW/antibodies.md#checking-the-changes-together) included the queue update and the longer job. In a separate Mac checkout a job starting during the check stopped the update. With 124 simulated waiting jobs, installing twice preserved eight changes, the settings and every ledger entry. The status report accepted exactly those eight changes, detected a new change in `pretraining_encoders.py` and accepted the restored copy. The Mac used the actual queue edit and seven simulated pretraining edits. See `installerLong28a.log` and `proof31a.log`. No installation on ARC.

**28 December · installation rehearsal.** In a temporary Mac checkout with the same 3,876 calculation names, the installer stopped when a simulated worker started between the two checks. With 119 waiting and none active, the proposed worker passed installation and a second check in 35.96 seconds overall. All 29 files matched the patch. The queue edit matched the supplied ARC digest and the seven simulated pretraining edits were preserved. The ledger and settings stayed unchanged. The actual ARC edits, claims and locks still need checking.

**28 December · extra worker files.** The installer could accept a worker module present only in the private copy. A module in the production checkout that Git did not track could also evade comparison, including one ignored by Git. Both Mac checks now identify extra files in the worker paths and leave the files in place. Local notes, outputs and unrelated scripts stayed unchanged. All 72 tests passed. See `extra45a.log` and `extra45b.log`. The earlier private ARC preview remains unchanged.

## hERG Ki fold 3

**Closed on 28 December at 04:19:46 UTC.** All five hERG Ki folds passed verification. Attempt 2 on fold 3 took 215.7 seconds and reused all 4,868 scores across the general search (3,248), kNN (180) and similarity (1,440). Both scores and budgets matched the [independent check](PAPERS_TONIGHT.md#arc-progress) exactly. No recovery or further retry is needed.

**26 December, 12:25 UTC.** The [ARC report](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) confirmed that the general, kNN and similarity scores passed verification. The SVM obtained inner RMSE 0.595040 at 500 features. The DNN obtained 0.596254 at 2,000 features. The ledger still counted 46 verified original folds. The original attempt lacked a saved blueprint.

Job `14381211` started with `b0ea8b23`. The attempt ran from 03:13:26 to 11:32:58 UTC and took 29,971.2 seconds. After 29,962 seconds of searches, code from `1e8bd145` tried to save the winning settings using three arguments. The previously loaded function accepted two. The exception was `TypeError: pruning_revisions() takes 2 positional arguments but 3 were given`. The earlier feature budget warning was unrelated. Fold 4 ran in a separate Python process.

The Mac [recovery preview](tests/experiments/papers/recover_search_summary.py) is for a failed attempt with matching saved scores and a missing blueprint. The automatic retry resolved this case.

The Mac version of `papers_tonight.py --original-folds` now checks the saved scores after this specific error. A verified score with a missing report still appears under the actual retry status. A database missing kNN scores fails the check. The command makes no correction. All 43 local checks passed.

**Check against the ARC revision.** A separate Mac copy used `1e8bd145` and only the five changes needed for recovery and the terminal report. All 32 checks on synthetic ledgers passed, including the 24 recovery checks. Of 92 imported project files, the other 87 matched the revision byte for byte. The test omitted the seven local ARC pretraining edits. The saved Mac copy beside the interactive master list is `herg_ki_report_1e8bd145`. It contains separate patches for code and tests and a file listing the checks. Neither patch is installed on ARC. Do not replace code used by an active worker.

## Current checks

**Pretraining files on the Mac · 27 December.** Keep the [prediction checks](PAPERS_LEDGER_REVIEW/inputs.md#can-the-saved-predictions-reproduce-each-score) and [restart checks](PAPERS_LEDGER_REVIEW/inputs.md#what-repeats-after-a-time-limit) together when comparing the two versions. The changes to `pretraining.py` and `pretraining_ready.py` use the matching `pretraining_artifacts.py`, `pretraining_predictions.py` and `pretraining_task_fits.py`. These are separate from the antibody preview below. Preserve the seven ARC edits and compare the changed files together before testing training.

The [ARC progress chat](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) is the place for server reports. Adelaide runs any necessary server commands. The main ledger chat reconciles the evidence and handles decisions. No forwarding between specialist chats is required.

- Preserve the run, its settings, the local pretraining edits, the saved results and attempt counts. Distinguish the checkout version, the versions workers started with and the calculations they actually ran.
- The checkout includes a change to which samples stop training in the Paper 2 five-model experiment. Before using it, verify the live Paper 2 selection, the named prediction tasks for that experiment, claims and result files. Keep the training choice open. Existing original searches do not use this experiment.
- On the next status reading reconcile Slurm, the claims and saved work. Verify the next completed result before relying on it. Check the first fits for hERG blocking and the three QM9 properties. Check the four FLAb attempts. Leave the completed QM9 and hERG blocking builds in place.
- Recount ready work against waiting jobs by resources after any change. Count only jobs for this run. Check coverage again as the remaining builds finish or further searches open.

## Recover the four H3 results

**Closed. No recovery needed.** All five CDR flexibility H3 folds are recorded complete. The four retries under job `14381176` matched the earlier scores and budgets. They count once each.

## Check only the failed antibody fits

### Check the worker without changing ARC

**29 December · [Mac proposal](PAPERS_LEDGER_REVIEW/results.md#what-is-in-the-proposed-worker).** The worker with the four-hour session changes passed 1,344 tests in 51 files. The preview checks 577 files before copying the local edits. It verifies the saved original Pruned scores and shows [how often 2,000 features won](PAPERS_LEDGER_REVIEW/paper2.md#how-often-did-2000-win). For each task and model it compares the inner scores and scoring times at 1,000 and 2,000. It reports the number of features used by the best settings and the best smaller budget on each RLM fold. The private preview also compares [original Pruned and pretraining inputs](PAPERS_LEDGER_REVIEW/inputs.md#did-both-searches-use-the-same-molecules) and reports [the added features in each inner fold](PAPERS_LEDGER_REVIEW/results.md#how-often-did-the-search-add-features) separately from the final rebuild. No new fits, installations, retries or submissions.

**Earlier ARC check.** Keep `/data/stat-ecr/scat9264/papers/worker_check_MJ5v4XBw`. The [private check](tests/slurm_scripts/papers_update_check.py) passed with the production queue order, seven edited pretraining files and SELFormer. All 53 Pruned folds and 41 pretraining comparisons passed. The 35 finished builds passed file and header checks. The four final checks returned zero. The worker remains uninstalled.

**No repeat needed.** The first 15 failures matched `check_ginkgo_skxs5fq5` and `check_ginkgo_onhw6mzk`. [Ang2 fold 4](PAPERS_LEDGER_REVIEW/antibodies.md#checking-ang2-separately) matched `check_ginkgo_1x400jp2` separately. The printed queue estimates included the first 15. [Count Ang2 once](PAPERS_TONIGHT.md#are-enough-jobs-waiting) when planning all retries.

The [saved examples](PAPERS_LEDGER_REVIEW/results.md#herg-ki-distances-on-arc) matched all five original Pruned folds. The [Mac splits differ](PAPERS_LEDGER_REVIEW/paper3.md#which-distance-results-can-be-compared). The new check keeps the earlier examples. It uses the seven local pretraining edits, SELFormer and the reviewed production queue order.

Keep the earlier `saved.log` for the timeouts and FLAb counts, `ang2.log` for the separate failure, `plan.log` for the [4,626 reference calculations](PAPERS_LEDGER_REVIEW/results.md#checks-on-the-list), `reduced_lists.log` for the two ways of shortening the search and `receipts.log` for the 16 jobs submitted on 28 December. The current waiting total already includes any of those jobs still waiting.

**1. On the Mac**, copy the preview. Skip the transfer if the combined command already copied this file. Check that the transfer finishes before requesting a node. The Mac command `master_list.py --next saved` checks the worker file on the attached drive first.

Worker preview SHA256 `c4646d9dfc301e8fad3ee60f4c0cc40c8ef4252b83a4a880a62f4c6e961c55df`

```bash
scp /Volumes/seagate/papers_ledger_20261216/check_worker_c4646d9dfc.sh scat9264@arc-login.arc.ox.ac.uk:/data/stat-ecr/scat9264/papers/
```

**2. On ARC login**, request an allocation. Skip this line if you are already in an ARC interactive allocation with 8 CPUs and 64G.

```bash
srun --clusters=arc -p interactive --time=00:59:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

**3. After ARC gives you a compute node**, run the preview.

```bash
bash /data/stat-ecr/scat9264/papers/check_worker_c4646d9dfc.sh
```

Keep `report.log` for the scores and job IDs. The private `pruned_budgets.tsv` contains the scores at all eight budgets for each model on the verified original folds. The private `pruned_costs.tsv` gives measured seconds at each budget and times for the settings scored at both neighbouring budgets. These times include scoring on the inner folds. They exclude adaptive pruning and work shared across settings. The duration of the last attempt applies to the whole fold and repeats for each budget and model. Count it once per fold. Read each estimate on its own. All three use the same waiting jobs. An active or unconfirmed job means the production checkout stays unchanged. A clear reading applies only at the time shown. The installer checks again before changing the code.

This check expects `1e8bd145` with the reviewed queue change and checks the local pretraining files. If the version or local files differ, keep the changes and compare again. The [wider changes on the Mac](PAPERS_LEDGER_REVIEW/results.md#which-changes-need-checking-on-arc) require separate checks. No repeat of the AC-SINS or Ang2 fits is needed.

### Both AC-SINS checks passed

**Finished on 27 December.** The private script ran twice on `arc-c296`. Both checks verified alternatives for all five Ginkgo AC-SINS folds on the original training samples. Each preview matched those five failures and ten earlier failures. Both previews covered the same 15 folds. No complete search was verified by these previews.

| ARC check | Private folder under `/data/stat-ecr/scat9264/papers` | Log under the December run | Outer folds matched |
|---|---|---|---|
| First AC-SINS check | `antibody_check_Ad344Bfb` | `logs/check_ginkgo_0_lrd5sm/check.log` | 5 |
| Second AC-SINS check | `antibody_check_i7Kkdeg5` | `logs/check_ginkgo_skxs5fq5/check.log` | Same 5 |
| HIC and AbCoV KD | `antibody_check_JNeSMViy` | `logs/check_ginkgo_onhw6mzk/check.log` | 10 |

Use the [second AC-SINS report](PAPERS_LEDGER_REVIEW/antibodies.md#27-december--checking-ac-sins-separately) and the original HIC and AbCoV KD report when rechecking the latest attempts. No repeat diagnostic is required while the same attempts and inputs remain current.

**Leave `--apply` off.** No retry has been released. The worker at `1e8bd145` cannot read these records. After the [installation checks](#protect-a-running-search-when-the-code-changes), verify the actual worker version and match the failures again. Review only the folds that still match. For Ang2 use `check_ginkgo_1x400jp2`, which matched the second failure. The first 15 matched folds and the additional Ang2 fold together account for all 16 failures.

**Why the earlier preview omitted AC-SINS.** On each of the five outer folds, the Gaussian process gave constant predictions for all ten views. The search could not divide the feature budget. On [outer fold 3](PAPERS_LEDGER_REVIEW/antibodies.md#what-the-latest-arc-check-found), even the choice between AbLang2 and IgT5 had no Spearman score for either view. Ang2 fold 4 was outside this review because an automatic attempt remained.

### What ARC checked

On 27 December, the saved log for `check_ginkgo_onhw6mzk` confirmed the same error on pruning fold 0 of outer folds 0, 1, 2 and 4. On outer fold 3 the earlier check reproduced the failure on both pruning folds. The preview confirmed ten possible retries. The queue reading is independent of this diagnostic.

The first call on `arc-c296` under `14411082` could not find the separate script. The subsequent check ran the private copy `antibody_check_JNeSMViy`. The [record of the diagnostic](PAPERS_LEDGER_REVIEW/antibodies.md) identifies the code, outputs and remaining checks. Exit 1 covered the unresolved AC-SINS fits. No production settings, attempts or jobs changed.

## Check the search choices before opening either paper

The revised `extend --all --dry-run` preview lists the comparisons each change adds or retires and names any gaps left afterwards. Its Pruned counts include pending work. Check the live entries and settings against the [December rehearsal](PAPERS_TONIGHT.md#which-results-are-missing). Adding the 400 Reduced comparisons and 40 Paper 3 calculations left the 310 augmentation searches for a separate change. The updated preview passed 26 checks on temporary ledgers in 7.89 seconds. No change to the live plan was made.

The Mac preview of `paper2-start` and `paper3-start` now reports missing capped or uncapped Pruned searches on tasks with donors. Opening the whole paper requires both methods in the plan. Individual comparisons that use the views directly can still open separately. The [search checks](PAPERS_LEDGER_REVIEW/searches.md#which-hybrid-supplies-the-prediction) have yet to run on the production checkout. Keep the current results and attempts.

### Check added features on hERG Ki

**29 December · passed on ARC. No repeat needed.** The private copy verified 571 files before preserving the nine local ARC files. Both SVM scores and the selected features matched the original fold. C04 and S01 matched five of five original folds. The [MoleculeACE results](PAPERS_LEDGER_REVIEW/paper3.md#resuming-the-independent-moleculeace-comparison) passed on 30 targets. The reports matched all 16 failed searches. The [queue comparison](PAPERS_TONIGHT.md#are-enough-jobs-waiting) used the actual waiting jobs. Nothing was installed, released or submitted.

**Keep both results.** The [two SVM fits](PAPERS_LEDGER_REVIEW/searches.md#added-features-on-herg-ki) finished on ARC. The capped fit retained all the original features. The earlier check expected a replacement and exited after reading both fits. Keep `check_added_features_f56671762f67e3f6` in the private hERG Ki run. There is no need to rerun the older script.

The command below reads both fits, checks their feature indices, scores and original fold, reads the private C04, S01 and MoleculeACE results and estimates demand with all 16 reviewed retries. It uses a separate copy. The production worker, settings, earlier checks and jobs stay unchanged.

On the Mac, copy the file once.

Added features preview SHA256 `40617c4774d7b24c4fda766a61e2202761b8959166b6cd23e65ec14078005196`

```bash
scp /Volumes/seagate/papers_ledger_20261216/check_added_features_40617c4774.sh scat9264@arc-login.arc.ox.ac.uk:/data/stat-ecr/scat9264/papers/
```

On ARC login, only if you need a new allocation, request an interactive session and wait for it.

```bash
srun --clusters=arc -p interactive --time=00:59:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

Inside the allocation, run the check.

```bash
bash /data/stat-ecr/scat9264/papers/check_added_features_40617c4774.sh
```

Keep the two hERG Ki scores, the five MoleculeACE correlations, the C04 and S01 comparison with the original folds, and the number of waiting jobs needed after the proposed changes. The checks use previously saved results. No new model trains.

On the Mac, 219 tests passed in the separate copy after including the saved feature comparison in the interactive report. A simulated ledger reproduced 115 ready calculations, 131 with the 16 retries and 181 with the three experiments too. The [ARC report](PAPERS_LEDGER_REVIEW/results.md#comparing-the-saved-plan) still needs to confirm the current counts.

### Check distances in parallel on ARC

**The [hERG Ki checks](PAPERS_LEDGER_REVIEW/results.md#herg-ki-distances-on-arc) finished in one ARC session.** Keep both results. The commands below document how the private checks ran. The same file also covers MoleculeACE. The separate [worker check](#check-the-worker-without-changing-arc) confirmed the ARC inputs.

**The same command works in two separate interactive sessions.** One session runs Paper 2 C04 on hERG Ki. The other runs Paper 3 S01 on the same molecules. Neither experiment needs a hybrid. A single session can run the command twice in succession.

On the Mac run `python3 -B /Users/apunt/repos/KIRBy/tests/experiments/papers/master_list.py --next parallel`. The Mac checks the file before printing these commands. Copy once from the Mac with the drive connected.

Interactive preview SHA256 `559d7ded406ce1cc7f366b3e2931e4384fcb3f4c2659f7a96c4bba0a483fd4a8`

```bash
scp /Volumes/seagate/papers_ledger_20261216/check_parallel_559d7ded40.sh scat9264@arc-login.arc.ox.ac.uk:/data/stat-ecr/scat9264/papers/
```

Check the remaining time in the current shell with `allocation` on the saved reader. Keep sessions already doing cliff work with those calculations.

```bash
srun --clusters=arc -p interactive --time=04:00:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

Inside each free interactive allocation, run the same line once.

```bash
bash /data/stat-ecr/scat9264/papers/check_parallel_559d7ded40.sh
```

The first session verifies the hERG Ki views. The second session waits for the views if needed. Each session takes a different available experiment and leaves C01 closed. Repeating the command checks existing results. The shared ledger and the locks protect started calculations. A dead terminal does not prove a job ended. Check Slurm and the saved attempt before using a retry command.

**Keep the final report from the session that finishes last.** Look for `hERG Ki | C04 and S01 agree on inputs | matched 5 of 5`. C04 reports held-out RMSE with and without weights for each method. The printed report file has the S01 Spearman correlations. Run the same command again to verify both finished results if the last report was lost. Keep the earlier hERG Ki files and their attempts.

**MoleculeACE finished in job `14430600` on 29 December.** The continuation from 11 saved targets took 475.0 seconds. The result in `/data/stat-ecr/scat9264/papers/check_early_moleculeace_146f779549db216b` passed verification. `master_list.py --next moleculeace` gives the readback command if needed. Keep the checked inputs and the private result separate. Only the [verified CSV files](tests/experiments/papers/moleculeace_check.py) can pass into the production ledger.

These are private checks. They do not change production settings, attempts, jobs or results. The next step is to verify the [production worker and selected experiments](#open-the-three-checked-experiments). No release is part of these commands.

## Preview C04 alone

The [Mac check](PAPERS_LEDGER_REVIEW/results.md#can-c04-and-s01-proceed-while-the-main-searches-are-changing) now counts C04 and S01 together before the estimate that also includes C01. The [current worker preview](#check-the-worker-without-changing-arc) includes the separate estimate. Earlier previews counted all three together. An estimate including C01 does not mean its training choice has been made.

C04 measures the effect of importance on distances. It uses the views directly. The private ARC check on 29 December matched all five hERG Ki folds. The proposed worker verified the saved result on 29 December. A preview of this comparison can check inputs and eligibility without changing the live selection. Confirm the order of work and the registered settings before opening it.

## Open the three checked experiments

**29 December · do not open the three together.** S01 and MoleculeACE remain closed until the [coefficient review](PAPERS_LEDGER_REVIEW/paper3.md#coefficient-review-before-production) and release checks are complete. Check any shared distances before considering C04 separately. The older instructions below document the earlier checks.

**Avoid `RUN CHECK --apply` in the old script.** In a local copy it issued both requests before checking the results, even with the private ledger missing. The [new command](tests/slurm_scripts/runbook/PAPERS.md#check-the-selected-experiments) is on the Mac. It can check C04, S01 and the independent MoleculeACE comparison together or separately. The command above reads the saved results and estimates demand without opening work. It still needs to be installed and checked on ARC.

**No combined launch is requested.** The earlier C01 check lacks the feature and fold records needed for the current review. Only the 26 C01 tasks with a DNN need the training choice. Use the CDR L3 check above for the other 13. The new C04 and S01 results match all five Pruned folds on ARC. Review the [S01 differences between ARC and the Mac](PAPERS_LEDGER_REVIEW/paper3.md#which-distance-results-can-be-compared). Each experiment needs its own production result and verification. The separate MoleculeACE check passed. Verify the same 30 input files before its production calculation.

Before any release compare the saved plan with a preview, examine every added or retired calculation and the effects on existing results. Confirm the approved choices, new and resumed fits, output checks, workers and coverage. The [master list](PAPERS_TONIGHT.md#what-has-to-be-true-before-only-monitoring-remains) records what still needs doing.
