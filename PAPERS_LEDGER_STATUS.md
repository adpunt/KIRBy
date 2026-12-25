# Papers 2 and 3 ledger · earlier reports

**Start with the [master list](PAPERS_TONIGHT.md#where-to-resume).** The reports below record earlier ARC checks. By 23:24 UK time on 24 December the [first eight original pruned folds](PAPERS_TONIGHT.md#arc-progress) had saved scores awaiting verification. All five Ginkgo AC-SINS folds had failed. Use the [current ARC report](tests/slurm_scripts/runbook/PAPERS.md#one-report-for-tonight) before changing jobs or settings.

[Tonight’s shared list](PAPERS_TONIGHT.md) · [Questions and evidence](PAPERS_LEDGER_BLOCKERS.md) · [Numbered questions and decisions](PAPERS_LEDGER_QUESTIONS.md) · [Local checks](PAPERS_LEDGER_CHECKS.md)

**ARC on 24 December, 20:32 to 20:36 UK time** · The [shared list](PAPERS_TONIGHT.md) gives all twelve timeouts and queue estimates. Seven main searches and ten pretraining comparisons were running. The five interrupted main searches held 10,415 scores. No main fold was recorded complete. The 150 waiting jobs use earlier code. Estimates with the reviewed code give 154 ready now, 384 with both approved searches and 457 after opening the first three experiments. Check the actual settings, time and memory before topping up. No new job was submitted from this chat.
At `7cf3aa83` all 34 saved pretraining searches and the files and headers of all 31 view builds passed verification.
ARC 14323472 reached its time limit on the first attempt at ChEMBL FXa fold 1 for pretraining. Fifteen other pretraining searches were active at that earlier check.
The queue report now recognises the earlier plan when both the reduced comparisons and their switch are absent. No extension is required to read it.
The two paper previews and the preview of 400 new reduced comparisons changed no settings.
ARC applied [both retries](#qm9-and-herg-blocking). The four view builds are pending.
Keep the November run, settings, claims, pointer and caches unchanged.
The new run is `/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7`.
Use `--run "$NEW_RUN"` for this run because `CURRENT_PAPERS` still points to the November run.

**Main search update, 24 December.** The new code compares the same models with and without augmentation, saves each score separately and checks the selected features in both papers. The [artificial example](PAPERS_LEDGER_CHECKS.md) reproduced a missing SVM score and passed after the fix. Adelaide [chose both capped and uncapped](PAPERS_LEDGER_QUESTIONS.md#22-can-augmentation-change-which-hybrid-wins) alongside the original. No new settings or submissions on ARC are implied by the local checks.

### Which decisions could require more searches?

1. **Both papers.** Adelaide chose to let augmentation compete **during the main pruned search**. [Question 22](PAPERS_LEDGER_QUESTIONS.md#22-can-augmentation-change-which-hybrid-wins) records her words.
   The current searches exclude augmentation. The [77 earlier comparisons](AUGMENTATION.md#12-should-augmentation-change-the-main-searches) do not measure the effect on held-out samples.
   Preserve the original searches. A change in the candidates requires additional scores before selecting budgets for the unpruned comparison and passing winners to either paper.
2. **Each completed pruned fold.** The unpruned comparison checks the winning budget for each model, including exact ties.
   The isolated hERG Ki result verified the pruned search. The unpruned comparison still needs verification.
3. **Paper 2.** [Question 16](PAPERS_LEDGER_QUESTIONS.md#where-augmentation-fits) concerns a separate experiment on one view and a hybrid.
   [Question 7](PAPERS_LEDGER_QUESTIONS.md#7-paper-2-comparison-for-molecules-with-identical-feature-values) concerns three molecular datasets.
   Neither experiment must change the main searches.
4. **Paper 3.** Review the first noise results for QM9 HLG, LogD, Caco-2 and hERG Ki before deciding the rest of the noise grid.
   The cliff comparisons have separate settings. Check the [Paper 3 preview](tests/experiments/papers/paper_start.py) for the first reason each comparison is waiting.
5. **Pretraining and new datasets.** Search comparisons and training on the two molecule lists have separate requirements.
   New prediction tasks need a model sweep and review before joining the main searches.

### ARC on 24 December

#### Earlier production counts reported at `13e0e10a`

ARC reported 29 running jobs. Of 151 calculations ready for another job, 150 fit distinct waiting jobs.
Each line describes one calculation across the December run. The ready count is included in pending.

| Calculation | Recorded complete | Running | Failed | Pending | Ready |
|---|---:|---:|---:|---:|---:|
| View builds | 31 | 4 | 0 | 4 | 2 |
| Main pruned folds | 0 | 6 | 0 | 189 | 149 |
| Pretraining search comparisons | 31 | 19 | 0 | 5 | 0 |

The ledger recorded 4 more pretraining comparisons over 1 hour 21 minutes. Verification of the 31 saved comparisons is pending.
The first completed hERG Ki fold belongs to the isolated check. It contributes no production score.
HER2 binary reached 1,400 of 3,360 pruning configurations. Job `14323489` accumulated another 1 hour 31 minutes 36 seconds of CPU time.
ADME HLM folds 0 and 1 reached 2,200 and 1,000 of 3,360 configurations respectively. Fold 2 started calculating feature importance.
Five jobs need attention. The latest summary omitted their names. Check the detailed warnings before inferring a timeout or a stall.

#### What changed in `ea67c879`

The [progress report](tests/experiments/papers/sections.py) groups the saved counts by initial model sweeps, initial searches, Paper 2, Paper 3 and pretraining.
The [full comparison](tests/experiments/papers/full_check.py) can use its own completed pruned fold on the December plan.
The [reduced comparison](tests/experiments/papers/reduced_check.py) requires all five standard pruned folds on that prediction task.
It uses all eight budgets in a separate cache. Earlier search results stay in place.

The first update on ARC is a preview only. Jobs started before this revision can miss the switch that holds the new reduced comparisons.
Keep the existing plan while those jobs run. The existing main searches, full comparisons and pretraining comparisons can use the existing plan.
The preview should add 400 reduced comparisons, all closed, and retire no work.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
L=tests/experiments/papers/ledger.py
python3 -Bu "$L" --run "$NEW_RUN" sections
python3 -Bu "$L" --run "$NEW_RUN" extend --all --dry-run
```

Once a Paper 3 prediction task has all five pruned folds, `audit --verify-paper3-task` checks those files and the reduced settings.
Other tasks can still be running. The local check used synthetic scores. Verification on ARC is pending.

#### Checks still needed for the December run

An earlier ARC report used `13e0e10a`. The local checks below used synthetic scores and temporary ledgers on Seagate.
Each line separates a software check from the evidence still needed on ARC.

| Calculation | Evidence on 24 December | Next check |
|---|---|---|
| General ARC jobs | ARC showed 29 jobs running. The ledger recorded 29 calculations running including six main searches. Five jobs needed attention. | Compare the next `status --track` with `audit --jobs`. Check an ended job against its saved progress before any retry. |
| QM9 and hERG blocking | The private builds are pending. The earlier conversion check covered 5,000 structures and retained 4,992 distinct molecules. | Verify the rebuilt files for all four prediction tasks, including the shared QM9 order and the hERG MolCLR input. |
| Main searches and comparisons | The isolated hERG Ki fold passed. The new checks used synthetic folds for exact ties, eight budgets, a timeout, separate caches and incomplete scores. | Read the first finished production fold. Verify its unpruned comparison at the selected budget and its reduced comparison after five folds. |
| Pretraining | ARC previously verified 23 comparisons. It now records 31 complete. The comparisons train no pretrained network. | Verify the saved scores, the two lists and the selected full search in the live settings. Keep the training checks separate. |
| Paper 2 | The main searches are in progress. The comparison settings are listed in [the questions](PAPERS_LEDGER_QUESTIONS.md). | Check the first complete prediction task and its dependent experiments. |
| Paper 3 | The local preview found the independent MoleculeACE comparison before the first pruned fold finished. The four representative prediction tasks still need 124 standard noise results for fold 0. | Check the comparison and the first complete task on ARC. Review fold 0 before any later noise folds. |

Use the current run with the KIRBy environment active. Each command reads the saved plan.
The last two commands preview each paper separately. Both leave the settings and queue unchanged.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
L=tests/experiments/papers/ledger.py
python3 -Bu "$L" --run "$NEW_RUN" audit --verify
python3 -Bu "$L" --run "$NEW_RUN" audit --jobs
python3 -Bu "$L" --run "$NEW_RUN" paper2-start
python3 -Bu "$L" --run "$NEW_RUN" paper3-start
```

At `4bc64398`, the audit reports the number of verified results for each step.
An older plan without reduced comparisons can still pass. A partly added set of reduced comparisons needs attention.

#### Paper 2 eligibility

The [preview](tests/experiments/papers/paper_start.py) separates decisions from unfinished searches.
A local copy of the December plan had 877 Paper 2 calculations pending. After the decision on C08, 528 needed no further Paper 2 settings.
The other 349 needed a choice or an earlier experiment. The preview lists the first unmet requirement for each calculation.
The final count of eligible calculations also checks the saved searches. The ARC counts remain unverified.

A local check with synthetic scores let hERG Ki start C02 after all five pruned folds finished.
LogD was still waiting for its own folds. Paper 3 and the comparisons with open settings stayed closed.
The check used no trained models. On ARC, read the first production fold and check the saved inputs before opening either paper.
Only an explicit `--apply` changes the selected paper's switch. No jobs are submitted by either command.

#### Checking the unpruned comparison without repeating hERG Ki

The [isolated fold](#verified-herg-ki-search) took 7 hours 16 minutes on ARC.
This preview reads its saved scores and checks the view build. It leaves the December and November runs alone.

```bash
cd /data/stat-ecr/scat9264/KIRBy
CHECK=/data/stat-ecr/scat9264/papers/check_pruned_herg_ki_14327266
python3 -Bu tests/experiments/papers/search_start.py --run "$CHECK" --isolated --steps full_check
```

Expect only hERG Ki fold 0, with 500 features for the SVM and 2,000 for the DNN.
Adding `--apply` to this command opens the comparison in that isolated folder only. It submits no jobs.
The check uses the same saved pruned scores for both models. Neither score counts toward production.
Local checks used synthetic data. The ARC comparison remains to be run.

#### Earlier production counts just after the QM9 and hERG retries

ARC reported 29 running jobs and 150 waiting for priority.
The running jobs included 2 main pruned searches, 23 pretraining search comparisons and 4 antibody view builds.
The ledger can give each waiting job distinct work. A further 5 units are eligible. Running jobs can take more work.

Each line gives the counts from the same December ledger report. Eligible work is included in pending work.

| Calculation | Complete | Running | Failed | Pending | Eligible |
|---|---:|---:|---:|---:|---:|
| View builds | 31 | 4 | 0 | 4 | 2 |
| Main pruned folds | 0 | 2 | 0 | 193 | 153 |
| Pretraining search comparisons | 27 | 23 | 0 | 5 | 0 |

ADME HLM fold 0 ran on ARC job `14323492` for 35 minutes. The latest log entry was 14 seconds old.
Trastuzumab–HER2 binary fold 0 ran on ARC job `14323489` for 12 minutes. The latest log entry was 6 seconds old.
Neither log gave a configuration count. The 27 completed pretraining comparisons still need a current score report.

The summary at 35 minutes into ADME HLM counted 10 jobs needing attention. The preceding detailed report identified 9 jobs.
All 5 jobs at risk of reaching the time limit in the detailed report advanced between readings.
Each line shows a single calculation. Remaining time assumes the latest speed continues for the rest of that calculation.

| ARC job | Calculation | Observed progress | Estimated time left | Time available |
|---|---|---|---|---|
| 14323480 | hERG IC50 pretraining search, fold 0 | 359 to 370 of 3,352 configurations | 136 h 35 min | 14 h 15 min |
| 14323488 | Koenig expression, ProstT5 | 920 to 960 of 4,277 sequences | 55 h 33 min | 17 h 15 min |
| 14323474 | Koenig binding, ProstT5 | 440 to 460 of 3,788 sequences | 55 h 44 min | 12 h 16 min |
| 14323483 | Adams expression, ProstT5 | 1,300 to 1,340 of 2,401 sequences | 17 h 9 min | 14 h 46 min |
| 14323484 | Adams binding, ProstT5 | 1,040 to 1,080 of 2,205 sequences | 19 h 10 min | 15 h 34 min |

The hERG IC50 speed changes across models and budgets. Koenig binding reports every 20 sequences, about 20 minutes at the measured speed.
The 10 minutes without output fit that interval. ADME RLM folds 2 to 4 and ChEMBL D2 fold 1 were slow with over 34 hours left.

#### Next ARC report on 24 December

The counts of completed, running and waiting work were unchanged. ARC still had 29 running jobs and 150 waiting.
The report identified 9 jobs needing attention. Koenig binding appeared under both quiet and at risk of reaching the time limit.
All 5 jobs at risk advanced. Each line shows one job and the change since the preceding detailed report.

| ARC job | Calculation | Progress | Estimated time left at recent speed | Time available |
|---|---|---|---|---|
| 14323480 | hERG IC50 pretraining search, fold 0 | 370 to 376 of 3,352 configurations | 162 h 34 min | 13 h 56 min |
| 14323488 | Koenig expression, ProstT5 | 960 to 980 of 4,277 sequences | 53 h 50 min | 16 h 55 min |
| 14323474 | Koenig binding, ProstT5 | 460 to 480 of 3,788 sequences | 54 h 29 min | 11 h 56 min |
| 14323483 | Adams expression, ProstT5 | 1,340 to 1,360 of 2,401 sequences | 16 h 46 min | 14 h 26 min |
| 14323484 | Adams binding, ProstT5 | 1,080 to 1,100 of 2,205 sequences | 18 h 46 min | 15 h 14 min |

The hERG IC50 estimate uses 6 configurations with the SVM at 2,000 features. Other budgets and models can run at different speeds.
ADME RLM folds 2, 3 and 4 had over 33 hours left. Koenig binding normally printed about every 19 minutes.
Trastuzumab–HER2 binary fold 0 had no output for 10 minutes after running for 25 minutes. The following log check identified the last calculation.
The [ledger](tests/experiments/papers/ledger.py) permits another attempt after Slurm confirms a timeout and the job has ended, up to 4 attempts in total.
The pretraining comparison waits behind eligible main searches. Leave existing claims and attempts in place.

In a simulated log, a baseline appeared after 11 minutes and the progress report still said there was no measured advance.
The [progress check](tests/experiments/papers/progress_log.py) now names the most recent baseline, feature importance, allocation scores, pruning or scoring across folds before the first count.
All 21 local progress checks passed. The test sets the simulated log time because the external drive retained the earlier file time until close.
The new report recognised the baseline and importance messages in the ARC log excerpt when read locally. Direct verification on ARC remains open.

#### ARC log check at `c8e939aa`

Trastuzumab–HER2 binary job `14323489` finished all 15 feature importance calculations in 768.9 seconds, across 3 methods and 5 folds.
The log named 3,360 configurations. The excerpt ended before any configuration count.
Slurm reported `AveCPU=1-07:03:23` and `MaxRSS=23356036K` for the batch job, including the earlier view build.
One reading cannot establish current CPU use.

hERG IC50 job `14323480` reached configuration 378 of 3,352 in the pretraining comparison.
SVM configurations 374 to 378 each had a budget of 2,000 features.
Mean time per configuration was 184.70 seconds, including 131.66 seconds fitting the model and 49.12 seconds predicting.
Building the hybrid took 2.76 seconds on average. The five timings cannot establish the speed at other budgets.
Neither excerpt contained a completed search result.

#### Saving completed work

At 164.91 seconds per configuration, the usual 25 scores between saves would take about 69 minutes.
New Papers searches also save completed scores at the first completed fit after five minutes.
The same timing applies during adaptive pruning. Reads of other jobs' scores still occur every 25 new scores.
In a simulated interruption the search recovered 120 completed pruning scores, up from 100. The resumed search kept the same configurations.
All 15 local search checks passed.

ProstT5 saves each completed prediction. New Papers builds check for a matching saved prediction again immediately before computing each sequence.
In a local check another job saved 19 predictions after the initial check. The model ran once for the 20 sequences.
All 9 local ProstT5 checks passed. Jobs that start the same sequence simultaneously can still repeat work.
ARC time saved is unmeasured. Already running calculations keep the code loaded at startup.

#### Verified hERG Ki search

ARC job `14329711` completed outer fold 0 in 26,173.2 seconds.
The [search report](tests/experiments/papers/search_report.py) and `audit --verify` verified the isolated result in `check_pruned_herg_ki_14327266`.
The DNN had the lowest inner RMSE at 2,000 features and the SVM at 500 features.
Every entry below gives the inner RMSE for one model and feature budget, rounded to 6 decimal places.

| Budget in features | DNN | SVM |
|---:|---:|---:|
| 10 | 0.683065 | 0.656631 |
| 25 | 0.619001 | 0.606971 |
| 50 | 0.617810 | 0.591408 |
| 100 | 0.596063 | 0.579920 |
| 250 | 0.585472 | 0.572190 |
| 500 | 0.573042 | 0.565462 |
| 1,000 | 0.568574 | 0.566198 |
| 2,000 | 0.564548 | 0.566209 |

The isolated scores serve only to check the search. All 5 production folds still need their own results.
No full comparison ran in the check.

#### Production queue at submission

The December run at `2e715c91` now uses the pruned search for both papers.
All 39 vector prediction tasks passed the settings check.
Of 195 main pruned folds, 150 were eligible when the searches opened.
The 60 antibody, 50 molecular, 30 nucleotide and 10 reaction folds had no matching production times yet.
Another 25 antibody folds needed the 5 running view builds.
The 3 failed QM9 builds and hERG blocking held 20 molecular folds.
The 400 full comparisons remain closed.

ARC reported 29 general medium jobs running and none waiting for the December run when the searches opened.
ARC then accepted 150 general jobs, each with 8 CPUs and 64 GB.
Each line describes one submission. Times are Slurm estimates at submission.

| Partition | Jobs | Time per job | First estimated start | ARC job identifiers |
|---|---:|---|---|---|
| short | 30 | 12 hours | 24 December at 13:19:07 | 14381176 through 14381205 |
| medium | 120 | 48 hours | 27 December at 04:30:49 | 14381211 through 14381288 and 14381290 through 14381331 |

The queue check counted all 150 jobs waiting. No main pruned fold had started.
The script staggers the earliest starts by 10 seconds per job, explaining 136 jobs waiting for `BeginTime`.
Each job takes available work when the allocation starts. The ledger reserves no fold in advance.
A job can complete several units. The 150 folds have no matching production timings yet.
The report at submission counted 10 of the 29 running units needing attention, with 5 time limit warnings, 5 slow jobs and 3 quiet logs.
The warnings overlap. Read the full report before drawing conclusions about an individual job.

The preceding report showed 25 completed pretraining search comparisons, 25 running and 5 pending.
The pretraining checks dated 23 December, updated on 24 December, report 23 verified comparisons.
On LogD fold 0, the DNN gave 0.431982 inner RMSE with the full search and 0.433667 with the reduced search at 2,000 features.
Adelaide wrote “Sure use full” for pretraining. Both papers still use the main pruned searches.
The remaining completed comparisons need their own score report.
The interactive allocation `14379894` reached its time limit at 00:26:39. The general jobs run independently.

#### Progress before opening the main searches

All 5 jobs at risk of reaching the time limit advanced between checks.
Each estimate covers the current calculation only and uses the latest measured speed.

| ARC job | Calculation | Progress | Estimated time left | Time available |
|---|---|---|---|---|
| 14323480 | hERG IC50 pretraining search, fold 0 | 332 of 3,352 configurations | 81 h 22 min | 15 h 59 min |
| 14323488 | Koenig expression, ProstT5 | 860 of 4,277 sequences | 62 h 15 min | 18 h 59 min |
| 14323474 | Koenig binding, ProstT5 | 360 of 3,788 sequences | 64 h 14 min | 14 h |
| 14323483 | Adams expression, ProstT5 | 1,240 of 2,401 sequences | 18 h 28 min | 16 h 29 min |
| 14323484 | Adams binding, ProstT5 | 980 of 2,205 sequences | 20 h 48 min | 17 h 17 min |

ADME RLM folds 2, 3 and 4 took longer than prior folds and continued to advance.
The last Trastuzumab–HER2 binary output named ESMC. Job `14323489` had no new output for 4 hours 14 minutes.
Check the log and CPU use before concluding the job stalled.

The earlier [ESM-C functions](src/kirby/representations/antibody.py) printed no counts during inference.
New Papers builds report heavy and light sequences separately, every 20 sequences and at completion.
An already running build keeps the code loaded at startup.
The [progress report](tests/experiments/papers/job_progress.py) now estimates the time between counts for both ESM-C and ProstT5.
For Koenig binding, 20 sequences at 67.65 seconds per sequence take about 22 minutes 33 seconds.
The quiet log warning came after 10 minutes. The next count was still within the expected time.
When a count is overdue, the report shows the delay and gives no credit for further unobserved groups of 20 sequences.
The 41 local checks used synthetic inputs. No model weights, saved view values or queue priorities changed.

#### CPU use during quiet calculations

The new local [progress check](tests/experiments/papers/progress_log.py) reads the main experiment process's [Linux CPU time](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html) at each five-minute update.
The check makes no additional Slurm requests.
When the log or count stops advancing, the report compares two readings at least 10 minutes apart for the same attempt and process.
The latest reading must be less than 10 minutes old.
An unchanged reading gives `CHECK CPU`. Separate processes and GPUs can still be working.
A rise in CPU time alone does not verify a completed calculation.
The 20 local progress checks passed with synthetic logs and CPU readings. ARC readings are unverified.
Jobs already running with older code have no CPU readings in their logs.

#### QM9 and hERG blocking

ARC verified all 5,000 QM9 conversions with stereochemistry, including all 21 earlier failures.
The 8 repeated InChIKeys left 4,992 distinct molecules, including 20 of the 21 earlier failures.
The ordered SMILES SHA1 was `0e2b0f89a4097ffe55640992b46dc00e992b6f23`.
The first preview predates opening the main searches. The preview identifier includes the settings.
The new preview on `arc-c296` covered all 3 prediction tasks together.

Adelaide [approved explicit hydrogens for MolCLR](PAPERS_LEDGER_QUESTIONS.md#herg-blocking-molclr-inputs) on hERG blocking only.
The hERG retry records the hydrogen choice and atom indices so earlier jobs leave the build for an updated job.
The 70 local checks passed. The 30 checks covering retries and shared builds passed again with the job restriction.
Each line identifies a reviewed preview from `arc-c296` with RDKit 2026.09.3 after the main searches opened.

| Prediction tasks | Preview identifier | Input check |
|---|---|---|
| QM9 gap, dipole moment and polarizability | `32fab774864a024505b2` | SELFIES 2.1.1 verified 5,000 conversions. The ordered list kept 4,992 distinct molecules. |
| hERG blocking | `2bbc407a2a1d5c896666` | Explicit hydrogens enabled for MolCLR. The 7,772 molecules, 3,630 active labels, 4,002 scaffolds and 5 outer folds matched the previously checked current inputs. |

Both retries reported pending private builds and retained earlier attempts. Neither retry submitted a job.
The retry script kept the original directories under the December run's `cache` directory.
The saved names were `qm9_before_rebuild_32fab774864a024505b2` and `herg_before_rebuild_2bbc407a2a1d5c896666`.
The ledger allows one job to build the 14 shared QM9 views. Each QM9 task checks the files before starting its own searches.
The three QM9 tasks account for 15 pruned folds. hERG blocking accounts for 5 more.

### ARC on 23 December

#### Progress and slow jobs

Run the same command for each check.
Add `--details` to include every running unit.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 -Bu tests/slurm_scripts/queue_ledgers.py status --run "$NEW_RUN" --track
```

The first check saves completed counts for each step.
Each later check shows the change since the preceding check.
The [job report](tests/experiments/papers/job_progress.py) prints every warning, including the job, prediction task, step, unit, elapsed time and remaining wall.
Slurm supplies the remaining wall for the whole job.
A count such as 1,763 of 1,920 configurations describes the current search.
A single fold can have several searches.
The search can pass over saved configurations.

| Warning | What to check |
|---|---|
| SLOW | Time per configuration, sample or epoch doubled between measured intervals of at least 5 minutes each. |
| SLOW | Elapsed time exceeded the longest successful matching fold on the same cluster by more than 20%. |
| WALL RISK | The current count and speed suggest this part may exceed the remaining wall. |
| WALL RISK | The longest matching fold exceeds elapsed time plus remaining wall, or at most 5 minutes remain. |
| QUIET | The unit log has no new output for at least 10 minutes. A single long fit can explain the gap. |
| CHECK PROGRESS | Output continued for at least 10 minutes without a measured advance. Some calculations report no counts. |
| CHECK CPU | No increase in main process CPU time during a quiet calculation. Check for work in separate processes or on a GPU. |
| CHECK JOB | The job update is missing or at least 10 minutes old, or Slurm could not confirm the running allocation. Check `audit --jobs`. |
| CHECK LOG | The report cannot read or verify the current attempt's log. |
| FAILED FIT | The last reported configuration failed. Check the unit log. |

These warnings affect reporting only.
The checks leave priorities, attempts, settings and caches unchanged.
New jobs save [progress](tests/experiments/papers/progress_log.py) every 5 minutes in the run's `logs/progress/` directory.
Jobs already running under earlier code get observations at each `--track` check.
For quiet view builds the report shows the last view named in the log when available.
The report checks the dates of private arrays and matching build records written since the attempt started.
The report skips links and never opens the arrays.
File dates alone cannot verify a completed build.
ProstT5 reports every 20 sequences.
When the log ends with a count at both checks, the report uses the time between the counts to estimate speed.
Before the first speed estimate, the report divides the remaining wall by the number of sequences still unreported.
Later work on the same view also needs time.
The noise logs now identify the latest reported fold, level and repetition when available.
The report without `--track` is read only.
The command `ledger.py --run "$NEW_RUN" progress --details` shows counts without querying Slurm.
The queue command also accepts an isolated check folder.

#### First ARC progress check

The December run had 33 general jobs running on ARC medium and no waiting jobs.
There were no further eligible units.
The ledger reported 29 completed view builds, 6 running builds and the same 4 failures.
The pretraining searches had 23 completed folds, 27 running folds and 5 pending folds.
The last score report covered 15 folds.
The 220 pretraining fits and 195 main pruned folds remained closed.

| ARC job | Unit | Last reported progress | Wall remaining |
|---|---|---|---|
| 14323480 | hERG IC50, pretraining search, fold 0 | SVM, 250 features, configuration 230 of 3,352 | 17 hours 52 minutes |
| 14323482 | ADME MDR1, pretraining search, fold 2 | DNN, 2,000 features, configuration 179 of 180 | 18 hours 22 minutes |
| 14323502 | ADME MDR1, pretraining search, fold 4 | DNN, 2,000 features, configuration 173 of 180 | 37 hours 30 minutes |
| 14323488 | Koenig expression views | ProstT5, 740 of 4,277 sequences, quiet for 15 minutes | 20 hours 52 minutes |
| 14323484 | Adams binding views | ProstT5, 860 of 2,205 sequences, quiet for 13 minutes | 19 hours 11 minutes |
| 14323489 | Trastuzumab–HER2 binary views | Quiet for 2 hours 21 minutes | 20 hours 59 minutes |
| 14323476 | Trastuzumab–HER2 multiclass views | Quiet for 6 hours | 16 hours 1 minute |

At 22.47 seconds per configuration, the current hERG IC50 search would need about 19 hours 29 minutes more.
The estimate exceeds the remaining wall by 1 hour 37 minutes.
The later searches within the same fold have separate counts.
The isolated hERG Ki check reached configuration 1,820 of 1,920 with 5 hours 5 minutes left.
None of the seven warnings establishes a failed job.

#### Earlier hERG Ki and QM9 checks

The latest hERG Ki log showed configuration 1,763 of 1,920 in a later search.
ARC job `14329711` had run for 6 hours, 45 minutes and 29 seconds of a 12-hour allocation.
The ledger had no verified standard pruned fold.
The QM9 preview still used the earlier SMILES because ARC had local ChEMBL checks in `pretraining_inputs.py`.
The ChEMBL checks and the QM9 correction change separate lines.

#### Earlier checks

ARC reported revision `6882e345`.
All 25 completed view builds passed the file and header checks.
10 builds were running and 4 failed.
The first report showed 38 running and 62 waiting general jobs on ARC medium.
The later job check confirmed 34 running pretraining searches and 10 running view builds.
Every running unit had a matching job.
Job `14329711` started on ARC short on 23 December at 14:45:07.
The isolated hERG Ki pruned search on fold 0 was running after 3 hours, 18 minutes and 54 seconds.
The last line reported configuration 3,049 of 3,344 in the current comparison.
No completed standard pruned fold was reported.
The main searches remained closed.
The noise review had 0 verified units out of 124 required units on fold 0.

#### Saved pretraining search scores

The audit verified 12 completed search files.
The later score report covered 15 outer folds and 33 model comparisons.
These are inner validation scores for searches with 3 views excluded.
All three searches agreed to the displayed precision on 31 comparisons.
The table lists the other 2 comparisons.

| Prediction task, model and outer fold | Budget for the full search | Pruned RMSE | Full RMSE | Reduced RMSE |
|---|---:|---:|---:|---:|
| hERG Ki, DNN, fold 4 | 2,000 features | 0.605689 | 0.604962 | 0.604962 |
| Mpro, LightGBM, fold 0 | 2,000 features | 0.608233 | 0.608233 | 0.608023 |

The [full search](tests/experiments/papers/pretraining_searches.py) uses the selected pruned budget.
The report did not include the winning reduced budget.
The 220 pretraining units remain closed.

#### Failed builds

Each line names the log under `logs/` in the December run.

| Prediction task | Last reported ARC job | Log | Failure |
|---|---|---|---|
| HOMO–LUMO gap | 14323489 | `qm9__reps__reps.log` | SELFIES conversion at molecule index 762 |
| Dipole moment | 14323485 | `qm9_mu__reps__reps.log` | Same conversion at index 762 |
| Polarizability | 14323485 | `qm9_alpha__reps__reps.log` | Same conversion at index 762 |
| hERG blocking | 14323489 | `herg__reps__reps.log` | The current ordered SMILES differ from the original view record |

[Paper 3](PAPER_3_OUTLINE.md#L113) uses all three computed properties for the QM9 test.
The [plan](tests/experiments/papers/plan.py) keeps separate searches for each property.
The HOMO–LUMO gap is required for the representative fold 0 review.
All three tasks share the same ordered molecules and 14 views.

The November build log at `/Volumes/seagate/qm9_rebuild_2026_11_04.log` reports 21 failed conversions.
The ordered SMILES for the local 4,995 molecules matched the original sample record.
All 21 failures matched the 21 zero vectors in the saved SELFormer array.
The first failed SMILES and bond count matched the ARC log.
ARC also found all 21 zero vectors at the 21 failed indices with SELFIES 2.1.1.
RDKit 2026.09.3 on ARC rejected both the original and decoded SMILES at index 762.
The positively charged carbon had 4 bonds in both strings.
The original coordinates for `gdb_20631` have 5 hydrogen atoms.
The saved SMILES has 6 hydrogen atoms.
Changing the SELFIES limits cannot resolve the difference.
No molecule was removed.
See the [two source comparisons](PAPERS_LEDGER_QUESTIONS.md#which-structures-should-supply-the-qm9-views).
Both passed locally for all 5,000 sampled molecules without changing SELFIES limits.
The original and decoded structures agreed on canonical isomeric SMILES and InChIKey.
Adelaide chose “sure keep stereochemistry”.
The [sampled QM9 structures](tests/experiments/papers/qm9_structures.py) use GDB bond orders and stereochemistry from the published coordinates.
The checked reference contains 5,000 original identifiers, molecular structures and full InChIKeys.
The loader checks the identifiers, atoms, connectivity, positions and 3 labels before using the structures.
The reference SHA256 before compression is `653ea3167047e2cc21214e3b9d750e3789e6192cefaa2e3b7d3d5fff36ca996c`.
The [reference builder](tests/experiments/papers/check_qm9_source.py) uses RDKit 2022.09.5 and SELFIES 2.1.1 on the Mac.

The local loaders returned the same 4,992 distinct InChIKeys in the same order for each property.
The 3 searches stay separate.
The full sample passed all 5,000 conversions with the original SELFIES limits.
The SELFormer tokenizer recognized every token. The longest input used 89 of 512 tokens.
All 21 previously failed records converted.
The existing duplicate rule keeps 20 of those records.
See [the record with an earlier matching key](PAPERS_LEDGER_QUESTIONS.md#which-structures-should-supply-the-qm9-views).

The corrected local sample adds 1,084 keys and removes 1,087 keys from the earlier QM9 exclusion list.
With the other 10 local lists unchanged, the combined count changes from 35,737 to 35,734 distinct keys.
The [exclusion builder](scripts/build_pretraining_exclusion_list.py) uses the corrected structures.
Both pretraining molecule lists need the new exclusions before training.
The [input check](tests/experiments/papers/pretraining_inputs.py) compares the exact keys when building lists, training and reading results.
The earlier files remain unchanged.
The 10 other pretraining search comparisons can continue.
The [QM9 split](PAPERS_LEDGER_QUESTIONS.md#local-qm9-checks-prompted-by-the-papers) affects the searches separately from the views.
Adelaide chose to keep each scaffold together on 23 December.
The three QM9 properties now use 1,629 scaffold groups in the local check.
No test molecule shared a scaffold with training molecules across the 5 outer folds.
The 531 molecules without rings remain in one group.
The [search preview](tests/experiments/papers/search_start.py) no longer holds QM9 for a decision on folds.
The view builds and normal checks still apply.
The local QM9 source and search checks passed 55 tests without fitting models.
The earlier view files, scores and pretraining exclusions cannot establish agreement with the corrected sample.

The [hERG blocking preview](tests/experiments/papers/retry_failed_views.py) on ARC matched the local FLuID file, ordered InChIKeys and activity labels.
Both copies had 7,772 molecules with 3,630 active labels and 4,142 inactive labels.
The saved ARC SMILES record matched the local SMILES from RDKit 2022.09.5.
RDKit 2026.09.3 on ARC produced different SMILES from the same file.
The order check compares the exact SMILES, so the earlier views cannot be reused on this evidence.
Both loads returned 4,002 scaffold groups.
The group numbers differed.
KIRBy assigns numbers by sorting scaffold SMILES.
The [membership check](tests/experiments/papers/check_herg_order.py) compares which molecules share each scaffold regardless of the numbers assigned.
The outer fold check uses the original group numbers from each load.
Scaffold membership matched on ARC and the Mac.
The test molecules assigned to the 5 outer folds differed.
Use the same verified ARC assignments for all current comparisons on hERG blocking.
The preview left the failed build, settings and saved views unchanged.
The hERG Ki and IC50 builds both passed their file checks.

The [MolCLR atom indices](PAPERS_LEDGER_QUESTIONS.md#herg-blocking-molclr-inputs) would also have affected a new hERG blocking build.
The ARC failure occurred before MolCLR ran.
KIRBy previously passed carbon as hydrogen to the MolCLR encoder.
The Papers conversion now uses MolCLR's atom indices and rejects unsupported atoms, chirality and bonds.
The [24 December decision](PAPERS_LEDGER_QUESTIONS.md#herg-blocking-molclr-inputs) resolves the hydrogen choice.

The [ledger](tests/experiments/papers/resources.py) holds hERG blocking independently.
The 3 QM9 failures need the retry preview before the next attempt.
The [private view record](tests/experiments/papers/representation_cache.py) stores the actual conversion with the ordered inputs and feature values.
The training loader rejects the earlier sample order for all 14 QM9 views and earlier links for hERG blocking MolCLR.
The diagnostic commands can inspect the original links without approving reuse.

The local checks used 3 test molecules per encoder.
The earlier QM9 conversions produced 768 finite SELFormer features per test molecule before the source mismatch was found.
Both hydrogen options produced 512 finite MolCLR features per molecule.
These checks fitted no prediction models.
The 62 focused tests passed.
The change to `molecular.py` changes the [pretraining feature cache directory](tests/experiments/papers/pretraining_features.py#L42) on the next build.
The earlier files remain intact.
The pretraining search comparisons use the existing task views independently of this directory.

The [read-only hERG check](tests/experiments/papers/check_herg_order.py) gave these local values.
The input file, ordered molecules, activity labels and groups have separate checks.

| Input | Local digest |
|---|---|
| FLuID training file, SHA256 | `22c708bac8ecc1659936f70129478c85985a05b5d1dd26add258c677973abd77` |
| Ordered SMILES, SHA1 | `a87134889269a589981eb74d22a7e8448fbbb006` |
| Ordered InChIKeys, SHA256 | `87980245163e85349d0d933e34056410726c1a6b6c92d0794b7215ab0f3792eb` |
| Activity labels, SHA256 | `d4dfb9951231d12b0761f8a2582de3df084420ad46bd1535f0f856b4155d5719` |
| Scaffold groups, SHA256 | `93f4bbe28363133d336b651d8f3be877b44e75d213c12f3cdcd06a05c723d3fb` |
| Scaffold membership ignoring group numbers, SHA256 | `9d1d376aec9a19d68443a855d9d300086c9f759afb296f7683b0e595c2511912` |
| Outer test fold per molecule, SHA256 | `78ff40ae8e5f3d7ba3eaf97ba831a495bea1680648e3d17745ca48507546e1e4` |

Local scikit-learn 1.6.1 gave 1,566, 1,660, 1,446, 1,510 and 1,590 test molecules across the 5 outer folds.
No scaffold appeared in both training and test samples on any fold.

| Input | ARC digest |
|---|---|
| Current SMILES, SHA1 | `caa374d52a73974ccad7be7cc62173d90623d058` |
| Scaffold groups, SHA256 | `8628929355d5d4ef2f38dcf481b602e2f7c407afc08483bb78540e0c43cd17ed` |
| Scaffold membership ignoring group numbers, SHA256 | `9d1d376aec9a19d68443a855d9d300086c9f759afb296f7683b0e595c2511912` |
| Outer test fold per molecule, SHA256 | `5da2b35d8e4d59ec55c4724e94c9c723df3c1953c608aac9dc7edbba39a3e931` |

ARC scikit-learn 1.6.1 gave 1,525, 1,674, 1,450, 1,696 and 1,427 test molecules across the 5 outer folds.

#### Commands for the failed builds

The first QM9 check on `arc-login02` stopped when PyTorch could not map `libcufft.so.11`.
The check never reached the molecules.
The QM9 loader reads PyTorch Geometric files and needs no GPU.
On an allocated ARC CPU, the following commands check the saved files without fitting models or changing the run.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 -Bu tests/experiments/papers/retry_failed_views.py --run "$NEW_RUN" --dataset qm9
```

The [preview](tests/experiments/papers/retry_failed_views.py) checks all 3 failed logs, the original links and any private builds.
ARC reported 5,000 verified conversions, 4,992 distinct InChIKeys and 8 repeated keys on 24 December.
Check the previously failed records and the preview identifier before applying a retry.
ARC needs the saved PyG inputs and the reference from Git.
The archive is only needed to regenerate the reference.
The published [QM9 archive](https://doi.org/10.6084/m9.figshare.978904_D12) has 86,144,227 bytes and SHA256 `3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c`.
The local copy is `/Volumes/seagate/papers_ledger_20261216/dsgdb9nsd.xyz.tar.bz2`.
Use `check_qm9_source.py --cache PATH --archive ARCHIVE --export-reference NEW_FILE` to reproduce the compressed reference.

The retry preserves the original December QM9 folder under `cache/qm9_before_rebuild_<preview identifier>`.
The next eligible general job builds private views for the 3 prediction tasks.
The ledger retains the attempts, failures and logs.
An older job sees the order check and leaves the new build to a job with the corrected loader.
The effect on held-out RMSE and ARC build time remain unmeasured.

The hERG check reports the known SMILES mismatch after printing the membership and fold comparisons.
The [hERG preview](tests/experiments/papers/retry_failed_views.py) checks the most recent failed build and the current FLuID inputs.
The preview includes scaffold membership and the test molecules on all 5 folds.
The same files can have different device numbers on different ARC nodes.
Changing only the device number now leaves the preview unchanged.
Different fold assignments invalidate the preview.
The retry stops if the run already has hERG blocking search files or results.
All 20 local retry and sample order checks passed on 23 December.
Use `python3 -Bu tests/experiments/papers/retry_failed_views.py --run "$NEW_RUN" --dataset herg` to refresh the preview.
The preview must show `"explicit_hydrogens": true` for hERG blocking.
If the files or settings change before applying a retry, review a new preview.
The preview leaves all jobs and files alone.
An approved hERG retry keeps the original links together and leaves the shared arrays unchanged.
The next available CPU job builds hERG blocking views in the private December folder.
The ledger keeps the failed attempt count and appends the next attempt to the same log.

#### Independent check of a standard pruned fold

The [isolated antibody check](tests/experiments/papers/check_pruned_views.py) can copy completed views into a separate run.
The isolated run has its own settings, ledger, logs and search caches.
The view check still loads the ordered samples before the pruned search can start.
The check does not copy any scores or change production priorities.
The [hERG Ki search](#verified-herg-ki-search) passed verification on 24 December.

### ARC on 22 December

#### Changes to the work listed in the December run

Adelaide ran `extend --all --dry-run` on the new run after the TATA change.
The preview replaced 5 SVM comparisons with 5 DNN comparisons for vector TATA.
The preview added 55 `pretraining_searches` units to the existing plan.
The later ARC status report confirmed 55 pending `pretraining_searches` units in the December run.
The pretraining chat confirmed that Adelaide opened `pretraining_searches` on 22 December.
The 55 comparisons cover 5 folds on each of 11 prediction tasks.
They wait for verified views and for other work at the front of the queue.
The comparisons use separate search caches and need no pretraining molecule list.
The 55 earlier `search_reps_excluded` units and the 220 `pretraining` units remain closed.
The choice of search for the pretraining features follows the comparison.
Updating the list submits no jobs and leaves the 100 queued jobs in place.
The preview found 0 completed searches and 0 running search claims.
The preview does not report running view builds.
The Paper 3 review still covers 124 standard noise units on 4 representative tasks for fold 0.

Adelaide wrote “Let's do vector as they are currently done and in this case only let's just try sequences too”.
Keep all 6 nucleotide tasks as vectors with their existing names and views.
For TATA the vector models are LightGBM and DNN.
The Paper 2 workflow also covers per-series models and vector models on transformed sequences.
Both new comparisons need separate searches and caches with the same samples, labels, groups and folds.
Neither comparison has a registered model sweep yet.
The initial sample count and models for the new comparisons remain open.
Adelaide has chosen no smaller set of tasks.

The earlier ARC queue showed all 100 jobs pending for priority on medium under `stat-ecr`.
Both fair-share reports showed higher scores for `stat-cadd`.
Start times for identical requests under both accounts remain unmeasured.
Leave billing to Slurm.

#### Work available to the 100 general jobs

The submission check found 34 eligible units in the production run.
The planned counts below come from the published plan at `f1f6e0b4`.
The server has confirmed the 39 prediction tasks, 4 comparisons, 195 pruned folds and 400 full comparisons.
Use the status command below for current counts.

| Step | Planned | Eligible at submission | What comes first |
|---|---:|---:|---|
| Initial model sweep for new tasks | 0 fits | 0 fits | Register the new prediction task and candidates. Adelaide selects 2 models after the sweep. |
| Build and check views | 39 tasks | 34 tasks | 2 QM9 tasks share views. 3 Ginkgo tasks need the ESM-2 order check. |
| Pruned search | 195 folds | 0 folds | Verify a pruned fold on ARC. Open the step. Each task needs verified views and its settings. |
| Full comparison | 400 comparisons | 0 comparisons | The corresponding pruned fold supplies each model's best budget. Check and open the step separately. |
| Fast search | 195 folds | 0 folds | Separate comparison. Closed. |
| Paper 2 | 877 units | 0 units | Open Paper 2 after checks. Each task needs 5 verified pruned folds. Some experiments need further choices. |
| Paper 3, including noise fold 0 | 1,040 units | 0 units | Open Paper 3 after checks. Search-dependent units need verified folds. Some comparisons have separate requirements. |
| Noise folds 1 to 4 | 800 units | 0 units | Check fold 0 on the 4 representative tasks and review the cuts. Keep later folds at the back. |
| Pretraining search comparison | 55 folds | 0 folds | Now open at the back of the queue. Compare pruned, full and reduced searches with 3 views excluded. |
| Earlier search for pretraining | 55 folds | 0 folds | Separate unpruned search on 11 tasks with 3 views excluded. Closed and behind the main work. |
| Pretraining | 220 units | 0 units | Each task needs 5 verified searches with exclusions, verified molecule lists and the pretraining checks. |

The November search results have no approval for this run.
The reduced searches take their settings from the standard pruned searches.
The fast search and full comparison do not supply the main Paper 2 or Paper 3 results.

| Prediction tasks | No further decision for the pruned search | Waiting for a choice |
|---|---:|---|
| Molecular | 14 of 14 tasks | None |
| Antibody | 17 of 17 tasks | None |
| Nucleotide | 6 of 6 vector tasks | None |
| Reaction | 2 of 2 tasks | None |

On 22 December Adelaide chose training samples in each outer and inner split for graph kernel features, ESM-2 positions and reaction features.
The decisions cover 90 pruned folds.
Adelaide chose DNN to join LightGBM on the vector TATA task.
The vector plan at `65e73f78` has the settings for all 195 main search folds.
The 14 molecular tasks account for 70 pruned folds.
The 17 antibody tasks account for 85 pruned folds.
Check the updated counts in the December run before opening searches.
The TATA change replaces 5 pending SVM comparisons with 5 DNN comparisons.
The 5 LightGBM comparisons stay in place.
Keep all current jobs, claims, attempts and cached views.

#### Local checks on 22 December

With synthetic data the ledger offered all 195 pruned folds after the view builds.
The TATA extension kept an existing claim, its attempt count and the 5 LightGBM comparisons.
The extension left the main searches closed.
The separate search preview added TATA to the earlier list.

The graph kernel and reaction checks used the training samples for feature selection in each split.
The ESM-2 check used synthetic vectors and compared the positions with the existing training-only calculation.
The Ginkgo check preserved the old file and required new ESM-2 inputs before searching.
The ARC check still needs the actual ESM-2 model and sequence order.
The Paper 2 and Paper 3 experiments still need separate checks for views selected on each training split.

#### Ginkgo checks on ARC

The order check passed for all 3 Ginkgo tasks in ARC session `14327266`.
The ledger can now assign the first builds.
The checks recorded which saved copies were missing without changing the arrays.

Each line gives one prediction task.

| Task | Samples | Older GPU views missing ordered copies | New ESM-2 residue views needed |
|---|---:|---:|---:|
| Ginkgo titer | 239 antibodies | 9 views | 1 view |
| Ginkgo colloidal | 242 antibodies | 8 views | 1 view |
| Ginkgo HIC | 242 antibodies | 8 views | 1 view |

The earlier status report showed 34 eligible builds and 100 waiting jobs before these checks.
The 2 additional QM9 tasks still share the first QM9 build.

#### Isolated hERG Ki check

ARC session `14327266` verified all 15 views for 1,412 molecules across 769 scaffolds.
The ordered SMILES cache matched 14 linked views.
The check used the separate folder `/data/stat-ecr/scat9264/papers/check_pruned_herg_ki_14327266`.
The 12:14 production audit independently verified the files and headers for all 15 hERG Ki views.
The production log confirms an ordered SMILES match for all 14 linked views.
The loader checks sample order and values before fitting.
The fold 0 check uses SVM and DNN across all 8 feature budgets.
The graph kernel features depend on the training molecules in each split.
The earlier 276-feature matrix alone cannot verify the calculation on each training split.

For a wall of 23 hours 59 minutes, ARC estimated 25 December at 09:51:54.
HTC estimated 4 January at 17:25:56 for the same wall.
The submission estimate for the 100 ARC jobs came before both dates.
ARC accepted job `14329711` on short with 8 CPUs, 64 GB of memory and a 12-hour wall.
The separate check allows 11 hours 50 minutes for the search.
ARC estimated a start on 22 December at 12:10:10.
HTC estimated 25 December at 16:32:25 for the same request.
At the 12:11 check, ARC still showed job `14329711` waiting for priority with no start estimate.
The isolated pruned search had no scores to review.
The 100 general jobs can take work from the December run independently of this check.

```bash
squeue -M arc -u "$USER" -j 14329711 -o '%i %j %P %T %S %R'
```

Read the isolated search and its saved scores after the job ends.
The search report verifies the recorded views, training folds and scores at each budget.

```bash
CHECK=/data/stat-ecr/scat9264/papers/check_pruned_herg_ki_14327266
python3 -Bu tests/experiments/papers/ledger.py --run "$CHECK" show herg_ki --step search_pruned
python3 -Bu tests/experiments/papers/ledger.py --run "$CHECK" audit --verify
python3 -Bu tests/experiments/papers/ledger.py --run "$CHECK" search-report herg_ki
```

Only fold 0 should have a result in the isolated check.
Read both models' RMSE values for all 8 budgets before opening production searches.
For a failed or interrupted check, read `$CHECK/logs/herg_ki__search_pruned__search_f0.log`.
Keep the isolated scores separate from production.

#### Isolated humanness check

The isolated folder is `/data/stat-ecr/scat9264/papers/check_pruned_humanness_20261222_035224`.
ARC job `14323208` passed ANARCI and reported loading 3 checkpoint files.
The 600-second timeout ended the view build with exit code 124.
The command stopped before submitting a pruned search.
The production ledger spent 0 attempts.
The [view check](tests/experiments/papers/representation_cache.py) found no matching ordered survey copy of IgT5.
The private rebuild covered 564 antibodies with 506 distinct heavy and light sequence pairs.
The log shows loading 3 checkpoint files took 13 seconds.
The time to complete the rebuild is unmeasured.
Keep the original arrays and the isolated folder intact.

The initial order check looked for missing copies.
A copy can exist and still disagree with the stored view.
The optional [antibody check](tests/experiments/papers/check_antibody_views.py) compares older GPU views at the precision used by the loader.
Run the comparison on an allocated CPU while the first production build is pending.

```bash
python3 -Bu tests/experiments/papers/check_antibody_views.py --run "${NEW_RUN:?}" --dataset humanness_therapeutic --compare-values --record
```

The report separates missing copies from copies with different values.
Each confirmed difference allows a private build on an available GPU.
ARC CPU builds remain eligible.
The queue checks whether either file has changed since the comparison.
The build still checks the actual values before reuse.
The synthetic IgT5 check confirmed a difference and kept both files unchanged.
The ARC check found ordered copies for all 8 older GPU views on humanness.
All 8 copies differed at the precision used by the loader.
The affected views were IgT5, AbRoBERTa, AbLang2, ESMC, ESM-2 per CDR, ESM-2 early, ProtT5 and ESM-2 middle layers.
The check cannot establish whether a different sample order caused the differences.
The production build can use an available GPU for the private copies.

#### Molecular and antibody searches

Use the existing ARC jobs for the main searches once a separate pruned fold passes verification.
Check the December run with the following preview.

```bash
python3 -Bu tests/experiments/papers/search_start.py --run "${NEW_RUN:?}" --steps search_pruned --domains molecular antibody
```

The earlier ARC preview showed 70 molecular folds and 85 antibody folds waiting for views.
The preview opened no searches.
After the server check and review, adding `--apply` opens the 31 tasks for the first 155 pruned folds as their views finish.
The 30 nucleotide folds and 10 reaction folds remain in the plan.
All 39 view builds stay in the plan with their existing priorities.
Once the pruned search opens, further domain selections keep already open tasks.
Opening the full comparison alone preserves the pruned task list.
The local tests used synthetic views and submitted no jobs.

The [preview](tests/experiments/papers/search_start.py) can also check all 39 vector tasks while hERG Ki is pending.
Omitting `--domains` includes 30 nucleotide folds and 10 reaction folds.
This command leaves all settings unchanged.

```bash
python3 -Bu tests/experiments/papers/search_start.py --run "${NEW_RUN:?}" --steps search_pruned
```

The 13:02 preview on 22 December confirmed all required search choices for 39 vector tasks.
All 5 hERG Ki folds would be eligible before Slurm, memory and wall checks.
The other 190 folds were waiting for views across 65 molecular folds, 85 antibody folds, 30 nucleotide folds and 10 reaction folds.
The preview left the main searches and all 400 full comparisons closed.
The isolated hERG Ki report passed on 24 December. The production pruned searches are open.

#### Independent MoleculeACE comparison

The [Paper 3 comparison](PAPER_3_OUTLINE.md#L363) checks the cliff definitions against the published labels.
The comparison requires no model fits, main searches or classifier decisions.
The [separate check](tests/experiments/papers/moleculeace_check.py) copies all 30 benchmark files and verifies 48,714 measurements.
The check keeps all 5 scaffold folds and all applicable rules.
Only the comparison can run in this folder.
No results from the check belong in the production ledger.

On 22 December the local 50-second check completed 5 folds for CHEMBL1862 Ki before the time limit interrupted CHEMBL1871 Ki.
The saved CHEMBL1862 Ki record passed all 650 comparisons and the file check.
All 6 synthetic checks passed.
ARC verification remains outstanding.

Check the interactive start estimates on the login node.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 tests/slurm_scripts/queue_ledgers.py check --summary --run "$NEW_RUN" --interactive --cpus 8 --mem 32G --time 00:59:00
```

Use the measured ARC interactive request.
Inside the allocation, keep the folder for inspection after the timed check.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
export ACE="${NEW_RUN%/*}/check_moleculeace_${SLURM_JOB_ID:?}"
python3 -Bu tests/experiments/papers/moleculeace_check.py --source "$NEW_RUN" --run "$ACE" --data-dir /data/stat-ecr/scat9264/moleculeace_benchmark &&
python3 -Bu tests/slurm_scripts/see_every_kind.py comparisons --run "$ACE" --dataset opig:opig_moleculeace_cliff_check --unit opig_moleculeace_cliff_check --unit-timeout 600
python3 -Bu tests/experiments/papers/ledger.py --run "$ACE" audit --verify
tail -n 10 "$ACE/logs/opig_opig_moleculeace_cliff_check__paper3__opig_moleculeace_cliff_check.log"
```

The comparison saves each finished target in `comparisons/opig_moleculeace_cliff_check.json.partial.jsonl`.
Inspect completed targets and the log before another attempt.

#### Submission and check-in

ARC accepted **100 general Papers jobs** on medium, IDs `14323472` through `14323571`.
Each job requested 8 CPUs, 64 GiB and 47 hours 59 minutes.
The submission estimate was 24 December at 15:00.
At the 12:11 check on 22 December, 2 general ARC jobs were running and 98 were waiting for priority on medium.
The ledger reported 1 completed view build, 2 running builds and 36 pending builds.
The ledger recorded 0 failures and 0 skips.
Of the pending builds, 34 were eligible and 2 were waiting.
Those counts leave 64 waiting jobs without distinct work at that moment.
The 55 pretraining search comparisons remain behind other eligible work.
The 12:14 audit matched both running jobs to ARC on medium.
Both jobs were on the first of 4 attempts.
The audit found 0 wall timeouts and 0 unconfirmed jobs.
The completed hERG Ki build passed the file and header checks.
No production searches had finished.

| ARC job | Prediction task | Latest log at 12:14 |
|---|---|---|
| `14323472` | Therapeutic humanness | ProtT5 was rebuilding a private view for 506 distinct sequence pairs from 564 antibodies. |
| `14323473` | Ginkgo AC-SINS | ProstT5 reported 20 of 480 distinct sequences for the SaProt view. |

The [ESM-2 views](src/kirby/representations/antibody.py) for humanness use the hidden states directly.
The newly initialised `esm.pooler.dense` weights in the warning do not contribute to those features.
The [ProstT5 calculation](src/kirby/representations/protein.py) saves each checked 3Di prediction before reporting progress every 20 sequences.
The 4 representative tasks each had 0 of 31 verified noise comparisons on fold 0.
All 800 later noise units were still held.

The earlier preview for 34 named builds submitted no jobs.
Do not repeat either request.

Adelaide wrote “I submit to ledger -> it allocates work”.
Use general Papers jobs for production.
The ledger chooses work at allocation and again as jobs finish units.
The job has no fixed prediction task, step or fold.
The ledger can use new prediction tasks once their plans and settings are ready.
Each prediction task keeps its own searches.

The production run had 34 eligible view builds at submission.
The 20 builds with optional GPU work were among those 34 builds.
Another 2 prediction tasks needed shared views.
The order checks held 3 Ginkgo tasks.
All other steps were closed.
If all 100 jobs start together before more work opens, 66 jobs could finish without a unit.

Check the jobs for this run from the server checkout after setup.

```bash
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 tests/slurm_scripts/queue_ledgers.py status --run "$NEW_RUN"
```

The status command shows each step and the jobs for this run on both clusters.
The count matches each waiting general ARC job to at most one eligible unit by wall time.
The count excludes running jobs, held jobs and jobs for other runs.
Units without timings have no verified duration.
Use `check` for fresh start estimates before submitting further jobs.
Omit `--summary` when comparing all walls.
For a specific measured wall, general ARC jobs accept `--time` with `--papers-only --run`.
The ledger still assigns the work.
The existing `--long` option still compares 47 hours 59 minutes on medium and long.
The local queue checks used simulated replies from Slurm.

The next server check needs a completed pruned fold and verified output in a separate run.
The earlier LogD result with excluded views reached the first baseline only.
A timeout cannot confirm completion.
After verification use [the molecular and antibody preview](#molecular-and-antibody-searches) before opening searches.
This step keeps both papers and the remaining searches closed.
The preview before the decisions showed 100 pruned folds waiting for views and 95 folds waiting for choices.

The recorded reaction check passed on `arc-c296` in 153.5 seconds.
The log is `$NEW_RUN/logs/first_checks_fcphuhqu/check_reaction.log`.
The previous 120-second limit would have stopped this check 33.5 seconds early.
No repeat is needed.

The successful check released the 2 reaction builds.
The [initial search preview](#first-searches-by-prediction-task) lists the choices for the remaining searches.

### ARC checks on 21 December

The new run contains 39 prediction tasks and 4 comparisons.
Only view builds are open.
The first checks used 0 attempts and submitted 0 jobs.
The logs are in `$NEW_RUN/logs/first_checks_ltwth2ce`.
The second ARC check reproduced both problems in `$NEW_RUN/logs/first_checks_uudy4qqb`.

| Check | Time | Result |
|---|---:|---|
| Antibody numbering | 4.5 seconds | ANARCI found 3 CDRs on each control sequence. |
| Reaction views | 120.0 seconds | The check timed out during CGR Morgan mapping. The check never reached RXNFP. |
| Molecular views | 59.8 seconds | The check recorded ordered SMILES for scheduling on 3 prediction tasks. |
| Antibody views | 41.1 seconds | The sample order for the existing ESM-2 entropy view remains unverified on Ginkgo titer, colloidal and HIC. |
| Search preview | 3.5 seconds | 100 pruned folds need views. Another 95 folds need settings. The full comparisons split into 200 units in each group. |
| Pretraining encoders | 68.0 seconds | All 9 learned views have identifiable encoder files. |
| Paper 3 dependencies | 41.1 seconds | The grouped flip check changed 18 labels across 5 synthetic folds. ARC found mmpdb 2.1 and 48,714 measurements across 30 MoleculeACE targets. |

The 3 Ginkgo builds remain held after the order check.
Question 4 covers position selection on 6 prediction tasks.
The second timeout also occurred during mapping, before RXNFP.
Neither timeout identifies the cause.
The separate reaction check stopped after 32 seconds with signal 4.
The [reaction log](#reaction-import-on-21-december) identifies a failed memory reservation by V8 during import.
The failed check held both reaction builds until 22 December.
No attempt was spent.

### First view builds on 21 December

The ARC estimate for 8 CPUs, 64 GiB and a 12-hour wall was 21 December at 22:31.
The HTC estimate with 1 GPU and the same wall was 25 December at 02:50.
The estimates were 76 hours and 19 minutes apart.
The server reported 0 first builds queued at the time of the check.

| State | Prediction tasks |
|---|---:|
| Available on ARC with no GPU work identified | 14 |
| Available on ARC or HTC with a GPU | 18 |
| Waiting for shared views | 2 |
| Waiting for the ESM-2 position and order check | 3 |
| Waiting for the reaction check | 2 |

The [queue preview](tests/slurm_scripts/papers_views.py) checks each job with Slurm.
Use fresh estimates and the preview ID before submitting.
An earlier estimate gives no guarantee of completing a build within 12 hours.

```bash
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
LOG="$NEW_RUN/logs/first_checks_ad_w83ov/check_reaction.log"
head -n 35 "$LOG" | cut -c 1-240
Q=tests/slurm_scripts/queue_ledgers.py
python3 "$Q" check --summary --views --run "$NEW_RUN"
python3 "$Q" check --summary --gpu --run "$NEW_RUN"
```

### Reaction import on 21 December

The first lines of `$NEW_RUN/logs/first_checks_ad_w83ov/check_reaction.log` report a failed V8 memory reservation in `py_mini_racer`.
The log does not establish how much physical memory was in use.
Chython 1.68 starts V8 while importing its 2D drawing code.
The [Papers reaction code](src/kirby/representations/reaction.py) now loads Chython without starting the drawing engine.
The change leaves the graph parser, atom mapping and fingerprint calculation unchanged.
Only the 2 reaction tasks request CGR Morgan in the current plan.

The [local comparison](tests/test_papers_reaction_views.py) used fixed atom maps for the 3 control reactions.
All 6,144 bits matched the original Chython 1.68 fingerprints with V8 active.
The next ARC check passed the Chython import in `$NEW_RUN/logs/first_checks_r3v5mcc4/check_reaction.log`.
At 90 seconds RXNMapper was importing Transformers.
The check timed out after 120 seconds.
ARC reported RXNMapper 0.4.3, RXNFP 0.1.0, Transformers 4.48.1 and PyTorch 2.2.2.
The interactive and queued reaction checks now share a 600-second limit.
The logs separate package imports, model loading, atom mapping and fingerprint calculations.
This limit applies to the 3 control reactions only.
The recorded check subsequently passed on 22 December.

The 22 December retry in `$NEW_RUN/logs/first_checks_jrf9gj3y` ran on `arc-login02` under base Python 3.9.
The import of `py_mini_racer` failed after 3.2 seconds.
The previous ARC check loaded the same package under `py311-kirby`.
The [first checks](tests/slurm_scripts/papers_first_checks.py) now reject a login session or the wrong cluster Python before opening the ledger.

For a future reaction failure, first check the interactive start time on the login node.

```bash
cd /data/stat-ecr/scat9264/KIRBy
git pull --ff-only
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh
python3 tests/slurm_scripts/queue_ledgers.py check --summary --interactive --cpus 8 --mem 32G --time 00:59:00
```

Run the printed session command. Inside the allocation, repeat only the reaction check.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh
export NEW_RUN=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
python3 -Bu tests/slurm_scripts/papers_first_checks.py --run "${NEW_RUN:?}" --reaction-only --record
```

The initialization messages about older files describe which arrays cannot be linked.
The ledger builds only the views requested for each prediction task.

The last individual HTC report showed job `9699879` waiting for priority.
The classifier report found 0 saved folds and no scores in the documented locations.
The [pretraining handoff](PRETRAINING_HANDOFF_2026-12-21.md#5-the-two-failed-jobs-and-why-the-testing-rule-exists) reports the causes of the earlier standalone LogD failures.

### Saved budgets and pruning settings

The [restart test](tests/test_papers_pruning_restart.py) reproduced different pruning decisions from identical synthetic scores for 3,360 configurations.
The uninterrupted search kept configurations with 2 views and 3 views.
The earlier restart put saved scores first and kept only configurations with 3 views.
The first budget had exact ties.

The [standard pruned search](src/kirby/find_best_hybrid.py) now reads saved votes in the original order.
The search repeats the vote once for earlier checkpoints without an order record.
A second interruption preserves the later scores.
All 81 local checks passed.
The November searches remain unapproved for reuse.

The search audit checked the current pruning rules.
The full comparison previously checked the pruning file records without comparing the current rules.
The [winner check](tests/experiments/papers/audit.py) now checks the search name, full schedule and ordered voting folds before reading a saved budget.
The [local test](tests/test_papers_pruned_coverage.py) changed a pruning threshold after the first read.
The second read stopped before opening the score database.
The local checks passed 143 tests and the shared checkout passed 161 checks.
The synthetic budget tests produced 31 warnings for 4 groups and 5 requested folds.
The pruning rules and the reduced search remain unchanged.

### Sample order before the first build

The [first checks](#short-checks-on-an-allocated-node) with `--record` now hold each prediction task while checking sample order.
A failed or interrupted check leaves the affected build waiting on ARC and HTC.
The other prediction tasks retain their places.
Once the cause is known, repeat the relevant check with `--dataset TASK --record`.
The read-only check leaves the hold unchanged.
No attempt is spent on a held build.

An empty cached measurement file or a broken link prevents a build for the 6 tasks using OpenADMET, hERG Ki and Polaris ADME.
A missing private file can still be downloaded by the builder.
An antibody survey link to the original file cannot verify sample order.
An older linked GPU view without an independent copy still qualifies for a private build on HTC.

The local checks passed 107 tests before the time limit.
The remaining 27 tests passed separately.
The local OpenADMET and hERG Ki checks confirmed the order of 5,028 LogD, 2,158 Caco-2 and 1,412 hERG Ki measurements.
The Caco-2 cache lacked independent copies of SMI-TED and MolFormer.
All 17 local antibody prediction tasks passed the check.
The antibody cache lacked independent copies of 25 views on 8 prediction tasks.
Both commands together took 121 seconds and left the ledger and settings unchanged.
ARC still needs separate counts.

### Initial model comparisons on 21 December

No new prediction tasks or model choices have been added.
F41 and F44 remain separate framework experiments.
An initial sweep has [one entry per prediction task](tests/experiments/papers/model_sweep.py).
An earlier model list cannot release a new sweep's searches.

After every scheduled fit has a verified score and time, `sweep-report` supplies a `review_id`.
Adelaide selects 2 tested models for the prediction task before the main searches start.
The [runbook](tests/slurm_scripts/runbook/PAPERS.md) gives the fields for recording the choice.
A change to any fit, score, time or selected model holds the affected prediction task and dependent comparisons.
Other prediction tasks retain their places.
The local checks passed 240 tests in 77.51 seconds.
All sweep scores in these tests were synthetic.

`sweep-smoke` copies the settings for one planned fit into a separate run.
The [worker check](tests/test_papers_sweep_smoke.py) uses a separate result key.
The production ledger rejects the check's score.
The source settings, model choices and run pointer stay unchanged.
The local checks passed 337 tests in 90.62 seconds.
The worker ran a synthetic fit.
The shared checkout passed 245 checks in 41.09 seconds.
No production sweep was submitted.

### Selected n44 cleanups on 21 December

The previous n44 selection recorded the requested methods and definition names.
The previous selection missed changes to the coefficients and shares behind `all`.
The [plan](tests/experiments/papers/plan.py) and [worker](tests/experiments/papers/worker.py) now use each prediction task's active cliff definitions.
The saved request includes the limits on selected coefficients and the inclusive gap rule.
The worker checks the request before resuming any fold.
The [result check](tests/experiments/papers/check_noise.py) rejects missing or changed requests in the summary, score record or fold records.

Changed definitions need `extend --all` in the new run.
Earlier folders remain intact.
The standard cleanups, cutoff sweep and selections using only `n25_existing` keep their earlier paths.
The fold 0 pause still applies.
No coefficient, share or cleanup was selected.

The local checks passed 241 tests in 51.71 seconds.
The restart checks used synthetic data.

### Queue checks on 21 December

The [separate launcher](tests/slurm_scripts/submit_papers_workers.sh) now reserves a named GPU build through the same [view checks](tests/slurm_scripts/papers_views.py).
The launcher looks for a waiting job on both clusters before submitting.
The launcher repeats the eligibility check after the start estimate.
An array or a second copy of the same named request could use more than one GPU for a single pending build.
The named path refuses both requests.
Use `queue_ledgers.py` for batches.

All 48 simulated launcher checks and 62 existing view checks passed.
The separate [QM9 check](tests/test_papers_shared_view_jobs.py) verified 30 distinct search commands, databases and input records.
The 3 prediction tasks share views across 5 folds.
Each task keeps separate pruned and fast searches and separate unpruned comparisons.
Only HLG has 5 searches with excluded views for pretraining.
The view and resource checks passed 26 tests after correcting the test for an empty step.

An isolated [view check](tests/slurm_scripts/papers_smoke.py) now checks every linked view before requesting a start and again before submission.
An inaccessible file needs a cache check before either cluster can use the view.
The earlier GPU check could mistake a broken link for a missing view.
All 110 local checks passed in 20.87 seconds.

Use [queue_ledgers.py](tests/slurm_scripts/queue_ledgers.py) for the Papers batches.
The submission command now checks eligible units and waiting workers again after Slurm estimates start times.
A running worker can claim the last fold while Slurm calculates the estimates.
The command stops if the proposed jobs would exceed the requested number of future jobs or the proposed walls no longer fit.
The production command still accepts an explicit request for future jobs.
Isolated Paper 3 checks count only work available now.
The November run and all queue priorities remain unchanged.

For a unit without a matching timing, the [worker](tests/experiments/papers/ledger.py) leaves the existing 300-second allowance for setup and verification.
The allowance gives no estimate of the time needed to finish the unit.
The worker checks the remaining wall again before spending an attempt.
Measured times still use the same prediction task, step and model with the existing 20% allowance.

All 109 local checks of the worker and submission commands passed in 28.30 seconds.
The simulated queue covered new claims, longer fold times and a step closing during the last start check.
The failed submission checks used simulated Slurm replies.
No job was submitted.

### Paper 3 comparison and recovery on 21 December

The [noise plan](PAPER_3_NOISE_EXPERIMENTS.md) separates the similarity measurements from the later cleanup comparison.
The [extension preview](tests/experiments/papers/preview_extend.py) adds one recovery unit to the local plan for 39 prediction tasks.
The preview retired no units and left the ledger and settings unchanged.
The plan still requires 124 standard noise units across 4 representative prediction tasks before the fold 0 review.

| Ledger unit | Required first | Saved measurements |
|---|---|---|
| `hybrid_metric_scores` | Verified main searches on the 4 tasks, coefficients, fold count and repetition count | Similarity scores and a record of the features, folds, labels and injected noise |
| `hybrid_metric_recovery` | Verified comparison scores and standard n44 results on fold 0 of all 4 tasks, then Adelaide's detector, cleanup and inner fold count | Matched scores and recovery percentages for each model and inner fold |

Each unit writes a separate file under `comparisons/`.
Recovery uses the same reduced searches and checks the original scores before fitting.
The original measurements remain unchanged.
The [local test](tests/test_papers_metric_steps.py) used synthetic inputs.
The test refused changed features, groups or injected labels and checked repeat runs.

Per fold, the [comparison](tests/experiments/cliffs/hybrid_metric_scores.py) requests the five hybrids in [Paper 3](PAPER_3_OUTLINE.md).
The single views are ECFP4 and the best other view for each model.
The [candidate checks](tests/test_papers_metric_candidates.py) confirmed the model order on all 4 prediction tasks.

| Hybrid | Model | Budgets |
|---|---|---|
| Binary similarity | No fitted model | 7 budgets through 1,000 features |
| Binary and count prediction | Both models separately | 7 budgets through 1,000 features |
| Distance | kNN | 6 budgets through 500 features |
| General prediction | SVM on hERG Ki and DNN on Caco-2, QM9 HLG and LogD | 7 budgets through 1,000 features |

The 2,000-feature budget remains in the main general search and S08.
The comparison checks the winning budget on restart and before recovery.
Both measurements use the inclusive cliff threshold and exclude self-pairs.
An undefined distance stops the affected calculation before neighbour selection.
Failed measurements remain available for retry.
The [local import check](tests/experiments/cliffs/hybrid_metric_scores.py) loaded all 9 metrics in 2.87 seconds.
The isolated checkout passed 462 local tests in 125.19 seconds with 2 tests excluded.
The shared checkout passed 111 local tests in 21.44 seconds.
The import command requires no experiment settings.

```bash
python3 tests/experiments/cliffs/hybrid_metric_scores.py --check-environment-only
```

The [settings report](tests/experiments/papers/paper3_settings.py) reads the actual cliff settings files even with Paper 3 closed.
The local file still contains `same_as_training`.
The [16 December correction](PAPER3_IMPLEMENTATION/10_check_these_against_the_code.md) keeps C2 open.
Check the server file before any production work using the held-out rule.
The [LogD comparison](PAPER3_IMPLEMENTATION/11_cliff_coefficient_results.md) reports both rules.
The separate pair classifier has no coefficient setting.

Cliff cleanup and recovery now request only correction predictions used by the chosen cleanup.
The saved time is unmeasured.
The ledger checks the active cliff and similarity settings on reuse.
The local checks do not verify ARC scores.

### First view builds on 21 December

Use the [short checks](#short-checks-on-an-allocated-node) on the new run after checking HTC job `9699879`.
Keep the same `NEW_RUN` path in the login shell and the interactive allocation.
The first view build could import an older installed KIRBy before reading the checkout.
An incompatible copy reproduced the failure at the import of `FeatureScaler`.
Commit `d4565624` fixes the order for all scripts using the [shared loader](tests/experiments/_shared.py).
The first build then passed the same check.

The [combined check](tests/slurm_scripts/papers_first_checks.py) passed all 7 local checks in 151 seconds.
The isolated copy used RXNFP 0.1.0 and the existing Mol2Vec file on the external drive.
The first attempt reported both missing dependencies and completed the independent checks.
The local run used all 39 prediction tasks.
Checksums of the ledger and settings matched before and after both calls.
The Mac had 2 older molecular views and 25 older antibody views without independent copies in matching sample order.
The server needs its own counts.

Papers workers can read shared inputs.
A missing file in a linked directory stops the reader before a replacement download.
This protection includes the original antibody files, PDB structures, ChEMBL pair tables and molecular measurements.
An unreadable pair table or a missing PDB download can no longer leave an apparently complete Papers task.
The settings for deduplication and the activity gap are unchanged.

All 17 local antibody tasks loaded with downloads blocked in 34 seconds.
The combined ΔΔG loader retained 429 samples.
The 3 ChEMBL task loaders passed the molecule order check in 20 seconds.

| Prediction task | Measurements | Matched pairs |
|---|---:|---:|
| D2 | 6,333 | 35,484 |
| FXa | 3,605 | 21,292 |
| Mpro | 1,924 | 12,594 |

The counts above are local checks of the readers.
The ARC inputs still need verification.

Commit `f009180c` makes a worker check the fold 0 priority again when Paper 3 opens during a unit.
The published queue keeps later noise folds behind runnable Paper 2 work.
The separate changes for opening individual sections remain in the shared checkout.
Those changes depend on the matching updates to `ledger.py`, `audit.py`, `test_papers_dispatch.py` and `test_papers_paper3_start.py`.
All 106 local checks of the combined changes passed.
Pretraining keeps a separate queue rule.

### Sequence importance on 21 December

The F44 changes remain in the shared checkout, separate from the ledger changes.
F44 checks imports before loading data and records versions for the requested models and importance methods.
The local imports for both input types took 22 seconds together.
The report retains elapsed seconds for failed comparisons and timeouts.
The local checks covered all 51 per-series candidates and all 45 per-time-step candidates with synthetic inputs.
The 67 tests of F44 and the first checks passed.
Zero scores in the synthetic comparisons produced 438 warnings about equal feature allocation.
No real importance comparison ran.
No default models or importance methods were selected.

### Local checks on 21 December

The main pruned search already requested classification importance.
Earlier predictive hybrid rebuilds could request regression importance on the same labels.
The plan includes 13 classification prediction tasks in Paper 2 and 6 in Paper 3.
Commit `50686f41` records classification importance for the affected experiments.
The ledger checks the saved scores and fold 0 records before allowing reuse.
Earlier classification results without the new field require verification.
The change leaves the main search files and the November run unchanged.

The isolated checkout passed 766 local tests in 98.29 seconds.
The test run excluded the ledger rewrite and the known LightGBM crash.
A synthetic Gaussian process test produced 9 warnings.
The permutation importance check used identical labels for classification and regression.
Both C18 and S02 matched the requested prediction type.

Commit `09b62d0c` stops Papers searches on a failed configuration.
A failed feature comparison can no longer qualify a second hybrid as distinct.
The local check passed 169 tests.

### Paper 2 comparisons on 21 December

The [census](tests/experiments/opig_shared_vectors_census.py) now uses the same registered view names and loader order as the Papers worker.
All 31 eligible prediction tasks matched the worker's lists of models and views.
hERG IC50 takes the hERG Ki view names while keeping separate labels, samples and searches.
The ledger still needs the list of unfinished census tasks.
The census checks repeated molecular inputs using full InChIKeys.
The first block identifies possible stereoisomers.
The counts include individual views, pairs, all views together and each measured hybrid.
Mixed groups have separate overlapping counts and remain unassigned.
Zero vectors alone do not establish a failed calculation.

The [scaffold check](tests/experiments/papers/scaffold_reference.py) compared the most frequent sequences with the position-wise consensus on each prediction task.
Both calculations gave identical references on all 4 tasks.
The check does not identify a published parent sequence.

| Prediction task | Samples | Positions | Unchanged sequences | Single substitutions | Multiple substitutions |
|---|---:|---:|---:|---:|---:|
| Koenig binding | 4,275 | 228 | 0 | 4,275 | 0 |
| Koenig expression | 4,275 | 228 | 0 | 4,275 | 0 |
| Adams binding | 5,000 | 229 | 50 | 1,568 | 3,382 |
| Adams expression | 5,000 | 229 | 55 | 1,566 | 3,379 |

The 2 Adams scaffold comparisons wait for the position count.
The 2 Koenig tasks match the 5 features and 1,140 positional features in [Paper 2](PAPER_2_OUTLINE.md).
Koenig binding still needs C02.

The [partner comparison](tests/experiments/opig_shared_vectors_remedy.py) previously lacked checks on Mordred and SMI-TED.
The local check matched 150 LogD molecules exactly for Mordred in 74.61 seconds with 8 CPUs.
The test drive required a temporary loopback connection for the local Python processes.
SMI-TED encoded 2,158 Caco-2 molecules in the original order before comparing 150 molecules.
The largest absolute feature difference was 0.0000124 against the existing tolerance of 0.0001.
The check took 118.97 seconds with 4 CPU threads.
These are checks of saved views only.

The [outline](PAPER_2_OUTLINE.md#L304) keeps every feature of the original view.
The older comparison could remove all original features during selection.
The ledger holds the 3 partner comparisons until the choice of partner features is clear.
No revised partner scores have been calculated.

Commit `e9d2921a` keeps earlier comparison files intact.
After an interruption the worker checks each saved fold against the loaded inputs.
A final JSON file alone cannot restore an unfinished comparison.
All 183 local ledger and comparison checks passed.
A separate set of 131 queue checks covered simultaneous requests for shared QM9 views and earlier failed GPU builds.

### Blueprint transfer between prediction tasks

The [read-only transfer check](tests/experiments/papers/blueprint_pairs.py) counted 105 directed pairs and 131 model comparisons in 3.63 seconds.
The [pair list](tests/experiments/blueprint_transfer_pairs.txt) has 79 pairs with 1 shared model and 26 pairs with 2 shared models.
The 9 extra QM9 properties occur in 54 pairs.
[The November decision](scratchpad/precompute_cuts/DECISIONS.md#L914) keeps those properties for transfer only.
Each property needs a separate search using the correct labels and shared views.

[Paper 2](PAPER_2_OUTLINE.md#L200) specifies a larger source and excludes target samples from the source search.
The local build records showed 72 larger sources, 14 equal sizes, 12 smaller sources and 7 unknown sizes.
All 12 smaller sources were QM9 tasks with 4,995 samples paired with LogD with 5,028 samples.
Possible sample overlap affects 11 QM9 pairs, 4 Ginkgo pairs and 1 Koenig pair.
The check identifies shared datasets without establishing overlap for individual samples.

The 6 pairs sharing the graph kernel need matching feature identities and order.
Caco-2 has 317 graph-kernel features and hERG Ki has 276 features.
[The older script](tests/experiments/opig_blueprint_transfer.py#L220) can drop a view on a width mismatch.
The local check lacked files or build records for 257 comparisons of a view across a pair.
A file can contribute to several comparisons.
No pair, view or search has changed.
The transfer experiment still needs ledger units and worker checks.

```bash
python3 -B tests/experiments/papers/blueprint_pairs.py --run "${NEW_RUN:?}" --views
```

### Two distinct hybrids

The [fold comparison](tests/experiments/_shared.py) previously looked at up to 6 candidates per condition when choosing 2 distinct hybrids.
If all 6 used identical features, a different hybrid at rank 7 went unexamined.
The Papers comparison now follows the existing ranking until 2 distinct hybrids are found or no candidates remain.
The check also covers ties, both metric directions and candidates from more than one condition.
The change adds no search jobs and leaves existing search files unchanged.
The 48 selection checks and 215 checks of subsequent comparisons passed.

### Production search and progress updates

Commit `5edd9bfa` requires `experiments_search=pruned` in both the production ledger and worker.
The fast search runs as a separate comparison.
A malformed search setting reports the search name before the worker starts.
Only the boolean `true` opens the initial model sweep.
No S or T prediction task has been added to the sweep.

Commit `3496a374` reserves the existing 300-second setup allowance when matching new and waiting workers to units.
A simulated fold taking 35,949 seconds required 43,138.8 seconds under the worker's existing 20% allowance.
The earlier check counted an 11-hour 59-minute wall with only 1.2 seconds left for setup.
The corrected check selected the longer wall in simulations of both a pruned search and a full check.
All 159 local queue and worker checks passed.
Actual setup times on ARC and HTC are unmeasured.
Slurm job names still carry the complete wall.
The worker still checks the remaining wall before each claim.

A synthetic 39-task ledger had completed the standard searches and the first Paper 3 steps.
The same progress update checked the front of the queue once instead of 60 times.
View checks fell from 125 checks to 11 checks.
All 11 checks concerned pending searches.
The report contents matched byte for byte.
Each new claim checks the queue again.
Slurm time savings remain unmeasured.
The local checks passed 203 tests across the ledger, workers and search comparisons.

### Adams expression and binding

Commit `a5d1449d` records the undefined similarity objective.

[Paper 2](PAPER_2_OUTLINE.md) and [Paper 3](PAPER_3_OUTLINE.md) specify random folds for both Adams prediction tasks.
The loader stores the 5 random fold assignments as group IDs.
Each outer training set contains 4 groups.
Each inner validation fold contains 1 group.
The similarity objective requires a neighbour in a different group within the same validation fold.

The [synthetic split check](tests/test_papers_adams_groups.py) found 0 defined scores across 40 inner validation folds.
The old worker requested a similarity search and the audit required scores for every budget.
The [dataset policy](tests/experiments/dataset_policy.py) records why the similarity objective is undefined.
Both predictive searches remain required, including the kNN search.
All 5 outer folds, all budgets and all planned similarity experiments remain.

The before and after plans match on all 86 binding units and 103 expression units.
The 10 Adams checks reproduced 8 failures before the change.
All 261 local checks of the affected paths passed after the change.
Server verification remains open.

### Retrying one timed search

Commit `68cd7338` adds the retry to the [batch check](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md).
The command accepts `--retry-timeout` for an isolated search after reading the original log.
A worker timeout and a program exit can both give exit code 124.
The worker now distinguishes the two cases.
Only a verified timeout can use the remaining failed attempt.
The same search inputs, log and failed attempt must still match at submission and at the start of work.
All 207 local worker and queue checks passed with simulated Slurm replies.
The [retry tests](tests/test_papers_batch_retry.py) also passed 5 checks of the batch script's arguments.
No server submission ran during these checks.

Keep `check_logd_b2026259` unchanged.
The search record at `b2026259` predates `view_order` and `distance_metric`.
Use a new isolated folder for the next LogD check.
The original report established the requested settings and 2 baseline scores only.

### AUROC and saved searches

Commit `a19094ea` checks the predictions and separates the affected searches.

The 6 affected prediction tasks are `herg`, `flab_binding_adams`, `cdr_flexibility_h3`, `cdr_flexibility_l3`, `tz_her2_binary` and `humanness_therapeutic`.
The search and several experiments could use predicted labels after a probability calculation failed.
The November report cannot establish whether any score came from this fallback.

The [prediction checks](tests/test_papers_binary_scores.py) require both probabilities in the original class order.
Internal evaluators without probability support can return their binary decision scores.
The worker records `auroc_predictions` for affected results.
The 6 tasks use separate search files ending in `__auc1` before the extension.
The separate files cover the full search comparisons, the additional searches and the scores used for pruning.
The [historical audit](tests/experiments/papers/full_search_audit.py) reads the original November filenames and reports unverified AUROC predictions.
The representation files and the other prediction tasks retain their names.
The search audit checks every inner fold for an AUROC between 0 and 1.
All 216 local checks of binary predictions, saved scores and search verification passed.
The single-view and PCA checks cover all 39 prediction tasks.

The [census test](tests/test_papers_attainable_auc.py) compares the attainable AUROC with every ordering of small sets of vectors.
For two different vectors with one positive and one negative sample each, the earlier calculation gave 0.75 AUROC.
The best attainable score is 0.50 AUROC.
The number of pairs forced to tie remains 2 pairs.
These numbers describe a synthetic check only.

### Noise filenames and the reduced search check

The LogD similarity search with changed labels can produce a filename of 256 bytes.
The binary HER2 kNN search can reach 259 bytes before the AUROC change.
The [filename checks](tests/test_papers_long_cache_paths.py) cover the 255-byte limit for the search, checkpoint and pruning files.
Long names use a digest of the original name.
The database retains the full search settings.

The reduced search check previously required the C17 ranking limits before checking the worker command.
All 18 local checks passed with the C17 decision still open.
The worker still requires all three C17 limits before starting C17.

### Paper 2 recovery

Commit `220ed5d7` checks the saved C01, C02, C09 and C18 comparisons.
C09 checks the saved C02 inputs before using the scores.
The queue check no longer counts unavailable view builds as work ahead of a ready prediction task.
The first LogD C01 check on the Mac reached the first view but saved no completed fit in 178 seconds.
The general and augmentation views required two separate loads of 5,028 molecules.

Commit `5a5718b5` loads the 13 LogD views together in the [C01 check](tests/test_papers_c01_resume.py).
The first local check saved 11 fits in 178 seconds.
The second check recovered all 11 fits and saved 6 more in 146 seconds.
The third check recovered all 17 fits and saved 2 more in 102 seconds.
The fourth check recovered both views' statistics and all 19 fits and saved the last Mordred SVM fold in 84 seconds.
These local scores check recovery only.
The first two calculations of mutual information on MHG-GNN differed by 0.0150 nats.
The first projection has no fixed seed.
C01 now saves each view's statistics for reuse after a restart.

[C22](tests/experiments/papers/permutation_results.py) checks the signed change in score for each of 5 shuffles per view.
[C24](tests/experiments/papers/transfer_results.py) checks 20 ordered pairs of folds per model and the summaries for each held-out fold.
C24 saves the feature counts but omits the selected feature indices.

Commit `aa05699e` checks waiting ARC workers before a named ARC or HTC view submission.
The shared working tree passed 74 worker and queue tests.
The separate queue check passed 43 tests with simulated Slurm replies.

Commit `66cc8ec3` checks calibration and training weights.
The [C08 check](tests/experiments/papers/conformal_results.py) requires the calibration results and the held-out scores for each fitted model.
The [C19 check](tests/experiments/papers/training_weights_results.py) requires the training median and the number of features strictly above the median.
C19 fits a single qualifying feature and records an undefined comparison when no feature qualifies.
The earlier code kept half the features in both cases.
The isolated checkout passed 256 checks in 59.49 seconds.

On 24 December Adelaide declined the extra C08 comparison that switched models. The hybrid and the best single view use the same model. The December plan preview now finds 528 of 877 calculations with no further Paper 2 setting required. Each still needs its own inputs and an open experiment.

The following choices affect individual Paper 2 experiments.
The main searches and the other experiments keep their existing requirements.

| Experiment | Outline | Earlier code | What remains open |
|---|---|---|---|
| C19 on multiclass HER2 | Compare 5 training conditions | Omit sample weighting and the combined condition | How to weight training samples with unordered labels |

### C17 feature selection

The [June record](MASTER_ISSUES_2026_06_04.md) lists 2,000 ranking samples and 2,000 candidate features.
Commit `617d518e` records the September limit of 200 selected features.
The original answers for the Papers run remain unverified.
Only C17 waits for `paper2.c17_mrmr` in the run settings.
The worker passes `max_budget`, `prefilter` and `max_samples` from the same record.

These counts apply to a joined view with more than 2,000 features.
The counts include the redundancy estimates and exclude the initial relevance estimates.

| Maximum budget | Candidate features | Largest eligible budget | Redundancy estimates per fold |
|---:|---:|---:|---:|
| 200 features | 500 features | 100 features | 44,950 |
| 200 features | 2,000 features | 100 features | 194,950 |
| 2,000 features | 2,000 features | 2,000 features | 1,999,000 |

ARC time for 2,000 training samples or all training samples is unmeasured.
The other methods keep every eligible budget.
The [recovery test](tests/test_papers_selection_checkpoint.py) interrupted the ranking during a redundancy calculation.
The resumed ranking reproduced the uninterrupted feature order with and without the initial filter.
The test also recovered completed fits at 10 and 25 features after an interruption at 50 features.

### First searches by prediction task

Use the [search preview](tests/experiments/papers/search_start.py) on the new run after updating the checkout.
The preview reads the ledger without opening a step.

```bash
python3 tests/experiments/papers/search_start.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}"
```

New runs record `open_search_tasks` separately from the switches for each step.
The [runbook](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md#papers-2-and-3-only-open-the-next-steps) gives the commands after the server checks.
The command opens only the named steps.
Opening the standard pruned folds records `experiments_search=pruned` if the source was unset and both papers are closed.
A conflicting source stays unchanged for review.
This allows [reduced-search verification](tests/experiments/papers/verify_reduced.py) after 195 standard pruned folds with both papers closed.
The read-only check can inspect the planned commands for the 2 held Adams comparisons and the 3 held partner comparisons.
The holds still prevent fitting and accepting scores.
All 78 local checks passed, including the synthetic ledger with 195 complete pruned folds.
ARC verification remains outstanding.
The worker checks the prediction task before claiming a unit and again before launching the search.
Neither priorities nor the fold 0 review change.

| Waiting for | Prediction tasks | Pruned folds | Full comparisons |
|---|---:|---:|---:|
| View builds and server checks only | 20 | 100 | 200 |
| Graph kernel feature selection | 10 | 50 | 110 |
| ESM-2 position selection | 6 | 30 | 60 |
| Reaction component categories | 2 | 10 | 20 |
| Second model on `nt_promoter_tata` | 1 | 5 | 10 |
| All tasks | 39 | 195 | 400 |

These counts describe the new local plan.
The [synthetic queue check](tests/test_papers_search_start.py) found 100 eligible folds after all view builds.
Changing one DNABERT-2 verification record held 5 folds on one task.
All 39 prediction tasks retained their view builds.
The search with 3 views excluded and the isolated checks have separate switches.

### Checks on the molecular views

Before commit `bbf320c4`, the [QM9 loaders](src/kirby/datasets/qm9.py) could delete the original processed files after an incompatible PyG read.
Both readers attempted deletion in a synthetic failure check.
Papers now reads existing inputs without downloads, processing or deletion.
The worker checks the ordered indices against the repository copy when both files exist.
The 3D loader also refuses raw SDF positions when the processed data lack SMILES.

The local check of gap, dipole moment and polarizability took 21.51 seconds.
The 3 tasks used 129,428 distinct RDKit-valid indices and the same sample of 5,000 molecules.
Removing duplicate molecules left the same 4,995 molecules in the same order, with 3 different sets of labels.
All 3 processed files retained their sizes and modification times.
The new run skipped the earlier cache of 9,978 molecules before linking any views.
The current local cache supplied 10 of 14 required views, with 4 views to build in the shared QM9 folder.
Including SMI-TED, the local survey had ordered copies for all 6 earlier GPU-capable views.
A repeat check took 17.88 seconds.
The worker still checks each linked file against the ordered copy.
The 4 missing views were topological torsions, 3D pharmacophores, USRCAT and the Coulomb matrix.
All 144 local checks passed.
The server needs its own order check.

### Shared Genomic Benchmarks inputs

The fallback downloader can remove an existing Cohn folder and overwrite the ZIP archive.
The [Papers loader](src/kirby/datasets/nucleotide.py) checks both splits and classes before reuse.
The downloader receives a fresh private directory under the run when the shared extraction is incomplete.
The view builder and the searches share the verified private download.
The local check read 27,791 samples of 500 bases each in 7.75 seconds without downloading any files.
All 34 local checks of Cohn and QM9 inputs passed.
The test drive lacks hard links, so the lock test simulated the extra link count.

### First builds for Caco-2, LogD and hERG Ki

The [ordered SMILES check](tests/experiments/papers/check_molecular_views.py) initially counted 8 older GPU-capable views on the Mac.
Both SMI-TED loaders support CUDA, bringing the total to 11 views.
LogD had separate ordered copies for 5 views and hERG Ki had copies for 3 views.
Caco-2 had an ordered copy for GROVER.
Caco-2 lacked separate ordered copies for MolFormer and SMI-TED.
The [queue](tests/experiments/papers/resources.py) retained all 3 tasks for ARC and identified only Caco-2 for an optional HTC rebuild.

The check reads the cached CSV files on an allocated CPU.
The check saves scheduling evidence only in the private run.
The worker verifies the sample order and array contents before reuse.
ARC needs a separate check because the linked files may differ.
All 35 local checks for the 2 surveys passed.
The test drive required a simulated hard link.

Mordred previously requested every CPU on the host.
Papers now limits Mordred to the CPUs assigned to the worker.
All 346 local checks of view builds and queue routing passed in 146.58 seconds.

The first build command failed to import the Papers worker after `setup.sh` cleared `PYTHONPATH`.
The [view jobs](tests/slurm_scripts/papers_views.py) now add the repository's test directory before checking the wall.
A separate process reproduced the failure before the change.
The same check reached the wall requirement after the change without contacting Slurm.
All 50 first-build checks passed in 110.25 seconds.

### LogD and other molecular views

The latest isolated LogD worker on the Mac verified 13 linked views for 5,028 molecules in 66.8 seconds.
Setup, the worker and the audit together took 79.4 seconds.
All 232 selected local checks passed.
No search ran during this check.

The [worker](tests/experiments/papers/descriptor_checks.py) checks the widths and finite values of 9 molecular views.
The worker recalculates all-zero vectors for those views with the original builders.
An all-zero vector can be correct for a short molecule.
The [graph kernel](src/kirby/representations/molecular.py) checks every input before adding the molecule's histogram.
The worker recalculates the ordered histograms when the final histogram is empty.
The graph kernel now counts molecules per feature before allocating the filtered matrix.
The calculation reproduced all 276 cached features on hERG Ki in 5.4 seconds and all 317 on Caco-2 in 11.2 seconds.
The choice of molecules for feature selection remains open.

The [test with two identical earlier files](tests/test_papers_cached_descriptors.py) found an incorrect zero vector.
The worker replaced only the link inside the isolated run.
The test also checked a failed rebuild and verified the two original files byte for byte.

## Work waiting on server output

| Work | Latest evidence on 18 December | Next check |
|---|---|---|
| Caco-2 representations | HTC job `9699879` uses `stat-ecr`, short, 59-minute wall, waiting for priority. Slurm no longer shows a start time. | The reduced search chat owns the isolated check. Read the result before another request. |
| LogD views | ARC job `14261792` passed on the first attempt in 66 seconds. All 13 views matched the ordered SMILES cache for 5,028 molecules and 2,413 scaffolds. | Keep `/data/stat-ecr/scat9264/papers/check_logd_b2026259` unchanged. The current worker adds source file checks. |
| LogD fold 0 | ARC job `14261862` reached 2 baseline scores before the 300-second check ended. The separate HTC job `9699619` failed after 4 seconds. | ARC verified the saved search inputs. The full fold still needs a completed search in the new run. |
| Pair classifier sweep | The folder appeared during ARC job `14231906`. Slurm reports a cancelled shell. No saved scores verified. | Check training counts, memory and recovery before restarting. Check all 3 held-out groups, refused targets, combined training, elapsed time and saved scores after a completed fit. |
| November views | The history check at `b2026259` read the original lists for all 39 tasks. Original sample order is missing on 10 tasks. | Check current inputs in isolated workers. Separate build records from evidence for individual views. |
| November searches | No earlier search approved. No completed Paper 3 units reported. | Fresh searches in a separate run. Keep the earlier files for inspection. |
| Pretraining | The loss functions and further training settings are recorded below. | Check the two early stopping questions, both production molecule lists and the separate server test. |
| Sequence models | Adelaide reported 72 queued framework jobs. The 12 possible interval model jobs remain unidentified. | Leave all jobs unchanged. Check the results before selecting defaults. |
| Slurm account | Adelaide is considering `stat-cadd`. Slurm confirmed `stat-ecr` for job `9699879`. | Keep Slurm's default account selection. Check each cluster separately using `queue_ledgers.py check --summary`. |

The [classifier sweep](tests/experiments/cliffs/cliff_classifier_sweep.py) varies 6 settings independently of the coefficient comparison.
The matched molecular pair kernel uses Tanimoto throughout.
The classifier scores cannot rank coefficients.
The separate [coefficient comparison](tests/experiments/cliffs/hybrid_metric_scores.py) belongs to the cliff settings work.
The original script in `933a8511` wrote only completed targets.
Fold files arrived with `e84cf5f5`.
The absence of fold files alone cannot identify a failure.

### Classifier checks on 21 December

The [fragment calculation](tests/experiments/cliffs/cliff_pairs.py) now distinguishes a failed cut from a molecule without eligible cuts.
The [classifier](tests/experiments/cliffs/cliff_classifiers.py) stops on a failed fingerprint.
The [saved fit check](tests/experiments/cliffs/pair_checkpoints.py) requires MCC, balanced accuracy and AUROC for every group with both classes.
The ledger checks the verified MoleculeACE build again when reading the report.
All 102 selected local checks passed with synthetic inputs.

The activity values in all 30 NPZ files matched the view builder's conversion of the CSV.
The earlier classifier reader gave different last digits for 3,306 of 48,714 measurements.
The local input check compared 559,447 pairs in 124.7 seconds without fitting classifiers.
Each count below measures disagreements with the source decimals.

| Activity values | Gap ≥ 1 log unit | Gap ≥ 2 log units | Gap ≤ 1 log unit |
|---|---:|---:|---:|
| Source decimals | 0 pairs | 0 pairs | 0 pairs |
| View builder | 57 pairs | 15 pairs | 23 pairs |
| Earlier classifier reader | 340 pairs | 130 pairs | 283 pairs |

The view builder included all 649 pairs with a recorded difference of exactly 2 log units.
The choice of numerical representation remains open.
The comparison changed no saved inputs, classifier settings or thresholds.
Training times for the three alternatives are not measured.

The local [workload check](tests/experiments/cliffs/pair_workload.py) counted 115,010 requested fits across 30 targets and both training scopes.
All 5 folds had enough pairs in both classes for each requested label rule and cutoff.
The count took 150 seconds without fitting classifiers.

| Training data | SVM fits over 10,000 training examples |
|---|---:|
| Separate targets, pairs | 5,508 fits on 12 targets |
| Combined targets, pairs | 540 fits |
| Combined targets, molecules | 45 fits |

The [registry](src/kirby/find_best_hybrid.py) currently refuses all 6,093 fits.
The matched molecular pair kernel uses a separate SVM.
The largest combined training set has 306,393 pairs.
One dense training matrix requires 699.44 GiB before fingerprints and fitting.
The largest separate target requires 12.25 GiB for the matrix alone.
The 64 GB request from 16 December cannot cover combined training.
The earlier job has no recorded fit error.

The [classifier worker](tests/experiments/cliffs/cliff_classifier_sweep.py) saves each successful fit after scoring every available held-out group.
The [recovery check](tests/experiments/cliffs/pair_checkpoints.py) compares the target, fold, training scope, files, code, settings and counts per group.
The kernel still fits the complete training matrix.
The worker calculates the matrix in blocks and releases the training matrix before predicting.
The worker refuses a matrix larger than the Slurm allocation before computing the matrix.
The progress report separates scores with different input files.
The [synthetic sweep](tests/test_pair_ledger_contract.py) covered 30 target names and both training scopes.
After one synthetic failure, the retry repeated only the failed fit.
The ledger rejected reports missing one fit or one held-out group.

The 17 December report on the cliff coefficients records a server installation of `mmpdb` version 2.1.
The [fragment script](tests/experiments/cliffs/mmpdb_fragment.py) imports `mmpdblib.commandline`.
The Papers worker still needs a check in the server environment.
Git tracks the Papers cliff settings file.
The separate framework experiment uses a different settings file.

The reported fair-share scores were 0.044 for `stat-ecr` and 0.087 for `stat-cadd` on a scale from 0 to 1.
The reported effective usage under `stat-ecr` was 0.669.
The [server runbook](tests/slurm_scripts/runbook/SERVER_ENVIRONMENT.md#accounts-and-fair-share) separates billing from access to the project files.
The [Oxford storage guide](https://arc-user-guide.readthedocs.io/en/latest/arc-storage.html) describes access and quotas for each project.
No account, priority or GPU request has changed.
This Slurm installation rejected `sacct` fields `StdOut` and `SubmitLine` and the request `--gres=none`.
Use absolute paths from the login prompt and direct file checks with time limits.

## Questions waiting for Adelaide

Adelaide answered [questions 1 to 6](PAPERS_LEDGER_QUESTIONS.md).
Question 22 puts augmentation in the main pruned searches. Questions 7 to 21 concern separate comparisons or future prediction tasks.

| Choice | Evidence | Work waiting |
|---|---|---|
| 7. Features from two other views | [Does telling more molecules apart lower held-out RMSE?](PAPERS_LEDGER_QUESTIONS.md#7-paper-2-comparison-for-molecules-with-identical-feature-values) The earlier hybrids could drop original features. Keeping them all has no measured RMSE yet. | Only the separate comparison on LogD, Caco-2 and hERG Ki |
| 8. Classifier activity values | [Pair labels](#classifier-checks-on-21-december) differ across the three conversions. The inclusive gap is unchanged. | Separate classifier sweep |
| 9. SVM limit for the separate classifier sweep | The 10,000-example limit blocks 6,093 fits. Running the same SVM above the limit would leave 0 blocked by the registry. Runtime is unmeasured. | The classifier sweep only |
| 10. Adams positions | [Scaffold check](#paper-2-comparisons-on-21-december). All 229 positions give 1,145 positional features. The outline specifies 1,140 features. Neither change in AUROC or Spearman correlation has been measured. | 2 Adams scaffold comparisons |
| 11. Transfer direction and sample overlap | [Transfer check](#blueprint-transfer-between-prediction-tasks). Keep the 12 directions or reverse the 12 directions to use LogD as the larger source. Both score changes are unmeasured. Equal sizes and repeated inputs need a separate rule. | Only the transfer comparison |
| 12. First models to test on each new prediction task | [Intake](INTAKE_TAKE2.md) and [ledger checks](tests/experiments/papers/model_sweep.py). No new task has been opened here. | Initial sweep, then selection of 2 models per prediction task |
| 13. Default models and importance methods for sequence classification and sequence labelling | The default model tests and the [importance method tests](tests/experiments/framework/F44.md) are separate framework experiments. | Future per-series and per-time-step searches |
| 14. Tasks and learners for the meta-learner with separate hybrids | Selection uses verified `c02` results and runtime. | Corresponding Paper 2 units |
| 15. Regularization settings for `c16` | The [ledger](tests/experiments/papers/paper2.py) waits for the settings for LightGBM, XGBoost, GP and DNN where applicable. | Each affected prediction task |
| 16. Augmentation in `c21` | [Paper 2 comparison](AUGMENTATION.md#paper-2-augmentation-comparison). The comparison now has independent settings. Prediction tasks, the single view, hybrid and feature selection settings remain open. | `c21` only |
| 17. Noise grid cuts | Review fold 0 on hERG Ki, Caco-2, QM9 HLG and LogD. | Selection after the representative results arrive |
| 19. Multiclass training weights | [Training weights](PAPERS_LEDGER_QUESTIONS.md#19-training-weights-for-multiclass-her2) affect two of five comparisons. | C19 on multiclass HER2 |
| 20. Feature selection limits | [The mRMR calculation](#c17-feature-selection) needs the maximum budget, candidate features and training samples. | C17 on 39 prediction tasks |
| 21. Identical feature values | Check earlier files for [the census](#paper-2-comparisons-on-21-december) before choosing which tasks to resume. | The census on up to 31 prediction tasks |

## Search instructions

- “each prediction task requires its own search + whole process”
- “one result per budget per model” · The main pruned search covers all 8 budgets on each outer fold.
- “Actual full search - for each model, take the top budget.” · Compare the same prediction task, model, fold and budget without pruning.
- “just figure out an industry standard way to solve this” · For exact ties the ledger uses increasing feature count and keeps all tied scores.
  [Scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/model_selection/_search.py#L790-L803) selects the first best rank using [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.argmin.html).
  The increasing order is a ledger convention.
- “The reduced search is implemented using the approved conditional expansion up to three.” · Verify each prediction task after its five pruned folds finish. Check the complete run after all 195 folds.
- “Default model testing stays out of the ledger” · The initial sweep on a new prediction task belongs in the ledger.
- “start fresh from the thesis results” · Earlier full searches need proof of unchanged settings and inputs before reuse.

## Queue and checks

### Adelaide's cluster instructions on 18 December

“Otherwise the default should be ARC”

“whatever can go on ARC goes to ARC, and if I happen to get a GPU resource it is allocated appropriately”

The current 39 vector prediction tasks all have CPU paths.
The DNN can use CUDA, but a saved search does not record the training device.
Keep search workers and retries on ARC CPUs.
The [pretraining worker](tests/experiments/papers/pretraining.py) trains the network on CPU.
The [worker](tests/experiments/papers/resources.py) recognizes 41 of 87 distinct views with a CUDA path for missing representations.
[RXNFP](https://github.com/rxn4chemistry/rxnfp/blob/master/rxnfp/transformer_fingerprints.py) and RXNMapper both use CUDA when available.
The ARC CPU and HTC GPU counts overlap. Recheck the available builds after each submission.
The server timing difference is unmeasured.
Use named jobs for the first builds.
If a GPU start is useful, reserve the selected HTC builds first and check the remaining ARC builds again.
A pending general worker has no assigned task.
A later named request can leave the general worker without work.
The pair classifier kernel needs host memory.
No held jobs have changed.
The [separate launcher](tests/slurm_scripts/submit_papers_workers.sh) now rejects requests for GPU jobs with a search or training unit.
The launcher checks the step and unit before asking Slurm for a start time.
All 67 local queue and launcher checks passed with simulated Slurm responses or dry runs.

QM9 HLG, dipole moment and polarizability share one folder for molecular views.
The [queue](tests/slurm_scripts/papers_views.py) reserves one builder while the folder has missing or linked views.
The queue checks existing view headers and original file records again before submission.
A damaged link, changed source order or incomplete private record leaves the affected build out of the available count.
An earlier static ESM-2 entropy view without independent order evidence also needs a check.
The queue reports the reason alongside the prediction task.
The [worker](tests/experiments/papers/resources.py) checks other reservations and claims under the ledger lock.
Each prediction task retains separate verification, searches and results.
The Mac preview listed 37 available first builds and 2 tasks waiting for shared views.
One simulated HTC reservation left 36 distinct builds available on ARC.
The server needs its own count.

After each build, `audit --verify` checks the required view files, build records, array headers and links for each active search.
The loader checks the actual sample order and view values before fitting.
The private LogD check on the Mac passed with 13 linked views.
The November folder uses a shared directory.
Use `audit --representations` and `audit --cache-history` for the original build records.

Generic workers need the view reservations from both clusters before claiming a build.
If one listing is missing, the worker can still take eligible searches.
The generic queue previously counted a damaged build in 5 checks where the named job check excluded the build.
Both requests now check the same view files.
A live claim reserves a build during the dependency checks, before the attempt starts.
The job ID and cluster must both match.
The first view submission and the generic worker share a separate lock in the new run.
Start estimates leave the lock free.
The submission checks the task list again under the lock before sending any jobs.
Workers can still take searches during a submission.
Workers restricted to builds wait up to 20 seconds for a submission.
An unanswered submission stops the batch after 30 seconds.
The same limit covers named view builds, general workers and smoke checks.
The queue requires one job ID for each submission.
An empty reply, multiple job IDs or a different cluster stops the batch and reports the number of confirmed jobs.
Check both queues before retrying an unconfirmed submission.
An incomplete queue listing also blocks another smoke request.
The final queue check and isolated submission share one lock across ARC and HTC for the same run.
The [view preview](tests/slurm_scripts/papers_views.py) prints a command ending in `--preview-id` and the preview ID.
Use the printed command after checking the selected builds.
The queue refuses the request if the tasks, views, wall or partition change.
An interactive GPU worker can take a first build with missing neural views.
An interrupted build stays on CPU, including shared QM9 views.

The [batch check](tests/experiments/papers/worker_queue.py) counts waiting ARC workers by run and by wall before estimating another submission.
General Papers jobs use `kpw_`, the run identifier and the wall in seconds.
The log names remain unchanged.
Waiting jobs have no assigned prediction task until allocation.
The check for named builds on either cluster reserves enough builds for waiting ARC workers without other eligible work.
Both submission commands check the same lock before requesting jobs.
A worker with no other work checks the queue again after a slow named submission.
The second check waits up to 40 seconds without holding the ledger lock.
The ledger keeps the existing priority order after checking successful timings for the requested task.
An earlier failure on another task previously changed the order of eligible folds.
The [job report](tests/experiments/papers/job_status.py) now separates time from unit start to timeout from time spent on earlier work in the allocation.
Elapsed time alone cannot predict the cost of resuming saved work.

The local checks passed 74 cases for workers and view requests and 43 cases with simulated Slurm replies.
The submission checks passed 108 worker tests, 41 named view tests and 43 queue tests in separate runs.
The shared working tree passed 113 tests.
The fresh local ledger had 37 available first builds.
Of those builds, 33 had a missing view capable of using a GPU.
One simulated HTC request followed by 36 simulated ARC requests covered all 37 builds without duplicates.
No jobs went to Slurm.
The [queue check and worker](tests/experiments/papers/job_status.py) both require a matching Slurm timeout before retrying a unit still marked running.
The worker checks the job, start time, heartbeat and attempt again under the ledger lock.
An out-of-memory job needs a log check before another request.
Use `ledger.py --run "$NEW_RUN" audit --jobs` to see the affected units and their logs.

### Short checks on an allocated node

Use [papers_first_checks.py](tests/slurm_scripts/papers_first_checks.py) to run the controls in sequence with a separate log for each check.
The command previews the initial search switches without opening any step.
Only `--record` saves the survey results and reaction check status for scheduling first builds.
No worker starts and no attempt is spent.
The command prints the folder containing the complete logs.
Numbering has a 60-second limit, reactions have a 600-second limit and the other checks have a 180-second limit.
An unsuccessful check leaves the other checks available.

After checking the interactive start time, use the command printed for ARC.
Inside the allocated session, use the new folder only.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh
export NEW_RUN="${NEW_RUN:-/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7}"
printf 'Papers run %s\n' "$NEW_RUN"
if test ! -e "${NEW_RUN:?}" && test ! -L "$NEW_RUN"; then
    python3 tests/experiments/papers/ledger.py init --run "$NEW_RUN" --no-pointer --shared-cache /data/stat-ecr/scat9264/.cache/kirby
fi
python3 -Bu tests/slurm_scripts/papers_first_checks.py --run "${NEW_RUN:?}" --record --moleculeace-dir /data/stat-ecr/scat9264/moleculeace_benchmark
```

Use the printed path in each subsequent shell.
ARC confirmed the MoleculeACE path on 21 December.
Without `--moleculeace-dir` the Paper 3 check tests only `grouped_flip`.
Use the individual commands below for any remaining checks.

The [ordered antibody check](tests/experiments/papers/check_antibody_views.py) and the [molecular check](tests/experiments/papers/check_molecular_views.py) identify older linked views needing private builds.
Use the [runbook](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md#choose-workers-for-the-first-view-builds) on an allocated CPU.
The check cannot release a search or approve an earlier result.
The worker checks the survey again before claiming a GPU build.
An updated survey can remove the need for the GPU.

The local humanness worker reached the 150-second limit during the IgT5 rebuild.
The source view stayed intact and no search ran.
The local order check confirmed 564 samples and identified 8 missing ordered copies for GPU-capable views in 7.45 seconds.
The earlier queue preview had identified 0 GPU builds for humanness.

The separate local check of 17 antibody prediction tasks found 21 such views across 4 tasks.
Koenig expression had 10 views, humanness had 8, AbCoV had 2 and Ginkgo HIC had 1.
The preview retained all 17 CPU builds and raised the number eligible for GPU work from 16 builds to 17 builds.
All 45 checked existing files retained their sizes and modification times.
The checks passed 225 local tests.
ARC needs a separate check of the server files.

The [dependency check](tests/experiments/papers/check_paper3_dependencies.py) uses the worker's noise package and matched pair code.
The noise check holds labels and training samples fixed while changing group membership.
The [antibody check](tests/experiments/papers/check_numbering.py) uses a heavy and light control before builds requiring IMGT numbering.
The controls leave the treatment of individual unnumberable sequences unchanged.
The [reaction check](tests/experiments/papers/check_reaction.py) tests RXNMapper, chython and RXNFP with 3 control reactions.
Named and generic workers check dependencies before starting an attempt.
The checks include linked CDR and structural views which may need a private rebuild.
The [generic worker](tests/experiments/papers/worker.py) releases the claim after a failed control and can take other work.
One worker cannot spend the next attempt on the same failure.
A later worker can retry the unit within the existing attempt limits.
The wall check uses the longest view build on the current worker, including failed builds, with the existing 20% allowance.
The worker keeps the last known deadline if a later Slurm query fails.
The [simulated allocations](tests/test_papers_generic_worker.py) covered both devices and a job with 1 second left.
All 76 local checks for named jobs, generic workers, numbering and reaction views passed.

From the login node, check the current interactive start time.

```bash
cd /data/stat-ecr/scat9264/KIRBy
python3 tests/slurm_scripts/queue_ledgers.py check --summary --interactive --cpus 8 --mem 32G --time 00:59:00
```

Use the printed session command when the start time works.
Inside the allocation, check the installation and the 30 target files.

```bash
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh
timeout 60s python3 -u tests/experiments/papers/check_numbering.py
timeout 180s python3 -u tests/experiments/papers/check_pretraining_encoders.py
python3 -Bu tests/slurm_scripts/papers_first_checks.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" --reaction-only --record
timeout 180s python3 -u tests/experiments/papers/check_paper3_dependencies.py --data-dir /data/stat-ecr/scat9264/moleculeace_benchmark
```

ARC read all 30 target files at `/data/stat-ecr/scat9264/moleculeace_benchmark` on 21 December.
The checks claim no units and write no scores.
The local dependency check read 48,714 activity measurements across 30 targets in the separate MoleculeACE benchmark.
The complete check took 47 seconds on the Mac.

### Isolated checks on 18 December

The ARC worker in `check_logd_b2026259` used 4,022 training molecules and 1,006 held-out molecules on fold 0.
The saved input record passed the check for 9 general views and RMSE.
The unpruned search left out `dimenetpp`, `graph_kernel` and `mordred`.
The full list covered 10, 25, 50, 100, 250, 500, 1,000 and 2,000 features.
The first `mhg_gnn` baseline gave 0.475 RMSE for DNN and 0.507 RMSE for SVM.
Both scores are debug output.
The 300-second check ended before a search result.
No production attempt was spent.
The current worker at `700d0e6d` verified the original order and all 13 linked LogD views locally in 74 seconds.

The [fast search check](tests/experiments/papers/audit.py) now requires every unpruned configuration.
The earlier check accepted an incomplete synthetic LogD search with scores at every budget.
The revised check accepted 336 general configurations, 36 kNN configurations and 336 similarity configurations on one synthetic LogD fold.
Removing one configuration from any search failed verification.
The fold 0 check covered 24,876 synthetic scores across all 39 prediction tasks.
No November score was approved.

The earlier [search records](tests/experiments/papers/search_inputs.py) omitted the order of the views and the distance used to find neighbours.
The worker now records both inputs before fitting.
Searches with exclusions must preserve the relative order of all shared views.
Older records missing either input cannot release a search or a pretraining fit.
The original ARC check folder remains unchanged.
The local checks passed 94 tests of search inputs and best budgets, then 194 tests of search and pretraining.

A fresh local LogD worker verified 13 linked views in 76 seconds.
The fast search reached baseline fitting before the 160-second check ended.
The fold 0 record contained 10 general views, 8 general budgets and 6 kNN budgets.
The loader returned 3 additional augmentation views.
The worker recorded Manhattan distance for the check.
No fold score was available.

The [loader](tests/experiments/noise/noise_helpers.py) previously loaded the molecules and assigned scaffolds separately for the general and augmentation views.
The Papers worker now loads both lists together for registered vector tasks with separate general and augmentation views.
The [synthetic checks](tests/test_papers_joint_views.py) compared the two loaders on 39 standard lists and 11 lists with exclusions.
The local LogD load took 123.3 seconds with separate requests and 56.6 seconds with one request.
All 13 view matrices matched in values and order.
The SMILES, labels, groups and fold 0 split also matched.
A fresh worker verified the 13 linked views in 73 seconds and loaded LogD in 59.8 seconds for the fast search.
The fold 0 input files were identical before and after the change.
The time saved on ARC is unmeasured.

The local pruned search, fast search and both searches with exclusions produced identical `mhg_gnn` scores on all 5 inner folds.
Both models used 1,024 features.
DNN averaged 0.4846 RMSE and SVM averaged 0.5133 RMSE.
The earlier ARC check reported 0.475 RMSE and 0.507 RMSE respectively.
All scores are debug output.
The cause of the difference remains unverified pending the saved ARC sample, group, label and view hashes.
The earlier input record contained the inner fold count.
Moving 2 groups between inner folds in a synthetic search left the earlier record unchanged.
The [search worker](tests/experiments/papers/search_inputs.py) now saves one hash covering the training and validation indices in order across all inner folds.
The same outer fold needs matching inner splits in the pruned, fast, unpruned and pretraining searches.
This check uses the existing group splits for regression and stratified group splits for classification when enough groups remain.
Earlier searches without the new record cannot supply scores for a fresh run.
An interrupted baseline fit can leave scores before the first search database write.
If the input record is missing, saved baselines, folds or fold scores now hold the affected search before another attempt.
The [checks](tests/test_papers_input_binding.py) passed 175 search and pretraining cases, 151 ledger and audit cases and 117 cases with the other local changes present.
The local LogD pruned search recorded all 8 feature budgets, DNN and SVM.
The fold 0 inner split hash was `620cce3dffa6d1890d84a3468bf136bc46126ef6ef43ac21f7991807ad5e530d`.
The 160-second check ended during baseline fitting.
No hybrid score was available.

The local check with all searches open held the search with exclusions behind the standard searches.
An isolated run with only the search with exclusions open verified 13 views in 68 seconds.
The search loaded 9 general views and 3 augmentation views in 56.7 seconds.
The 160-second limit ended the check during baseline fitting.

The [pruned search](src/kirby/find_best_hybrid.py) records each set of configurations selected for all inner folds before reading saved scores.
The [audit](tests/experiments/papers/audit.py) checks every selected configuration, blueprint, metric and inner score against the corresponding record.
The [budget report](tests/experiments/papers/pruned_winners.py) requires the same verified files when loading the winners or starting a comparison.
An earlier report without the pruning records cannot release a comparison. A resume can reuse the matching scores and regenerate the records.
The [local checks](tests/test_papers_pruned_coverage.py) exercised the real database writer and resume for general, kNN and similarity searches with synthetic fits.
The reduced search check covered 195 synthetic folds across 39 prediction tasks without changing the input files.
ARC verification still waits for all 195 standard pruned folds in the new run.

The first QM9 check lost a completed `top_torsion` view when the 160-second limit interrupted `pharmacophore3d`.
The [worker](tests/experiments/_shared.py) now saves each completed molecular or nucleotide view before beginning the next view.
The repeat check reached the same limit during `pharmacophore3d`.
All 3 QM9 tasks found 11 of 14 views, including 2,048 finite `top_torsion` features per molecule across 4,995 molecules.
The remaining views were `pharmacophore3d`, `usrcat` and `coulomb_matrix`.
The [private build record](tests/experiments/papers/representation_cache.py) binds each view to the original sample order, additional inputs and feature values.
The worker verified the saved matrix after the same 160-second interruption with the new record.
An earlier private view without a build record requires verification before reuse.
Partially cached Papers builds now return the same view order as subsequent loads.
The [antibody check](tests/experiments/papers/representation_cache.py) compares independent ordered survey files even when the linked view is newer than the folder record.
A synthetic reversal of 2 samples in a structural view passed the earlier check.
The new check required a private rebuild and preserved both source files.
All 211 local view and worker checks passed.
Each of 5 simulated cache problems left the affected unit at 0 attempts and the other prediction task available.

The [reaction loaders](src/kirby/datasets/reaction_yields.py) read existing source files in place and save missing files under the new run.
Both loaders reproduced the reaction order, components, groups and yields from `432f9f72`.
The Buchwald–Hartwig workbook has 3,955 reactions and 22 additives.
The Doyle file has 4,599 records, including 287 without aryl halide SMILES.
The loader returned 4,312 reactions across 23 named additives and a separate group of 180 reactions without an additive name.
Each reaction appeared in the test set once across 5 folds per prediction task.
Training and test groups were disjoint on all 10 folds.
The indicator views matched all 45 stored features on Buchwald–Hartwig and all 78 on Doyle plates.

The earlier [CGR Morgan builder](src/kirby/representations/reaction.py) could use unmapped reactions after an RXNMapper failure.
All 3 unmapped control reactions produced nonempty fingerprints.
The fingerprints differed from the mapped fingerprints by 15, 15 and 24 bits.
The Papers worker requires a shared atom mapping and a nonempty fingerprint for each reaction.
The new run builds CGR Morgan privately on both prediction tasks.
The original arrays remain unchanged.
The local checks reproduced all 3 mapped fingerprints and returned 256 finite RXNFP features per control reaction in 4.5 seconds together.
RXNFP version 0.1.0 ran from an isolated directory on the external drive. The server installation remains unverified.
All 319 local checks passed. Without RXNFP both named builds stopped before claiming a unit or spending an attempt.

The local graph kernel check reproduced all 276 stored features for hERG Ki and 317 for Caco-2.
Training-only lists differed from the stored lists on all 10 outer folds.
Each of the 50 inner training lists also differed from the corresponding outer training list.
The difference ranged from 10 to 68 features on hERG Ki and 24 to 73 features on Caco-2.
No model was fitted for this check.

The local Caco-2 worker rebuilt 200 PDV features in 72.5 seconds.
The 170-second check ended during the private `mhg_gnn` rebuild.
The earlier array lacked independent evidence of the original molecule order.
The local FLAb expression check on Koenig loaded 4,275 samples.
The check saved the mutation features and their inputs before the 170-second limit during `esm2_llr`.

The [3Di predictions](src/kirby/representations/protein.py) and [structure predictions](src/kirby/representations/structural.py) now have separate records of the predictor, ordered sequences and saved bytes.
Swapping predictions for sequences of equal length or truncating a structure failed the local checks.
Earlier intermediate files stay in place. A missing view uses the verified predictions or computes new predictions in the private run.

The earlier DNABERT-2 loader could substitute standard BERT after a loading error.
The Papers [loader](src/kirby/representations/sequence.py) verifies the native encoder and the pretrained weights.
The [cache](tests/experiments/papers/representation_cache.py) requires the verification record for `nt_H3K4me3` and `nt_H3K9ac`.
The local CPU check reproduced 768 features per sequence for repeated inputs across 16 synthetic sequences.
Both ANARCI controls returned all 3 CDRs locally.

The [MoleculeACE build](tests/experiments/papers/check_moleculeace_files.py) verifies ordered SMILES, activities, scaffold groups, 9 fingerprints, descriptors and the Tanimoto matrix.
The build records the source and output checksums separately for each target.
The subsequent worker and audit check the records again.
The 163-second local check verified CHEMBL1862 Ki, CHEMBL1871 Ki, CHEMBL2034 Ki and CHEMBL2047 EC50.
The remaining 26 targets have no completed build from this check.
The check produced no classifier scores.
The upstream comparison checks the source CSV before accepting a saved target.
The agreement comparison and the classifier using individual molecules also check the corresponding representation file.
When a target changes, the agreement comparison keeps verified scores for the other targets.
The classifier audit requires RF, LightGBM and SVM on every requested view.
Both baseline definitions, `n01` and `moleculeace`, use the single held-out rule `same_as_training`.
The 73 local checks used synthetic scores.

### ARC report on 18 December

For 8 CPUs, 64 GB and a 59-minute wall, ARC short estimated 18 December at 05:51:09.
HTC short estimated 20 December at 19:02:58.
The estimate applies to a new job.
No change to the pending Caco-2 job or the queue order.

| Cluster | Account | Running jobs | Waiting jobs | Held jobs |
|---|---|---:|---:|---:|
| ARC | stat-cadd | 0 | 0 | 85 |
| ARC | stat-ecr | 3 | 0 | 0 |
| HTC | stat-ecr | 3 | 121 | 0 |

The classifier folder was created on 16 December at 13:04:37 UTC.
The [documented request](PAPER3_IMPLEMENTATION/10_check_these_against_the_code.md#L174) matches ARC job `14231906` on short with 16 CPUs and 64 GB.
The shell ran from 12:42:39 to 15:20:16 UTC.
The second matching shell, job `14234994`, started at 16:21:38 UTC.
Slurm records both shell steps as cancelled by user ID 7519 before the wall.
The respective maximum resident memory readings were 2,036,472 KiB and 434,280 KiB.
Neither shell has a confirmed command.
The [coefficient comparison](PAPER3_IMPLEMENTATION/11_cliff_coefficient_results.md) used jobs `14238261` and `14238262`.
Slurm reported exit code 1 after 1 hour 30 minutes for the first job.
Only the second job reached the wall.

The [history check](tests/experiments/papers/cache_history.py) uses the view names recorded by the original worker.
Missing or incomplete lists leave the corresponding file dates unchecked.
The command finished 39 synthetic prediction tasks in 0.25 seconds without the model packages.
The separate representation check uses the current required views.
On ARC the history check returned exit code 0 for all 39 tasks.
All 29 tasks with an original sample record had at least one array older than the record.
The 3 QM9 tasks share a single folder for 4,995 molecules.
The hERG IC50 job found 7 earlier views and requested another 3 views.
The November logs identify no worker revision under the format used by `b2026259`.
The [November worker](tests/experiments/orchestrate/ledger.py) saved the cluster, job ID, host and process ID together.
The revised check also inspects named combined worker logs under `logs/ledger_workers`.
The check requires matching job, cluster, run folder and host when recorded.
No score or view is approved for reuse by a worker revision.

The ARC report at `3767fdef` matched worker revisions for 188 of 226 completed searches.
The missing logs cover 38 searches and 37 view builds.

| Step | `2076bce3` | `4d2ac2a2` | `f2e85ef0` | `ec6bf772` | Missing log |
|---|---:|---:|---:|---:|---:|
| Views | 0 units | 1 unit | 0 units | 1 unit | 37 units |
| Pruned | 35 units | 6 units | 29 units | 0 units | 15 units |
| Fast | 31 units | 5 units | 31 units | 0 units | 8 units |
| Earlier full | 17 units | 6 units | 28 units | 0 units | 15 units |

ARC accepted LogD on short after estimating a start of 07:24:28 on 18 December.
The check had finished by Adelaide's report at 02:16 UTC.
For 8 CPUs, 32 GB and a 59-minute wall, ARC interactive estimated 18 December at 02:09:16.
HTC interactive estimated 22 December at 23:29:18.
Adelaide wrote “remember for small checks interactive sessions may be useful and more efficient”.
Compare interactive and batch starts before further short checks.

On the Mac, `grouped_flip` preserved each sample's noisy label across 5 folds on 400 synthetic samples.
The actual `mmpdb` 2.1 command reproduced 15,679 pairs across 632 of 794 molecules on CHEMBL1862 Ki.
These checks took 55 seconds together.

In the isolated local LogD check, all 13 views matched the separate cache for 5,028 molecules in order.
The view check took 77 seconds including setup.
The pretraining search on fold 0 used 9 general views, 4,022 training molecules and 1,006 held-out molecules.
Only Mordred appeared among the 3 exclusions.
DNN and SVM finished the first single-view comparison before the 180-second local limit.
The worker wrote the search input record.
The search produced no completed hybrid result.
Slurm no longer retained the job description of standalone HTC job `9699619`.

In a separate local hERG Ki check, the worker verified 14 linked views and built PDV privately.
The 15 views covered 1,412 molecules and 769 scaffolds.
The view check took 59 seconds.
The pruned worker fitted DNN and SVM on all 10 general views.
The worker reached importance scoring within the 180-second check.
No completed pruned fold was produced.

The [claim check](tests/experiments/orchestrate/ledger.py) at `7f996d63` protects units claimed during or after a Slurm query.
The earlier 20-second queue listing could miss a worker which had just started.
The isolated local copy passed 97 checks across classifier recovery, saved results, concurrent claims and the Papers worker.

### Checks after `bc93549b`

The [Paper 2 checks](tests/experiments/papers/paper2.py) require the requested views and methods for `c04` and the comparisons on every fold for `c11`.
The meta-learner with separate hybrids waits for verified `c02` scores on the same prediction task.
The [candidate check](tests/experiments/papers/meta_learner_own_hybrids.py) covers all 9 candidate models.
The read-only [reduced search check](tests/experiments/papers/verify_reduced.py) checks the worker command before any task is selected.
An actual fit requires Adelaide's selection.
The [GP implementation](src/kirby/find_best_hybrid.py) excludes training sets above 1,000 samples.
The [SVM implementation](src/kirby/find_best_hybrid.py) excludes training sets above 10,000 samples.
The [ledger](tests/experiments/papers/paper2.py) checks the actual training count per `c02` fold before a claim.
An unavailable candidate holds the affected fold with 0 new attempts.
The prediction tasks for the comparison remain open.

### Paper 2 fold and model checks on 18 December

The `c01` worker uses the hERG Ki view names with the IC50 labels.
The ledger now checks those names without relying on a worker-only registration.
The separate ledger check accepted a synthetic IC50 report and rejected the Ki report.
The `c18` test now expects the 30 October comparison in the [outline](PAPER_2_OUTLINE.md).
The 7 October format predates the comparison across 1, 2, 3, 5 and all views.
All 167 selected checks passed locally.

The [fold list](tests/experiments/_shared.py) keeps the original 5-fold split.
The [ledger](tests/experiments/papers/paper2.py) previously required all 5 folds for `c06`, `c23` and `c33` on every prediction task.
These 3 comparisons use folds 0–2 on 27 prediction tasks and all 5 folds on 12 prediction tasks.
The main pruned searches still use all 5 folds.

The [capacity comparison](tests/experiments/papers/capacity_results.py) checks the settings, budgets, selected scores and correlations against each fold.
An undefined score requires evidence of an attempted search at the budget.
Correcting an earlier fold now preserves later verified folds in the checkpoint.
LightGBM has no capacity settings in `c06`.
The current model list for `nt_promoter_tata` leaves no eligible family after the SVM exclusion.
The second model decision still holds the prediction task.

The [evaluator comparison](tests/experiments/papers/evaluator_results.py) checks the requested evaluators and actual winners on each fold.
The [budget comparison](tests/experiments/papers/budget_results.py) checks the inner scores, held-out scores, tied budgets and random features of the same width.
The [hERG IC50 checks](tests/experiments/papers/fit_coverage.py) require SVM and DNN scores on the requested folds.
The maximum training size is 9,607 measurements across all 5 folds.
The SVM limit remains 10,000 training measurements.

The [augmentation experiment](tests/experiments/complexity/c21_single_rep_augmentation.py) used to skip the augmented hybrid whenever the general search excluded augmentation.
The [comparison settings](tests/experiments/papers/augmentation.py) now require one named view and either a fixed hybrid or the winner on each outer training fold.
The [result check](tests/experiments/papers/paper2.py) requires both comparisons and both decoy counts.
The [synthetic checks](tests/test_papers_c21_ledger.py) cover the two choices and changed source scores. ARC time and held-out scores remain unmeasured.

The [noise review](tests/experiments/papers/ledger.py) requires 124 verified fold 0 units across 4 representative prediction tasks.
The earlier worker accepted a score file missing a complete line.
The [worker](tests/experiments/papers/worker.py) now checks the saved scores for fold 0 and folds 1 to 4 before taking the ledger lock.
The checks cover task, metric, condition, level, repetition, model, score count and duplicate fits.
Equal scores from different fits remain separate.
Each prediction task needs matching labels, groups and split counts across the standard conditions.
The ledger records the verified summaries, scores, reduced search records and companion files.
Missing or changed files hold later folds.
Older units without these records need verification.

A synthetic check stayed closed through 123 units and opened at 124 units.
The check covered 31 units each on hERG Ki, Caco-2, QM9 HLG and LogD.
The latest review read 18,708 synthetic scores and produced 1,004 comparisons.
The ledger tracked 528 files.
Removing each of 28 LogD files in turn stopped later folds.
The two latest runs averaged 67 milliseconds and 79 milliseconds per check.
No server scores entered the check.

The [fit check](tests/experiments/noise/saved_fits.py) matches standard n43 and n44 scores with completed fits for each requested fold, level and repetition.
Missing scores trigger a retry of the affected fit.
The n43 score file also records the method details needed after an interruption before the next checkpoint.
Older scores without those details need a complete checkpoint to recover the method details.
The Papers noise searches stop on a failed configuration.
The [model check](tests/experiments/noise/noise_helpers.py) uses the largest requested training fold for a model shared across folds.
The local hERG IC50 data contain 12,008 measurements on 9,802 molecules from 5,132 scaffolds.
Folds 0 to 2 use 9,606 training measurements each.
Folds 3 and 4 use 9,607 training measurements each.
No held-out molecule or scaffold also appeared in training on any fold.
All 5 folds fit within the SVM limit of 10,000 training examples.
The main search uses 7,841 or 7,842 training molecule means per fold.
The classifier sweep uses different training sets.

The [similarity comparisons and cliff checks](tests/experiments/papers/model_limits.py) also use each requested training count for hERG IC50.
The per-fold cliff definitions build each pair matrix on at most 9,607 training measurements.
The existing limit is 12,000 training measurements.
The separate comparison of errors on held-out molecules can use all 12,008 measurements to calculate similarities.
One such matrix needs 577 MB at 32 bits per value.
Peak memory and elapsed hours on ARC remain unmeasured.
The [similarity summary](tests/experiments/papers/paper3_results.py) checks the 3 source comparisons against the fold selections, training data and expected search IDs.
Changing a source file invalidates the summary.
The [meta-learner summary](tests/experiments/papers/meta_learner_summary.py) ignores macOS metadata in earlier standalone results.
The isolated copy passed 193 checks with 2 exclusions and 9 separate reduced search checks.
The shared checkout passed 132 overlapping checks.
Both runs produced 9 Gaussian process warnings in the same synthetic regression test.

The [detector check](tests/experiments/noise/detector_grades.py) requires a grade or a documented unavailable input per model, fold, level and repetition.
Some conditions have no oracle fits.
A failed grade stays incomplete.
The [source check](tests/experiments/noise/structure_scores.py) matches each available configuration against the simulated source conditions.
The [measurement check](tests/experiments/noise/measurement_scores.py) compares individual scores with the saved fits for n27, n37 and c10.
The companion files need the same original labels, groups and split count as the main experiment.
The synthetic LogD checks used the actual n46 and n47 writers with simulated fits.
Interruptions before publication and later losses of complete scores both recovered without duplicates.

The [feature importance check](tests/experiments/noise/importance_results.py) matches n16 against the clean inputs in n47 for each model and fold.
The [noise grid](PAPER_3_NOISE_EXPERIMENTS.md) uses the best single view and up to 2 distinct hybrids per model.
The previous n16 worker also used the second single view.
Censoring has 1 repetition.
The other injected conditions have 3 repetitions each.
Each repetition needs the recorded vectors and the matching file contents.
An interruption before saving the n47 summary leaves the completed n16 comparisons available for recovery.
The synthetic checks verified recovery from the saved vectors and detected a changed file.
The isolated copy passed 394 checks with 2 tests excluded.
The shared checkout passed 278 noise checks.

The [variant cleanups](PAPER_3_NOISE_EXPERIMENTS.md) have a separate prerequisite.
Every standard cleanup on the 4 representative tasks must pass on fold 0 with the current reduced search.
The chosen condition also needs the matching standard cleanup on the requested task.
Folds 1 to 4 stay at the back of the queue after verification.
The [16 December decision](PAPER3_IMPLEMENTATION/02_her_decisions.md#L151) specifies a reminder when the representative results arrive.
Later folds can start before Adelaide finishes the review if earlier work runs out.
The [worker](tests/experiments/noise/noise_identity.py) checks the fold list and hybrid roles on saved summaries and unfinished scores.
The [similarity calculations](tests/experiments/similarity/similarity_helpers.py) use Spearman correlations with average ranks for ties.
The baseline preserves the 200 shuffles and the saved spread.
The [variant cleanup](tests/experiments/noise/n44_detect_and_clean.py) records each cliff definition, molecule count and refusal reason before the first fit using the definition.
Missing records from earlier attempts hold verification.

The [comparison](tests/experiments/cliffs/hybrid_metric_scores.py) keeps completed measurements during a repeated cleanup recovery calculation.
Separate conditions and repetitions keep separate scores.
The [ledger](tests/experiments/papers/paper3_results.py) checks the 5 required hybrids by name on each task and fold.
An identical successful retry preserves the earlier refusal separately.
Earlier refusal files without the original settings still need checking before accepting a result.

The isolated copy passed 403 checks, including the read-only check on 195 synthetic pruned folds.
The shared checkout passed 412 checks with the other search changes present.
The 2 sets of checks overlap.
The synthetic GP fits produced 9 convergence warnings.
The checks leave the experimental settings unchanged.
The read-only check on ARC still needs all 195 standard pruned folds.
The ARC LogD view check passed at `b2026259`.
No completed search on ARC has verified the later changes.
The pending Caco-2 job belongs to the separate search check.

### ARC report on 17 December

The November [extension preview](tests/slurm_scripts/runbook/PAPERS.md#check-the-november-run) preserved 226 completed records and 41 claims.
Slurm confirmed 34 pruned search timeouts and 7 full search timeouts.
No affected unit had exhausted all 4 attempts.
The November run still records all 41 claims as running.
The live extension has not run.
The [worker](tests/experiments/orchestrate/ledger.py) checks job liveness before retrying a lost unit.
Releasing the prediction task claim leaves the unit status and attempt count unchanged.
The submission preview counts a timed-out unit only after Slurm confirms the allocation and the ledger checks the remaining attempts and prerequisites.
The earlier 7 full searches remain closed to new work.

The [historical full search audit](tests/experiments/papers/full_search_audit.py) found 0 of 66 completed full searches matching the grid and logs.
For hERG Ki, the original distance search evaluated SVM, DNN and kNN.
The current distance search uses kNN alone.
Each original fold included 5,040 extra distance configurations alongside the 360 expected configurations.
The general and similarity searches each matched 3,360 of 3,360 configurations per fold.
The earlier files lacked `input_kind` and the original feature hashes needed for verification.
No original files were changed.

| Cluster | Pruned search timeouts | Full search timeouts | Running jobs across all work | Waiting jobs | Held jobs |
|---|---:|---:|---:|---:|---:|
| ARC | 24 | 5 | 3 | 0 | 85 |
| HTC | 10 | 2 | 7 | 121 | 0 |

The first representation audit passed 29 of 39 prediction tasks.
The hERG IC50 check covered only 10 general views.
The updated check also requires 5 augmentation views from the hERG Ki list, built on the IC50 samples.
The other 10 tasks lack the sample order from the original build.

| Source | Prediction tasks needing a separate build |
|---|---|
| FLAb | Expression and binding for Adams and Koenig |
| Trastuzumab–HER2 | Multiclass |
| Nucleotide Transformer | H3K27me3, H3K4me3, H3K9ac and H3K9me3 |
| Genomic Benchmarks | Human enhancers Cohn |

The 4 November representation folders all link to `/data/stat-ecr/scat9264/.cache/kirby/rep_cache`.
No earlier inputs or scores have been moved by these checks.
The full search database folder exists.
The two checked `result_db` directories contained no `_stale_input_kind*` subfolder.
The archive location remains unknown.
The `stat-ecr` share reported 658 GB available.
The home folder reported 19,011 MB used against a 15,360 MB soft quota and a 20,480 MB limit.

The 4-hour HTC interactive estimate was 23 December at 00:20:22.
The earliest HTC batch estimate was 19 December at 19:22:08 for a 59-minute short job.
The 12-hour short job was 2 seconds later.
ARC rejected the HTC node name.
The separate node queries found `htc-g011` on HTC only.
Every new submission needs current estimates.

The November Caco-2 pruned search took 12.4 hours on fold 0, 13.0 hours on fold 1 and 12.0 hours on fold 2.
The 12-hour HTC short partition cannot cover the longest measured fold.
The [wall check](tests/experiments/papers/ledger.py) requires more than 15.6 hours for the next fold using the displayed 13.0 hours and the existing 20% allowance.
Job `14243347` was an ARC interactive shell with 8 CPUs and 64 GB.
The [step report](tests/experiments/papers/ledger.py) now accepts `show caco2 --step search_pruned` without a pipe.

### Changes since the November ledger

The first ledger commit was `c94f0adb`.
The [cache history report](tests/experiments/papers/cache_history.py) checks each worker's logged revision separately.
Worker revisions and cached view creation dates can differ.

| Change in Git | Implication for the new run |
|---|---|
| `2bc27720` changed the folds for both Adams prediction tasks. | Compare fold indices before considering saved scores. |
| `f4d2c829`, `dd290033` and `06e65da8` changed the QM9 sample count twice after the first reduction. | Check the full ordered list of 4,995 distinct molecules across all 3 prediction tasks. |
| `9c53a6a7` remapped matched pairs after removing duplicate molecules. | Check the pair list separately from molecular view values. |
| `29bff7b7` introduced the 5,000-sequence selection after loading the nucleotide views. | Verify the original complete sequence order before selecting samples. Recheck all 6 prediction tasks. |
| `a8e60b32` restricted the distance search to kNN. `9207cef4` introduced input kind. | Earlier search scores need separate evidence of the full grid and inputs. |
| `42e97499`, `7cea5aad` and `2e11abd9` changed cliff definitions, shuffled controls and the second hybrid in noise experiments. | Start with empty noise scores and computations. |
| `2bce829a`, `ab60be32` and `ee0f5c75` changed fold 0, damaged-label searches and reduced search verification. | Earlier noise files cannot release the remaining folds. |

The [September audit](tests/tools/pdv_cache_audit.py) found standardized descriptors in both molecular caches.
The September finding alone cannot establish the contents of the November files.
The current list includes `pdv` on 9 prediction tasks.
Both reaction tasks use `onehot_components`, which depends on the component names.
Reaction SMILES alone cannot verify the component names.

### Caco-2 view checks on the Mac

The local worker loaded 15 views for 2,158 molecules.
The local `pdv` matrices in both caches matched each other exactly.
The current raw calculation differed on all 2,158 molecules.
All 165 varying descriptors in the earlier copy had means within 0.000001 standardized units of zero.
Their standard deviations were within 0.000001 standardized units of one.
The independent build took 46.1 seconds on the Mac.
The two GROVER copies differed by at most 0.00000143 per feature.
The local worker rebuilt the raw descriptors and started rebuilding GROVER.
The next attempt reused the new descriptors.
GROVER alone exceeded the 180-second limit on the Mac.
Both original copies remain unchanged.
The pending HTC check uses an earlier version of the worker.
The current rebuild still needs a server check.
The earlier local copy lacks independent files for `mhg_gnn`, `smited` and `molformer`.
The other 10 linked views matched the files indexed by the ordered SMILES.
No server score follows from the local checks.

The [representation step](tests/precompute_reps.py) checks the actual sample order even when every view is already cached.
New runs build raw `pdv` and `onehot_components` under the new run folder.
When files in the two molecular caches disagree, the [worker](tests/experiments/papers/representation_cache.py) requests the current calculation for the whole prediction task.
Only the new run's link can be replaced.
The original files stay in both caches.
The search waits if a required view cannot be built.

### Current plan

The [November summary](PAPERS_LEDGER_PLAN_2026-12-16.md#ledger-update-17-december-2026) covers 39 vector prediction tasks.
Paper 3 shares 30 prediction tasks with Paper 2.
MoleculeACE has a separate benchmark.
Slurm reported timeouts for all 41 jobs still marked running.
The November ledger records 226 completed search units.
The 85 pruned and 75 fast search records still need verification.

The new plan has 80 model and prediction task combinations across 39 prediction tasks.
The main search records 3,200 best scores across 8 budgets and 5 outer folds.
The plan has 400 [unpruned comparisons](tests/slurm_scripts/runbook/PAPERS.md#verify-the-best-budget-per-model).
The separate search chat's local changes add 400 reduced comparisons across all 8 budgets.
The second model decision for `nt_promoter_tata` holds 10 comparisons in each step.
These counts describe planned work.
The time saved across all budgets remains unmeasured.

The ledger changes alone cover 3,821 units after adding the recovery comparison on 21 December.
The isolated local plan on 17 December includes the separate search chat's changes and contains 4,220 units.
The 17 December copy had every unit pending.
The audit found 39 eligible representation builds and 4,181 units on hold.
The audit left the settings, ledger, progress and events unchanged.
The initial model sweep has no finalized prediction tasks yet.

| Step | Planned units |
|---|---:|
| Representation builds | 39 |
| Main pruned search | 195 |
| Fast search | 195 |
| Unpruned comparison at the best budget | 400 |
| Reduced comparison across all 8 budgets | 400 |
| Pretraining search with exclusions | 55 |
| Paper 2 experiments | 877 |
| Pretraining | 220 |
| Paper 3 experiments including noise fold 0 and the new recovery comparison | 1,040 |
| Noise folds 1 to 4 | 800 |

### Paper 3 before opening the gate

The [extension preview](tests/experiments/papers/preview_extend.py) checks Paper 3 settings even with the gate closed.
The separate [Papers settings](tests/slurm_scripts/runbook/PAPERS.md#settings-and-holds) describe the fields.
All 30 Paper 3 prediction tasks have registered models.
The 24 regression tasks and 6 classification tasks need 150 main pruned folds.
Paper 3 requires no sequence task, pretraining result or Paper 2 model selection.
The approved main search is `pruned`.
The November setting `experiments_search` remains unset after extension.

The local plan has 117 direct holds for settings and 1 hold for the source comparison scores.
Each unit contributes only the first hold to the preview.

| Work | Units | Required settings |
|---|---:|---|
| `s05` | 30 | `s05_selection` and `s05_options` for equal weighting |
| `s10` | 30 | `importance_exponent` and `weight_convention` |
| Cliff experiments | 56 | Selection in `cliff_experiments` across 14 prediction tasks. Selected units also need their corresponding [cliff settings](tests/experiments/cliffs/required.py). |
| Hybrid metric comparison | 1 | `metric_folds`, `metric_repetitions` and the coefficients |
| Hybrid cleanup recovery | 1 | Original comparison scores, standard n44 results, detector, cleanup and `recovery_inner_folds` |

The 30 `s09` summaries also wait for `s02`, `s05`, `s08` and `s10`.
The noise grid has 800 standard fold 0 units.
The [review](tests/experiments/papers/review_fold0.py) needs 124 verified units on the 4 representative prediction tasks.
The [16 December decision](OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md) replaced the earlier percentage.

### Checks by step

| Check | Status |
|---|---|
| Main search | The worker records labels, groups, fold indices, views and search settings. Missing evidence holds dependent work. |
| Unpruned comparison | A synthetic worker run verified the selected model, fold, budget and saved results. Server testing remains open. |
| Reduced comparison | Each model and outer fold needs all 5 verified standard pruned folds on the prediction task. The comparison uses all 8 budgets. |
| Additional searches | The reduced settings come from the same prediction task. Verification on ARC waits for 195 completed standard pruned folds. |
| Legacy full search across all budgets | Keep results and attempts available for inspection. No further claims under the new instruction. |
| Fast tier | Separate comparison in the [Paper 2 outline](PAPER_2_OUTLINE.md). |
| Standard search with 3 representations excluded | Separate pretraining requirement on 11 prediction tasks. The 55 units stay at the back of the queue. |
| Pretraining | Closed. Verify both molecule lists, activity labels, the 11 exclusions and the server test. |
| Paper 3 | Verify the cliff results, the inclusive gap, mmpdb, grouped_flip, the noise grid and the fold 0 review on ARC. |
| Later noise folds | Folds 1 to 4 stay at the back of the queue. Queue order alone allows later folds to start when no earlier work can run. |
| Submission | Adelaide runs the server commands. Check measured starts and wall times before each submission. No priorities changed here. |

## Worker checks on 17 December

The [isolated worker checks](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md#search-checks-from-the-november-run) accept the earlier settings.
The local source ledger, settings and current run stayed unchanged.
The following Caco-2 checks used normal settings.
No completed search score came from the local checks.

| Local worker check | Outcome |
|---|---|
| Representations | All 15 representations were present. |
| Pruned search on fold 0 | The worker reached the 120 second limit after 8 single-view fits. The comparison still needs a completed search. |
| Pruned and fast searches on fold 1 | Both reached the 120 second limit during single-view fitting. All 10 general views, samples, labels and groups matched. |
| Search with exclusions on fold 2 | The search reached the 120 second limit during single-view fitting. Of the 3 exclusions, only `graph_kernel` appeared in the 10 general views. The search used 9 views. |
| DNN comparison on fold 0 | The worker waited for the pruned result and used 0 attempts. A real comparison still needs a completed pruned fold. |

The [model capacity check](tests/test_papers_reduced_nested.py) verifies the family evaluator and a separate cache for each fold.
The [worker checks on ARC](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md#check-the-ledger-and-worker-before-submission) remain open.

### Local tests

| Coverage | Passed checks |
|---|---:|
| Experiments, pretraining, cached views and pruning | 470 |
| Ledger, inputs, comparisons, reports and fold 0 review | 383 |
| Queues, workers and historical searches | 126 |
| Molecule files, representation exclusions, feature choices, hidden features and noise folds | 89 |
| Total | 1,068 |

The separate local copy used commit `6e296231` with the ledger changes and excluded the other chat's uncommitted reduced comparison.
The separate copy passed 540 checks across queues, workers, searches, extension, representations and pretraining.
The shared checkout total excludes repeat runs in the separate copy.
The later cache, search and cliff checks passed all 87 tests in the separate copy.
The shared checkout passed 166 checks and held one synthetic LogD comparison.
The synthetic test had left the unpruned comparisons unfinished.
All 28 related tests passed after completing the comparisons in the test.
The separate chat's section ordering remains outside the ledger commit.
The ledger rewrite test and both known Mac LightGBM crash tests were excluded.
The synthetic Gaussian process test produced 9 convergence warnings.
Jupyter produced 1 warning about its path names.
One standalone network test omitted scaffold groups and produced 1 warning.
The [worker tests](tests/test_pretraining_worker_flow.py) placed each repeated scaffold on one side of the early stopping split in all 32 synthetic task fits.
The isolated plan passed verification with 0 completed results.
The representation audit reported 34 prediction tasks missing at least one verified view on the Mac.
Both checks preserved the ledger, progress document, events and settings.

### Checks before another attempt

- An unreadable `decided_grid.json` stops the extension before any settings or units change.
- A missing model list for a prediction task cannot retire all saved comparisons for the prediction task.
- In the synthetic worker checks, an invalid LogD model list used 0 attempts and left the Caco-2 model list unchanged.
- A failed configuration stops the search before a pruning vote can use an incomplete comparison.
- A missing input record or a changed score database holds the comparison before the worker claims the unit.
- The worker compares labels, groups and shared views across the prediction task's searches before fitting.
- The pruned, fast and representation exclusion searches must agree on the training and held-out samples for the same outer fold.
- The pretraining worker checks the held-out samples and views against the search with exclusions.
- Pretraining results and checkpoints carry the hash of the original search inputs. A changed view blocks reuse even when the winning score stays the same.
- The checks reject identical molecule lists, missing source names, inconsistent build records and lists without an early stopping holdout.
- A damaged noise score file stops the review with the path and byte offset.
- The fold 0 review and later noise folds require the same verified reduced searches as the saved scores.
- The queue uses successful timings from the same prediction task and matching work when checking a wall.
- The queue matches short walls against separate eligible units before proposing longer walls for the remaining jobs.
- Isolated batch checks and production estimates allow 300 seconds for setup and verification.
- A simulated queue with 1 short search and 2 longer searches received 1 short job and 2 longer jobs.
- The queue refuses a second isolated check for the same prediction task while the earlier job is waiting or running.
- The separate Paper 3 batch worker checks isolation before submission and on allocation.
- An empty `--run` value stops a worker before a missing shell variable can send an isolated retry to the live run.

### Representation records

The local Caco-2 build record matched all 15 cached arrays with 2,158 molecules each.
Only 5 of the 39 local prediction tasks had every requested file and original build record.
The 5 tasks were hERG Ki, Caco-2, LogD, `flab_expression_koenig` and `nt_promoter_tata`.
The other 34 tasks had missing views or missing build evidence on the Mac.
The [build check](tests/experiments/papers/representation_cache.py) found 7 local caches with sample order recorded only at a later load.
The affected tasks are `abagym_EGFR`, `nt_H3K27me3`, `nt_H3K4me3`, `nt_H3K9ac`, `nt_H3K9me3`, `gb_human_enhancers_cohn` and `buchwald_hartwig`.
The local cache for `tz_her2_multiclass` was absent.
The [ARC check](tests/slurm_scripts/runbook/PAPERS.md#check-the-november-run) uses `audit --representations` to list missing views per task.
The hours required to rebuild any unverified views on ARC are unmeasured.

## Pretraining evidence

### Isolated pretraining check on 21 December

Pretraining remains closed.
The [two early stopping questions](#early-stopping-questions-from-the-worker-check-on-21-december) and verification of the production molecule lists remain open.
Commit `66ba8305` checks each training and validation loss during pretraining.
A nonfinite value stops the fit.
The [checkpoint reader](tests/experiments/papers/pretraining_artifacts.py) now rejects an impossible stopping epoch both on save and on restart.

The [isolated check](tests/experiments/papers/pretraining_smoke.py) can use completed searches from the new production run.
The November run, smoke runs and tasks with active claims cannot supply searches.
For the selected prediction task, the view build and all 5 searches with exclusions must have passed.
No new search starts.

After the choices and file checks, preview the required space on an allocated CPU.
The example uses the LogD activity objective on fold 0.
Set `PRETRAINING_CHECK` to a new sibling folder for the check.
The earlier `EXCLUDED` example uses a separate Caco-2 search folder.

```bash
python3 -Bu tests/experiments/papers/pretraining_smoke.py --source "${NEW_RUN:?}" --run "${PRETRAINING_CHECK:?}" --dataset logd --unit chembl_activity__f0
```

The preview checks free space for the copy only.
The user's quota and storage needed for training require separate checks.
If the production paths are unset, `--lists "${CHEMBL_LIST:?}" "${CHEMBL_ZINC15_LIST:?}"` checks both explicit files for the isolated run.
The short API test list cannot supply production or ledger smoke inputs.

Add `--prepare` to the same command after reviewing the preview.
The command copies the databases, input records, baselines, allocation scores, task files and private views.
The [task file check](tests/experiments/papers/pretraining_smoke_inputs.py) compares ordered SMILES with the original view build before copying.
The worker checks the file contents again before launching the fit.
Papers sets `KIRBY_DATA_DIR` for each worker so an interactive session cannot redirect the task reader to an earlier run.
The [view check](tests/experiments/papers/pretraining_smoke_views.py) retains links only to verified files in the original shared cache.
The source folder and `CURRENT_PAPERS` stay unchanged.
The isolated ledger keeps all 20 pretraining units with no previous attempts.
Only the pretraining step opens in the copy.
The command prints a separate worker command for the requested unit.
The printed command uses the existing limit of 600 seconds for a crash check.
A timeout can occur before the first saved network.
Use `python3 tests/experiments/papers/ledger.py --run "${PRETRAINING_CHECK:?}" audit --pretraining` after the worker returns.

The [source record](tests/experiments/papers/pretraining_smoke.py) now identifies the configured molecule lists, build records and ChEMBL activity labels.
The worker compares the copies of every search database, baseline, allocation score file and search input record before fitting.
The [local tests](tests/test_papers_pretraining_smoke_identity.py) refused a valid replacement list at the same path.
Older isolated copies without the list records need a fresh copy.
The 187 local checks passed after correcting the preview's settings lookup.
The server list paths remain unverified.

Commit `ec558449` adds the isolated worker check.
The shared checkout passed 234 synthetic checks of the task files, linked inputs, pretraining and saved searches.
The normal saved-search reader recovered the selected DNN configuration on all 5 copied LogD folds without starting a fit.
All 11 prediction tasks passed the synthetic checks for linked and private views.
The external drive required simulated hard-link counts for 4 view checks and 1 task file check.
A local check of the original 13 LogD links preserved sample order for 5,028 molecules in 4.2 seconds.
The first local check with the LogD CSV reached the 145-second limit during repeated checks of the same SMILES.
Checking the order once and matching file contents on each copy passed in 56 seconds.
The isolated file contained the same 464,076 bytes as the original.
No production score or timing estimate follows from these checks.

### Selected features and learned views on 21 December

The [budget in Paper 2](PAPER_2_OUTLINE.md#L107) is a maximum.
Three checks previously required exactly the budgeted number of features.
The [worker](tests/experiments/papers/pretraining.py) and [ledger](tests/experiments/papers/pretraining_ready.py) now check the saved width against the actual feature count.
The search record keeps the original budget.
The worker skips a view assigned 0 features when building the pretraining list.
The restart tests used 10 selected features under a 25-feature budget across all 4 objectives at both learning rates.

The [encoder check](tests/experiments/papers/check_pretraining_encoders.py) found all 9 learned views on the Mac in 8.36 seconds.
The separate local test encoded 20 control molecules with all 9 models in 59.52 seconds.
Each view returned finite values.
The tests establish which encoder files were available locally.
Earlier feature values and server files need separate checks.

The worker verifies the weights, vocabulary and source files before using each selected encoder.
New files for a changed encoder occupy a separate folder.
Every objective on a fold must use the same ordered features and encoder files.
The [storage checks](tests/experiments/papers/pretraining_storage.py) reject links in private pretraining outputs and verify interrupted builds before cleanup.
The tests used simulated hard link and pipe metadata where the external drive lacked support.
The tests used real symbolic links.
The isolated copy passed 396 local checks of pretraining and the required searches.
A worker check of a pretraining fit still needs 5 complete folds with exclusions in the same isolated folder.
A successful audit exit alone allows pending folds.

The [cached inputs](tests/experiments/papers/pretraining_task_smiles.py) reproduced the recorded sample order on all 11 local prediction tasks.
hERG IC50 had 12,008 measurements before averaging.
The [view comparison](tests/experiments/papers/check_pretraining_views.py) reproduced all 300 GraphMVP features for all 5,028 LogD molecules on the Mac.
The comparison took 83.46 seconds.
GraphMVP here is a candidate input view. The separate pretraining objective remains excluded.
The comparison checks every value before missing value replacement and before averaging repeated measurements.
Matching values alone cannot establish which weights produced the earlier file.
The 32 synthetic checks covered changed sample order, nonfinite values, changed files and incomplete comparisons.

For one comparison on an allocated CPU, use the isolated LogD check with the saved views.

```bash
timeout 180s python3 -Bu tests/experiments/papers/check_pretraining_views.py --run /data/stat-ecr/scat9264/papers/check_logd_b2026259 --dataset logd --view graphmvp
```

Exit code 0 means every value matched. Exit code 1 reports differences. Exit code 2 means the comparison was incomplete.
The command does not replace any view or change the ledger.

### Early stopping questions from the worker check on 21 December

[Question 1](PAPERS_LEDGER_QUESTIONS.md) is decided.
The worker now averages validation loss across all predictions scored.
The worker records the calculation in the training settings and checks the settings before reusing weights and scores.
The [calculation check](tests/test_pretraining_train_network.py) passed for a final batch of 1 sample after a batch of 256 samples.

Adelaide answered [question 2](PAPERS_LEDGER_QUESTIONS.md) on 22 December.
Fine-tuning and training from scratch use only the labels that update the weights to calculate the mean and standard deviation.
LogD fold 0 uses 3,228 training labels and excludes 794 validation labels and 1,006 test labels from both calculations.
Earlier results missing this record need new task fits.
The saved pretrained weights and main searches remain unchanged.
All 17 [synthetic checks](tests/test_pretraining_worker_flow.py) passed locally in 41.50 seconds.
The test RMSE difference remains unmeasured.

The [late handoff](PRETRAINING_LEDGER_HANDOFF_2026-12-17.md) reported 725 of 1,824 configurations for LogD fold 0.
The [current grid check](tests/test_papers_excluded_coverage.py) counts 7,080 configurations per outer fold for LogD with exclusions.
The general search requires 3,360 configurations, kNN requires 360 configurations and similarity requires 3,360 configurations.
The earlier time estimate uses a different count.
The [audit](tests/experiments/papers/audit.py) at `45fb7a7a` checks every configuration before accepting a fold.
All 21 synthetic checks passed across the 11 prediction tasks and 10 deliberately damaged searches.
The standalone HTC job `9699619` failed after 4 seconds.
The [shared cache](setup.sh) and [ledger search cache](tests/experiments/papers/ledger.py) normally use different folders.
The [21 December handoff](PRETRAINING_HANDOFF_2026-12-21.md) reports that job `9699619` could not locate `setup.sh`.
The same handoff reports a newline between Python and the script in job `9706693`.
Neither failure establishes reuse of any standalone scores.
The ledger requires the original search inputs and all recorded inner folds.
No standalone result has been accepted.
The [audit](tests/experiments/papers/audit.py) only counts configurations for the views and widths recorded before fitting.
The [search worker](tests/experiments/orchestrate/search_unit.py) checks the saved DNN blueprint, allocation scores and single-view scores before reporting success.
The first check of the general search accepted changed ranking settings and inconsistent spreads in a synthetic LogD database.
The [current check](tests/experiments/papers/saved_search.py) compares configuration settings, the ranking metric, inner scores, mean and spread before fitting.
The [ledger](tests/experiments/papers/pretraining_ready.py) also reads the evaluator and requested view count from the saved feature choice.
The recorded DNN settings must match one complete winning configuration, including when several configurations share the best score.
All 149 local checks across the search audit, saved searches and pretraining requirements passed.
The shared checkout passed 248 checks including the other search changes in progress.
All 11 pretraining prediction tasks had synthetic search coverage.
The [synthetic LogD check](tests/test_papers_saved_search.py) passed the saved search through the pretraining worker arguments, optimizer and ledger result checks.
Changing the held-out sample record prevented reuse.
The [pretraining report](tests/slurm_scripts/runbook/PAPERS.md#pretraining) compares each verified fold against training from scratch at the same learning rate in the prediction task's metric.

On 17 December Adelaide approved standardizing continuous features throughout and preserving binary features.
Adelaide wrote “I think this is a good rule”.
The [ledger](tests/experiments/papers/pretraining_inputs.py) requires `pretraining.standardize_features=true`.
The [worker](tests/experiments/papers/pretraining.py) reuses the same transform during further training and held-out scoring.
An extension keeps existing values. The audit reports incompatible values.

The separate chat report verified the local exclusion files for all 11 prediction tasks.
Together the files contain 35,737 distinct InChIKeys.
The local ChEMBL list lacks 5 required build fields and activity labels.
The combined list was absent from the local input directory.
Neither ARC list has been verified.
The 979-molecule server test list is excluded from both ledger inputs.
The ChEMBL build needs the measured pActivity field and a new output path.
Both builds need the exclusion files at their final server location.
The [builder](scripts/build_pretraining_molecule_list.py) prevents two jobs writing different molecules and labels to the same path.
The [candidate list check](tests/slurm_scripts/runbook/PAPERS.md#pretraining) verifies both builds and the activity labels before either path is selected.

Adelaide wrote “Sure test both learning rates” for fine-tuning.
She answered “yep” to testing both learning rates from scratch.
She answered “sure” to 256 samples per batch and 20 epochs of patience for both starting points.
She answered “yep” to 0 frozen layers.
She answered “yep” to MSE for ChEMBL activity.
She answered “yep that sounds good” to MSE on standardized RDKit descriptor targets.
The [descriptor transform](tests/experiments/papers/pretraining_targets_disk.py) excludes the early stopping samples when fitting each mean and standard deviation.
She answered “sure” to binary cross-entropy for functional group presence.
She answered “yes” to scoring only hidden entries.
She answered “yes” to one MSE across hidden binary and continuous features together.
The [reconstruction loss](src/kirby/feature_hiding.py) excludes visible entries.
The [worker](tests/experiments/papers/pretraining.py) records both 0.001 and 0.0001 for each starting point.
One unit fits 3 pretrained networks, 6 fine-tuned networks and 2 networks from scratch.
The 2 fits from scratch use the same task inputs and split across all 3 fractions of features hidden.
The [worker](tests/experiments/papers/pretraining.py) rejects a nonfinite batch loss during fine-tuning or training from scratch at either learning rate.
The [audit](tests/experiments/papers/pretraining_artifacts.py) checks each epoch, the best holdout loss and the stopping epoch.
A retry preserves earlier reports for both learning rates without the task histories.
The matched comparison requires a build record for each saved pretraining view.
All 140 local pretraining checks passed. Neither production molecule list has passed a server check here.
The time for the matched comparison on ARC remains unmeasured.
The real Adam optimizer completed 44 fits across all 4 objectives on synthetic inputs with the approved settings.
The standalone server test remains separate.

The 4 saved full files for the [f29 survey](tests/experiments/framework/f29_model_and_tuning_survey.py) contain no tuned scores for any model.
Both [September timing runs](PRECOMPUTE_RUN_PLAN_2026_09_14.md#L929) used the same DNN settings.
The cost of tuning further training remains unmeasured.

The local ChEMBL build record reports 2,084,724 input molecules, 1 unreadable molecule, 18,145 exclusions and 2,066,578 retained molecules.
The local build record alone cannot establish activity labels or availability on ARC.
The [handoff](PRETRAINING_LEDGER_HANDOFF_2026-12-17.md) specifies checks against the recorded build.

The [earlier ECFP4 results](tests/results_server/comparisons/imrie_transfer_learning.json) compare training from scratch with further training.
The [script](tests/experiments/imrie_transfer_learning.py) changes initialization and learning rate together.
The score difference for the learning rate alone is unmeasured.

| Prediction task | From scratch, RMSE | Further training, RMSE |
|---|---:|---:|
| LogD | 0.5251 | 0.6813 |
| Caco-2 | 0.3001 | 0.3496 |

The [framework loss experiment](tests/experiments/framework/f34_loss_functions.py) has no saved scores in the local copies checked.
The October [noise experiment](tests/experiments/noise/n33_robust_training.py) used fixed hybrids without pretraining.
Each score below uses clean labels on outer fold 0 at 0% censoring.
Huber values multiply the residual scale.

| DNN loss | Caco-2 first hybrid RMSE | Caco-2 second hybrid RMSE | hERG Ki first hybrid RMSE | hERG Ki second hybrid RMSE | LogD first hybrid RMSE | LogD second hybrid RMSE |
|---|---:|---:|---:|---:|---:|---:|
| MSE | 0.23407 | 0.23963 | 0.59723 | 0.61203 | 0.39772 | 0.39464 |
| Huber × 0.5 | 0.23747 | 0.23886 | 0.62272 | 0.64000 | 0.40034 | 0.39401 |
| Huber × 1 | 0.23217 | 0.24238 | 0.62311 | 0.62033 | 0.39985 | 0.38610 |
| Huber × 1.5 | 0.23517 | 0.23957 | 0.62173 | 0.58755 | 0.39901 | 0.38514 |
| Huber × 2 | 0.23794 | 0.23726 | 0.63394 | 0.60318 | 0.39962 | 0.39098 |

The saved scores are in `/Volumes/seagate/kirby_results_2026-10-10b/noise/n33_robust_training/{caco2,herg_ki,logd}__censoring.json`.
The keys under `summary.per_level.0` are `hybrid` and `hybrid__general2`.
