# Which antibody searches can be retried?

[Master list](../PAPERS_TONIGHT.md) · [ARC instructions](../PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits) · [Antibody chat](codex://threads/01a2aeb4-072b-7a23-9ebd-61a6b1a664a8)

## FLAb Adams binding on 2 January

The [ARC report](codex://threads/01a2a861-b9d7-7ac3-8a2e-1e1546d9d7ed) identified the group split error in all ten capped and uncapped searches. The error occurred on inner fold 0 with two views and a DNN internal evaluator. The error reported 1,999 training samples on each outer fold except fold 2, with 2,000 samples.

The earlier check expected the search name to end in `s42`. Adams binding uses AUROC and appends `__auc1`. [The corrected check](../tests/experiments/papers/augmentation_groups.py) compares the full name with the one used for the saved scores. The ten reported names matched on the Mac. The corresponding names without the suffix did not match.

[The private test](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx385b.log) used artificial scores and kept the retry checks from `86bad413`. All 25 checks passed. The [ARC command](../PAPERS_ARC_NEXT.md#check-the-augmentation-split) reads the corrected check from `df15d140` without replacing any installed files. Production verification of the training samples and predictions is still needed.

At the reported attempt counts, four searches on outer folds 0 and 1 needed a reviewed retry. The other six had one attempt each. No retry was released by the Mac check.

## Capped and uncapped searches on 30 December

**31 December · ARC job 14441923.** [The private check](../PAPERS_ARC_NEXT.md#check-the-augmentation-split) on arc-c297 used reader `02a61936f120`, four allocated CPUs and 16 GiB. All nine failures with added features matched the group split error. HIC, colloidal stability and titer each had one capped and one uncapped failure. AC-SINS had two capped and one uncapped failure.

No other augmentation failure or earlier review was found. Four of the nine searches can retry automatically once resumed. Five require a reviewed retry. Keep all four pauses while earlier workers are active. Recheck the new worker before any retry. ARC still used `1e8bd145` and the check left jobs and attempts unchanged.

**All four pauses took effect.** The pause affects new searches only. The report covered 60 Pruned searches, including the originals. The ten earlier failures on HIC and AC-SINS remain part of the 16 original antibody failures. The other nine need their latest logs checked individually.

| Ginkgo task | Completed | Pending | Failed | Of those, original | With added features |
|---|---:|---:|---:|---:|---:|
| HIC | 0 | 8 | 7 | 5 | 2 |
| AC-SINS | 0 | 7 | 8 | 5 | 3 |
| Colloidal stability | 5 | 8 | 2 | 0 | 2 |
| Titer | 5 | 8 | 2 | 0 | 2 |

The first ARC check stopped before any prediction. It required eight CPUs before reading the Slurm job record. [The revised check](https://github.com/adpunt/KIRBy/commit/d3ae8fcd81f91d66e831f8cfe7cc930a5f1b1e04) verifies the current job and runs one prediction fit at a time on one CPU. It reads the latest attempt for each search, matches the training inputs and checks the predictions. In the private Mac test a simulated four-CPU session with 16G and no shell CPU count passed. The full experiment checks still require eight CPUs and 64G.

**Memory in interactive sessions.** Jobs `14435438` and `14435442` printed `mem unknown GB`. The split explains both failures. If the shell omits memory, the [updated worker](https://github.com/adpunt/KIRBy/commit/c9547b2583a91ce9dcc743997d6ec72b9fd46394) checks its own running ARC allocation on the current node. A Mac test supplied a simulated 64 GiB job and a previous 128 GiB limit. The worker and the fit’s memory check both read 64 GiB. No model was fitted. The test with an unavailable scheduler left the ledger unchanged. Check the first worker startup line on ARC after installation.

**Two confirmed failures.** On `arc-c297` at 08:34:12 UTC, job `14435438` took Ginkgo HIC and `14435442` took Ginkgo AC-SINS. Both stopped after 14 seconds on capped outer fold 0, inner fold 0, using two views and the DNN internal evaluator. The [updated worker](https://github.com/adpunt/KIRBy/commit/f7c4936af48dba04d57957b40d79a90c07357daa) corrects the split. [Run the check on ARC](../PAPERS_ARC_NEXT.md#check-the-augmentation-split).

Five groups supply the outer folds. After reserving one for the outer test, one for inner validation and one to assess the feature allocation, the ranking fit has two groups left. On both failed fits the groups contain 48 and 44 samples. Requesting three folds was impossible. KIRBy now trains once on each group and predicts the other. It keeps the existing three folds whenever possible. The outer folds, models and budgets are unchanged. The Papers worker still refuses a single group, misaligned group IDs or missing predictions.

**Scope.** This pattern occurs on all four Ginkgo tasks and both FLAb Adams tasks. Each has five outer folds and two searches with augmentation. These 60 searches are potentially affected. The two original examples prompted the checks above. The later [Adams binding report](#flab-adams-binding-on-2-january) covers ten more failures. The 16 original failures below involved constant predictions.

| Issue | Evidence | Fix | Mac check | ARC check | Production | Next |
|---|---|---|---|---|---|---|
| Group split | `1e8bd145` reproduced both exceptions | Use both groups intact | 120 splits on six tasks, 87,472 out-of-fold predictions | Pending | No successful full search confirmed here | Match the saved samples, settings, views and log with `groups` |
| Attempts | Each failed search has one automatic retry | [Check the latest failure](../tests/experiments/papers/augmentation_groups.py) before offering one further attempt | A private ledger kept the old scores and refused a second worker | Pending | No new attempt authorised by the check | Install when idle. Use only the printed retry command if needed |
| Run name | The worker at `1e8bd145` printed the November default before reading `--run` | Respect the explicit path in the launch message | Both forms of `--run` and both defaults passed | Pending | Both logs identify the December run | Confirm the first launch after updating |

**Local split checks on 30 December.** All 120 checks passed. Each task had five outer folds with four inner folds each. Each fit predicted every training sample once using only the other group. The counts below include samples used in several fits.

| Task | Starting view | Augmentation features checked | Out-of-fold predictions |
|---|---|---|---:|
| Ginkgo HIC | AAC | Paratope | 1,878 |
| Ginkgo AC-SINS | AAC | Paratope | 1,878 |
| Ginkgo colloidal stability | AbLang2 | Paratope | 1,878 |
| Ginkgo titer | AbLang2 | Paratope | 1,850 |
| FLAb Adams binding | BLOSUM | AAC | 39,988 |
| FLAb Adams expression | BLOSUM | Unavailable locally | 40,000 |

Each Ginkgo task had one repeated heavy and light sequence pair. Both copies stayed together in every outer fold. No sequence appeared in both training and test on any of the 20 Ginkgo outer folds.

The local titer directory lacked a registered starting view. All 239 titer samples matched by sequence in each of the other three Ginkgo tasks. After matching sample order, the three AbLang2 files agreed exactly. The AAC and paratope values also matched the titer files. The check used only titer labels and splits. No files were replaced.

The first check reached its time limit during Adams expression. A separate check finished all 20 Adams expression fits in 101.22 seconds. The predictions passed. The augmentation features still need checking on ARC. See `gx322a.log` through `gx322d.log` in the December check directory.

**Saving and resuming.** The two small fold 0 searches on HIC and the two on AC-SINS checked saving, reading and resuming both methods. Each used two registered views, paratope augmentation features, a budget of ten and one configuration. All four saved scores were reused with refitting disabled. These checks do not compare the methods for held-out prediction. No complete ARC search was repeated. The 113 grouped prediction, recovery and worker tests, 153 earlier search and failure tests and 92 installer and command tests passed in isolation.

The Mac logs are in [the December check directory](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/). See `ginkgo314a.log`, `gxinputs.log`, `gxclass.log`, `gxISO314Real.log`, `gxISO314B.log`, `gxISO314orig.log`, `gxISO314CLI.log` and `gxISO315B.log`. The two ARC logs are `logs/ginkgo_hic__search_pruned__search_f0__capped.log` and `logs/ginkgo_acsins__search_pruned__search_f0__capped.log` under `run_2026_12_18_72fe9ec7`.

## What the latest ARC check found

**29 December · all 16 failures matched together.** The [private ARC check](../PAPERS_ARC_NEXT.md#check-added-features-on-herg-ki) matched `check_ginkgo_skxs5fq5` to five AC-SINS folds, `check_ginkgo_onhw6mzk` to five HIC and five AbCoV KD folds, and `check_ginkgo_1x400jp2` to Ang2 fold 4. The 135 waiting jobs covered the 115 ready calculations plus those 16 retries. No retries were released. Recheck the installed worker and the attempts before release, then verify the full searches.

**29 December · Mac check before releasing a retry.** The earlier command accepted a valid diagnostic report even when the worker could not be verified. The [revised command](../tests/experiments/papers/retry_failed_searches.py) now stops if the installation is unverified, the local files or active workers differ, or a job cannot be confirmed. On a temporary ledger, all four checks left the failed search untouched. With the expected worker, the same command allowed one more attempt and retained both earlier attempts. The 193 tests passed on the Mac and in the proposed worker copy. No retry has been released on ARC.

The earlier `worker_check_MJ5v4XBw` counted only the first 15 retries before checking Ang2 separately.

**28 December · 16 original folds failed without an automatic retry.** The ARC worker preview matched 15 to the reports below. The 04:27:11 UTC report identified AbAgym Ang2 as the remaining task. The earlier failure was on fold 4. Check the latest attempt against the saved inputs and error before using the earlier diagnostic. Keep Ang2 separate from the 15 matches.

**27 December · all 15 failures matched on ARC.** The two [private checks](#27-december--checking-ac-sins-separately) found scorable alternatives on all five Ginkgo AC-SINS folds. Each preview matched the five AC-SINS failures and the same ten Ginkgo HIC and AbCoV KD failures to the current attempts. No further diagnostic fits are needed on the same attempts. The live worker has yet to change. All 15 complete searches still need verification after retry. Ang2 had a separate ordinary retry then.

### Can the same folds start twice?

**29 December · Mac simulation.** The [proposed worker](results.md#what-is-in-the-proposed-worker) accepted three artificial reports in either order. They identified the same 16 failed folds as the ARC check. The preview left all 163 files unchanged. Supplying only one or two reports, an older AC-SINS report or a repeated report could not release the set. Changing any one report after preview, even with the same file time, stopped all 16 retries.

Each fold could start once. A second job could not take it. The ledger retained the previous error and attempt count and stopped after a simulated third failure. Repeating the approval before or after the attempts did nothing. The check used artificial Slurm and installation records. No ARC retry has been released by this check.

### Checking Ang2 separately

**29 December.** The [replacement](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) preserved the SELFormer file. The diagnostic `check_ginkgo_1x400jp2` matched Ang2 fold 4 on attempt 2. Some predictions were constant. Alternative configurations gave finite Spearman scores. The complete search remains unverified.

**28 December at 15:40:39 UTC.** Both attempts on outer fold 4 failed at the same configuration. The second attempt used the GP to predict and as the internal evaluator, performance weighting, DeepLIFT, 10 features and five views. On inner fold 0, the 76 validation samples had 49 distinct labels. The GP gave two distinct predictions before restoring the training scale, then one value for all 76 samples. Spearman is undefined. The fitted RBF length scale was 0.001. The white noise level was 0.451. Of 18,620 kernel values, 361 were nonzero. This identifies the failure. The next day’s check found a finite alternative for this attempt.

**The earlier Ang2 check cannot release the current failure.** Ang2 still had an automatic attempt left when the first diagnostic ran. ARC subsequently reported one Ang2 failure with no automatic attempt left. On the Mac the diagnostic could inspect Ang2, but the retry preview rejected even a complete new report.

The [new check](../tests/slurm_scripts/papers_early_checks.py) can inspect Ang2 alone with `--only ang2 --use-remaining`. The command leaves the reports for the other 15 folds intact. It reads the latest failed attempt, checks the training samples, views, groups and labels, then tests every matching representation count on the affected inner folds. An earlier check cannot stand in for a later failure.

For Ang2 the [preview](../tests/experiments/papers/retry_failed_searches.py) requires constant predictions on varying labels and another representation count with finite Spearman on every required fold. A changed search log, changed inputs, incomplete evidence or another cause of failure stops the retry. A separate review is required before a worker can claim the fold. No score is assigned for a failed fit.

**Example on artificial samples.** Seven of eight fits gave finite Spearman and one gave constant predictions. Before the change the preview rejected the report. After the change the preview offered one fold and left the ledger unchanged. The test released the fold in a private copy. Only one worker could take it. All 156 checks passed on the Mac and again in an isolated copy of `1e8bd145` with the proposed changes. Logs `ang2Probe28a.log`, `ang2Probe28b.log`, `ang2After28d.log` and `testIsolated28_ang2_a.log`. ARC has since checked the failed fits. The whole search remains outstanding.

### Why the earlier check stopped

**26 December, `check_ginkgo_onhw6mzk`.** The private diagnostic finished with exit 1. The diagnostic checked 16 failed outer folds using the original training samples. Fifteen folds had failed twice. Ang2 fold 4 had failed once. No production attempt, setting or saved result changed.

| Prediction task | Outer folds with verified alternatives | Outer folds with unresolved allocation |
|---|---:|---:|
| Ginkgo HIC | 5 | 0 |
| AbCoV KD | 5 | 0 |
| AbAgym Ang2 | 1 | 0 |
| Ginkgo AC-SINS | 0 | 5 |

**27 December, [ARC preview](../PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits).** ARC verified all ten possible retries against the saved evidence. Ginkgo HIC and AbCoV KD each contributed outer folds 0 to 4. The preview changed no attempts or settings, submitted no jobs and confirmed no complete outer search. Ang2 fold 4 had an ordinary retry. The first preview excluded the five AC-SINS folds.

**Why all 16 retries have to wait.** The [private check](../tests/experiments/papers/antibody_diagnostic.py) marks confirmed constant predictions with `constant-v1-`. The worker at `1e8bd145` accepts only the earlier 64 hexadecimal characters. The [local reader](../tests/experiments/papers/retry_failed_searches.py) also recognises `allocation-v1-` for the separate AC-SINS evidence. Verify the production worker before using any preview to release work.

**What happened on AC-SINS?** The new extract from `check_ginkgo_onhw6mzk` confirms that the Gaussian process (GP) could not score any view on pruning fold 0 of outer folds 0, 1, 2 and 4. On outer fold 3 the failure occurred on both pruning folds. Each of six checks reported ten fits with constant predictions, zero finite Spearman scores and zero other failures. The diagnostic stopped on the first failed allocation for outer folds 0, 1, 2 and 4. That check did not reach the second pruning fold for those four allocations.

**Which prediction failed?** Outer fold 3 had a configuration with a budget of ten features from AbLang2 and IgT5. The GP was the internal evaluator. Each view gave a constant prediction across the 49 validation samples, which had 32 distinct labels. Neither view had a Spearman score. The search had no basis for deciding how many features each view should supply. The hybrid was never built.

**Can the GP still predict from a hybrid?** Yes. On outer fold 0, the DNN was the internal evaluator and the GP was the downstream model. With three views and a budget of ten features, the GP scored Spearman 0.21128174 and 0.23949173 on the two pruning folds. On four outer folds (0, 1, 2 and 4), three of the four representation counts produced a score on both pruning folds. These are [earlier diagnostic fits](#what-the-copied-log-shows). The folds differ, so the scores do not measure a benefit from switching the internal evaluator. They are not held-out test scores.

**Why the first summary said inner fold 1.** The terminal reused the last inner fold of the earlier prediction check. The raw errors in the 27 December extract explicitly identify pruning fold 0 on outer folds 0, 1, 2 and 4. The updated local diagnostic prints the inner fold at the point where the GP scores the views.

**How many configurations use the GP for allocation?** The [general search grid](../tests/experiments/papers/search_inputs.py) contains 3,360 configurations per AC-SINS outer fold before pruning. The GP divides the budget in 480 configurations, 60 per budget. Another 1,440 use the GP for prediction with a different internal evaluator. The remaining 1,440 use LightGBM for prediction. The [search order](../tests/experiments/papers/saved_search.py) was counted on the Mac in `acScore26a.log`. Counts describe dependencies. No score or runtime follows from a count.

**27 December decision.** Adelaide answered “yes” to “If KIRBy cannot build one particular hybrid, should it record the failure and continue testing the others?” The GP still competes for prediction. All 3,360 configurations enter the original general search on each AC-SINS fold. The 2,880 that use another internal evaluator can still compete even if the GP cannot divide the budget. The effect on test Spearman and ARC hours is unmeasured.

**What the search records.** The [internal evaluator](../src/kirby/find_best_hybrid.py) must produce one finite value for every validation sample. The values must be constant for each selected view and the labels must vary. A missing score alone proves nothing. When older files contain only scores, the search repeats the required internal fits once per view on that inner fold. It keeps the same training samples, labels and groups. It never divides the budget equally as a substitute.

The separate [record of undefined Spearman correlations](../src/kirby/_undefined_spearman.py) identifies the configuration, inner fold, selected views, number of samples and distinct labels. An allocation failure has no feature count or score. A built hybrid with constant final predictions has a feature count but no score. Neither can win. A model and budget without a complete alternative still block the result.

**What the separate AC-SINS check required.** Check the original failure on each of the five outer folds. For fold 3, reproduce the missing allocation on both pruning folds for each requested representation count. Check other internal evaluators already in the search until at least one configuration has a finite Spearman score on both pruning folds. Keep GP for prediction, the same allocation method, the same importance method and the same ten-feature budget. For folds 0, 1, 2 and 4, verify the original constant final predictions, a complete alternative and the per-view GP failures. Confirmed alternatives in this check cannot replace the full set of required fits.

**Evidence.** ARC reported revision `1e8bd14559717c4e88b7d63679e9d6ff23ed1131` with the private diagnostic changes. The environment log is `/data/stat-ecr/scat9264/papers/antibody_check_JNeSMViy/environment.log`. The detailed output is `logs/check_ginkgo_onhw6mzk/check.log` under `run_2026_12_18_72fe9ec7`. The terminal report was read. The full log and ARC environment file were not copied to the Mac at this reading. The Mac script `/Volumes/seagate/papers_ledger_20261216/check_antibodies_2fb7ae47a0.sh` has SHA256 `2fb7ae47a09736cff72fd201e1eb27f9c197314af883c37f62e3aa78ada88ace`.

### 27 December · checking AC-SINS separately

Both [ARC checks](../PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits) ran on `arc-c296` using the original training samples. The first matched `check_ginkgo_0_lrd5sm`. The second matched `check_ginkgo_skxs5fq5`. Both read `check_ginkgo_onhw6mzk` for HIC and AbCoV KD. The private reports are `antibody_check_Ad344Bfb/report.log` and `antibody_check_i7Kkdeg5/report.log` under `/data/stat-ecr/scat9264/papers`. The terminal output confirms constant predictions and alternatives with finite scores for every AC-SINS fold. The terminal did not give the individual alternative scores or full search times. No production settings, jobs, results or claims changed.

ARC ran `check_acsins_54866a875c.sh`. SHA256 is `54866a875caf56b718e087f9b87e798c13745ef5ef3e12284711afddf95cb451`. The script takes seven changed files into a private copy of `1e8bd145`. It saves its own environment and diagnostic logs. The copy does not install the worker or change the live attempts. Do not use an earlier preview value.

**Mac check using artificial data.** The [AC-SINS command](../tests/slurm_scripts/papers_early_checks.py) originally rejected `--only ginkgo --use-remaining`. The corrected command checked only AC-SINS, reserving five minutes for closing. The local test used a simulated allocation and the output of five example folds. The preview matched all five failures to their current attempts and matched ten earlier examples on HIC and AbCoV KD. The complete preview and a test with the AC-SINS report missing left all 121 existing files unchanged. No production fold was verified. The logs are `assembleDiag27b.log` and `privatePreview15b.log` beside the interactive master list.

### Local checks of the terminal report

**26 December.** A simulated ARC log reproduced the incorrect inner fold and the omission of three out of four messages. The [terminal summary](../tests/slurm_scripts/papers_early_checks.py) and the [saved report](../tests/experiments/papers/antibody_diagnostic.py) now show each incomplete outer fold. New allocation checks include their own inner fold number. Earlier allocation lines without an inner fold number keep only the outer fold in the summary.

The [diagnostic](../tests/experiments/papers/check_ginkgo.py) checks both pruning folds for all five allocation methods in the general search. The preview uses the checked code and names each task and fold. A finished diagnostic can provide a preview on another task when one task is incomplete. An interrupted log with no final message cannot provide a preview. At that reading, production rules for allocation and retries were unchanged.

**Local tests.** The combined command stopped at its 140-second limit (`acLabelsAfter26a.log`). The same files passed separately. The 58 retry checks took 86.09 seconds (`acRetry26b.log`). The 36 diagnostic checks took 59.85 seconds (`acGp26b.log`) with 91 warnings, including unused features where no remaining feature had positive importance. The 27 terminal checks took 28.73 seconds (`acEarly26b.log`). The logs are beside the interactive master list. These 121 checks do not verify a production fold.

**Preview using the private program.** The Mac copy assembled from the transferred script used patch SHA256 `a84768464280c118cd49fddc086fabf4884f11111f39d264a55c1ac06087ced4`. The actual preview command read a separate synthetic ledger in `acTenPreview26c.log`. The command listed five HIC and five AbCoV KD folds, excluded AC-SINS and Ang2, and preserved the contents and modification times of all 46 files. The 32.10 seconds included creating the test inputs. The 27 December ARC preview independently listed the same ten folds.

## Earlier evidence from the first three prediction tasks

**26 December.** The earlier ARC diagnostic reproduced all 15 original failures. The selected views matched in all 156 fits. Reordering the views did not solve the problem.

**Adelaide, 26 December** · “keep testing the others? I recommend yes - yes”. When a hybrid gives every validation sample the same prediction, record undefined Spearman for the configuration and continue testing the other configurations. Never assign zero or average the successful folds alone. Preserve the requested budgets and models. Errors and missing required results still stop the search. The effect on test scores and ARC time is unmeasured.

**What happens during augmentation?** The search first checks the hybrid with no augmentation features, then compares different numbers of augmentation features. If a required comparison gives constant predictions, the search records the inner fold, the number of augmentation features being tested, the width of that candidate and the numbers of distinct predictions and labels. It cannot choose how many features to add for that configuration. It goes on to the next configuration. A fit error, missing predictions or constant validation labels still stop the search. This leaves the rule for allocating features to individual views unchanged.

### What the copied log shows

The check repeated the settings at each failure with a budget of ten features and representation counts of two, three, five and all. Each task had five failed outer folds. Each entry counts fits on individual inner folds.

| Prediction task | Finite Spearman | Constant prediction | No allocation | Fits checked |
|---|---:|---:|---:|---:|
| Ginkgo AC-SINS | 27 | 5 | 8 | 40 |
| Ginkgo HIC | 30 | 10 | 0 | 40 |
| AbCoV KD | 71 | 5 | 0 | 76 |

Of 60 configurations across the 15 outer folds, 37 scored on every inner fold checked. Fourteen outer folds had at least one such configuration. The check used two inner folds during adaptive pruning and five on AbCoV KD outer folds 0, 1 and 3. No complete outer search was verified by this check.

- **Ginkgo** · Eight Gaussian process fits had zero kernel values between all training and validation samples. Seven more gave distinct predictions before restoring the training label scale and a single value afterwards.
- **AbCoV KD** · LightGBM made no split in five fits, each using two views. On outer fold 0, mean inner Spearman was 0.30112 with three views, 0.22688 with five and 0.15873 with all ten. Two views gave one prediction across 22 samples on inner fold 3.
- **AC-SINS outer fold 3** · The Gaussian process used as internal evaluator had no Spearman score for any of ten views on either inner fold. Each validation set had 32 distinct labels. All four representation counts failed before the downstream fit. The later ARC check confirmed constant predictions in all ten views. No change to allocation has been agreed.
- **AbAgym Ang2 outer fold 4** · A separate failure after 336.7 seconds on job `14381211`. The Gaussian process was both the internal evaluator and the downstream model. The later private check found finite alternatives on this fold.

The ARC log is `logs/check_ginkgo_zg_xdciv/check.log`. The Mac copy is `/Volumes/seagate/papers_ledger_20261216/check_ginkgo_zg_xdciv.log`. SHA256 `64b3fee98eae4059ca4bb5f788d8460117f18485e4a979f534b4a5222a186782`.

## What happened on ARC?

The three jobs logged each failure on the last attempt. Each number below is an **outer fold**. The log message `fold-0 eval FAILED` refers to a pruning calculation inside that outer fold. The pruning calculation uses the first two inner folds here.

| Prediction task | Evidence | Findings from the copied log |
|---|---|---|
| Ginkgo AC-SINS · 14323503 | GP with DeepLIFT. The GP score was undefined on folds 0, 1, 2 and 4 with DNN as internal evaluator. Fold 1 used `softmax_T1`, the others `performance_weighted`. Fold 3 used the GP internal evaluator with `performance_weighted`. | Allocation failed on fold 3. Constant predictions affected the other four outer folds. |
| Ginkgo HIC · 14323506 | GP and DNN internal evaluator. Folds 0, 2 and 3 used `performance_weighted`. Folds 1 and 4 used `power_2`. All used DeepLIFT except fold 4, which used LightGBM gain. | All five outer folds included constant predictions. |
| AbCoV KD · 14323500 | LightGBM, `wglobal_power2` and DeepLIFT. Fold 3 used the random forest internal evaluator. The others used DNN. | Every fit using three, five or all views had a finite score on the folds checked. |

The separate **CDR flexibility H3** issue was a log-reading error. The four saved results passed independent checks. The four retries under `14381176` matched all eight scores and budgets in 110.3 seconds. All five folds are now recorded complete. See [the earlier AUROC scores](../PAPERS_LEDGER_NOTES_2026-12-25.md#arc-progress).

## Which checks prevent a wasted retry?

1. **Use the same training samples.** The first ARC check at `7359cb53` tested zero fits. Importance uses only the training part of the internal split. Allocation uses both parts. The [diagnostic](../tests/experiments/papers/check_ginkgo.py) now checks the corresponding files, labels, groups, views and settings. It repeats only the settings that failed, with all four representation counts because the original error omitted that information.
2. **Check what the model predicted.** The [search](../src/kirby/find_best_hybrid.py) continues only for an undefined Spearman correlation with one finite prediction per sample, identical predictions and at least two distinct finite validation labels. It stores the inner scores and evidence for every undefined score separately. A configuration missing any required inner score cannot win or vote in pruning. Every required model and budget must still have a complete score. The rule applies to original, capped and uncapped predictive searches using Spearman. No metric, budget, model or stopping rule changed.
3. **Check the GP used to allocate features.** Where no view had a score, repeat the individual fits using the original preprocessing. Report each failed fit, missing prediction, constant prediction or recovered score. Preserve the original allocation scores. When all selected views have confirmed constant predictions, record the configuration without a score and keep testing the others. An unexplained inability to divide the budget still stops the search.
4. **Review each outer fold.** The [retry preview](../tests/experiments/papers/retry_failed_searches.py) checks every inner fold, the representation count, model, settings, sample counts and evidence from the latest attempt. With two pruning folds it needs eight fits. With five inner folds it needs twenty. For a constant prediction it requires an alternative with finite scores on all checked folds and matching views. A corrected selection of views has its own separate checks. A dated or incomplete log cannot release retries. The diagnostic does not retry a fold.
5. **Protect saved work.** Check scores and saved view selections before resuming. Confirm that the worker has the matching version installed, that the original failure and inputs are unchanged and that an earlier job cannot claim the same calculation. A reviewed retry adds one attempt and preserves the original errors. Ang2 is outside that review. It had one automatic attempt left at the last reading.
6. **Verify the result.** Read the saved scores, the separate records of undefined Spearman, and the selected blueprint. Check every required model and budget and verify the complete outer fold. Report any new failure by task, method and fold. Do not count a diagnostic as a finished fold.

### Checks on 26 December

- On artificial data, a real LightGBM fit gave constant predictions for all 32 validation samples on each of two pruning folds. A different choice of features scored on all five inner folds with mean Spearman 0.987736. Both configurations requested ten features. The check supplied artificial feature rankings to reproduce the failure. A second search read both records without repeating either fit. This score tests the software only.
- All 164 local checks on the isolated diagnostic passed with 112 warnings, including examples using fewer features than requested. Imported project code came from the private copy. It used ARC revision `1e8bd145` with six changed code files and excluded the seven local ARC pretraining edits. The patch SHA256 is `a84768464280c118cd49fddc086fabf4884f11111f39d264a55c1ac06087ced4`. See `isolatedConstant2.log` and `prepareARC_B.log` under `/Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP`.
- The 59 checks in `constCount1.log` passed with 78 warnings. A forced interruption preserved the evidence for an undefined score. Restart used it without repeating the fit. The [timeout report](../tests/experiments/papers/timeout_progress.py) separates usable scores from undefined configurations. Full and Reduced count both as work done.
- The 55 checks in `constRanks1.log` passed with 61 warnings. In a controlled Ginkgo HIC example each of the three methods had one undefined configuration. The valid means were −0.5 for original, −0.25 for capped and −0.75 for uncapped. The [terminal report](../tests/experiments/papers/search_report.py) showed each method separately. Capped won on the supplied artificial scores. These numbers check ranking only.
- The worker, ledger checks and reports passed **313 local checks** in 88.04 seconds with 230 warnings on a separate copy of `1e8bd145`. The test checked all 127 imported project modules against that copy. It included the same six diagnostic files and ten files for verification and reporting. The warnings included equal allocation in an artificial example where every view had weight zero, and examples with fewer features than the budget. See `isolatedAll26a.log` and `antibodyWorker-os1k8t51` in the same Mac directory. The additional verification patch has SHA256 `beffc741cb5f6b75659534c2a398fe9117ccb7959cf1ca5dfb31ce1b0aa96e80`. The check counts overlap. Do not add them.
- The [private ARC check](../PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits) subsequently ran. The earlier copied report cannot authorise a retry under the new rule.


### What the Mac verified after the first diagnostic

The following checks use artificial data. Their scores check the software only. They give no estimate of the effects on test predictions or ARC time. The logs are in `/Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP`.

**Pruned.** In [four examples](../tests/test_papers_undefined_spearman.py), one of two settings gave constant predictions on both pruning folds. The other scored on all five inner folds and won. Each restart used the saved evidence without another fit. Mean inner Spearman was 0.996261 for the original GP. For LightGBM it was 0.987736 original, 0.987717 capped and 0.987736 uncapped. All 40 checks passed in 22.51 seconds with 115 warnings (`allSpearmanProof26.log`).

**Reduced with changed training labels.** A second [LightGBM test](../tests/test_papers_noise_augmentation.py) used two controlled feature rankings, 160 training samples and 40 held out. At first, both augmented searches stopped during the check with zero augmentation features. All 28 validation samples had different labels and one prediction. The earlier log is `observe26a.log`.

After the fix, each method recorded one valid score and one undefined configuration for each set of training labels. Each entry is mean inner Spearman over all five validation folds. Higher is better.

| Training labels | Original | Capped | Uncapped |
|---|---:|---:|---:|
| Unchanged | 0.987504 | 0.986085 | 0.987504 |
| Reversed for this test | 0.112733 | −0.000981 | 0.112733 |

Changing the training labels repeated all six evaluations. Changing only the 40 held-out labels repeated none. All six valid scores and six separate records of undefined Spearman survived a restart. With reversed labels both views had zero weight in six comparisons. The existing allocation rule split that budget equally. The test ran in 20.19 seconds (`readChangedTrial3.log`, `traceLinear26.log`). The synthetic task uses LightGBM for this check only.

**Compatibility.** Revision `1e8bd145` wrote one synthetic original fold for each of 39 prediction tasks. The revised worker and the Mac checkout separately verified the same inputs and winners for 80 models across tasks and eight budgets each. All 226 files retained the same content and modification time. An earlier test compared a saved report including the inputs with a summary that returned the inputs separately. Comparing inputs and results separately passed in 21.41 seconds (`verifyOld26b.log`). The existing ARC results need their own checks.

**Scope of deployment.** The [private ARC check](../PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits) only diagnosed original searches. A separate local copy of `1e8bd145` with 17 changed files passed 317 checks in 78.57 seconds with 230 warnings. All 127 project modules came from that copy (`isolatedAll26b.log`, `antibodyWorker-eghku4hw`). It includes the changes to the [augmentation comparison](../src/kirby/hybrid.py). The two patches have SHA256 `572ca7d206095c97f044da4316de279e069bd54b3731c5b9065c6ac91a10ed83` and `beffc741cb5f6b75659534c2a398fe9117ccb7959cf1ca5dfb31ce1b0aa96e80`. The Mac checks overlap. They include 83 focused checks with 291 warnings in 39.26 seconds (`headerAndSearch26v1.log`), 55 checks of saved results and noise searches in 99.77 seconds (`constReaders3.log`), and a separate check of the 505 planned searches in 81.09 seconds (`constAll505.log`). Warnings included unused feature slots and zero weights. No production file, attempt or job changed.

### Checking the changes together

**28 December · testing the AC-SINS, HIC, AbCoV KD and Ang2 check in a fresh directory.** The first preview omitted `tests/find_best_hybrid_molecular.py`, needed to load hERG Ki. Adding it exposed a second omission, `tests/precompute_reps.py`. The replacement includes both scripts and checks where Python imported them from. The seven local pretraining edits and the queue change still have to match on ARC. The production worker is unchanged.

**Mac evidence on real hERG Ki data.** With an empty private ledger, the replacement built the 200 physical and chemical descriptors, linked 14 views and verified all 15 for 1,412 molecules and 769 scaffolds. Paper 3 S01 used ten representations. It saved 24 results in 107 seconds. The Mac then ran the S01 command prepared by the worker. It read all 24 saved results, preserved each byte and added ten distinct results before the 51 second limit. The first two folds took 0.7 seconds each to read. Paper 2 C04 reached feature importance on five folds and three methods before its separate 107 second check ended. Neither experiment has a final score from these checks. An actual worker retry needs an ARC interactive allocation. The Mac rejected that request without changing attempts.

On the papers drive, see `ledger_checks_20261224_1324/master26.teNTdglP`. The relevant logs are `worker47withrepsb.log`, `distanceRun47c.log`, `distanceRun47d.log`, `distanceRun47e.log`, `distanceResume48a.log` and `resumeMac48a.log`.

**28 December · [worker check after submission](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc).** The proposed worker passed 774 distinct tests on a private copy of `1e8bd145`. The tests used 163 project files from that copy. This total includes overlapping checks reported earlier. A separate extraction of `check_worker_0c45ac7ab3.sh` matched all 169 files, including the 41 proposed changes. The installation rehearsal preserved the exact queue edit and seven simulated local pretraining edits. The production checkout and its jobs still need checking on ARC.

The [queue check](../PAPERS_ARC_NEXT.md#check-the-queue-after-submission) distinguished waiting, held, running and absent jobs on 242 artificial listings. Testing 64 combinations of outcomes confirmed that incomplete checks still stop the installation review. The preview cannot install a worker, release a retry or submit a job. The 15 reviewed retries remain separate from Ang2.

Mac evidence on the papers drive in `ledger_checks_20261224_1324/master26.teNTdglP` includes `trial30*a.log`, `installer30a.log`, `proof30a.log` and `proposal32a.log`. The 41-file change in `ac28/worker_report.j_pdefa8/worker.patch` has SHA256 `645e5ce749acfe6956c4999df6f9a4be355390667a633885b4a2c738bef5000d`. The version with tests in `worker-and-tests.patch` has SHA256 `4e0b4c6890d3f635614ed6bb7ecd5b6f536880edb01f3464379d0cb7ff77bccd`. Neither includes the local pretraining edits or a change to the live queue order.

**Earlier on 28 December · all 41 proposed files together.** The [worker](results.md#can-the-independent-experiments-start-before-the-new-pruned-searches) now includes the checks for opening each whole paper and the separate C04 and S01 estimates. The 746 distinct tests on a copy of `1e8bd145` passed. The tests loaded 162 project files from that copy. A separate extraction verified all 167 files in the diagnostic, including the 41 changes. The [installation rehearsal](../PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes) preserved the supplied queue edit and seven simulated pretraining edits. The 746 include tests from the earlier checks below. They do not establish scores for the 16 failed folds.

Local evidence in `ledger_checks_20261224_1324/master26.teNTdglP` on the papers drive includes `trialRoll29*.log`, `proposalRoll29a.log`, `installerRoll29a.log` and `proofRoll29a.log`. The 41-file change in `ac28/worker_roll.tt4ov_y5/worker.patch` has SHA256 `a13ddcdbc78e297475afb02a2010484c8820364285909a0fe42c398fc4fb617e`. Keep any existing checks that match the same failed attempts. The actual seven pretraining edits and running jobs still require checking on ARC.

**Earlier on 28 December · which worker has been checked?** The ARC diagnostic below checks the antibody failures and previous timeouts. The queue command checks demand. Neither installs a new worker.

On a separate copy of `1e8bd145` the [long job preference](results.md#comparing-the-saved-plan) and the revised queue command ran together with the antibody fixes. All 579 distinct local tests passed. They covered 156 diagnostics and retry checks, 74 tests on undefined Spearman scores, 34 on original folds and recovery, 106 on saved results and claims, 39 on installation and job revisions, 144 on the queue and 26 on job allocation. Some Gaussian process fits on small artificial samples raised convergence warnings. The tests do not establish scores for the 16 failed searches.

Local evidence on the Mac in `ledger_checks_20261224_1324/master26.teNTdglP` on the papers drive includes `reviewTrial28*.log` and the proposed 31-file update in `ac28/worker_long.nxzskb7s/worker.patch`. Its SHA256 is `211cf1d32e65137ce5048778be7cf30daa943334a2701f32d26c46f0463e43b1`. The 45 files including tests passed the reverse check. The separate extraction in `proposalLong28a.log` matched all 144 files. This version still needs the private ARC files checked. The earlier diagnostic remains usable for the same attempts.

**29 December · [earlier ARC check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc).** `check_worker_790b3a90d0.sh` checks 177 files on extraction. The 53 proposed changes include the earlier antibody corrections. The private check reads existing Ang2 evidence first. After both paper experiments finish, `--next examples` on the Mac prints a command which checks their saved results alone. The check on artificial data left 74 files unchanged. The live worker still needs verification and installation.

**Earlier check on 29 December.** `check_worker_7a91a4096b.sh` checks the proposed worker, saved work and Ang2. The separate command checks both experiments on hERG Ki. All 171 files matched the expected copies on extraction, including the same 41 changes to the worker. The receipt check passed 242 artificial job listings. The comparison of Reduced settings read five artificial folds for each method without altering the saved scores. See `archive51a.log` on the papers drive. ARC verification is pending.

**28 December · previous version, keep for reference.** `check_worker_f165460c3c.sh` combined the checks of current jobs, the 15 earlier matches, the remaining Ang2 failure, saved work after timeouts and the hERG Ki distances. All 172 checked files matched on extraction, including the two missing dependencies for a fresh run. The proposed changes to the worker are identical. No production change. The 15 matches and any later Ang2 match need separate reviews. Check the actual job counts after releasing any work.

Each line below covers a distinct set of tests against a private copy of `1e8bd145` with the reported change to the queue order. Logs are beside the Mac reader.

| What the tests checked | Passed | Seconds | Log |
|---|---:|---:|---|
| Antibody checks, retries, proposed jobs and early experiments | 156 | 39.52 | `testIsolated28_ang2_a.log` |
| Queue, progress and time limits | 126 | 117.26 | `testIsolated28_queue_a.log` |
| Constant predictions and dividing the feature budget | 74 | 37.01 | `testIsolated28_spearman_a.log` |
| Installing while preserving local edits and detecting active workers | 39 | 53.96 | `testIsolated28_install_a.log` |
| Original folds and recovery | 34 | 17.44 | `testIsolated28_original_a.log` |
| Claims, Pruned search coverage and saved blueprints | 106 | 27.17 | `testIsolated28_folds_a.log` |

**535 distinct tests passed.** All 139 imported project files matched the private copy. Warnings included GP convergence on small artificial samples. Both patches applied and passed the reverse check. The external Mac drive reported different executable permissions for new Python files. Their contents matched. The 29 worker files exclude the seven local pretraining files and `plan.py`. The patch for the worker has SHA256 `65fb65e241791a9e4ece47ad09803889808a3ef93055403cc7b2b98ffc939007`. The separate copy including 13 test files has SHA256 `c52624c73ffeaa519b8a8dc3ebda6001f1bfabdbfad562d92696f7438a81790c`.

**The transfer itself.** On the Mac the extracted copy passed all 144 file checks. A simulated ARC checkout retained the seven artificial pretraining edits and the actual queue edit. The last check rejected a file changing during the preview. The preview left 158 files unchanged and matched the original 15 failures once. With 20 artificial calculations ready, 19 waiting jobs left one uncovered. The check detected an active worker. Ang2 was checked only after both automatic attempts failed. Repeating the check used the existing evidence. Changing the original error log prevented reuse. See `makeJoint28b.log`, `jointDemo28a.log` and `singleAng2_28a.log`. The seven actual ARC edits and the latest Ang2 error still need verification there.

**28 December.** On ARC, `worker_check_FiKJVCUD` matched all 15 failed attempts. The preview showed 128 ready calculations if those retries were released, nine beyond the 119 waiting. Of those 128 calculations, 119 lacked measured times. The final check caught a concurrent change to the queue order. The previous estimate needs updating. No retries were released.

The earlier preview used `check_worker_207326bc0c.sh`. It accepts the exact queue edit on the reviewed ARC revision. It prints all failed task names even when no diagnostic report matches them. The next ARC reading identified Ang2 as the sixteenth failure.

On the Mac, all 43 installation and preview checks passed. The expanded preview passed 15 tests, including two new checks. Only the installer and two queue reports changed among 136 checked files. The artificial test preserved the edited plan and seven pretraining files, rejected a file changing during review and detected a running worker. The preview left all 158 files unchanged. The separate test of releasing 15 retries kept earlier failures, rejected a second claim and left Ang2 alone. See `pack28b.log` and `sample28b.log` beside the Mac reader. This does not establish which files the live ARC worker uses.

**27 December · previewing the worker and the 15 retries together.** The [new command](../tests/slurm_scripts/papers_update_check.py) reads the reports separately and checks the original attempts again. An overlapping report cannot double the count. A later unfinished report on the same task prevents use of the earlier result. The preview checks recorded results, calculates eligibility and tests coverage using the waiting jobs for the run. A running job at the last check prevents clearance for installation. The actual installer must still check again.

The [earlier ARC preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) uses `check_worker_89e53e966e.sh`. SHA256 `89e53e966ef0cfc27cd1a44fdab62668722af05b1cf212a8802dd200775bdb83`. The Mac checked 136 files and the location of imports in `packageGuard27a.log`. Four files let the preview compare the saved plan with the [master list](results.md#checks-on-the-list). The preview copies local pretraining edits and checks they are unchanged at the end. It reads both diagnostic reports and checks job coverage before and after adding the 15 retries on a private copy of the ledger. The actual production files still require the ARC check.

**A single review for both reports.** After installation the [retry command](../tests/experiments/papers/retry_failed_searches.py) can take `--check` twice and offer one review for both reports. A newer incomplete check on the same task or a change to the logs or the selected failures stops use of that review. The preview script cannot approve retries. Never reuse the earlier preview value.

**Test with 15 artificial failures.** The Mac preview kept all 158 files unchanged. Of 20 ready calculations, one lacked a waiting job when 19 were waiting. The test detected a worker starting and a change to one of the seven simulated pretraining edits. In a separate test on the artificial ledger, the combined approval refused either report on its own and the older AC-SINS report. Each of the 15 attempts could start once. All earlier failures remained, the 154 files outside the ledger stayed unchanged and a different failure stopped a further attempt. Ang2 was unchanged. See `guardedPreview27a.log`, 21.19 seconds. No production retry was approved.

The separate [Reduced report](searches.md#can-another-fold-affect-the-list-of-settings) read both an artificial December plan with original searches only and a plan with all three methods. It detected 160 possible configurations together and 80 separately on each example. It refused a changed winner and kept all 32 and 92 files, respectively, unchanged. See `guardedLists27a.log`, 21.81 seconds. No lists were published.

**Which files go together?** The current copy is `worker_ready_cakytsl8` beside the Mac list. Its `worker-and-tests.patch` has SHA256 `6ef96471f48e63bb043d2b2494339f184707009f298c9dde91d053ef20d27545`. The file `worker-and-tests.json` identifies the 24 worker files, the preview command and 11 tests.

On 28 December I checked the patch against both `1e8bd145` and `603e9315` in separate temporary Git indexes. All 36 files matched the tested copy. The patch leaves `plan.py` and the seven pretraining files alone. Five files have further Mac edits excluded from the patch. See `scope28a.log` beside the Mac list. The earlier `worker_ready_hu_ubwnd` predates the priority change. No changes have been installed on ARC.

| Isolated check on 28 December | Passed | Seconds | Log |
|---|---:|---:|---|
| Diagnostic fits and reviewing retries | 117 | 62.62 | `checkCandidate28Aa.log` |
| Private checks and undefined Spearman correlations | 79 | 43.54 | `checkCandidate28Ba.log` |
| Installation, saved searches and restoring the blueprint | 64 | 134.22 | `checkCandidate28Ca.log` |
| Constant predictions during allocation | 20 | 25.83 | `checkCandidate28Da.log` |
| Worker versions, eligibility, winners and completeness | 115 | 41.05 | `checkCandidate28Ea.log` |

All **395 distinct tests** passed. The 132 imported project files came from the isolated copy. The earlier 386 checks were repeated alongside seven new installation checks and two new job estimates. Warnings on artificial examples included constant predictions, unused feature budgets, fewer groups than folds and model convergence. The live queue, local ARC files and full antibody searches still need checking.

**27 December · can a GP still win?** In a Mac check with artificial data, the GP could not divide a budget of ten features between two or three views. On one inner fold it gave constant predictions for each view, with 28 different labels among 28 validation samples. Both configurations were recorded without a score. The search continued with a random forest dividing the budget and the GP still making the predictions. The five inner Spearman scores matched a separate search using only the random forest for allocation. The mean was 0.988856304985337 in both. Restarting the first search recovered the same result and the same two recorded failures.

This checks that the software can continue. The score says nothing about performance on AC-SINS. The 48.69 seconds covered the search, restart and separate comparison on the Mac. The script is `ac27/trial_gp_fail.py` and the log is `publicUnmocked27b.log` in the directory above. The first example (`publicUnmocked27a.log`) had no constant predictions, so the second example changed one artificial feature for the 28 validation samples to exercise the failure.

**The AC-SINS search grid.** The Mac checked what would happen if the GP failed to divide the budget in all 480 configurations that ask it to do so. The [search](../src/kirby/find_best_hybrid.py) used the ten registered views and all 3,360 original general configurations. The test supplied artificial inputs and controlled predictions and scores. KIRBy applied its usual adaptive pruning and wrote the results. All 480 failures were recorded, 60 per feature budget. With these artificial scores, 192 configurations remained for all five inner folds. After a restart, both the GP and LightGBM had a verified result at each of the eight budgets. No hybrid was evaluated twice on restart. The test took 23.60 seconds (`ac27/real_ac_schedule.py`, `fullACSchedule27a.log`). The number that will remain on ARC is unknown.

**Original, capped and uncapped.** A separate check supplied saved evidence for the same 480 failures in each of the three searches. KIRBy kept all 1,440 failures separate from the scores. All valid scores were negative so a zero assigned to any failure could have won. Every winner had a complete negative score. The ledger also rejected each search while its pruning record lacked the failed configurations. It took 22.74 seconds (`ac27/check_all_allocation.py`, `allAllocations27a.log`).

**Paper 3, Reduced searches with changed labels.** When the original search had no GP score for a required budget, the [experiment](../tests/experiments/_shared.py) stopped before trying capped and uncapped. The Mac reproduced this on a small artificial example with 160 training samples and 40 held out. The test controlled the GP predictions used to divide the feature budget and fitted the GP on the resulting hybrids. The original training labels gave a complete alternative under each method. Reversing the training labels left no usable score for the original hybrid (`noiseAllocation27a.log`, 44.07 seconds).

On a copy of those saved results the updated experiment ran just the four remaining configurations. None supplied a complete score. The experiment reported all three missing results and kept the fold incomplete. Restoring the first labels recovered the earlier scores. Changing only the held-out labels caused no further fits (`noiseRestart27a.log`, 15.46 seconds). Errors without evidence of undefined Spearman still stop the experiment immediately.

A smaller change to the training labels gave one valid score and one failure per method for each set of labels. KIRBy repeated the six configurations for the changed training labels and none for changed held-out labels. The GP still predicted from a hybrid with a random forest as internal evaluator (`noiseFinite27a.log`, 42.48 seconds). These are software checks. The effect on test predictions and the time required on ARC remain unmeasured.

**27 December · both changes together.** A separate copy added the noise experiment code to the 24 worker files. Ten checks passed in 29.74 seconds (`combinedNoise27a.log`). A warning in the artificial example arose when scores existed but the weights were all zero. The search checks for at least one finite score before weighting views. A GP that made constant predictions on every selected view could not trigger an equal allocation through this warning.

The restart repeated only four missing configurations (`combinedRestart27a.log`, 21.93 seconds). With a smaller change in training labels, all six configurations were repeated and all three alternatives had scores. Changing only the held-out labels repeated none (`combinedFinite27a.log`, 48.8 seconds). These checks used the Mac versions of `additional_search.py`, `selected_features.py`, `noise_helpers.py`, `noise_identity.py`, `n09_lnl_survey.py` and the selection functions in `_shared.py`. The ARC worker preview does not include the later noise changes.

**27 December · reading two diagnostic logs.** The terminal previously hid HIC and AbCoV KD after a separate AC-SINS check. In `checkTwoReports27a.log` the Mac reproduced that failure. The [revised command](../tests/slurm_scripts/papers_early_checks.py) shows the latest check for each task. It keeps attempts separate and withholds a preview if two relevant checks have the same timestamp. A newer incomplete check cannot borrow the earlier result for that task. A retry is still verified against its original log.

In `checkTwoReports27c.log` the two artificial logs gave five checked folds for each of the three tasks, each shown once. The report counted four configurations that could not be built on outer fold 3 and eight checks across its two pruning folds. It reported constant final predictions separately for each internal evaluator. The contents and modification times of all 121 files matched before and after the check. It took 6.60 seconds. Two test corrections are recorded in `bothLogs27a.log` and `fullReports27a.log`. The drive gave the same timestamp to dates too early for it to store. A second example was needed to test two internal evaluators on the same fold. The corrected examples passed in `bothLogs27b.log` and `fullReports27b.log`.

**27 December · compatibility with earlier results.** The Mac drive returned different file identifiers for all 147 databases and pruning files from the earlier artificial example (`verifyOld27a.log`). Both the original code and the revised code refused the 39 earlier reports. Separate checks matched the saved inputs and all 640 results at the eight feature budgets. All 226 files were unchanged during that check (`verifyOld27b.log`). The reason the identifiers changed is unverified. No rule was relaxed.

With fresh files written by `1e8bd145`, the revised worker and the Mac checkout each verified all 39 reports, covering 80 model comparisons and 640 results. All 226 files were unchanged during verification. Writing and both checks took 24.95 seconds (`verifyFresh27a.log`). The real ARC files still need verification in their original location.

**27 December · earlier checks including Reduced.** The 24 code files tested together in `ac27worker-v5yqln_b` passed 369 distinct checks. The 369 include the previous 364 and five additional checks. All 131 imported project files came from the isolated copy. The only change in `_shared.py` was in `search_on_fold`. The separate code for trying all three methods after changing training labels requires its own deployment check.

| What the local tests checked | Passed | Test time in seconds | Log |
|---|---:|---:|---|
| Diagnosing failures and reviewing retries | 102 | 47.10 | `checkedReduced27Aa.log` |
| Reporting the checks and recording undefined Spearman scores | 79 | 36.72 | `checkedReduced27Ba.log` |
| Original folds, recovering a report and installation | 53 | 91.14 | `checkedReduced27Ca.log` |
| Failures to divide the budget, restarts and Reduced | 20 | 23.00 | `checkedReduced27Da.log` |
| Worker revisions, saved blueprints and Pruned search results | 115 | 42.91 | `checkedReduced27Ea.log` |

**27 December · earlier combined checks.** The isolated copy `ac27worker-xzvq6jay` of `1e8bd145` with 23 code files changed passed 364 distinct tests. All 131 project files imported by these tests came from that copy. There were 634 warnings across the five runs, including unfilled feature budgets. Test times below exclude preparing the copy and checking imported files.

| What the local tests checked | Passed | Test time in seconds | Log |
|---|---:|---:|---|
| Diagnosing the failed fits and reviewing retries | 102 | 56.10 | `final27Aa.log` |
| Reporting the checks and recording undefined Spearman scores | 79 | 60.00 | `final27Ba.log` |
| Original folds, recovering a report and installing safely | 53 | 98.22 | `final27Ca.log` |
| A hybrid that cannot be built, including after a restart | 15 | 25.03 | `final27Da.log` |
| Worker revisions, saved winners and Pruned search results | 115 | 38.18 | `final27Ea.log` |

The private ARC script has the same search and retry rules. Only local reporting and tests changed between the script and the 364 checks. The later changes for Reduced are separate. The local patches are `diagnostic.patch` (SHA256 `55a33baca2c1d0b3d4e6e97768546defd1648931ff85125e84ce18cc3f4ca472`), `audit.patch` (`20fd72a041b5329ddebd4e95610e26cb3708711b7f5a4bbbe2c141e8398a988d`) and `checks.patch` (`56c39d82999df572d015d02009f860caeedccfaeae4a643a31d6ee916fc1ad88`). The interactive check installs none of them in the production checkout.

**After correcting the allocation report on 26 December.** The separate copy of `1e8bd145` with 23 code files changed passed all 329 distinct tests. All 131 imported project files came from that copy. The six files changed since the earlier combined check were three diagnostic programs and three test files. The 329 tests include the 121 checks above. The live worker still needs verification on ARC.

| What the local tests checked | Passed | Test time in seconds | Log |
|---|---:|---:|---|
| Failed fits and reviewed retries | 94 | 40.31 | `groupAC26A.log` |
| Terminal reports and undefined Spearman | 67 | 46.39 | `groupAC26B.log` |
| Installation, running jobs, recovery, saved scores and completed folds | 168 | 126.86 | `groupAC26C.log` |

The first selection of 20 tests did not load the installer. The combined check reached its 163-second limit. The three separate runs included all 329 tests once and checked the imported files against the same copy, `workerAC26-0zrp07ah`. The Mac used one thread for LightGBM. The 206 warnings included unused feature slots. The diagnostic patch SHA256 is `7c89ea577bb858cdedd715a5a378e69e464649c06775fc3162aec38c874f951e`. The second patch was unchanged. The patches are local. The December production checkout and the earlier private ARC diagnostic are separate.

**Earlier combined check.** On 26 December a separate copy of `1e8bd145` with 23 changed files passed 323 tests in 120.99 seconds. The 206 warnings included unused feature slots when the remaining features had zero importance. All 131 project imports came from the same copy. The tests covered the constant predictions, adaptive pruning, interrupted fits, missing winners, the worker and the [installation checks](../PAPERS_ARC_NEXT.md#protect-a-running-search-when-the-code-changes). These tests overlap the earlier checks and do not verify the live inputs or the seven edits on ARC.

The log is `togetherChecks26a.log` beside the interactive master list. The temporary copy is `workerCombined-oumb5bec`. The two code patches in that copy have SHA256 `a2430c6254d372e909ebf1791b86eff99d6d0a8be34639a714bd307183b3ee38` and `20fd72a041b5329ddebd4e95610e26cb3708711b7f5a4bbbe2c141e8398a988d`. The [ARC diagnostic](../PAPERS_ARC_NEXT.md#check-only-the-failed-antibody-fits) remains the smaller, separate check.
