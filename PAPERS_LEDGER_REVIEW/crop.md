# UCR Crop · checks before the initial sweep

**30 December 2026 · ARC job `14433605`.** [All five checks passed](../PAPER2_DATASETS/interactive.md#crop-training-only-arc-pass) on four CPUs with 16 GiB. The retry read the original raw result and fitted the other four examples in 44.43 seconds including the checks. Startup and saved job and memory records agreed. Every fit used the same 5,761 training samples and 1,439 validation samples, in the same order. The validation samples shared no identical sequence with training.

These are 120-second checks. The sequence fits used QUANT with two trees. Both additions preserved the original sequence and added two trajectories. The saved raw result passed verification. Its score and elapsed time were absent from the returned summary.

| Input | Correct of 1,439 | Seconds |
|---|---:|---:|
| First differences and validity | 622 | 8.08 |
| Original sequence with first differences and validity | 829 | 8.07 |
| Original sequence with recovery and availability | 807 | 9.24 |
| Converted vector with 21 features and random forest | 763 | 3.49 |

The first proposed initial fit uses 200 trees and a limit of 10,800 seconds. [The separate ARC check passed](#first-10800-second-key-on-arc) on 31 December. The latest production report showed `model_sweep` closed, with zero initial fits ready or running. Preserve the short examples in `/data/stat-ecr/scat9264/cropCheck.SjSMfekc`. No check changes the shared settings or releases a fit.

## First per-series fits

Start with `ucr_crop` sequences. Use `archive_train_unique_sequence` to keep all training and validation samples within the 7,200 samples of `Crop_TRAIN.txt`. Keep matching sequences together. The [earlier ARC run](../PAPER2_DATASETS/interactive.md#passed-on-server) used `unique_sequence` across all 24,000 samples. Preserve those results separately. The 10,000-sample limit on SVM and TabPFN cannot exclude a new training fold drawn from 7,200. Check TabPFN’s 500-feature limit separately.

Adelaide approved **10,800 seconds per initial fit**. Keep short interactive tests separate. Check each proposed key against its settings, inventory, device and worker files. Record the allocation, memory, ordered samples, checksums, elapsed seconds, readback and audit in the interactive checks. When every fit in a review uses the new split, the shared evidence reader needs only `Crop_TRAIN.txt`. The published test file must stay out of that review.

**Current limits.** The short checks used a 120-second limit. The approved 10,800-second fits have different keys. ARC verified the settings and inventory for 660 CPU requests, with saved fit memory and score verified for the one 200-tree example. No new fits are open. Keep the converted task, any unsupported model and any comparison without a matching starting fit visible for separate checks. Reuse unchanged results. Do not open hybrid searches.

## Closed ledger for the training-only check

The [private proposal on Seagate](file:///Volumes/seagate/papers_ledger_20261216/crop_review_b54dd6f33d60/) contains **660 standalone fit specifications**, 22 view settings × 6 Full defaults × 5 example folds. All have a 10,800-second limit and specify CPU. If each fit reached the limit, the fitting allowances would total 1,980 hours. This excludes setup, checks and any retries. No run time has been estimated for the list. No fit has been released to the shared queue.

This check used the diagnostic split, model and view seeds of 42, grouping identical sequences and standardising with each training fold’s mean and standard deviation. It does not settle any open choice. The five validation sets had 1,439, 1,424, 1,416, 1,452 and 1,469 samples. The 7,200 training samples each appeared in validation once. No sequence appeared in both training and validation within a fold.

For the interactive check, the [review archive](file:///Volumes/seagate/papers_ledger_20261216/crop_review_b54dd6f33d60.tar.gz) accompanies the [isolated Crop code](../PAPER2_DATASETS/interactive.md#crop-training-only-package--29-december). I ran `verify.py` on the Mac against that exact archive. All 660 specifications and five ordered splits matched. The command checks the code and the four independently prepared files, creates a new closed run and compares the 660 keys, fit settings and ordered sample hashes with the Mac. It cannot start a fit. Use the [exact request list](file:///Volumes/seagate/papers_ledger_20261216/crop_review_b54dd6f33d60/checked/crop_requests.json) to reproduce the review. The private generator checks TS2Vec and the other learned views with `crop_embeddings.validate`, matching the worker.

- Review archive SHA256 `4190a1cf33830a385fd61b69352a8d6fd076668a29d85e289bde61716aaf3e41`.
- Isolated Crop `FILES.sha256` digest `47b61615c6bad2fc6b5c9c3e91482f7ad54aa2c989a66fbeff7f1c83556b661d`.
- [Fit settings](file:///Volumes/seagate/papers_ledger_20261216/crop_review_b54dd6f33d60/checked/crop_settings.json) SHA256 `4901301c41d5e336f325a9725fbc6927456c4c976039efa2581c53bcd36ff7a0`.
- [All requested fits](file:///Volumes/seagate/papers_ledger_20261216/crop_review_b54dd6f33d60/expected/expected_fits.jsonl) SHA256 `b54dd6f33d60fca0fe4092f9a9c762ae1c3f497f2bc66981b60026ceef8f95a4`.
- First check proposed for `quant_386` on `raw`, fold 0. The ordinary fit is `fit__e000c114b15b7f254766576e919fcc05e264d3b4335754a86ed5844f697288b7`. The private check gets a different key and must preserve the exact requested settings.

**30 December · private Mac fit.** Using the isolated Crop code, QUANT with 200 trees on the raw sequence trained on 5,761 samples in fold 0. It classified 1,046 of 1,439 validation samples correctly (72.69%). The fit took 33.73 seconds. The worker finished in 38.25 seconds with a 16 GiB memory setting. The requested limit was 10,800 seconds and the diagnostic had a separate 100-second limit. The [saved fit report](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac29/fullQuant.09a68kox/review.json) passed readback and audit. The [log](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/cropFull280.log) records the separate diagnostic key and the unchanged closed run. Keep the score out of selection. The [ARC check](#first-10800-second-key-on-arc) below measures the same example separately.

### First 10,800-second key on ARC

**31 December · ARC job 14441923 on arc-c297.** On the raw sequence, QUANT with 200 trees classified 1,046 of 1,439 validation samples correctly in 25.84 seconds. The Mac gave the same count. The 200-tree predictions have not been compared individually.

The [check](crop_arc/check.py) ran against archive `024a03b6` with reader `9711aebae3d4`. Slurm reported four CPUs and 16G on one node. The worker and the saved fit both recorded 16 GiB. ARC matched all 660 proposed CPU keys, the five ordered splits and the inventory. Only the first fit ran, under a separate diagnostic key. Fold 0 contained 5,761 training and 1,439 validation samples from `Crop_TRAIN.txt`. No identical sequence crossed the split. The audit and ordered input checks passed.

[Private report](file:///data/stat-ecr/scat9264/papers/crop_024a03b6_e000c114/fit.8Mmwka5V/report.log) · `worker.log`, `review.json` and `recovery.log` are in the same directory. The evidence comes from the terminal summary. No production fit was released. The diagnostic does not replace a production result.

**Two-tree recovery check.** ARC classified 807 of 1,439 samples correctly and the Mac classified 810 correctly. Ten of twelve checksums matched, including all ordered inputs, features and labels. Only probabilities and predicted labels differed. The difference of three correct classifications does not give the number of individual predictions that changed. Keep this example out of selection.

The completed check used the following command. No repeat needed.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && git --no-pager show 9711aebae3d4:PAPERS_LEDGER_REVIEW/crop_arc/run.sh | bash -s -- 9711aebae3d4
```

The [private ARC command](crop_arc/run.sh) uses `code.tgz` from job 14433605 and a new directory. It reads [the proposed requests](crop_arc/requests.json), recreates the closed list with the [ledger reader](../tests/experiments/papers/sweep_intake.py) and checks six files against the Mac. The [worker check](crop_arc/check.py) compares the inventory, keys, settings, CPU requirement, five splits and ordered sample IDs. Only the original raw QUANT example with 200 trees on fold 0 can start. Its separate diagnostic key is `fit__d9513198d2077b913a7ee96a5e6e179b8a395a0d89daab32cc245ff56ed8ffcb`. The private worker stops after 240 seconds. The fit setting stays at 10,800 seconds. A second paste after success prints the earlier report. The [same command](https://github.com/adpunt/KIRBy/commit/9711aebae3d41998b69e1f0d9187268220c4e507) also compares 12 saved checksums for the earlier recovery example. If the raw 200-tree result already passed under `f536d870`, only the saved comparison remains. A missing recovery file leaves that comparison unverified and does not start a replacement fit.

The [Mac check of this command’s Python code](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/cropArchive300.log) gave the same 1,046 correct in 31.85 seconds. The job and 16 GiB allocation were simulated. Changing either or any of the six input files failed verification. The ARC review needs the new `report.log`, `worker.log`, and `review.json`. Preserve all short results and the CPU checks on their own versions. No initial fit can enter the live run from this command.

**What remains outside the 660.** The 330 Full additions need starting views selected on validation. Keep the research list, converted vectors and source comparisons separate and visible. This check cannot establish their coverage. Preserve both the 120-second diagnostics and any existing matching fits.

### Can one checked fit start separately?

**31 December · yes in the private Mac preview.** With 4 hours and 16 GiB the worker could start exactly one ordinary CPU fit. With 3 hours left it refused the fit because the limit leaves no time for setup and verification. A GPU worker could not take it. The test read the saved Mac result. No model trained.

The [preview](crop_arc/first.py) checks the saved job, memory, ordered training samples, inputs, predictions and full request list. It compares eight checksums for the 200-tree QUANT example with the Mac. It reports any differences in predictions or probabilities. Different inputs stop the check.

Use the following command inside an ARC interactive session. It reads the December counts, keeps the private plan closed and never starts fitting. An ordinary fit starts with no score. The earlier diagnostic cannot supply its production result.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && git --no-pager show 31dc57951006:PAPERS_LEDGER_REVIEW/crop_arc/run.sh | bash -s -- 31dc57951006 preview
```

The other 659 requests remain in the full comparison list. The 330 additions still need starting fits. Model selection remains closed. [Mac evidence](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/pr331b.log) · [Tests](../tests/test_papers_crop_arc.py)

**31 December · first ordinary fit on the Mac.** A private ledger with [all 39 original tasks and one Crop request](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ordinary335e.log) passed verification. The 200-tree QUANT fit took 20.31 seconds and classified 1,046 of 1,439 validation samples correctly. Training IDs, validation IDs, labels, feature names, predictions and probabilities matched the Mac diagnostic exactly. Asking the worker for more work left the attempt count at one. Selection stayed closed.

A separate ledger with Crop alone failed the audit because the 39 original tasks were missing. Preserve them when adding Crop. The [preview](crop_arc/first.py) counts a timeout only when the worker records the fit limit. A process can also exit with code 124 for a different reason.

### Ordinary Crop fit with the 39 existing tasks

**31 December · private Mac ledger.** [The first request](crop_arc/ordinary.py) added one CPU fit and preserved all 39 original tasks. The worker found the training file with the same directory structure as ARC and no dataset path supplied by the shell. It classified 1,046 of 1,439 correctly in 11.48 seconds. Six arrays matched the saved Mac check, including validation predictions and probabilities. A second session read the result and left the attempt count at one. [Local evidence](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx340a.log)

**31 December · ordinary ARC fit verified.** Job `14447877` ran the proposed 200-tree QUANT fit in 58.77 seconds with 16 GiB. It matched the earlier 1,046 correct out of 1,439, including predictions and probabilities. The live ledger contained zero Crop fits. The [next check](../PAPERS_ARC_NEXT.md#first-crop-check-on-arc) reads this result.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" crop
```

The private check used `86bad4130e2e`, checked 660 CPU requests and ran one fit. The 10,800-second limit applies to the fit. The [report](../PAPERS_ARC_NEXT.md#check-crop-c01-and-pruned-scores-together) verified the same inputs as the first ARC check.

Only a verified request can be considered for the live ledger. Keep the remaining 659 requests and 330 pending additions separate. Leave selection and hybrid searches closed.

### Adding the first checked Crop request

**31 December · [Mac queue check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx359a.log).** The proposed worker counted the pending Crop fit once. The same fit disappeared from ready work when paused or complete. With the 10,800-second fit limit and 300 seconds for setup, a job with 11,100 seconds left could not take the fit. Jobs with 11,101 seconds or 48 hours left qualified. ARC verification remains pending.

**Why Crop waits for the worker update.** The [same private Mac ledger](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx353b.log) contained 39 prediction tasks and one verified Crop fit. Version `1e8bd145` could not read the ledger because Crop was absent from the registry. The proposed `86bad413` verified the saved fit. All 11 files were unchanged. The [combined check](../PAPERS_ARC_NEXT.md#check-crop-c01-and-pruned-scores-together) can run alongside the earlier workers.

**31 December · live addition pending.** The [December command](../PAPERS_ARC_NEXT.md#first-crop-check-on-arc) checks the private result and the current workers. An earlier worker must finish before the checkout changes. After installation the preview lists the settings. Only its matching command adds the proposed fit. No comparison, other fit or hybrid search opens.

The [proposal](crop_arc/enrol.py) uses the original sequence, QUANT with 200 trees, interval depth 6, quantile divisor 8 and `max_features=0.2`. The first fit measures accuracy on validation fold 0 of 5. All seeds are 42. Identical sequences stay together within `Crop_TRAIN.txt`. Scaling uses the training mean and standard deviation. The command adds a pending fit and starts no worker. The ledger can assign it to any eligible CPU worker with more than 3 hours 5 minutes left. Repeating the same command preserves the saved attempt.

**31 December · general worker on the Mac.** A [private ledger with 39 existing tasks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx370d.log) recorded zero attempts after the addition. A worker with the batch arguments and a simulated 64 GiB allocation took the fit once. It verified 1,046 correct out of 1,439 in 12.84 seconds. The original tasks stayed intact. [Separate tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx371a.log) checked concurrent additions, ordinary work order, earlier preview IDs and interruptions. No live fit opened.

### Which Crop fits can be compared?

**31 December · Mac only.** The [coverage report](crop_arc/coverage.py) rebuilds all 660 standalone requests independently of the plan. It reads the saved evidence before counting any completed fit. In the [private ledger](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx346d.log), one ordinary raw QUANT fit verified, 659 proposed fits were absent and all 330 additions needed starting comparisons. A claim still needs a separate scheduler check. No production count follows from this private example.

Each of the 11 narrow settings has 3, 4 or 9 possible starting views per model and training fold. The [input check](crop_arc/inputs.py) verified 53 possible combinations for each of six models and five folds, or 1,590 specifications. Those are alternatives for the 330 comparisons. Use the highest validation accuracy on the same model and training fold only when the narrow view alone and every compatible starting view have verified results. The report shows all ties. It never opens a fit or selects a hybrid.

On [all five training splits](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx346e.log), the check built the 18 inputs that need no trained encoder and verified 34 possible additions per split. Training and validation trajectories matched both standalone inputs in name, order, width and value in all 170 checks. TS2Vec with two settings, T-Loss and TST still need trained encoders. They account for 19 further possible additions per split. No model was fitted in this check. The 7,200 training samples each appeared in validation once, with no identical sequence in the corresponding training samples.

[117 local tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx346g.log). The coverage report accepts the ledger directory with `--run`. Add `--details` for individual keys, reasons, validation scores and times. The input check reads the training archive independently. The first ordinary check can proceed separately. Neither reader changes the live plan.

### Which additional sequence comparisons are compatible?

**31 December · [Mac check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx358c.log).** All 660 Full requests kept their original keys. The two other registered settings and 68 further settings allow 6,900 more standalone fits under the same proposal. Keep the settings from F41 and published comparisons separate. These counts give no permission to run an additional fit.

Each line counts fits across all 22 fully specified sequence inputs and the five proposed splits within `Crop_TRAIN.txt`. Each addition needs its own compatible starting fit on that split. Time for each set of fits remains unmeasured.

| Downstream models and settings | Compatible standalone fits | Incompatible standalone fits | Additions awaiting a starting fit |
|---|---:|---:|---:|
| Six Full defaults | 660 | 0 | 330 |
| Other registered settings, `quant_383` and `gru_70` | 220 | 0 | 110 |
| 68 further settings | 6,680 | 800 | 3,110 |
| 616 alternatives from the F41 settings table, counted separately | 67,760 | 0 | 33,880 |

Nine classifiers accept one trajectory only. Keep their 400 compatible standalone fits. A second trajectory is incompatible. The BreizhCrops LSTM and StarRNN lose all variation on one trajectory. OmniScaleCNN would create an empty convolution above 35 trajectories. The [review](crop_arc/research.py) checked the width after each possible addition and verified all proposed standalone keys against the independent inventory. No starting view was selected.

The [complete list](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac30/gx358c.json) gives each setting, compatible inputs, reasons for exclusions and alternative starting views. The list also records 53 settings for published splits only. Two classifiers and 84 input definitions have open settings. Keep converted inputs, conditional additions and research comparisons separate from the first raw QUANT check. Compatibility does not establish that the package, memory or run time on ARC is sufficient.

[58 tests passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx358e.log). No models were fitted in this review. No ledger or job changed.

### Files required by the Crop worker

**31 December · private Mac ledger.** The proposed [worker check](../tests/experiments/papers/sweep_resources.py) looks for the required packages and verifies the encoder source files before taking a fit and again before starting it. This change has not been installed on ARC. The first raw QUANT fit uses no encoder source files.

| Input | Standalone comparisons | Extra code |
|---|---:|---|
| 18 settings without a trained encoder | 540 | None |
| TS2Vec, two settings | 60 | Six files under `KIRBY_TS2VEC_DIR` |
| T-Loss | 30 | Three files in `UnsupervisedScalableRepresentationLearningTimeSeries` under `KIRBY_CROP_SOURCES` |
| TST | 30 | Two files in `mvts_transformer` under `KIRBY_CROP_SOURCES` |

In the [simulation](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx347d.log), 540 fits passed without these sources and all 660 passed with them. A four-hour worker could take an eligible fit. With 11,099 seconds remaining it could take none. The limit is 10,800 seconds per fit with 300 seconds for setup and verification. The [191 checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx347c.log) passed with no live change.

Preserve explicit source paths. Otherwise the reader checks the Crop bundle’s `ts2vec` and `sources` directories under the grid data directory. It also recognises the archived `opssat_ad/ext/ts2vec` directory under the benchmarks directory. QUANT needs both aeon and PyTorch on CPU. Verify the actual installations and imports on ARC before release. No performance result or approval follows from detecting a package.

### Optional Crop status on ARC

In an ARC interactive CPU session, this command reads the December ledger and tests imports in a private copy. The command can run while existing workers are active. It cannot install a worker, change the plan or start fits. The [ordinary first fit](#ordinary-crop-fit-with-the-39-existing-tasks) has a separate check.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show aaf2ce00d2ee:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" crop-status
```

The reader prints a read-only notice at startup and keeps the full output in a private file. The interrupted check left import coverage unconfirmed. Neither the 660 proposed fits nor the diagnostic results count as production fits. [Six import checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx347f.log) passed on the Mac. ARC imports remain unverified.

### Checks before the first Crop fits

**30 December · private Mac check.** The [private copy](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac30/series_private_4eb27aab358b.tgz) reproduced all 660 proposed standalone CPU fit names and read the saved result for 200 trees. In the [test with four workers](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/release307c.log), each took a different fit. With 10,800 seconds left no new three-hour fit could start because setup and verification also require time. With four hours left all 660 were eligible before the first claim. The [files](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac30/assembly307.json) remain on the Mac. ARC later verified the [first request](#first-10800-second-key-on-arc) using its private key. The live ledger had zero initial fits at 01:28 UTC.

**Crop recovery check.** The two-tree QUANT fit with recovery and its availability indicator gave 807 correct of 1,439 on [ARC](../PAPER2_DATASETS/interactive.md#crop-training-only-arc-pass) and 810 on the [Mac](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/recovery309a.log). This is a difference of three in the count. The later comparison found different predictions. The individual samples affected remain unidentified. On the Mac, the ARC source archive `024a03b6` with [scikit-learn 1.7.2](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/recovery309b.log) gave the same validation predictions and probabilities as 1.6.1. The [Mac readback](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/dual310a.log) reproduced all 12 checksums. The [ARC checksum comparison](#first-10800-second-key-on-arc) found differences only in probabilities and predictions. Even a matching number correct can hide different predictions. Keep these short checks out of selection.

## Crop widths before choosing budgets

One raw Crop sequence counts as one trajectory with 46 positions. The 22 settings for the closed example cover 15 named sequence views. **Eight names have only one or two trajectories each.** The settings are alternatives. Adding one setting per name gives a width of 829, of which 800 come from three learned views. The other twelve supply 29. The sums describe the proposed inputs before choosing views or checking compatibility. Even adding every alternative separately gives 1,161.

For this list a request for 5,000 cannot produce 5,000 distinct trajectories. Once the views are chosen, check each training fold’s usable count. For a narrow set, compare whether requests for 2 and 5 could give distinct hybrids below 10. A request of 1 cannot combine two trajectories. Check whole views, model requirements and actual widths before proposing numbers. Gain and time at those budgets are unmeasured. Repeat the review for converted vectors separately. No budget changed.

## What the saved fits show

The sequence checks used a small QUANT fit with two trees. Grouping identical sequences left 19,101 training samples and 4,899 validation samples with no sequence in both. Each line uses the same validation samples.

| Input | Correct out of 4,899 | Accuracy | Seconds |
|---|---:|---:|---:|
| Original sequence | 3,013 | 0.6150 | 14.840 |
| First differences and validity | 2,289 | 0.4672 | 15.311 |
| Original sequence with both added | 2,893 | 0.5905 | 17.096 |
| Original sequence with recovery and availability | 2,916 | 0.5952 | 17.081 |

Adding first differences and validity corrected 585 predictions and lost 705. The separate conditional addition corrected 626 and lost 723. Both preserved the starting input and sample order. Small checks establish that the saved fits can be compared. Neither addition has been excluded.

The vector check used 21 features, a two-tree random forest and an individual split with 19,200 training and 4,800 validation samples. The fit took 16.91 seconds. The forest got 1,128 of 1,227 repeated sequences correct and 2,003 of 3,573 others correct. The overall 3,131 of 4,800 cannot rank the vector and sequence fits. Their validation samples differ.

## Which settings can run together?

The [30 December check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/compat313a.log) used only `Crop_TRAIN.txt`. The five training folds contain 5,731 to 5,784 samples each. All five gave the same [compatibility counts](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac30/compat313a/). Each entry pairs one view setting with one model setting per fold. The 132 Full sequence comparisons across five folds reproduced all 660 proposed fit keys. This check fitted no models.

| Input | View settings | Full comparisons per fold | Research comparisons per fold | Awaiting fitted width |
|---|---:|---:|---:|---:|
| Sequences | 22 | 132 | 14,932 | 0 |
| Vectors | 111 | 555 | 4,830 | 14 |

- The [earlier vector counts](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac28/ucr166coveragea/) of 444 Full and 4,773 research comparisons used splits of all 24,000 samples. Restricting validation to the archive training file puts all 111 SVM comparisons below the 10,000-sample limit and adds 57 TabPFN comparisons.
- Of the 111 vector view settings, 28 have widths that depend on training. The [TabPFN check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac30/compat313a/ucr_crop_tabular.tsv) excludes 26 fixed widths and 14 training-dependent widths above 500 features. Measure the other 14 training-dependent widths on each fold before counting those comparisons.
- Sequence width rules exclude 160 research combinations. Keep the 53 source model settings separate.
- Eleven narrow settings span eight views. The 66 compatible Full and 7,420 research additions still need starting fits. Eighty research comparisons allow just one trajectory. Another 46 cannot fit the narrow view alone.
- Check the eight conditional additions separately. The current list lacks named starting views for uncertainty in the curve and in the state.
- Preserve the archive comparison, duplicate-aware comparison and F41 separately. Check the missing weights, original satellite inputs, and why the local Catch22 fit classified 42 fewer samples correctly than F41 with the dataset owner.

## Evidence for interactive review

The checked Crop archive has SHA256 `398353dc4b4945156c6541ba29890ece52323cae4fa22192b45fd9c7c42ec74e`. The 41 Crop files matched. Three of 24 shared files differed at the check, covering the inventory, measurements and pairs. Check the exact versions, including the preview code, before using the archive on a server.

The [Mac readback](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ucr161proofa.log) checked stored predictions, input order, split, widths and paired fits without refitting. The [compatibility report](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ucr166coveragea.log) lists the restrictions. The [shared tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ucr163testsB.log) passed 203 checks. Only a reviewed server result for the exact inputs can support a Step 4 handoff.
