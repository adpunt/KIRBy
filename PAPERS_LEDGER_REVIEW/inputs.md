# New prediction tasks and pretraining

**28 December.** [Per-series work](#per-series-work-on-28-december) is proceeding alongside the 39 existing tasks. See the [pretraining checks](results.md#pretraining), [dataset list](results.md#intake-by-dataset) and [ARC report](../PAPERS_TONIGHT.md#arc-progress).

Paths in backticks refer to the Mac checkout. Several of these files have yet to reach Git and ARC.

**29 December · entry to Step 4.** Adelaide wrote “make sure stuff only goes to the ledger once its been checked on the interactive sessions”. The [interactive chat](../PAPER2_DATASETS/interactive.md) records ARC checks and HTC checks where required. Only that chat sends reviewed passing work to Step 4. Earlier local checks give no clearance. Keep unverified work out of live settings and jobs. Return failed checks to the dataset owners for repair. See the [earlier Crop checks on the Mac](crop.md).

### First per-series fits

**29 December · Crop sequences.** Use the [training-only check](crop.md) for the initial fits. The earlier ARC comparison included the published test samples. Its four sequence checks establish that the earlier worker could run those examples. They cannot supply validation scores or establish that the new split passed. The general workers on ARC had no eligible initial fits in the 18:52 UTC report.

[Crop private ledger](crop.md#closed-ledger-for-the-training-only-check) · The Mac checked 660 proposed standalone Full fits on the 7,200 archive training samples. On 30 December a separate Mac check of the first proposed fit passed readback and audit in a private run. The list is closed. The 330 additions need starting fits. In a [private Mac check](crop.md#checks-before-the-first-crop-fits) four workers took four different fits. The live ledger showed zero initial fits on 30 December at 01:28 UTC. Research comparisons and converted vectors remain separate.

**30 December · Crop training samples only.** [All five short checks passed](../PAPER2_DATASETS/interactive.md#crop-training-only-arc-pass) on ARC job 14433605. The retry reused the raw result. Both startup and saved fits recorded 16 GiB. All five used the same training and validation samples with no identical sequence across the split. The [first 10,800-second request](crop.md#first-10800-second-key-on-arc) passed separately on 31 December. The production sweep remains closed.

**31 December · Crop, ARC 14441923.** [The 200-tree QUANT check](crop.md#first-10800-second-key-on-arc) on fold 0 classified 1,046 of 1,439 validation samples correctly in 25.84 seconds. The 660 CPU requests matched the inventory and all five ordered splits. Only one diagnostic fit ran. The worker and saved fit each recorded 16 GiB. No production fits opened.

**31 December · [ordinary Crop fit](crop.md#ordinary-crop-fit-with-the-39-existing-tasks).** A second private [ARC check](../PAPERS_ARC_NEXT.md#first-crop-check-on-arc) with the 39 existing tasks classified 1,046 of 1,439 correctly in 58.77 seconds. Inputs, predictions and probabilities matched the earlier check. The [worker code](https://github.com/adpunt/KIRBy/commit/86bad4130e2e4ee9937630d6a002ff457b9d6699) includes the Crop, LSST and RoBo6 adapters. Zero live Crop fits were planned.

**31 December · [first Crop request](crop.md#adding-the-first-checked-crop-request).** A separate Mac ledger added just the checked fit with a limit of 10,800 seconds and kept every existing task. The revised command can add one pending fit after checking the result and the worker. The ledger allocates it in the usual order. The remaining 659 requests, additions, initial model selection and all new hybrid searches stay closed.

### Crop, RoBo6 and BEANS bats on ARC

**Step 4 handoffs received on 29 December.** [ARC job 14433229](../PAPER2_DATASETS/interactive.md#passed-on-server) used archive `45175fc7`. Review the named CPU fits only. Start with the Crop sequences. Startup memory for the workers is unverified. Later code, additional models and GPU fits still need their own checks. No task is released.

**Initial checks.** All nine requested CPU tests passed in the private copy. Six passed initially. The other three passed after the worker received the allocation’s verified memory limit of 64 GiB. See `p2check.YzD3rUD4` and `retry.izOyR8Gy` under that directory.

- Crop `quant_386` passed on the raw trajectory, first differences, the raw trajectory with first differences and the conditional recovery comparison. The two additions each supplied two trajectories. Input order matched. Neither sequence comparison had any held-out repeats. The separate RF test on TSF vectors had 1,227 repeats among 4,800 held-out samples. Keep the vector score out of selection.
- RoBo6 `83f9041e` passed 1NN on `mean_100` and RF on 42 TSF features using the released split. Two [further checks with additions](../PAPER2_DATASETS/interactive.md#robo6-additions--29-december-2026-at-200051-utc) passed at 20:00:51 UTC in `pairs.FurA3OKW`. The sequence fit took 9.08 seconds. The vector fit took 11.18 seconds. Each had 1,404 verified predictions. Compare the 22-feature result with a matching fit on 21 features. The earlier standalone fit used 42. Check whether the whole pass is available at prediction, confirm validation on training tracks only and verify coverage by fold. The test process removed the job ID.
- BEANS bats passed `quantiles_rf_620` with loudness, RF with duration and count, the conversion to 420 TSF features and both matched input checks. Only temporary registration passed. Check shared registration and keep both tasks held. Report the released and recording splits separately. Keep original windows separate from whole calls.

**31 December · BEANS registration.** The private [Mac ledger](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx349d.log) checked five standalone fits and two additions on the same 30 calls as ARC job 14433229. The job and memory were simulated. Both additions matched the separately saved inputs. A repeat with a different job and memory read all seven results without changing any of the 102 files. The earlier ARC check used temporary registration and a different code revision. Both tasks await [the ARC registration check](beans.md). The diagnostic scores cannot select models for the paper.

**29 December · incoming initial sweeps.** Adelaide wrote “only run the S ones as I'm waiting on T default models”. Review S (per-series) tasks for the initial non-hybrid sweep. Hold T (per-time-step) tasks, including their transformed inputs, until the default models and release are confirmed. Keep all 39 existing tasks, saved results and job limits unchanged. Each task still needs its own approved settings, independent inventory, matching fit keys and isolated worker check. LSST keeps its individual hold. No new task was opened.

**LSST · Step 3 received on 29 December.** [Step 4 preparation and nine validation checks](lsst.md) cover `lsst` and `lsst_tabular`. The first comparison still needs approved inputs and interactive verification. The ledger checks the measured number and order of vector features on each fold. It allows standalone fits before the choice of starting view and holds selection until the requested additions have matching validation fits. Both tasks and all hybrid searches remain closed.

**BEANS bats · Step 3 received on 29 December.** The [handoff](../PAPER2_DATASETS/beans_handoff.md#message-for-the-ledger-chat) reports paired Mac checks with temporary registration for `beans_bats` and `beans_bats_tabular`. Both S tasks are held. Keep the released split separate from folds grouped by recording. Keep the original window and whole calls separate. The [shared checks still needed](../PAPER2_DATASETS/beans_handoff.md#integration-still-owned-by-the-coordinator) include registration, the independent list, exact starting fits, widths measured per fold, classifiers restricted to one waveform and validation of the saved predictions. [MetaPerch, BioBaseline, animal2vec XC and VGGish-S](../PAPER2_DATASETS/beans_coverage.md#unavailable-or-ambiguous-originals) still need the exact weights or source confirmation. Settings, folds, checks outside the verified CPU examples and release are outstanding. Receipt only.

**RoBo6 · Step 3 received on 29 December.** The [local checks](../PAPER2_DATASETS/robo6_step3.md) cover `robo6` and `robo6_tabular`. Both S tasks await approval. Confirm whether the whole telescope pass is available at prediction. Keep validation on [published training tracks](../PAPER2_DATASETS/robo6.md#step-3-on-29-december-2026). The [handoff](../PAPER2_DATASETS/robo6_deployment.md) authorises no Step 4 work, searches or submissions.

**31 December · RoBo6 on the Mac.** A [private ledger](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx345f.log) ran the 21-feature random forest, the mean phase alone and their combination with 22 features. They used the same ordered 5,653 training samples and 23 validation samples, with 4,296 and 18 separate tracks. All came from the published training set. They classified 9, 9 and 10 of 23 correctly in 12.06, 9.42 and 12.72 seconds respectively. This small diagnostic checks the comparison. It cannot choose a model or replace the missing 21-feature ARC fit. The worker used a simulated job clock. The [audit and report](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx345j.log) checked all three results alongside the 39 existing tasks.

**Before using RoBo6 scores.** Supply [one list per validation fold](../tests/experiments/papers/robo6_inventory.py) when widths vary. In a task’s `folds` dictionary, each key is `robo6_models.identity(membership)` and each value comes from `robo6_inventory.declaration`. A [conversion that gives two features on one fold and three on another](../PAPER2_DATASETS/robo6_step3.md#checking-converted-widths) needs the separate whole addition on the two-feature fold. A classifier with a fixed input still needs its standalone fit. The worker checks the stated incompatibility against the classifier. The [report](../tests/experiments/papers/sweep_measurements.py) checks the saved predictions, sample order, feature names and measurement units. It does not compare the saved feature values across models. Selection requires validation on training tracks. These checks preserve the existing fit keys.

**Still held.** The Mac used implementation `27944dcf`. ARC checked `83f9041e` on the published split. Verify the matching training-only fits on ARC, the available portion of the telescope pass at prediction and the requested models, views and folds before enrolment.

**FI-2010 · Step 3 received on 29 December.** [Ten task records](../PAPER2_DATASETS/fi2010.md#task-records) cover 10, 20, 30, 50 and 100 events, each with a sequence and a vector. All ten remain on hold for the T defaults and Adelaide’s release. The [local report](../PAPER2_DATASETS/fi2010_step3.md) records temporary CPU checks. Only the two 10-event tasks have separate measurements of both inputs alone and their combination in the matched worker checks. No registration, Step 4 work, search or job is authorised by [the handoff](../PAPER2_DATASETS/fi2010_deployment.md#message-for-the-ledger-chat).

**Step 5.** For each retained dataset, [ask whether C33 should run with Pruned](../PAPER2_DATASETS/step5.md#should-c33-run-upfront) before requesting hybrid searches. For an exact request of 5,000, use the [feature budget review](../PAPER2_DATASETS/step5.md#would-testing-5000-features-help) for each new task. A standalone comparison cannot establish whether a larger hybrid budget helps.

**Mac checks on 29 December.** 182 tests passed in 55.16 seconds (`intake131b.log`). In a ledger with both types, the worker could claim S while T remained waiting. The T restriction also applied after transformation to tabular input. Earlier LSST and Crop fit keys remained usable. These tests used temporary settings and saved no production result. In a separate check of the registered requests, LSST, Crop and RoBo6 could use CPU for the examples. All ten FI-2010 examples waited on both CPU and GPU, including the tabular versions (`series133a.log`).

**UCR Crop.** The [inventory check](../tests/experiments/papers/sweep_inventory.py) now compares a Crop donor’s settings with the corresponding standalone view, counting its name only once. Require the request identifiers, inputs and seed to match. No fit key changed. Check actual paired coverage separately before release.

**One trajectory only.** A [Crop classifier](../tests/test_papers_crop_inventory.py#L167) that accepts exactly one trajectory can still use that trajectory alone. Record why an addition is impossible and check that the classifier refuses the combined width. An unanswered choice of starting view still holds selection. The Mac checks accepted the single-trajectory cases and refused an unsupported omission for QUANT. All 341 tests in `combined134a.log` passed in 49.82 seconds. These include the sweep checks, budget reports and Terminal list.

**Width by training fold.** For a [Crop vector with a fitted width](../PAPER2_DATASETS/before_the_sweep.md#narrow-views-in-the-first-sweep), the initial list can record `width="fitted"`. The [reader](../tests/experiments/papers/sweep_measurements.py) checks the training and held-out feature counts against the saved names, samples, predictions and score. A realised width of one or two keeps the standalone result and holds selection for a separate addition. LSST vectors have a [separate check](lsst.md#fitted-vectors) for feature counts and order. Native inputs still require a fixed trajectory count.

**Verification on the Mac.** All 205 checks in `crop138a.log` passed in 49.08 seconds. The [Crop tests](../tests/test_papers_sweep_crop_widths.py) used artificial samples and different feature counts across two training folds. They preserved the standalone result at widths one and two, held selection and detected a changed count, changed feature order or missing evidence. The first production run still requires review and an isolated check on ARC.

### RML22 and promoter TATA on ARC

[29 December at 20:43 UTC](../PAPER2_DATASETS/interactive.md#rml22-and-tata) · On job 14433229 both diagnostic runs passed in parallel. All five CPU fits passed the audit, report and prediction checks. Each used temporary registration and an isolated sample. Only those inputs reached Step 4 review. No initial sweep opened.

| Dataset | Checked on ARC | Elapsed seconds |
|---|---|---:|
| RML22 | 33 training samples. 18 trajectories with I/Q, 11 features with I/Q means and a separate 42-feature TSF conversion. | 26.97 |
| Promoter TATA | 16 training samples. 5 trajectories with GC and 85 features with global GC. | 14.47 |

Before selection, check each addition with the matching starting fit and the added view alone. A conversion of another view cannot supply that score. Keep the six existing nucleotide vector tasks unchanged. The [shared record](../PAPER2_DATASETS/interactive.md#rml22-and-tata) lists the revisions, times, memory and evidence directories under `checks.r8jbRuWw`.

The [ARC archive](../PAPER2_DATASETS/interactive.md#shared-dependency-change-on-29-december-at-2052-utc) was `p2cpu.V4KvHhVF`. The passes cover RML22 `6dc812d5` and nucleotide `97896d2a` only. RML22 `8bb35dec` and the later nucleotide fit keys still need verification on ARC. The change to `nested_cv_evaluate` on the Mac falls outside the verified archive.

**[Nucleotide handoff received](../PAPER2_DATASETS/interactive.md#nucleotide-completion) · 29 December at 21:37 UTC.** The other ten diagnostic CPU fits passed in 73.05 seconds on the same job. All 12 passed on the archived revision. H3K27me3, H3K4me3, H3K9ac, H3K9me3, Cohn and TATA each had a direct QUANT comparison with GC and a tabular RF comparison with global GC added to 84 TSF features. Each used 16 training samples. The ten additional records agree with the allocation of eight CPUs and 64 GiB. See `checks.gL1po2PY`. The full datasets, later revisions, other models and GPU fits remain unverified.

**Cohn grouping remains open.** [Local checks](../PAPER2_DATASETS/interactive.md#cohn-grouping--29-december-2026) found 54 overlapping pairs across three diagnostic folds, involving 107 of 27,791 samples. In the released split, 47 test samples share bases with training samples. The small diagnostic worker samples do not contain this overlap. The full split still needs a decision.

### DroneRF on ARC

**29 December 2026 · 20:19 UTC · Step 4 review only.** The [interactive report](../PAPER2_DATASETS/interactive.md#dronerf-arc-completion) records 14 CPU fits and two saved-result checks on ARC job `14433229`. The two commands took 59.21 and 46.54 seconds. The 64 GiB allocation and job identifier matched the worker and saved records. All fits used temporary registration and diagnostic samples.

| Task, each with a sequence and a vector | What passed on ARC | What remains |
|---|---|---|
| Detection | Eight fits. Bursts with and without departure, departure alone and bursts with validity indicators. Welch with and without level, level alone and a 42-feature conversion of departure. The separate checks matched saved inputs and verified recovery in a copy. | The diagnostic used 20 training and 10 held-out samples. Check the approved data and splits at full size. |
| Type and mode | Four combined fits, two for each target. | For each sequence and vector, check the starting view and added view separately on matching samples. |
| AR versus Bebop | Two combined fits, each holding out one of eight recording codes in turn. | Check both standalone views for each input. Confirm recording groups and the metric. |

**Reusing the evidence.** The [first report](../PAPER2_DATASETS/interactive.md#dronerf-detection--29-december) used `drone.YdRO5K0K` and the second used `drone.VenwCJRh` under `/data/stat-ecr/scat9264`. The diagnostic input and all 64 named files in the Mac copy of the transfer passed checksum checks. All 40 fit dependencies matched revision `d39d5302cf1153df1d5278f1277113219fa81c64d9f597a1e1e0298a750dfcb1`. The 14 saved Mac fits had separate diagnostic keys. Their scores cannot count towards production.

**Still held.** On a separate [Mac example](../PAPER2_DATASETS/dronerf_step3.md#local-results) with 72 training samples, tsfresh selected zero features for departure. At ten positions R-STSF produced six autoregressive coefficients and needed at least seven. Neither case was in the 16 ARC checks. Separate Mac checks selected 11 burst features for both inputs and R-STSF passed at 12 positions. Those results do not clear the two failed cases. Keep views that need receiver alignment diagnostic until the timing is verified.

**Before the initial sweep.** The [full input files](../PAPER2_DATASETS/dronerf_step3.md#arc-inputs), settings, groups, metrics and full-size costs still need checking. The diagnostic used quantiles with random forest 620 for sequences and random forest for vectors. The [shared registration](../tests/experiments/papers/model_sweep.py), [independent list of fits](../tests/experiments/papers/sweep_inventory.py) and [checks on saved inputs](../tests/experiments/papers/sweep_measurements.py) still need to cover all eight tasks. Check the approved Full defaults, research comparisons, standalone views and additions against that list. Repeat affected interactive checks before release. Keep source comparisons, F41 and hybrid searches separate.

### Per-series work on 28 December

**[LSST, BEANS bats and UCR Crop have review tables](../PAPER2_DATASETS/step2.md#which-chat-to-use).** The [review for each dataset](../PAPER2_DATASETS/before_the_sweep.md#step-2-reply) covers the views, augmentation features and downstream models. See the 29 December Step 3 records for [LSST](../PAPER2_DATASETS/lsst_step3.md), [Crop](../PAPER2_DATASETS/crop_step3.md) and [BEANS bats](../PAPER2_DATASETS/beans_handoff.md). Local checks still need separate approval for the initial sweeps. Keep both LSST tasks on hold and preserve the [earlier LSST results](../PAPER2_DATASETS/lsst_restart.md), registered adapters and live work. The December work can continue while the new tasks wait.

**29 December · the [initial sweep](../PAPER2_DATASETS/before_the_sweep.md#initial-sweep).** Include every compatible Full default on every standalone view. List every compatible comparison for the additional research models. Propose all feasible pairs. Reducing that list needs measured resource evidence and Adelaide's agreement. A low validation score does not exclude a view. For each addition use the best compatible standard view on validation as the starting view. Reuse its unchanged fit.

The [ledger](../tests/slurm_scripts/runbook/PAPERS.md#check-both-uses-of-a-narrow-view) can record separate requests, keeping compatible fits outside each request visible. This lets the first comparison finish before the paired additions. Check what was actually measured against the complete list before selecting views or models.

**What the Mac checked.** In a [test with two models, two folds and three views](../tests/test_papers_sweep_requests.py), the first six standalone fits kept their keys when four matched additions were requested. A separate request added the research model on one view in both folds. The other four compatible research fits stayed available. Missing requested fits stopped the check. Finishing only the first six fits gave no selection ID. The LSST adapter preserved both standalone fit keys when a single addition entered the example. UCR Crop and RoBo6 both held hybrid selection with the paired comparison still missing. No data were fitted. The new dataset hold remains in place.

**How we check narrow views.** Before opening the first sweep, the ledger needs the [independent list of views and intended additions](../tests/slurm_scripts/runbook/PAPERS.md#check-both-uses-of-a-narrow-view). For each compatible model, split and seed, check the narrow view alone, the starting view alone and the same starting view with the narrow view added in full. An identical starting fit can be reused. A group of additions cannot tell us how much one of them helped.

**What the saved scores can prove · 29 December.** The earlier LSST report accepted three artificial fits even though one addition used 23 of 24 features and the other two fits lacked their input records. The [report and audit](../tests/experiments/papers/sweep_measurements.py) now refuse a review of those results. For the new LSST fits they check the independent list again, the attempt that produced each score, the samples, the recorded predictions, the calculation of accuracy and the names, order and count of the features. When two records disagree about order, both are marked invalid whichever file is read first. Compare the actual transformed values separately. The evidence in this check cannot establish that every value is identical.

**Mac checks.** All 14 [input and prediction tests](../tests/test_papers_sweep_measurements.py) passed, including changes to the held-out samples, feature order or predictions. These tests used artificial data. No new dataset was enrolled. The older explicit LSST results, separate diagnostic fits and other datasets do not gain approval from these checks.

**The [later hybrid search](../PAPER2_DATASETS/before_the_sweep.md#whole-views-in-the-hybrid-search) has a separate rule.** Native per-series and per-time-step searches compare feasible combinations of whole views of width one or two within the budget. Widths of three or more use ordinary allocation. Keep `_whole_views.py`, `find_best_hybrid.py`, `hybrid.py` and `tests/experiments/_shared.py` together for deployment. The initial sweep still needs separate comparisons with each narrow view. Neither search nor sweep has been released for LSST.

The width of a sequence counts trajectories. Crop raw and RoBo6 `mean_100` each have one. Widths one and two require both tests. The wider cutoff and the starting views remain open. Neither of these adapters currently supplies a matched addition. Check the features and predictions on the agreed inputs before release. The held-out scores and cost of these additions are unmeasured.

**28 December, 23:45 UTC · Mac.** [Thirty checks](../tests/test_papers_sweep_inventory.py) passed. The real LSST adapter matched the earlier example of six raw trajectories and eighteen excursion trajectories, then detected a missing standalone fit. The example is a software check only. Crop and RoBo6 refused an incorrect width. Separate tests caught missing fits even when the plan matched its own report, changed sample membership, bundled additions and changes between claim and dispatch. All 99 earlier tests for model fits, the preview, device selection and isolated checks passed. No approval or deployment for the six tasks.

**Who does what?** The dataset work covers research, the approved implementation and isolated tests. The ledger work includes the [full first comparison](../PAPER2_DATASETS/before_the_sweep.md#what-to-send-to-the-ledger-chat), deployment and checks. Adelaide runs the transfers and server commands. The worker proposed for the antibody retries is separate from the new tasks.

1. After the [handoff](../PAPER2_DATASETS/lsst_handoff.md#message-for-the-ledger-chat), match every standalone view to its compatible Full defaults. Check the additional research models against the agreed subset after validation. List omissions, duplicates, incompatibilities and source-only results separately. Keep F41 scores separate. The earlier list of 191,806 possible fits predates the new defaults and paired comparisons.
2. Check each addition against its own starting fit with the same samples, folds, downstream model, settings, seed and metric. The two LSST sequence examples added complete sets of trajectories. [Selecting fewer trajectories](../src/kirby/hybrid.py#L3834) still needs a sequence importance method. [Grouping variants for discussion](../tests/experiments/lsst/intake.py) leaves feature allocation unchanged.
3. Follow the [five deployment checks](../PAPER2_DATASETS/before_the_sweep.md#what-to-send-to-the-ledger-chat) before releasing the approved fits. Verify the first saved score, timing, failures and source comparisons. Keep hybrid searches closed. Adelaide reviews the results before choosing the views and two downstream models, or cutting the task.

**What passed on the Mac.** I checked the four logs under `/Volumes/seagate/paper2_intake_checks`. [The runner](../PAPER2_DATASETS/check_registered.py) requires the real registration, disables CUDA and refuses skipped tests. These tests cover examples. They do not verify all settings, training time on ARC or the four lists of default models.

| Evidence | Tests passed | Mac log folder |
|---|---:|---|
| LSST including earlier explicit fits | 4 | `lsst_registered_5011ney8` |
| UCR Crop | 2 | `crop_registered_ffv6q6wq` |
| RoBo6 | 2 | `robo6_registered_zqowcc6v` |
| Shared registration and review | 94 | `registry_registered_1xtg1ry5` |

**What would start together?** The [new preview](../tests/experiments/papers/sweep_preview.py) shows every initial fit across all configured tasks. Supply a separate list of reviewed fits to check each name and its full settings. A second list produced from the same settings cannot establish approval. See the [commands](../tests/slurm_scripts/runbook/PAPERS.md#preview-the-initial-fits-together).

In a private copy of the example plans, the six direct and transformed tasks contained 20 CPU fits. Crop accounted for 16. With the switch closed none could start. With the switch open in memory all 20 appeared in the CPU queue check. A separate check combined 18 CPU fits with the RoBo6 Astroconformer source comparison. Only the 18 CPU fits appeared. The comparison requires CUDA. The earlier explicit LSST example retained its own key. These checks read the example plans and used no production settings or scheduler. See `jointPreview33b.log`.

**LSST with and without added features.** The [three isolated tests](../PAPER2_DATASETS/lsst_handoff.md#first-comparison) each used 2,466 held-out samples. I matched both isolated fit keys in each test to their starting plan and reran the reader on the saved predictions. All six specifications and all three results matched, including the class counts and times. The plans themselves remain closed.

| Additional input | Correct before | Correct after | Errors corrected | New errors |
|---|---:|---:|---:|---:|
| Cadence, 24 features | 1,489 | 1,482 | 128 | 135 |
| Complete excursions, 18 features | 1,559 | 1,565 | 142 | 136 |
| Context, 5 features | 1,721 | 1,832 | 180 | 69 |

Each comparison uses its own starting view and model. The [ledger report](../tests/slurm_scripts/runbook/PAPERS.md#preview-the-initial-fits-together) links an added input to the exact starting fit. An augmented fit cannot stand in for a score on a single view. The model and view selection still needs review. Keep LSST and LSST tabular closed. Check the subset of trajectories used by C21 before any request for fewer than all available trajectories. The full QUANT comparison still needs a server check.

**Does an LSST feature change when it is added to another view?** The initial [60-object check](../PAPER2_DATASETS/lsst_positions.md#the-same-features-supplied-by-donors) found 31 changes in one band at a reference distance of 1 Mpc. The [archive check](../tests/experiments/lsst/test_combined_dates.py) compared all 12 flux and error features at 36 positions on each of 2,459 training objects and 2,466 test objects. The same sequence had different values in the two roles because the code applied the vector limit of ±10¹⁰ to added sequences.

| Reference distance | Training objects affected | Test objects affected | Changed values before | Changed values after |
|---|---:|---:|---:|---:|
| 1 Mpc | 149 | 159 | 9,364 | 0 |
| 10 Mpc | 1 | 2 | 23 | 0 |

On the Mac, [KIRBy](../src/kirby/hybrid.py) now keeps the same sequence values when adding features as when using the sequence directly. All 2,127,600 comparisons per distance matched at the precision supplied to the model. This check covers the two proposed reference distances. It does not measure accuracy or choose a distance. The [tests](../tests/test_papers_sequence_augmentation.py) also covered missing values, feature order and complete sets of trajectories in C21. The handling of vectors stayed unchanged. See `lsstRole40a.log` and `lsstRole40c.log` under `/Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP`. Keep individual trajectory selection and production searches on hold.

**Which sequence fits match the defaults?** The [28 December lists](../tests/experiments/framework/F41_MODEL_SELECTION.md) share three settings. The other three are in Full alone. The [library tests](../tests/test_per_series_defaults.py) compared all six with F41 using 42 artificial training samples and six held out, with one epoch for each network. Classes and probabilities matched. The internal evaluators gave finite scores. The 22 checks in `perGrid45b.log` included both search grids. The earlier `seriesF4137b.log` covered the previous eight distinct settings.

The table counts settings available for one sequence view in a private example. Fast is included in Full. Fitted performance on the actual datasets still needs review.

| Dataset | Direct settings matched out of six in Full | Of those, matched out of three in Fast |
|---|---:|---:|
| LSST | 6 | 3 |
| UCR Crop | 4 | 2 |
| RoBo6 | 4 | 2 |

The two missing direct settings on Crop and RoBo6 are quantiles with random forest 620 and selected tsfresh features with random forest 622. A transformed version of each can be tested separately. Both tasks still need a check of the direct implementations before the full comparison can run.

**Why keep the two random forests separate?** On the same artificial samples, quantiles with random forest 620 on the transformed Crop and RoBo6 tasks reproduced all 491 features and every predicted probability. For selected tsfresh features with random forest 622, all three implementations returned 93 features. The largest probability difference from the reference was 0.01 on each task. The six predicted labels agreed.

All 93 selected statistics had matching names. Only 57 appeared in the same position for Crop and 54 for RoBo6. Using the reference order gave identical probabilities on the six test samples. Crop also reproduced all 93 training features exactly with the reference precision. RoBo6 extracted 783 statistics before selection and the reference extracted 777. See `tsDiff38a.log`. The transformed fits have their own settings and keys. Do not use either as evidence of a direct fit. See `seriesForest37a.log`.

**Search size before pruning.** For two, five and ten views the library Full list would give 73,440, 220,320 and 293,760 configurations per outer fold for the prediction objective across eight budgets. Fast would give 11,016, 22,032 and 22,032. These examples use all listed models and internal evaluators. The separate Paper 2 Full comparison checks one selected budget. Neither paper has selected the two models for these new tasks. See `defaultMap37a.log`. Time on ARC is unmeasured.

**Can earlier checks be reused?** The [private preview](../tests/experiments/papers/sweep_preview.py) matched 14 fit keys to the current direct examples. With the initial fits closed, none was eligible. Opening them in memory made all 14 eligible for CPUs. Nine keys and their settings matched the earlier 20 examples. The LSST entry for QUANT 386 changed from a shared model to the named default. The four RoBo6 entries recorded a different version of the implementation. Keep the earlier evidence separate and verify the current keys before a launch. See `map45a.log` and the earlier `intake38a.log`. These examples cover one view at a time. The full comparison still needs all compatible models, views and paired additions.

**Keeping the reviewed pair when reading results.** The worker already checked the chosen models before dispatch. A reader still accepted the review of DNN and SVM after a test changed the registered pair to random forest and SVM. The [reader](../tests/experiments/papers/sweep_selection.py) now checks both model names and their order before reusing the review. The [tests](../tests/test_papers_model_review.py) cover changes to a name, order and length. See `seriesMatch38a.log` for 200 passing checks.

**Mac checks after the device changes.** The following are individual worker checks with diagnostic settings. Accuracy is the share of correct predictions on each named test split. Timing is the saved fit time in seconds. The checks used different settings and, for Crop, different splits. They cannot select a model or establish production time.

| Example and split | Accuracy | Seconds |
|---|---:|---:|
| Earlier LSST archive · flattened random forest | 0.28224 | 2.02 |
| LSST archive · direct dummy classifier | 0.31509 | 3.10 |
| LSST archive · band statistics, random forest | 0.65207 | 4.77 |
| Crop · unique sequences, direct QUANT | 0.58726 | 13.19 |
| Crop · individual split, `tsf_set`, random forest | 0.65229 | 10.98 |
| RoBo6 release · direct `mean_100`, one nearest neighbor | 0.36182 | 9.17 |
| RoBo6 release · `raw__tsf_set`, random forest | 0.52778 | 17.63 |

The saved examples, `newDevice32lsst.log`, `newDevice32crop.log`, `newDevice32robo.log` and the preview log are under `/Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP`. F41 uses separate results. No HTC fit or production sweep has been verified here.

**28 December · before a worker claims a fit.** On the Mac the [check for one isolated fit](../tests/slurm_scripts/papers_smoke.py) could describe a CUDA fit as ready without a GPU. The dispatch check would refuse the fit later. Now only the submission preview can simulate the requested device. Without an allocation the worker left the fit pending with zero attempts. With a simulated HTC allocation the worker completed one artificial fit. The CPU could then verify the result. The live HTC check still needs the approved task and an actual allocation.

**Time spent checking the ledger.** For 3,000 artificial fits, 2,500 required a CPU. Looking up their times used to visit all 3,000 entries per fit. The [worker](../tests/experiments/papers/ledger.py) now looks up the exact fit key. The Mac time fell from 1.9018 to 0.0083 seconds. No selected fit or requested time changed. A different fit still cannot supply a missing time.

For 100 saved artificial scores among 120 planned fits, [verification](../tests/experiments/papers/audit.py) took 0.0471 seconds after the change, compared with 0.4244 before. The report generated the list three times in total, down from 102. Each file was still read separately. One edited setting and one altered result were both caught. These times cover checking the ledger only. Logs `clockSweep34b.log` and `clockSweep34c.log`. All 202 tests in `wallSweep34b.log` passed. The separate tests in `unclaimed34e.log` and `unclaimed34f.log` passed, with some tests in common.

**What to send together after each dataset review.** Include the direct and transformed task names, approved fits with exact settings and expected keys, ordered views, augmentation donors, release and file hashes, dependencies, paths, split membership, preprocessing, seeds, metric and direction, fit limits, memory and measured times. Identify source comparisons and any CUDA requirement in either the model or the feature calculation. Supply all imported files for an isolated checkout. Preserve the earlier `lsst` keys and all six nucleotide vector tasks. Keep the new sequence identities separate. No exhaustive LSST sweep has been requested.

**Before release.** Check live jobs and claims again. The [December plan](../PAPERS_TONIGHT.md#arc-progress) last showed no model sweep open. Plan only approved fits with that switch closed. Compare the exact keys before and after the plan extension and check every fit that the shared switch could release. Validate representative fits interactively on ARC CPU first. Reserve HTC for confirmed requirements such as the RoBo6 16-bit source comparison. The live worker only routes GPU jobs to view builds. Keep CUDA fits pending until the worker has been checked on HTC. All transfers and submissions require the current settings and verified server evidence.

**Before hybrid searches.** Keep [both LSST tasks on hold](../PAPER2_DATASETS/lsst_handoff.md) through the dataset discussion and review of the initial fits. The [per-series lists](#who-chooses-the-sequence-models) are separate from the two models for each task. Verify the sequence correction on ARC and the exact inputs to `search_fits` before enabling any dependent calculation. Initial fits and F41 diagnostics have separate results. The [five checks](../PAPER2_DATASETS/before_the_sweep.md#what-to-send-to-the-ledger-chat) apply independently to each dataset.

The older observations below refer to the files available when they were checked.

## Which inputs still need work?

Use the research register (`PAPER2_DATASETS/README.md`), task names and metrics (`PAPER2_DATASETS/tasks.md`) and [dataset checklist](../PAPERS_TONIGHT.md#new-datasets) together. The separate cryptanalysis request is outside this review.

For each target, record the source release, access, file hashes, weights, ordered sample IDs, labels, groups and splits in the existing task record (`PAPER2_DATASETS/before_the_sweep.md`). Reproduce the published metric on the authors’ split or explain the difference.

| Evidence so far | What would close the gap |
|---|---|
| LSST (`PAPER2_DATASETS/lsst_handoff.md`) and Crop (`PAPER2_DATASETS/crop_handoff.md`) passed isolated Mac fits with temporary registration. | Preserve the older flattened LSST forest and its scores. Only two of 53 LSST views retain the sequence. Adelaide still needs to choose complementary views and separate augmentation donors. For Crop report the archive and grouped comparisons separately. The archive has 2,753 test samples matching training samples. |
| RoBo6 (`PAPER2_DATASETS/robo6_deployment.md`) and FI-2010 (`PAPER2_DATASETS/fi2010_deployment.md`) passed isolated CPU checks. | Resolve RoBo6 groups and model weights. Report accuracy and source macro F1 separately. Verify stock boundaries, memory and label gaps for all five FI-2010 horizons on both inputs. |
| BEANS (`PAPER2_DATASETS/beans.md`), WiSig (`PAPER2_DATASETS/wisig.md`), RML22 (`PAPER2_DATASETS/rml22.md`), DroneRF (`PAPER2_DATASETS/dronerf.md`) | Check BEANS recording overlap and encoder settings. Verify WiSig receiver membership, RML22 release and class count, and paired DroneRF recording times. See the [later tests of all four DroneRF targets](#dronerf-on-arc). |
| LOBench (`PAPER2_DATASETS/lobench.md`), Qlib (`PAPER2_DATASETS/qlib.md`), MASTER (`PAPER2_DATASETS/master.md`) | Check stock-specific fits, Qlib history lengths and MASTER universes and horizons. Preserve unlabelled stocks where attention uses them. Match daily Rank IC by date. |
| Bonds (`PAPER2_DATASETS/bonds.md`), options (`PAPER2_DATASETS/options.md`), VOLARE (`PAPER2_DATASETS/volare.md`), daily yfinance (`PAPER2_DATASETS/yfinance.md`) | Verify bond weights and order, all ten option targets and monthly refits. Obtain the VOLARE panel and distinguish point and average forecasts. Daily prices need an agreed universe, dates, adjustments and target before acquisition. |
| Matbench (`PAPER2_DATASETS/matbench.md`) and ProteinGym (`PAPER2_DATASETS/proteingym.md`) | Match the six regressions to supplied folds and MAE. MODNet needs C02. Separate structure-dependent models. Match mutation IDs and position splits per assay. Convolution needs residue features. |

**Nucleotides.** [Adelaide wrote](../PAPERS_LEDGER_STATUS.md#changes-to-the-work-listed-in-the-december-run) “Let's do vector as they are currently done and in this case only let's just try sequences too”. Keep all six names and schedules (`PAPER2_DATASETS/tasks.md`), including vector TATA LightGBM and DNN.

The [loader](../tests/experiments/_shared.py) matches name prefixes and sends both proposed suffixes to vector code. Neither `_per_series` nor `_per_series_tabular` has a registered sweep. Separate the dispatch, searches and caches. Recover held-out chromosomes 20 and 21 and Cohn coordinates (`PAPER2_DATASETS/nucleotide.md`) for source comparisons. The sequence subset, sample size, models and settings remain open. The limit of 5,000 and TATA model choice apply only to existing vectors.

## What must reach the ledger after review?

1. **Check the views.** Match each custom model and view (`PAPER2_DATASETS/implementation.md`) to its source, weights and settings. Match direct and transformed samples, labels, groups and folds. Check clocks, padding, missing values and training-only preprocessing. Build supervised training features out of fold. Change held-out labels and future values separately to test leakage.
2. **Check conversion.** [Automatic conversion](../src/kirby/find_best_hybrid.py) accepts one sequence view. Multiple sequence views need separate transformations per view and fold. Check [all six per-series transformations](../src/kirby/timeseries/transform_per_series.py). Pass dataset metadata for [per-time-step inputs](../src/kirby/timeseries/transform_per_time_step.py), including available lags and dates. Report every missing transformation even when the search succeeds.
3. **Check each approved initial fit.** The [Mac registry](../tests/experiments/papers/model_sweep.py) includes LSST, UCR Crop and RoBo6 in direct and transformed form, preserving the earlier LSST adapter for explicit fits. Registration alone can hold an existing search. After release, follow the five handoff checks (`PAPER2_DATASETS/before_the_sweep.md`) without temporary registration. Verify saved predictions, metric, samples, elapsed time, failures, restart and exact fit keys through [the isolated worker](../tests/test_papers_sweep_smoke.py), audit and report.
4. **Check placement and enrolment.** Adelaide asked for CPU when practical. Verify fits interactively on ARC (`EXPERIMENT_TESTING.md`) first. The [proposed worker](../tests/experiments/papers/resources.py) also allows a named isolated GPU fit on HTC. The [device check](../tests/experiments/papers/sweep_resources.py) keeps CUDA model and encoder settings out of general CPU work. Verify the isolated worker and results on HTC before enabling any production CUDA fits. Preview `extend --all --dry-run` and everything the shared switch would release. Verify planned keys after `extend --all` and read the first production result.
5. **Record Adelaide’s selection.** The [review](../tests/experiments/papers/sweep_selection.py) needs two tested models, one to ten ordered views and separate donors per retained task. Each adapter needs its own verified `search_fits`. Test both models with one feature, a reordered subset and all selected features together. Exclude source-only fits. Preserve failures and explicit cuts. The [review tests](../tests/test_papers_model_review.py) require every score finite. Changed scores, times or settings require fresh review.
6. **Verify the actual search.** [Search input checks](../tests/experiments/papers/search_inputs.py) assume vectors and zero horizon. [The search worker](../tests/experiments/orchestrate/search_unit.py) only records inputs, dispatches augmentation and saves pruned winners for vectors. Verify grouped or walk-forward inner and outer folds, horizon gaps and [full searches](../tests/experiments/papers/full_budget.py). Confirm the [plan](../tests/experiments/papers/plan.py) includes each retained task and applicable [Paper 2 results](paper2.md) independently of initial fits.

**First check unresolved fits.** On 27 December the [Mac check](../tests/test_papers_model_review.py) confirmed that `sweep-report TASK --needs` shows the fold, model, view, metric, limit, attempt time, job, error and log where available. Verify why a completed score and the ledger disagree before running a fit again. The plain report keeps all measurements. An explicit decision on an unresolved fit or on excluding a task still needs recording before the main search. No new fit was released.

## Who chooses the sequence models?

**29 December · training only for [selected tsfresh features with random forest 622](../src/kirby/models/ts_series.py).** On the Mac, missing statistics in a held-out series used replacement values calculated from the other held-out samples. With 60 artificial training samples, the same constant series appeared alone, alongside six samples from the first class and alongside six from the second. The raw values matched. They included 389 missing or infinite statistics out of 777. Changing the other samples changed 38 of 270 selected features for classification and 36 of 261 for regression.

The Mac now uses the minimum, maximum and median of each training feature for replacements. The classification probability was 0.55, 0.51 and 0.65 before the correction and 0.60 in all three cases afterwards. The regression predictions were 0.69403, 0.63194 and 0.78691, then 0.7044 each time. All training features and predictions matched the earlier fits exactly. The check measures dependence on other samples. The effect on dataset scores is unknown.

Only [model 622](../src/kirby/models/ts_defaults.py) changed its fit key among six Full defaults on an artificial LSST plan. Its earlier measurements remain separate from the corrected fits. Its classification and regression model identifiers also changed. The [tests](../tests/test_ts_training_imputation.py) include unseen values, a feature missing throughout training, different sample and feature orders, and reloading. See `independent109a.log`, `isolate109a.log`, `same109a.log`, `identity109a.log`, `identity109b.log` and `select109b.log`. All 29 checks passed. No changes to the F41 scripts or the production worker. Both LSST tasks are still on hold.

**29 December · when model 622 scores views.** The downstream model already distinguished the revised settings. The internal evaluator still used its name alone for dividing the feature budget. A Mac test made the two versions prefer opposite views on purpose. The earlier code kept the old choice without fitting either view again. The fix distinguishes scores used to divide the budget, pruning decisions and saved hybrid scores. It keeps the earlier files.

With two views and two folds, only 622 repeated its four view fits. The database retained all eight original settings. The four settings using 622 received new scores. The unchanged random forest kept all four earlier scores. A repeat used the saved results with no new view fits. The test covered both specifying 622 by name and matching the downstream model. See [the restart tests](../tests/test_ts_training_imputation.py), `eval115prunea.log`, `audit115a.log`, `match115a.log` and `ts115a.log`. The 48 Mac tests passed. This explains how previous scores are handled. It says nothing about actual performance on Crop or LSST.

- **F41.** The [26 December ARC record](../tests/experiments/framework/F41_PANEL_RECOVERY.md) listed 10,584 usable scores of 22,353 eligible configurations. That leaves 11,769 at that reading. The [25 December Mac snapshot](../tests/experiments/framework/F41_VERIFICATION.md) had 10,501. Check the current accepted scores and both queues together before counting any later results.
- **Which models run on ARC?** Prefer ARC CPUs for practical fits. On 27 December the [MASTER check](../tests/experiments/framework/F41_ARC_CONTINUE.md) recorded Spearman 0.022077 for each of two QUANT settings with 50 trees. The fits took 532.67 and 362.12 seconds and each used under 20 GiB. Neither resumed. Verify a saved checkpoint and a new setting before extending that result to longer fits. The recovery command can submit a job. Keep it separate from read-only checks.
- **Failures and resources.** The [26 December checks](../tests/experiments/framework/F41_VERIFICATION.md) recorded 5.042 seconds for an LSST Transformer epoch on ARC and matching FCN predictions after a restart on HTC. Qlib still needs a memory review. For 108 of 216 QUANT settings the training matrix alone needs at least 64 GiB. Check completed months for the option data, earlier FI-2010 claims and RoBo6 memory before retries. Read [F41 warnings separately](chats.md#f41-gpu-failures).
- **Per-series models.** The [28 December lists](../tests/experiments/framework/F41_MODEL_SELECTION.md) use QUANT 386, GRU 84 and quantiles with random forest 620 in both Fast and Full. Full adds ResNet 453, selected tsfresh features with random forest 622 and LITETime 195. The ledger and worker read the same model and internal evaluator settings on LSST, Crop and RoBo6. The three transformed tasks and 39 existing vector tasks matched as well. See `perGrid45a.log`. [Check timing as well as performance](../S_AND_T_IMPLEMENTATION/02_her_decisions.md#default-models-and-evaluators). RoBo6 exceeded the time limits on 453 and 195. Both per-time-step lists remain open.
- **Ledger check on 28 December.** The search used the per-series lists while the ledger expected the older pair and the vector importance methods for LSST, Crop and RoBo6. [Plan](../tests/experiments/papers/plan.py) and [verification](../tests/experiments/papers/search_inputs.py) now read the model and internal evaluator names for the requested search. Both grids retained all 51 listed sequence importance methods. Check F44 before using those lists. The [tests](../tests/test_papers_series_grids.py) cover both searches and preserve explicit model settings. All three transformed tasks and the 39 existing vector tasks matched. See `sGrid37a.log`, `seriesGrid37b.log` with 95 tests passed and `sGrid37b.log`.
- **What remains.** A default list does not select the two models for a particular task. None of the six new registrations currently provides `search_fits`. The search input record currently accepts vector tasks only. The initial single-view fits can be checked separately. Keep the hybrid searches closed pending review and input checks.
- **F44.** [Real comparisons remain unverified](../tests/experiments/framework/F44.md). Choose tasks, endpoints, views, fast models and settings. Check available inner dates, especially FI-2010 and LOBench. Allow 20 minutes per importance method across views per split. Network fitting has a separate limit. Report paired held-out scores, agreement, time and failures. Keep F41 and F44 outside Papers fit counts.

## What remains before pretraining?

**ARC verified 41 of 55 comparisons.** All 41 completed comparisons passed the [specialist audit](codex://threads/01a29807-23ba-7ca0-94ae-4a83d9156b3a) in `/data/stat-ecr/scat9264/papers/remaining_14404929_otnvo3ar/audit.log`. [Nine marked running had timed out](../PAPERS_TONIGHT.md#arc-progress) across hERG IC50 folds 0–4, LogD 2–3, D2 4 and Factor Xa 1. The QM9 build passed its file and header check. The five QM9 comparisons and the nine retries were eligible in the 29 December reading. See [all 55 folds](pretraining_folds.tsv).

- **Order of work.** The 55 comparisons run their own searches. The [Mac scheduling check](#which-pretraining-work-can-start) distinguishes these from the 55 older searches with views left out and the 220 training calculations. Check whether section 1 should hold the latter two when Full is closed.
- **Blueprints.** For each of the [eleven tasks](../tests/experiments/papers/plan.py) verify five independent [comparisons](../tests/experiments/papers/pretraining_searches.py) without augmentation, Mordred, graph kernel or DimeNet++. Derive reduced settings from each fold’s training molecules alone for all eight budgets. “Sure use full” (`PRETRAINING_CHECKS_2026-12-23.md`) selects the full DNN at each fold’s best pruned budget. The code picks the smallest tied budget. Reuse the exact ordered view and feature indices across objectives. Exclude the older 55 searches from this count.
- **Inputs.** ARC passed input checks for all four objectives. Recheck 35,734 exclusions (`PRETRAINING_CHECKS_2026-12-23.md`) across all eleven tasks after any molecule change, especially QM9. Verify list order, hashes and [maximum pIC50 per InChIKey](../scripts/build_pretraining_molecule_list.py) after averaging within each target.

| Verified list size | Losses chosen by Adelaide (`PRETRAINING_ANSWERS_FOR_LEDGER.md`) |
|---|---|
| 1,059,058 ChEMBL 37 molecules | Activity uses MSE. Reconstruction uses one MSE over hidden features only, including binary features. |
| 11,000,000 ChEMBL and ZINC15 molecules | Standardised RDKit descriptors excluding Ipc use MSE. Functional groups use binary cross-entropy with logits. |

- **Shared files.** Edits to `molecular.py`, `find_best_hybrid_molecular.py` or [pretraining_features.py](../tests/experiments/papers/pretraining_features.py) change the cache directory across tasks and both lists. Package versions also matter. Preserve task arrays. [Match encoder files and features](../tests/experiments/papers/check_pretraining_views.py) against the original inputs. Check quota, scratch space, a full 8,192-molecule GROVER block and restart. ARC checked 8,192 × 85 functional group targets in 6.2 seconds. Reuse passed with no unreadable or missing entries.
- **Training remains closed at 0 of 220.** ARC job 14387563 (`PRETRAINING_CHECKS_2026-12-23.md`) checked 512 molecules per list. Verify [readiness](../tests/experiments/papers/pretraining_ready.py) with `audit --pretraining` across all five comparisons before training each task. Check four objectives per fold. Verify [network widths and masking](../tests/experiments/papers/pretraining_inputs.py), including 15%, 30% and 60% hidden, zero plus indicator, training-only scaling, preserved binary inputs and [validation loss per prediction](../PAPERS_LEDGER_QUESTIONS.md#1-how-should-the-worker-average-validation-loss-decided-on-21-december).
- **Restart.** The [worker](../tests/experiments/papers/pretraining.py) saves pretraining progress after each epoch. The [interruption check](#what-repeats-after-a-time-limit) recovered the last complete epoch and every completed task fit on the Mac. Check the same behavior on the first real fold with [changed inputs](../tests/test_papers_pretraining_ready.py) and unchanged inputs.
- **Results.** Only the activity output supplies a score before fine-tuning. Compare all-layer fine-tuning against training from scratch on matching folds at 0.001 and 0.0001, batch 256 and patience 20. [Scale labels](../PAPERS_LEDGER_QUESTIONS.md#2-which-labels-determine-the-mean-and-standard-deviation-for-fine-tuning-and-training-from-scratch-decided-on-22-december) using only samples updating weights. The [Mac worker](#can-the-saved-predictions-reproduce-each-score) saves the ordered predictions and checks each score. Check the first real result on ARC before using `pretraining-report` for the paper.
- **Publication.** The [December comparison](../PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md#1-what-is-being-tested) needs released checkpoints on matching folds. The [November collaborator plan](../PRETRAINING_PLAN_2026-11-27.md) is separate. [Paper 2 inclusion](../PAPER_2_OUTLINE.md#if-the-hybrid-pretraining-works--conditional-nothing-assumed) depends on beating the released models. Matched retraining comes last if time permits. ChemBERTa used 77 million PubChem molecules. With 11 million ChEMBL and ZINC15 molecules, the comparison cannot isolate the objective from source or size.

### Did both searches use the same molecules?

**ARC comparison pending.** The 41 checks above verified the pretraining searches. Each search can finish before its original Pruned counterpart. Comparing the two requires both records.

I exchanged two equal-sized folds for LogD on artificial data. Each search passed its own check, even though the two now trained on different molecules. There is no evidence of this happening on ARC.

The [read-only check](../tests/experiments/papers/pretraining_folds.py) compares labels, groups, ordered training and held-out samples, inner folds and the shared views, including their order, widths and feature values. It expects the pretraining search to leave out Mordred, the graph kernel and DimeNet++. The [private preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) lists differences by task and fold in `report.log`. A completed search missing its input record needs checking. An unfinished search with no inputs yet can wait. This check changes neither search.

The Mac check used 60 artificial samples on each of the eleven tasks. It first found 28 original folds only and 27 pretraining folds only. After both searches had input records it matched all 55 pairs. All 17 [tests](../tests/test_papers_pretraining_folds.py) passed. See `probe87a`, `pairprobe87a`, `pretests87a` and `pairpkg87a` in `ledger_checks_20261224_1324/master26.teNTdglP` on Seagate.

## Which pretraining work can start?

**28 December.** The proposed worker now accepts the exact [ARC queue change](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc). I tested the same ten examples with the original and edited `plan.py`. In the edited version the five pretraining comparisons could run alongside Pruned, Full or the first experiments. In nine examples the first calculation stayed the same. Only the example with an unrelated sweep changed the first choice, from sweep to pretraining comparison.

The edited version reproduced the Mac ordering below. Training the networks remained on hold. The comparison used artificial hERG Ki inputs. No server jobs ran. See `schedNew28a.log` and `schedNew28b.log` beside the Mac list, 8.06 and 7.58 seconds respectively.

**Before the ARC queue change.** A local check on 27 December gave hERG Ki artificial views and search scores and selected Full for pretraining. For each example a 64 GB CPU worker requested work from the ledger. No models were fitted. A waiting job can start other calculations while the ones below are held.

| Work on offer | `1e8bd145` and proposed antibody fix | Mac checkout |
|---|---|---|
| Views ready, Pruned open | Pruned first, five pretraining comparisons held | Pruned first, five comparisons also available |
| Views ready, Pruned closed and no work ahead | Five comparisons available | Same |
| Pruned complete and Full closed with no other work | Five comparisons available | Same |
| Full open with ten checks | Full first, five comparisons held | Full first, five comparisons also available |
| Both papers open on this task after Pruned, Full closed | 13 Paper 2 and 31 Paper 3 calculations available. First claim was N43. Comparisons held. | Same paper counts and first claim. Five comparisons also available. |
| Only pretraining work open after Full | Five comparisons and five earlier searches with views left out available. Comparisons first. | Five comparisons. The earlier searches waited until the comparisons were closed. |
| A model sweep for an unrelated example is also ready | Sweep first | Comparison first |

The [Mac code](../tests/experiments/papers/sections.py) still checks the task’s initial sweep and views. Its 55 pretraining comparisons are independent of the main searches. For training, check the task’s own comparisons, verified inputs, settings, main Pruned searches and Full checks. These are different requirements. This test measures the order of claims with particular settings. It cannot tell when Slurm will start a job, how long training takes or whether a failed comparison has a valid result.

The earlier versions for the antibody review agreed on all ten cases, including turning the extra sweep off and closing the comparisons. Preserve the choice of Full for the pretraining DNN. Reconcile priority separately before installing the rest of the Mac changes.

## Can the saved predictions reproduce each score?

**On 27 December the earlier worker saved 35 scores and no predictions in four artificial examples.** A check substituted 10,000 for one RMSE before saving each result. It tested training from scratch and fine-tuning for all four objectives. It also tested the activity score before fine-tuning. The earlier worker accepted all nine substitutions. Its file check already caught later changes to a saved report.

The [Mac worker](../tests/experiments/papers/pretraining.py) now saves the indices and labels of the held-out molecules once per fold and objective. It checks them against the outer split and source labels. It saves each fit’s predictions in the same order. A [separate calculation](../tests/experiments/papers/pretraining_predictions.py) reproduces RMSE before the worker accepts a result and when the ledger reads it. An earlier verified report stays readable. The report says when it lacks predictions. A replacement preserves the older file.

**What passed on the Mac.** Each example used the real optimizer with 12 artificial pretraining molecules and a task with eight training and two held-out samples. The two learning rates and three fractions gave six fine-tuned scores per objective. The two scores from scratch were shared across fractions. Activity had three further scores before fine-tuning.

| What was checked | Outcome |
|---|---|
| RMSE from saved predictions | 11 of 11 for activity and 8 of 8 for each other objective |
| Difference from the earlier run | 0 for all 35 scores |
| Deliberately changed RMSE, changed prediction or missing predictions | All 105 damaged copies rejected |

The [17 checks](../tests/test_pretraining_predictions.py) also include a different sample order and an earlier result without predictions. The 92 checks in `groupPT3All.log` passed after correcting the [QM9 test](../tests/test_pretraining_task_smiles.py). It had replaced the old reader while the worker used the corrected 3D sample. Reversing the sample fails the revised test. The QM9 loader and the saved sample were unchanged.

**What remains.** See `ptBaseline27a.log` and `ptAudit27a.log` for the local examples. They give no estimate of prediction quality on a real task. The changes are separate from the antibody worker preview. Compare them with the seven ARC pretraining edits before installing. Check the ordered held-out molecules against the first real fold, including the hERG IC50 measurement averages when applicable. Verify predictions, stopping samples, scores and recovery together before counting the training calculation.

### Did pretraining change which features the network saw?

**29 December · Mac check with artificial inputs.** All four objectives used the same ten features in the same order. The example supplied a Full blueprint for D2 and used 12 artificial pretraining molecules, eight training samples and two held out. No group appeared on both sides of the split. Changing the feature order or the internal evaluator stopped the calculation before another fit.

The check interrupted each objective after seven of eight fits on the prediction task. All 28 files kept their contents and modification times. Restarting finished the four remaining fits. The 32 scores and the three extra scores before further training on the activity objective matched the saved predictions exactly. The check ran the optimizer and reused the supplied blueprint. It gives no measure of D2 performance. The comparison with ARC's pretraining files is still outstanding.

## How much FLAb work overlaps?

**29 December · ARC verified 4,746 of 7,020 distinct ProstT5 predictions.** The private report `worker_check_MJ5v4XBw/saved.log` checked the saved files for all four interrupted builds. Each line below counts sequences in one task. A shared sequence counts only once in the total.

| FLAb task | Verified | Still needed | Distinct sequences |
|---|---:|---:|---:|
| Koenig expression | 2,017 | 2,260 | 4,277 |
| Koenig binding | 2,017 | 2,260 | 4,277 |
| Adams expression | 2,387 | 14 | 2,401 |
| Adams binding | 2,362 | 0 | 2,362 |
| All four, counted once | 4,746 | 2,274 | 7,020 |

ARC counted 2,260 repeated requests for missing predictions. Both Koenig tasks have 2,260 missing. Adams expression still needs 14. Adams binding still needs four representation files. The four builds remain unfinished. The [worker check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) left all attempts unchanged.

**28 December · 19:51 UTC on ARC.** The Adams binding log for attempt 2 reported 2,264 saved predictions and the remaining 98 before timeout. The 29 December file check confirmed all 2,362 predictions for Adams binding. The table above includes the other three builds. SaProt and the complete representation files still need checking.

**28 December · Mac inputs.** The four source files matched byte for byte across `kirby_cache` and `kirby_cache_local`. Using the same samples as the worker, I compared the full sequences after removing surrounding spaces, converting to capitals and omitting empty sequences. The two Koenig tasks had identical sets of 4,277 sequences. The Adams tasks shared 2,020. Expression needed another 381 and binding another 342. The two studies had no sequences in common.

That gives 7,020 distinct ProstT5 predictions for 13,317 requests across four builds. The four builds still need separate representation files. Sharing predictions cannot tell us how long those builds will take. The remaining ARC count depends on which files are present and pass verification.

**The [Mac report](../tests/experiments/papers/timeout_progress.py)** retains each build's counts. For multiple FLAb builds that Slurm confirms timed out and that still need SaProt, it counts a missing prediction once across those builds. It checks both the sequence and the saved prediction. If work resumes or a prediction arrives during the checks, the total can be withheld. The [worker check](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc) in `check_worker_7a91a4096b.sh` includes this count. The earlier `check_worker_89e53e966e.sh` did not include it.

**29 December · Mac only.** Two simultaneous builds could both start the same prediction before either saved it. The [updated code](../src/kirby/representations/protein.py) reserves one missing prediction at a time inside a Papers run. Other workers can take the next input. A worker returning to a busy input verifies the saved file or calculates the missing prediction after the previous worker exits. The finished outputs stay in the original order.

In a test with two artificial inputs, two concurrent workers made four calls before the change and two after. Both returned the same values. A separate test interrupted a worker. The other worker finished the missing calculation and verified both outputs. The [tests](../tests/test_papers_antibody_failures.py) use simulated predictions. No ARC saving has been measured. The change is in the [current worker preview](../PAPERS_ARC_NEXT.md#check-the-worker-without-changing-arc). The change needs a worker update on ARC, including a check that the shared filesystem respects the lock across nodes.

**Checks.** The isolated report matched the independent count on the four sources. It left the private files unchanged. With two saved predictions in a small example, the report identified five missing predictions across eight requests. A new prediction left the directory time unchanged on the test drive. Checking the individual files caught the change and withheld the total. All 102 related tests passed. See `overlapRep28a.log`, `flTiming28b.log`, `flGenerated28b.log` and `sharedFLtests28c.log`.

## What repeats after a time limit?

**27 December · Mac check on an artificial task with two restarts.** I stopped a separate process while writing the third epoch with 30% of the features hidden. It left a seven-byte file. The second process loaded the complete second epoch and continued. I stopped that process at the start of the second fine-tuning fit for the same fraction. Neither interruption produced a finished result.

Previously the two fits after hiding 15% ran three times each. The first fit after hiding 30% ran twice. The [updated worker](../tests/experiments/papers/pretraining_task_fits.py) saved the completed fits. It reused two after the first interruption and three after the second. This avoided all five repeated fits. The eleven scores and their predictions matched the uninterrupted example exactly. The eight task training histories, starting weights and stopping splits also matched. See `ptInterruption27a.log` and `ptInterruption27b.log`.

**Limits.** The worker repeats the interrupted pretraining epoch. During fine-tuning or training from scratch, it repeats an unfinished fit. It checks the task inputs, held-out samples, starting weights, settings, worker and individual scores before reuse. The [tests](../tests/test_pretraining_task_fits.py) change these inputs and damage saved fits. No reduction in time on ARC has been measured. Verify all four objectives there. Keep the seven separate pretraining edits intact.

**Another interruption during the [hidden features comparison](../tests/test_pretraining_task_fits.py).** Seven task fits had finished when the eighth stopped. The restarted calculation read all seven and left the saved files unchanged. It retried the eighth and completed the remaining work. The final check read the predictions and verified the scores. This Mac example used artificial inputs. See `groupPTResume.log`.

All 352 local pretraining checks passed on 27 December. The tests include changed task inputs, omitted predictions, interrupted training and comparison with training from scratch. They do not verify the production molecule lists, ARC edits, feature files or training times.
