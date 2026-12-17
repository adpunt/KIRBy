# Papers 2 and 3 ledger plan · 16 December 2026

See [current decisions and open questions](PAPERS_LEDGER_STATUS.md) for the new full search comparison and the queue.

**Check the November run before opening any work.** The [read-only commands](tests/slurm_scripts/runbook/PAPERS.md#check-the-november-run) cover the worker claims, full searches and planned extension.

> “each prediction task requires its own search + whole process”

## Ledger update, 17 December 2026

Adelaide supplied the November ledger and Slurm accounting summaries.
All 41 jobs still marked running ended at the wall.
ARC had 3 short jobs, 9 medium jobs and 17 long jobs.
HTC had 12 long jobs.
The pruned search for `adme_hlm` fold 2 used 2 attempts.
Each of the other 40 units used 1 attempt.

| Step | Completed units in the ledger | Timed-out units still marked running | Pending units |
|---|---:|---:|---:|
| Representations | 39 | 0 | 0 |
| Standard pruned search | 85 | 34 | 76 |
| Fast search | 75 | 0 | 120 |
| Full search | 66 | 7 | 122 |
| Paper 2 | 0 | 0 | 852 |
| Paper 3 | 0 | 0 | 1,196 |
| Noise folds 1 to 4 | 0 | 0 | 799 |

The 226 completed search records still need verification.
The [pretraining handoff](PRETRAINING_LEDGER_HANDOFF_2026-12-17.md) reports 1,710 databases moved to `_stale_input_kind_2026_12_16/`.
The archive location and overlap with the November run remain unverified.
The [full search audit](tests/experiments/papers/full_search_audit.py) reports current and archived files separately.
No earlier search has approval for reuse.
The reduced search check on ARC waits for all 195 standard pruned folds.

The [search log](tests/experiments/papers/search_inputs.py) records the full grid, fold, training and held-out indices, labels, groups and hashes of the views.
New full searches with exclusions use the same record.
The earlier logs lack the view hashes.
The worker checks the complete general grid and saved blueprints for the pretraining search with exclusions.
The [best budget comparison](tests/slurm_scripts/runbook/PAPERS.md#verify-the-best-budget-per-model) covers one model and one budget on an outer fold.
The November `search_full` step stays available for inspection only.
The worker refuses new claims on the November full search.
The [pretraining report](tests/experiments/papers/pretraining_ready.py) checks the counts, files and exclusions against each build.
The [updated handoff](PRETRAINING_LEDGER_HANDOFF_2026-12-17.md) specifies no fixed count after exclusions.
The server check of a real pretraining unit belongs to the pretraining chat.

The [extension check](tests/test_papers_pretraining_extension.py) uses 39 synthetic prediction tasks with the November search counts.
The extension preserves the existing gates, attempts, priorities and claims.
The test adds 55 search units with exclusions and 220 pretraining units.
Both steps stay closed.
An earlier plan reconstructed from commit `2bce829a` projects 877 Paper 2 units, 1,039 Paper 3 units and 800 later noise units.
The projections exclude initial model sweeps.
The real November plan and logs still need a direct comparison.

The [initial model sweep](tests/experiments/papers/model_sweep.py) has no registered prediction tasks yet.
Each finalized task needs its own settings and an implementation for the requested models.
Default model testing and [f44](tests/experiments/framework/F44.md) remain outside the ledger.
The October model pair for `nt_promoter_tata` includes SVM.
The December nucleotide exclusion removes SVM.
The ledger holds the prediction task for Adelaide's second model.
No model defaults or queue priorities have changed.

## Paper 2 additions since the thesis

### Sequence datasets for intake

The [sequence registry](tests/experiments/dataset_policy.py#L390) has 11 datasets with 29 prediction tasks.
Each prediction task needs a separate search and hybrid.
The [vector transformation](tests/experiments/dataset_policy.py#L515) keeps the same prediction task.
The [testing list](S_AND_T_IMPLEMENTATION/02_her_decisions.md#L111) leaves Paper 2 membership open.
None of the 29 prediction tasks appears in the [Papers ledger](tests/experiments/papers/plan.py#L168).

| Dataset and source notes | KIRBy loader | Prediction tasks |
|---|---|---|
| [LSST](PAPER_2_DATASET_SOURCES.md#L138) | [Per-series](src/kirby/datasets/per_series.py#L292) | Astronomical object class |
| [UCR Crop](PAPER_2_DATASET_SOURCES.md#L188) | [Per-series](src/kirby/datasets/per_series.py#L324) | Crop class |
| [BEANS bats](PAPER_2_DATASET_SOURCES.md#L233) | [Per-series](src/kirby/datasets/per_series.py#L365) | Bat identity |
| [RoBo6](PAPER_2_DATASET_SOURCES.md#L274) | [Per-series](src/kirby/datasets/per_series.py#L414) | Rocket body class |
| [Speck32/64](PAPER_2_DATASET_SOURCES.md#L315) | [Per-series](src/kirby/datasets/per_series.py#L477) | 3 tasks, `speck5`, `speck6` and `speck7` |
| [FI-2010](PAPER_2_DATASET_SOURCES.md#L361) | [Per-time-step](src/kirby/datasets/per_time_step.py#L243) | 5 horizons of 10, 20, 30, 50 and 100 events |
| [LOBench](PAPER_2_DATASET_SOURCES.md#L420) | [Per-time-step](src/kirby/datasets/per_time_step.py#L258) | Price direction, `trend_h5_th0.0003` |
| [Qlib CSI300 Alpha158](PAPER_2_DATASET_SOURCES.md#L465) | [Per-time-step](src/kirby/datasets/per_time_step.py#L268) | Stock return |
| [MASTER CSI300](PAPER_2_DATASET_SOURCES.md#L523) | [Per-time-step](src/kirby/datasets/per_time_step.py#L275) | 4 horizons of 2, 5, 7 and 10 trading days |
| [Corporate bonds](PAPER_2_DATASET_SOURCES.md#L585) | [Per-time-step](src/kirby/datasets/per_time_step.py#L292) | Next month's excess return |
| [Goyal–Saretto option panel](PAPER_2_DATASET_SOURCES.md#L644) | [Per-time-step](src/kirby/datasets/per_time_step.py#L299) | [10 return definitions](tests/experiments/dataset_policy.py#L508) |

The [prediction task names](PAPER_2_DATASET_SOURCES.md#L31) cover 7 per-series tasks and 22 per-time-step tasks.
The [f41 model comparison](tests/experiments/framework/F41_SERVER_RUN.md#L63) used a subset of prediction tasks.
The [per-series models](scratchpad/new_dataset_intake/grid_model_options_2026-12-02/final_lists_2026-12-02.md#L17) and [per-time-step models](scratchpad/new_dataset_intake/grid_model_options_2026-12-02/final_lists_2026-12-02.md#L132) are candidates.
Adelaide has yet to choose the fast and full lists.

### Other datasets outside the sequence registry and Papers ledger

| Dataset | Prediction task or scope | Evidence |
|---|---|---|
| [WiSig](NEW_DATASETS.md#L1447) | WiFi transmitter identity | [2 checks of the authors' CNN](NEW_DATASETS.md#L1537). The [view screen](tests/experiments/screen/datasets.py#L612) still needs protocols and models. |
| [DroneRF](NEW_DATASETS.md#L788) | 3 tasks with 2, 4 and 10 classes | [Paper 2 after the view screen](NEW_DATASETS.md#L83). The [6 requested models](scratchpad/precompute_cuts/DECISIONS.md#L960) include SVM. The [5 screen defaults](tests/experiments/screen/datasets.py#L90) omit SVM. |
| [RML22](NEW_DATASETS.md#L1221) | Modulation class | The [benchmark](tests/experiments/benchmarks/b11_rml22_published.py) has a synthetic check. A held-out score on the data remains outstanding. |
| [VOLARE](scratchpad/new_dataset_intake/INTAKE_STEPS.md#L558) | Volatility of stocks, currencies and futures | Earlier finance intake. The [download requires an account](scratchpad/new_dataset_intake/finance_search_summary.md#L19). |
| [MASTER CSI800](scratchpad/new_dataset_intake/INTAKE_STEPS.md#L561) | Stock returns | Earlier finance intake. Only CSI300 has registered MASTER tasks. |
| [Daily yfinance prices](scratchpad/new_dataset_intake/INTAKE_STEPS.md#L583) | Prediction target open | Earlier finance intake. The stocks and years remain open. |
| [Matbench](NEW_DATASETS.md#L330) | [6 regression tasks](src/kirby/datasets/matbench.py#L45) | [Paper 2 membership remains open](PAPER_2_OUTLINE.md#L114). |
| [ProteinGym](NEW_DATASETS.md#L658) | [13 candidate assays](src/kirby/datasets/proteingym.py#L122) | [Paper 2 membership remains open](PAPER_2_OUTLINE.md#L114). |

The [earlier finance notes](scratchpad/new_dataset_intake/INTAKE_STEPS.md#L602) also mention electricity prices, Duke realised volatility and the Shenzhen 2019 order book.
The notes record no approval for those datasets.

### Vector prediction tasks in the Papers ledger

The [Papers ledger](tests/experiments/papers/plan.py#L168) has 39 vector prediction tasks.
The [thesis hybrid dataset table](thesis.tex#L1719) covers 18 of the current prediction tasks.
Another 5 prediction tasks appeared elsewhere in the thesis.

The following 8 sources supply 16 prediction tasks absent from the thesis.
Each prediction task has a separate ledger search.

| Source | Prediction tasks | Ledger names |
|---|---|---|
| QM9 | Dipole moment and polarizability | `qm9_mu`, `qm9_alpha` |
| Adams | Expression and binding | `flab_expression_adams`, `flab_binding_adams` |
| CDR3 flexibility | Heavy and light loops | `cdr_flexibility_h3`, `cdr_flexibility_l3` |
| Anti-coronavirus antibodies | Binding affinity | `abcov_kd` |
| Trastuzumab–HER2 | Binary and three-class binding | `tz_her2_binary`, `tz_her2_multiclass` |
| Nucleotide Transformer Revised | Four histone marks and TATA promoter | `nt_H3K27me3`, `nt_H3K4me3`, `nt_H3K9ac`, `nt_H3K9me3`, `nt_promoter_tata` |
| Genomic Benchmarks | Cohn human enhancers | `gb_human_enhancers_cohn` |
| Doyle plates | Reaction yield | `bh_doyle_plates` |

The [Paper 2 outline](PAPER_2_OUTLINE.md#L111) describes 5 more tasks as outside the thesis.
The thesis used [human microsomal clearance](thesis.tex#L1010), [hERG IC₅₀](thesis.tex#L4626) and [dopamine D2, Factor Xa and Mpro](thesis.tex#L2681) in other comparisons.
The QM9 HOMO–LUMO gap and Buchwald–Hartwig yield appear in the main table.

## ARC progress supplied on 16 December 2026

The progress report at commit `e3a50327` lists all 39 vector prediction tasks.
The report counts 41 running units, 0 failed units and 0 skipped units.
The report gives no scores or per-step breakdown of running units.

| Step | Completed units | Planned units |
|---|---:|---:|
| Representations | 39 | 39 |
| Standard pruned search | 85 | 195 |
| Fast search | 75 | 195 |
| Full search | 66 | 195 |
| Search with exclusions | 0 | 0 |
| Pretraining | 0 | 0 |

Both Adams prediction tasks have zero Paper 3 units in the saved ARC ledger.
The local plan includes both Adams tasks in Paper 3.
The local plan includes 55 search units with exclusions and 220 pretraining units.
The saved ARC ledger contains neither set of units.
The ARC progress report alone cannot verify the model lists in completed searches.

Adelaide wrote “Verify the integration on ARC once all standard pruned folds are complete.”
The reduced search uses the approved conditional expansion up to 3 configurations.
The ARC integration check waits for the remaining 110 standard pruned folds.
The integration check leaves the noise review and queue order unchanged.

## What counts as complete

- [ ] List every dataset and prediction task from the [Paper 2 outline](PAPER_2_OUTLINE.md) and [Paper 3 outline](PAPER_3_OUTLINE.md).
- [ ] Match every applicable experiment and decided setting to the ledger plan, worker, saved result and paper comparison.
- [x] Check separate search files and registered metrics for all 39 vector prediction tasks with synthetic data.
- [ ] Verify label selection, folds, searches, blueprints, downstream models, results and completion on the server for each prediction task.
- [x] Check independent searches on synthetic inputs for 3 QM9 properties and both Adams tasks. Finishing one prediction task leaves the other tasks available.
- [x] Repeat the synthetic check after a worker restart. Results for another prediction task or fold fail validation.
- [x] Separate source names from prediction tasks in `ledger.py audit --verify`. Check the overlap before counting searches.

The isolated ledger has the following coverage. Server coverage remains unchecked.

- Paper 2 has 39 vector prediction tasks. The [source list](tests/experiments/papers/audit.py) groups the 39 prediction tasks under 21 source names.
- Paper 3 shares 30 of those prediction tasks under 16 source names, including 3 QM9 properties and both Adams prediction tasks.
- MoleculeACE has 30 additional benchmark prediction tasks across 29 target identifiers. CHEMBL237 has separate Ki and EC50 tasks. The outline names the comparison with the supplied flags.
- The sequence registry has 7 per-series prediction tasks and 22 per-time-step prediction tasks. Admission to the ledger waits for Adelaide.

## Before changes

- [ ] Read and report finished results first. Check the cliff classifier sweep and saved results by target, including combined training.
- [x] Check the [Paper 3 handoff](PAPER3_IMPLEMENTATION/07_progress.md) and [per-series and per-time-step progress](S_AND_T_IMPLEMENTATION/07_progress.md) for work in progress.
- [x] Leave reduced search, cutoff investigations and unfinished cliff settings with the chats handling each question.
- [x] Flag the check requiring 2 models to the reduced search chat. The reduced search now accepts every registered model on Factor Xa and Mpro.
- [x] Coordinate with the Paper 3 implementation chat before changing experiment code. Preserve [all search caches](PAPER3_IMPLEMENTATION/ARC_SEARCH_LOCATIONS.md).

## Paper 2 vector prediction tasks

Check vector prediction tasks independently of pretraining and sequence experiments. The order below gives no new queue priorities.

- [x] Compare the outline with `plan.py` and `worker.py` for `c03`, blueprint transfer, the CGR comparison after `b10`, MODNet feature scores and hybrid features.
- [x] Check the scaffold hybrid and both shared vector experiments. Keep the generator scoring comparison and trastuzumab enrichment separate until confirmed.
- [ ] Check `c02` metrics and mutation counts, `c04` coverage, `c16` budgets, `c21` without augmentation and held-out results in `s03`.
- [x] Trace `meta_learner_own_hybrids.py` and `meta_learner_summary.py` through the worker, comparison and `c11`.
- [ ] Check all candidate models, the minimum of 500 samples, feasibility of 5 inner folds and selection of exactly 5 models.
- [ ] Show Adelaide the `c02` scores and hours per prediction task before selection for the meta learner.

## Paper 2 pretraining

- [x] Compare the [pretraining handoff](PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md) with each worker input and output for 11 prediction tasks, 4 objectives and 5 folds.
- [x] Check missing inputs, changed exclusions and incomplete saved searches before a claim. Verify the scores against the current DNN search on restart.
- [ ] Check exclusions across all 11 prediction tasks before building either molecule list. Verify both list lengths and the pActivity labels on the server.
- [x] Apply Adelaide’s 17 December decision to standardize continuous features throughout and preserve binary features.
- [ ] Confirm the source files, losses and further training settings with Adelaide. Leave both steps closed.
- [ ] Read the separate server check from the pretraining chat. Confirm the saved blueprint uses the matching outer fold.
- [x] Trace pActivity labels from source to training. Check which objectives can use a list containing only SMILES.
- [x] Check the search without `mordred`, `graph_kernel` and `dimenetpp` against the intended prediction tasks.
- [ ] Check saved selections, checkpoints, memory, disk space and restarts. Compare training from scratch with published checkpoints where specified.
- [ ] Verify which comparisons require scores before and after further training. Leave open settings for Adelaide.

## Paper 3 and the noise review

- [ ] Verify every experiment against the outline and [noise grid](PAPER_3_NOISE_EXPERIMENTS.md). Check `mmpdb` and `grouped_flip` on the server.
- [ ] Identify earlier results computed with a strict cliff cutoff. Recompute affected results with equality included while preserving searches.
- [ ] Check distances in `s01` and `s02`, coefficients in `s05`, budgets in `s08`, timing of `s09` and weights in `s10`.
- [ ] Check all 5 hybrids and supporting single representations. Check recovery after missing results arrive.
- [ ] Verify applicable noise conditions, levels, repetitions and controls for each prediction task. Distinguish failures from inapplicable conditions.
- [ ] Check the standard cleanup run before the variant cleanups run. Check Adelaide’s selections before running variants.
- [x] Verify fold 0 comes first for hERG Ki, Caco-2, QM9 gap and LogD. Keep folds 1 to 4 at the back of the queue.
- [x] Test the order through both general workers and workers requesting a particular step. Check other work remains available during review.
- [x] Check `check_noise.py` and `review_fold0.py` against the [fold 0 walkthrough](NOISE_GRID_CUT_WALKTHROUGH.md) and [remaining evidence needed](NOISE_GRID_MORE_DATA_NEEDED.md).
- [x] Require current fold 0 results for every expected comparison. Compare treated and untreated scores on identical damaged labels in each prediction task’s own metric.
- [ ] Show gains separately by experiment, noise condition, noise level and setting. Report spread across refits separately.
- [ ] Stop for Adelaide’s cuts before changing the grid for later folds.

## Paper 2 per-series and per-time-step prediction tasks

- [x] Read the existing `f41` server results first. Report model scores and hours separately for sequence classification and sequence labelling.
- [x] Plan separate framework experiments for importance methods, including applicable vector methods at each time step. Keep framework experiments outside the main search.
- [ ] Compare fast tier and full model lists, configurations and internal evaluators separately for each task type. Check inner folds for FI2010 and LOBench.
- [ ] Present each candidate with a measurement or “not measured” and one recommendation per open setting. Stop for Adelaide’s choices.
- [ ] Add each prediction task only after Adelaide finalizes the dataset and settings. Dataset-specific views and models remain outside this work.

## Before any submission

- [ ] Check each step through the actual ledger and worker in a separate run folder. Keep normal settings and existing search caches.
- [x] Check holds, failed units, retries, restarts and the limit of 4 attempts per unit. Check `see_every_kind.py` includes the meta learner and loads ledger state.
- [x] Record skipped checks and timeouts separately from passes. Time-box local checks to a few minutes each, one heavy job at a time.
- [ ] Give Adelaide server smoke commands following the [server runbook](tests/slurm_scripts/runbook/SERVER_ENVIRONMENT.md). Include server-only checks and both known Mac LightGBM crashes.
- [ ] Inspect saved results and failed unit logs. Repeat failed checks after fixes. Only Adelaide runs server commands.
- [ ] After smoke checks pass, use current `queue_ledgers.py check` or `where_to_submit.sh` output to choose partitions and wall times.
- [ ] Preserve queue priorities unless Adelaide approves a change. Use `extend --all` for an existing ledger.
- [ ] Report units by step, causes of failures, waiting jobs by partition and unusual scores in each prediction task’s metric.

## Outstanding comparisons and settings

| Outline or decision | Current ledger or code |
|---|---|
| Paper 2, c03 | No ledger unit. Prediction tasks, grouping and minimum dataset count for Spearman remain open. |
| Paper 2, blueprint transfer | No ledger unit. Each source and target pair needs the shared models and both searches. |
| Paper 2, CGR comparison | No ledger unit. The outline requires the reaction screen first. |
| Paper 2, MODNet | No ledger unit. The outline requires Matbench c02 results on the server first. |
| Paper 2, generator scoring and trastuzumab enrichment | Both are tentative. Neither runs. The generator comparison has two descriptions of the random matrix. |
| Paper 2, c16 and c21 | Units wait for the corresponding model settings or augmentation choices. |
| Paper 2, meta-learner | The worker and comparison exist. Prediction tasks and the learner list await Adelaide. No c02 selection has been made. |
| Paper 2, sequence classification and sequence labelling | The main ledger has no sequence units. Fast tier, full lists, importance methods and finalized tasks remain open. |
| Per-time-step inner folds | Commit `10bdad4d` allows fewer inner folds on short training periods. The framework check reports any shortfall and stops before fitting. |
| Paper 2, pretraining | All 11 prediction tasks have a DNN. Only the activity objective yields a single output before further training. The other 3 objectives have no rule for mapping multiple outputs to one label. |
| Paper 3, ChEMBL | The measured gap includes 2.000 log units. The existing comparison ignores measured gaps from 1.000 to below 2.000 log units and uses 1.500 log units for predicted gaps. The latter rules have no separate confirmation here. |
| Paper 3, earlier results | The result checks reject earlier strict comparisons. Recalculation, the cliff sweep and current server coverage remain unverified. |

## Local checks, 16 December 2026

| Check | Outcome |
|---|---|
| [f44](tests/experiments/framework/F44.md) | 52 tests passed. The single-view tests used synthetic LSST sequences and synthetic 12-month windows for corporate bonds. Zero weights on synthetic views produced equal allocation warnings. |
| Pretraining and feature hiding | 98 tests passed. The synthetic checks covered DNN losses, gradients, transfer of weights and restart for 4 objectives. No weights were trained in these checks. |
| Ledger, workers, queue and paper comparisons | 315 tests passed. The checks excluded the [2 known Mac LightGBM crashes](IMPLEMENTATION_WORKFLOW_2026-12-16.md) and the ledger rewrite test. |
| Caco-2 through the actual worker | All 15 representations passed. All 4 search checks timed out. No search result was available for a score check. |
| Server | The [ARC report](#arc-progress-supplied-on-16-december-2026) covers vector searches. The copied cliff sweep folder was empty. The per-time-step results contained only part 0 of 6 for corporate bonds. |

The first 465 local tests do not establish server readiness.
Later checks overlap the first checks.
The Paper 2 vector and ledger checks passed 124 tests.
The noise review passed 24 tests.
The reduced search passed 6 tests using synthetic searches, including 195 fold databases for 39 prediction tasks.
The pretraining and ChEMBL checks passed 126 tests before the last change to the exclusions.
The combined rerun reached the local time limit after 15 tests passed.
The separate input and worker rerun reached the local time limit after 2 tests passed.
Pytest reported a temporary directory cleanup error during interruption.
All 11 input checks passed with synthetic files in memory, including changed exclusions across prediction tasks and molecule lists.
The worker restart checks on disk remain unverified after the exclusion change.
The isolated ledger checks are separate from the production ledger.
The [server instructions](tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md) need the current code on the server.

## Current work, 16 December 2026

- The new framework experiment is [f44](tests/experiments/framework/F44.md). The [report](tests/experiments/framework/f44_analyse.py) compares held-out scores, feature scores and seconds.
- The first draft in commit `10bdad4d` predates f44. Use the numbered files together. No default model list has changed in this work.
- Synthetic checks cover restarts, timeouts and metric direction for all 29 registered prediction tasks. The [workbook](tests/experiments/framework/f44_workbook.py) separates scores, timings, agreement and failures.
- No per-series or per-time-step model has run locally for this experiment.
- The registry expands to 51 per-series and 45 per-time-step combinations of importance method and network. The counts include the 3 vector methods on individual time steps.
- FI-2010 and LOBench still lack enough days for the first inner training and validation split. MASTER needs separate sample selection inside every training fold.
- `f41` is the separate model comparison. Only saved server files have been read. The copied corporate bonds file contains 16 configurations.
- The copied server model scores and timings are in `/Volumes/seagate/papers_ledger_20261216/Server_model_scores_2026-12-16.xlsx`. No defaults changed.
- The raw LSST view has 6 features. The raw corporate bonds view has 81 features. Task, view, model, budget and training settings for f44 remain open.
- [The isolated worker checks](tests/slurm_scripts/see_every_kind.py) now use the Papers worker. The `worker-smoke` command copies settings into a fresh run and leaves the live pointer unchanged.
- The local Caco-2 check found 15 of 15 representations. The pruned search reached the 150-second limit during single-representation fitting.
- The fast search, full search and full search with exclusions each reached the 120-second limit. No completed search score is available from these checks.
- The isolated ledger lists 877 Paper 2 units, 1,039 Paper 3 units, 220 pretraining units and 800 later noise units.
- The later noise units wait for the 124 expected fold 0 units across the 4 representatives. Other runnable work takes priority over the later noise units.
- The ChEMBL comparison now reads each prediction task’s registered search. D2 uses DNN and SVM. Factor Xa uses SVM, LightGBM and DNN. Mpro uses LightGBM, RF and DNN.
- Reuse requires the same folds, molecules in order, labels, groups, representations and RMSE. Earlier generic results fail validation. The cliff definition includes a gap of exactly 2.000 log units.
- Pretraining builds representations and targets in batches. The 11,000,000-molecule list at 2,000 selected features needs 88 GB for one matrix alone. Server disk space needs a fresh check.
- Pretraining still needs verified molecule lists, losses and further training settings. The comparison with training from scratch remains open.
- The CPU and GPU session checks require a measured start time. Simulated checks passed. No live queue information is available here.
- The reduced search chat recorded the selected expansion to at most 3 configurations in [clean_cutoffs.md](PAPER3_IMPLEMENTATION/clean_cutoffs.md). The fold 0 decision on the noise grid remains separate.
- The worker and the crash check require every registered model to finish the latest search attempt. Saved general scores must cover all 8 budgets for each model.
- The kNN check covers 6 budgets. The similarity check covers 8 budgets where the objective is defined. The registry records 7 prediction tasks with undefined similarity.
- The saved server model scores come from f41. The new importance tests used synthetic inputs and stand-ins.
- The server checks remain outstanding. No submission has been made.
