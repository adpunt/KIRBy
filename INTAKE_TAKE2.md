# Intake, take 2

One section per dataset. Each section is written by a separate Claude chat. Codex then implements from
this document. The older version is `scratchpad/new_dataset_intake/INTAKE_STEPS.md`. Her words: "Intake
steps are wildly outdated, but I'm sure they contain some useful information".

## Her brief, verbatim (2026-12-16)

Every dataset section answers this brief in full. Nothing in it is shortened.

> Take a look at the S and T documentation
> Figure out which category this dataset belongs to
> It should be mostly wired in already (I think?)
> There's three things I need, and the research results and work you did with intake step shuold help inform these
> I expect you to use a workflow with agents to get the answers I want and to do everything thoroughly
>
> 1. Figure out which models to add - for every dataset, I need two "best" (or best within computational reason) models to test with. I have defaults, but this is where I can get creative. Or better yet, test the same models that the external source(s) that I'm comparing against use. I am MAKING THESE UP please I beg of you do not actually implement these. Let's say I have default time series models - a CNN and QUANT. But I'm looking at something image-related, and other papers that look at it use ResNet which for the purposes of this example are not in the default full or fast tier list. That list hasn't technically been defined, but I'm less focused on that and more focused on what models work for this dataset. PLEASE consider all the possibilities for that defualt list - it was made with this question in mind across many datasets. But they beyond that list - what else is there? This is where I need you to use agents - to PROPERLY read the source code/documentation and make sure the right models with the right settings are being tested. This initial sweep should be part of the experiments ledger. After that sweep, we'll do a check-in and I'll select the two models I want to proceed with for paper 2 (I may just cut the dataset or prediction task if it's not looking good or if there's no room for the hybrid to improve)
> 2. Additional views - here's where I did a TON of research. PLEASE do not loose it. This is the CORE of why the hybrid works. I was going to say the more views the better, but that's not necessarily true. Its the diversity of views and their features which addes richness to the problem at hand. My research outputs SHOULD have this information. If they don't, please let me know. But if they do, specify those views and all necessarily implementation details in the doc. Again, I expect agents to comb through the relevant documentation (my research output + the relevant sources) to ensure this happens
> 3. Sanity check to make sure the wiring is right. Is the dataset being used how it was intended? Do the splits match those of the source material, where applicable? Are the preprocessing steps correct? You need a side-by-side comparison of the source material to that dataset's loading code in KIRBy

## The standard every section meets

Her words, 2026-12-16: "A codex chat SHOULD be able to look at INTAKE_TAKE2.md and immediately be able to
implement it without much else". So each section is an implementation brief, not a report:
- Every model and view says which file it goes in, which existing function or class it reuses (file:line),
  and every setting with its value. Nothing is left for Codex to look up in a paper or a repository.
- Every change to KIRBy's loading code is written as the change: the file, the function, what it does now,
  what it must do.
- The sweep says how it enters the experiments ledger, which command runs it locally, the time limit per
  fit, and the published score each result is checked against.
- A setting she has not decided is written as "open", with its candidate values. Codex does not choose it:
  the code takes it as a named input with no default, and the sweep covers every candidate value.
- Anything nobody opened says "not checked".

The shared section "How to implement a dataset section in KIRBy" below says where models, views and
ledger entries go, so the dataset sections do not repeat it.

## What every dataset section contains

Sources to read first: `S_AND_T_IMPLEMENTATION/` (category S is grid-based input with one label per sample;
category T is grid-based input with one label per time step), the older `INTAKE_STEPS.md`, and her research
output for the dataset.

0. **Category and wiring state.** S, T or vector, with the line of the S and T documentation that lists the
   dataset. What KIRBy already loads for it, with file:line.
1. **Models for the initial sweep.** The sweep is part of the experiments ledger. After it, she picks the two
   models for Paper 2, or cuts the dataset or the prediction task (not looking good, or no room for the
   hybrid to improve). The models are only written here, never implemented by the chat. Three lists:
   - every model in her default and candidate lists, each checked for whether it fits this dataset;
   - the models the external source(s) used, with the settings read from their code or documentation;
   - any other models used on this data or this kind of data, beyond both lists.
   Each model has its exact settings, its source, and its measured cost or "not measured".
2. **Additional views.** Every view from her research, with all implementation details and its source. The
   point is diversity of views and features, not count. If her research does not cover the dataset, the
   section says so.
3. **Wiring check.** A side-by-side table: the source material against KIRBy's loading code, for how the
   dataset was meant to be used, the splits (where the source has them) and each preprocessing step. Each
   difference is written as two things that disagree. From the older `INTAKE_STEPS.md` (Part 1, still
   to be checked against the current code): no dataset changes the split code, so the section says which
   samples must stay together (the groups), translated from the source's own splitting, and whether a preset
   split can be replicated. It also names the published score each sweep result is checked against.

## How to implement a dataset section in KIRBy

Read from the working tree on 2026-12-16, branch `similarity-metrics-study`, by an agent that opened every
file cited; nothing was run. 33 files carry uncommitted edits from other chats, so line numbers in those
files will move.

### 0. Open before anything is built: no ledger has a unit that runs a model sweep

Her brief says the initial model sweep is "part of the experiments ledger". Two ledgers exist, and neither
has a unit that scores candidate models one at a time:
- `tests/experiments/orchestrate/` registers every per-series and per-time-step entry through `build_st_row`
  (`orchestrate/plan.py:481-519`). Each row's only unit is `search_f{fold}` (`orchestrate/plan.py:190`), a
  full hybrid search with the downstream models listed in `tests/experiments/decided_grid.json`.
- `tests/experiments/papers/` refuses any name not in `PAPER2_DATASETS` (`papers/plan.py:540-543`), which
  holds the 39 vector prediction tasks only (`papers/plan.py:168-190`).

The documents disagree about which one is "the experiments ledger". `S_AND_T_IMPLEMENTATION/07_progress.md`
("Decided by her in this chat, 2026-12-16") says `tests/experiments/orchestrate/`, not `papers/`.
`HANDOFF_PAPER3_LEDGER_2026-12-15.md` and `PRETRAINING_PLAN_2026-11-27.md:647` say `tests/experiments/papers/`.
Her words (`PAPER3_IMPLEMENTATION/01_her_prompts_verbatim.md`): "The experiments ledger is the framework in
charge of getting all of the results in that paper 3 outline needs / It also handles paper 2".
`PAPERS_LEDGER_PLAN_2026-12-16.md` says: "Add each prediction task only after Adelaide finalizes the dataset
and settings." Open: which ledger the sweep goes in, and what unit kind it is. Codex does not choose; if a
dataset section does not say, Codex stops and asks.

The only code that scores candidate models one at a time is f41 (`tests/experiments/framework/
f41_per_series_model_scores.py`, `f41_per_time_step_model_scores.py`): the authors' split once, no folds, in
no ledger. Her words in that header: "Never carry 'one split, no folds' into src/". f41 is read for settings,
never edited and never imported.

### 1. Registering and loading a dataset

**Registry entry (every kind).** A `DatasetInfo` (`src/kirby/registry.py:56-69`) in `DATASET_REGISTRY_DATA`,
`tests/experiments/dataset_policy.py:242`. Fields: name, task_type (`classification`/`regression`), metric,
lower_is_better, domain, input_kind (`vector`/`per_series`/`per_time_step`), n_samples, notes.
`verify_registry` (`registry.py:321-379`) raises on an unknown domain (list at `registry.py:47-49`), unknown
input_kind, or a metric direction that disagrees with the metric table. One entry per prediction task.

**Per-series (one label per sample).** A loader in `src/kirby/datasets/per_series.py`, modelled on
`load_lsst` (`:292-319`) or `load_robo6` (`:414-472`), ending in `_result(...)` (`:261-287`), which returns:
- `'reps'`: `{'raw': array}`, shape (samples, time steps, features), float32. Stored (samples, features,
  time steps) arrays are transposed once (`:311`); a univariate series gets a feature axis of 1 (`:350`).
- `'labels'`: shape (samples,), coded 0..K-1 by `class_codes` (`:221-242`).
- `'task_type'`: hard-coded `'classification'` (`:274`); a per-series regression task changes that line.
- `'groups'`: the only input to the fold split. One group per sample (`:313`, `:521`), a metadata column
  (`:383`, `:460`), or an input with no default checked by `_check_groups` (`:245-258`).
- Also `'input_kind'`, `'period'`, `'n_classes'`, `'class_names'`, `'domain'`, `'dataset_name'`, `'source'`,
  `'source_preprocessing'`.

Then wire the name in four places:
1. A branch in `load_per_series` (`per_series.py:535-556`) and the name in `PER_SERIES_DATASETS` (`:158`).
2. `_PER_SERIES_DATASETS`, `tests/experiments/_shared.py:4549` (load branch `_load_data_impl`, `:5756-5787`).
3. `ALL_FOLDS_DATASETS`, `_shared.py:4232-4259`.
4. A rule in `PREPROCESSING_RULES` (`src/kirby/timeseries/preprocess.py:293`) and in `LABEL_RULES` (`:1666`).
   `_rule_key` (`:417`) raises for a dataset with no rule.

A loader setting with no default arrives as `load_data(..., loader_kwargs=...)` (`_shared.py:5041-5074`).
The ledger path (`search_unit.py` → `noise_helpers.load_noise_data`) passes no `loader_kwargs`, so a ledger
run cannot supply one. `_finalize_load_data` (`_shared.py:4971-5038`) raises if the loader's input_kind or
task_type disagrees with the registry.

**Per-time-step (one label per time step).** A `PerTimeStepEntry` in `_build_entries`,
`src/kirby/datasets/per_time_step.py:241-319`: panel folder under `$GRID_DATA_ROOT/grid_t_data` (`:138-141`),
`label_file`, `task_type`, `n_steps` (look-back window), `window_rule` (`present`, `session_present`,
`calendar_ffill_bfill`), `label_horizon` (periods), `period_unit`, `class_codes`. The panel is X.npy
(entities, time steps, features) with NaN labels where there is none; each labelled (entity, time step) is
one sample (`_build`, `:742-799`). `'reps'` is `{'raw': WindowedView}`, never gathered; `'groups'` is each
sample's period. Wire: `_PER_TIME_STEP_ENTRY_BY_DATASET` (`_shared.py:4556-4570`; load branch `:5789-5823`),
`ALL_FOLDS_DATASETS`, a preprocessing rule (`preprocess.py:293-404`, matched by panel name prefix
`:405-434`) and a label rule.

**Vector.** A branch in `_load_data_impl` (`_shared.py:5107`; branch order `:5162-5756`; an unknown name
falls through to the SMILES loader, `:5826-5846`) returning `'reps'` {view name: (samples, features)},
`'labels'`, `'groups'`, `'task_type'`, `'domain'`, `'augmentations'` (example: antibody branch `:5740-5753`).
Plus `DATASET_REPS[name] = {'general': [view names]}` in `tests/experiments/complexity/complexity_helpers.py`;
`load_noise_data` raises without it. Non-chemistry vector benchmarks (DroneRF, WiSig) go through the screen
ledger instead, `tests/experiments/screen/datasets.py` (contract `:1-30`, one Spec class per dataset).

**Folds and seed.** `DEFAULT_N_FOLDS = 5` (`src/kirby/find_best_hybrid.py:4669`), read by
`orchestrate/plan.py:268-270`. `search_unit.py:99-102` takes `--fold` (required), `--n-folds`, `--seed`
(default 42). Outer split: `nested_cv_outer_folds` (`find_best_hybrid.py:12514`). Splitter:
`_make_cv_splitter` (`find_best_hybrid.py:5157-5240`): per-time-step `WalkForwardGroupSplit(n_splits,
gap=label_horizon)`, 5 folds (`timeseries/walk_forward.py:30`), no gap default, inner splits
`shrink_to_fit=True`; per-series and vector classification `StratifiedGroupKFold(shuffle=True,
random_state=seed)`; regression `GroupKFold`. No random split anywhere (`_shared.py:2814-2883`). No dataset
changes the split code; a dataset decides only its groups.

### 2. Adding a model

**Per-series and per-time-step models go in `src/kirby/models/ts_defaults.py`, never `DEFAULT_MODELS`**
(a `DEFAULT_MODELS` entry with tier `fast`/`full` is fitted on every vector dataset, `ts_defaults.py:13-17`).
1. The estimator in its own file under `src/kirby/models/` (beside `ts_fcn.py`, `ts_quant.py`, `ts_lstm.py`,
   `ts_lightgbm.py`), with `fit(X, y, groups=None, sample_weight=None)`, `predict`, and for classification
   `predict_proba` and `classes_` (example `TSFCNClassifier`, `ts_fcn.py:177-193`). X is a (samples, time
   steps, features) array or a lazy `WindowedView`: never `np.asarray` it; read with
   `ts_common.gather_rows` / `WindowFeed` (`ts_common.py:85`, `:180`). Train networks with
   `ts_common.train_network` (`:239-275`), device from `select_device` (`:174`), classes with `ClassCoding`
   (`:139`), her kernel rule with `ts_kernels.fit_kernel_windows` (`ts_kernels.py:85`), early-stopping
   holdout with `ts_common.validation_rows` (`:373`).
2. A factory pair and an entry in `PER_SERIES_MODELS` or `PER_TIME_STEP_MODELS` (`ts_defaults.py:133-155`):
   `classifier`, `regressor`, `tier='placeholder'`, `input_kind`. Name → constructor:
   `_resolve_models` → `_model_spec` → `_build_named_model` → `ts_defaults.build_model`
   (`find_best_hybrid.py:4048-4130`; `ts_defaults.py:237-260`). `MATCH_MAP_ADDITIONS` (`ts_defaults.py:164`)
   makes the model its own internal evaluator. The name is in every cache key, so a model with different
   settings gets a new name (as `lightgbm_per_time_step` vs `lightgbm`, `ts_defaults.py:144-148`).
3. A model runs in a search only if the dataset's entry in `decided_grid.json` lists it. That file is
   generated: edit `tests/experiments/build_decided_grid.py:318-401`, then run
   `python tests/experiments/build_decided_grid.py`. Changing the lists at `ts_defaults.py:172-187`
   changes every per-series and per-time-step dataset.
4. Interval models: KIRBy has only QUANT (`ts_quant.py`, aeon `QUANTTransformer`, 200 trees). f41's
   catalogue is the reference for settings, ported never imported: `f41_per_series_model_scores.py:377-484`
   (`MODELS`, `make_interval` `:1129`, `build_network` `:575`), `f41_per_time_step_model_scores.py:555-725`.

**Settings.** Only `epochs` and `label_horizon` reach a model from a search (`find_best_hybrid.py:11262-11279`;
`_kept`, `ts_defaults.py:113-130`; evaluators via `hybrid.set_ts_evaluator_settings`, `hybrid.py:3040`).
The ledger path passes no `epochs`, so a ledger run trains for each class's own value (FCN 2,000,
`ts_fcn.py:51`; LSTM 200, `ts_lstm.py:55`). Every other setting is a constructor default in the model file;
a different value means a different name.

**Per-fit time limit: none in KIRBy.** `train_network` dropped f41's time box (`ts_common.py:253-256`).
f41's is `--max-seconds-per-fit S`: a network stops after the epoch that passes S, and a fit still running at
S + 300 s is killed (`f41_per_series_model_scores.py:44-52`). The only clocks in `src/` are on importance
(`src/kirby/importance/ts_deadline.py:44,47`, 20 minutes).

**Vector models.** `DEFAULT_MODELS` (`find_best_hybrid.py:3550`) with `regressor`, `classifier` and a tier;
`fast`/`full` run on every vector dataset, `extra`/`off` by name only (`:3802-3824`).

### 3. Adding a view

- A view is one key of the loader's `'reps'` dict; the key is its name. The hybrid's view list is
  `DATASET_REPS[name]['general']` in `complexity_helpers.py` (per-series and per-time-step entries get
  `['raw']` for both names, `:759-797`).
- **Flag off:** an extra grid view is another 3-D array under a new key, added to that `'general'` list. A 2-D
  view raises at `check_input_kind` (`find_best_hybrid.py:150-198`). Width is `shape[-1]`, selection is
  `X[..., idx]` (`find_best_hybrid.py:100-114`). Not checked: whether two grid views with different numbers of
  time steps can be joined on the last axis. The per-series and per-time-step load branches ignore
  `rep_names` (`_shared.py:5768-5771`, `:5808-5812`).
- **Flag on** (the `_tabular` suffix, `dataset_policy.py:546-600`): exactly one grid view is turned into one
  vector view per row of her table (`tabular_transformation_views`, `find_best_hybrid.py:1839-1938`); more than
  one grid view raises ("Hand the raw view alone", `:10419-10425`). An extra 2-D view passes (`:179-180`).
  Rows: `PER_SERIES_TRANSFORMATIONS` (`timeseries/transform_per_series.py:63-70`: quant, tsfresh all, TSF set,
  tsfresh selected, catch22, signatures) and `PER_TIME_STEP_TRANSFORMATIONS`
  (`timeseries/transform_per_time_step.py:86-99`: the same six plus lagged targets and calendar variables).
  A new transformation is a new row plus a branch in `per_series_transformation` / `per_time_step_transformation`
  (`transform_per_series.py:110-132`; `transform_per_time_step.py:143`), as a `VectorView` factory
  (`transform_per_series.py:135-169`).
- Size check: `max_feature_matrix_gb` from `dataset_policy.transformation_settings` (`:636-687`), job memory
  from `SLURM_MEM_PER_NODE` or `KIRBY_JOB_MEMORY_GB`, raises if neither is set.
  `python tests/experiments/st_transformation_sizes.py --job-memory-gb <n>` prints which rows fit.
- Vector datasets: a (samples, features) array in `'reps'`, listed in `DATASET_REPS[name]['general']`;
  augmentation views under `'augmentation'` (`_shared.approved_rep_pool`, `:4705-4745`).

### 4. Ledger, units, commands, results, timeout

What exists today in `tests/experiments/orchestrate/` (the ledger question in part 0 is open):
- `build_st_row` gives each row a `complexity` step with `search_f0`…`search_f4` only. The 58 per-series and
  per-time-step names are kept out of `dataset_roster` (`orchestrate/plan.py:231-236`); her words,
  `orchestrate/plan.py:199-201`: "these new datasets should not be run in the experimental ledger quite yet".
- Experiments that cannot take grid input are skipped with a reason, `dataset_policy.experiment_skip_reason`
  (`:1182`, tables `:1101-1180`).
- Server: `python tests/experiments/orchestrate/ledger.py --run <run root> init --no-pointer --no-opig
  --no-cross --datasets <names>`, then `bash tests/slurm_scripts/worker.sh --dataset <name> --experiment
  search_f0 --one-stage` inside one `srun ... --pty /bin/bash` shell
  (`S_AND_T_IMPLEMENTATION/09_server_smoke_lines.md` section 3, written before commit 10bdad4d).
- Local, one unit: `KIRBY_JOB_MEMORY_GB=<n> python tests/experiments/orchestrate/search_unit.py <name> --fold 0`
  (memory only needed for a `_tabular` name; set `GRID_DATA_ROOT` / `KIRBY_BENCHMARKS_DIR` if the data is not
  under `/Volumes/seagate`).
- Local, through the ledger: `KIRBY_RUN=<run root> python tests/experiments/worker.py --dataset <name>
  --experiment search_f0 --one-stage` (`--dry-run` prints the unit, `worker.py:104-121`).
- Local, one outer fold outside any ledger: `python tests/experiments/st_smoke.py --mode S --out DIR`
  (`--crash-check --minutes N` narrows the grid and is not a score).
- Results: a `search_f` unit writes no result file (`orchestrate/plan.py:398-401`); it stores per-fold searches
  in the result store under `$KIRBY_CACHE_DIR`, namespace `ocv{n}f{fold}s{seed}`. Logs:
  `<run>/logs/<row>__<step>__<unit>.log`.
- Unit timeout: none by default; both workers take `--unit-timeout` seconds (`tests/experiments/worker.py:121`;
  `papers/worker.py:308`); a timed-out unit is killed and marked failed (`runner.py:151-212`). A failed unit
  runs twice; a unit whose job died runs four times (`orchestrate/ledger.py:46-47`).

### 5. Metrics

A dataset's metric is its registry `metric` (`_shared._resolve_dataset_metric`, `:3287-3350`). Functions are
`BUILTIN_METRICS`, `find_best_hybrid.py:2469-2505`: accuracy, auc, f1_weighted, f1_macro (`:2481`), mcc, rmse,
mae, r2, spearman, pearson, ci, daily_ic, r2_uncentred. `daily_ic` needs each sample's period
(`registry.py:107-185`). Non-standard metrics go in `registry.EXTRA_METRICS` (`:97-105`). `find_best_hybrid`
has a `secondary_metrics` argument (around `:10056`); whether the ledger path computes a second metric is not
checked.

### 6. Tests

`python -m pytest tests/test_timeseries_windows.py tests/test_period_context_and_walk_forward.py
tests/test_timeseries_preprocess.py tests/test_ts_models.py tests/test_ts_transformations.py
tests/test_ts_importance.py tests/test_shared_alignment.py tests/test_orchestrate_ledger.py
tests/test_papers_ledger.py -q`. No test covers the per-series or per-time-step ledger rows. Two tests crash
inside LightGBM on the Mac before any change and are deselected (`IMPLEMENTATION_WORKFLOW_2026-12-16.md`).
Not run by the agent.

### 7. In flux on 2026-12-16

- Uncommitted edits from other chats in `_shared.py`, `orchestrate/runner.py`, `tests/experiments/worker.py`,
  `papers/ledger.py`, `papers/plan.py`, `papers/worker.py`, `queue_ledgers.py`, `where_to_submit.sh` and the
  runbooks. Do not stage other chats' files by hand.
- `preprocess.label_transform_for` / `PerFoldLabelTransform` (`preprocess.py:1763-1770`, Qlib and MASTER label
  z-scores) has no caller, so those train on raw labels today.
- Stale text: `09_server_smoke_lines.md` section 5 (both settings since settled in commit 10bdad4d);
  `dataset_policy.py:396-416` notes for `ucr_crop` and `robo6` (loaders now default to one group per series and
  to meta.csv `id`, `per_series.py:352-353`, `:460-461`, commit e84cf5f5); `_shared.py:1108-1112` (option
  panel horizon is now 0); `hybrid.py:3062-3064` vs `ts_fcn.py:15-16` on the FCN holdout.
- No flag-on run has finished, locally or on the server (`08_smoke_report.md`; `09` header "Nothing here has
  been run").
- The per-series and per-time-step default models (QUANT + FCN; LightGBM + LSTM), the fast and full tiers,
  the importance list and the budgets are placeholders she has not chosen (`ts_defaults.py:51-54`;
  `build_decided_grid.py:330-353`).


---

## RoBo6

Written 2026-12-17 from six readers and six checkers, each of which re-opened every source. Their full
reports, with every file:line, are kept on Seagate at
`/Volumes/seagate/intake_take2/robo6/` (one file per reader: `wiring.md`, `authors_models.md`,
`default_list.md`, `other_papers.md`, `her_views.md`, `source_views.md`). Nothing was implemented or trained.

Short forms: `R/` = `/Volumes/seagate/benchmarks_protocol/robo6/clones/RoBo6_Model_Comparison` at commit
8d0e6f9. `A/` = `/Volumes/seagate/benchmarks_protocol/robo6/clones/Astroconformer` at commit 2ae06eb (the
authors' fork; the submodule folder inside `R/` is empty). `P` = the RoBo6 paper, arXiv 2412.00544v1.
`00` and `02` = `S_AND_T_IMPLEMENTATION/00_her_documentation_verbatim_2026-12-10.md` and `02_her_decisions.md`.
Data: `/Volumes/seagate/benchmarks_protocol/robo6/arrays/` (`mag.npy`, `phase.npy`, `meta.csv`) and `raw/`.
Her research file: `/Users/apunt/Downloads/RoBo6.md`.

### R0. Before anything is built

**KIRBy cannot run any of the five published RoBo6 models today, and none of the five published inputs exists
in KIRBy.** KIRBy's RoBo6 entry runs QUANT and FCN (`decided_grid.json`, `datasets/robo6`) on one view of
7,080 curves × 10,000 time steps × 2 features, magnitude and phase angle (`per_series.py:452-456`). The
authors ran five networks, each on its own input. Four of the five read magnitude only, and three of the
five read a cut, pooled or folded series. So the two differ in 5 models and 5 inputs. Part 1 below adds the
five networks with their inputs, copied from the authors' code. Two settings block the sweep, and each is
hers to decide:

1. **Which ledger, and what unit kind** (shared section, part 0). Open.

2. **Groups for the folds.** `02:213`: "the splits should follow the logic of the original - kirby should
   just expect groups". The authors split by `id` (track): 5,393 ids, 4,314 in train and 1,079 in test,
   none in both (counted). Candidates, measured: `id`, 5,393 groups; one group per part, 7,080 groups (this
   would put 155 repeated rows in a different group from their copy, see R3). Physical object (NORAD ID) is
   not in the released files. Recommendation: `id`, the only grouping on disk that copies the authors'
   separation. The loader already defaults to `id` (`per_series.py:460`, commit e84cf5f5), but you have not
   decided it (`02:208` lists it as open).

Scaling is decided, and it differs from the authors'. Her 2026-12-14 answer (`02:230`): "Scaling, one mean
and SD per feature from the training data only: yes". KIRBy does this per fold, on non-zero values only
(`preprocess.py:619-643, 1104-1110`). The authors use one fixed mean 3.249606 and SD 0.733620 for magnitude
(`R/dataset.py:17`, `raw/mean_std.csv:2`) and (p − 90)/90 for phase angle (`R/dataset.py:18`). Both scale
non-zero values only and leave zeros at 0, so the two differ in one way: a fixed pair against a per-fold
fit. On phase angle the gap is large: the non-zero mean and SD are 47.28 and 21.18, against 90 and 90. Her
other answer, "copy each source exactly" (`02:242`), is about missing values, which both sides treat the
same. Codex keeps the per-fold rule.

### R1. Models for the initial sweep

Three lists. All candidates are written here only; Codex builds them in `src/kirby/models/` as the shared
section part 2 says. Each network class takes its input transform as part of the model (the authors' code
treats the model and its input as one unit, `R/configs.py`), so the S view stays the 2-feature grid and the
model cuts, pools or folds it inside `fit` and `predict`. The stored rotation period reaches the model
through the loader's `period` field (`per_series.py:472`), which no code reads today.

**Epochs are open on RoBo6.** `02`, 2026-12-02: "It's dataset sepcific - there is no rule, it will have to
be determined for each dataste we test." Candidates: the authors' 50 (`R/configs.py:11`), and each network's
own count in her table (`00:162-266`). Recommendation: 50 for the authors' five networks, because the
published scores were trained at 50.

**Per-fit time limit: open.** KIRBy has none (shared section, part 2). f41's rule is the only one in the
repository: a network stops after the epoch that passes S seconds, and a fit still running at S + 300 s is
killed (`f41_per_series_model_scores.py:44-52`). Candidate values of S: not proposed by her. Measured GPU
seconds per 50-epoch run, from the authors' result timestamps: Furfaro 79, Allworth 103, Yao 114,
Astroconformer 627, ResNet20 1,074.

#### R1a. The authors' five networks (copy exactly)

Shared by all five (`R/main.py`, `R/lightning_module.py`):
- Loss `CrossEntropyLoss()` with no class weights (`R/lightning_module.py:15`).
- 50 epochs, no early stopping, the weights after the last epoch are scored (`R/main.py:83-85`). The
  authors passed the test set as Lightning's validation set; it was logged and used for nothing.
- Training loader shuffled, `num_workers=4` (`R/main.py:66-67`). No seed (`R/main.py:105`).
- Optimiser Adam, lr 0.001 (`R/lightning_module.py:22-23`), except Astroconformer.
- Metrics: accuracy, and macro F1 as the mean of the six per-class F1 (`R/lightning_module.py:78-81`).
- The authors ran Allworth, Furfaro, Yao and ResNet20 on two GPUs (inferred: every one of their 80 result
  rows is a whole number of test curves out of 702, half of 1,404). Each optimiser step then saw twice the
  configured batch, and each GPU kept its own BatchNorm statistics. The earlier port emulates this
  (`tests/experiments/benchmarks/robo6_published.py:32-43`, `ddp_emulated: 2`). Whether KIRBy copies the
  doubled batch: open. Recommendation: copy it, as the port did.

| network | input, computed inside the model | batch | published accuracy / macro F1 (P Table 3) | laptop re-run, 1 run |
|---|---|---|---|---|
| Astroconformer | magnitude, all 10,000 steps | 32, 16-bit | 0.725 ± 0.011 / 0.684 ± 0.015 | not run |
| ResNet20 | magnitude, all 10,000 steps | 32 | 0.694 ± 0.023 / 0.600 ± 0.034 | not run |
| Yao | magnitude folded at the stored period into 200 bins | 32 | 0.672 ± 0.017 / 0.604 ± 0.023 | 0.6802 / 0.6019 |
| Furfaro | magnitude, first 500 steps | 128 | 0.628 ± 0.009 / 0.552 ± 0.013 | 0.6346 / 0.5366 |
| Allworth | magnitude and phase angle, first 9,600 steps, mean of non-zero values in runs of 8, giving 2 × 1,200 | 256 | 0.559 ± 0.044 / 0.478 ± 0.038 | 0.6161 / 0.5124 |

The README's score columns are shifted: its "Precision" column holds macro F1, "Recall" holds precision and
"F1 Score" holds recall (recomputed from `R/results/*.csv`). Check against P Table 3 only. The ± is the
population SD over the result rows; for the first four networks those rows are half-test-set scores.
Re-run files: `/Volumes/seagate/benchmarks_protocol/results/robo6_published/{allworth,furfaro,yao}__run0.json`.

**Furfaro** (`R/modules/furfaro.py:19-40`). Three blocks of Conv1d(→64 filters, kernel 31, 11, 5, padding
kernel//2) + ReLU + Dropout 0.2 + MaxPool(3, stride 2, padding 1). Flatten 64 × 63 = 4,032 → Linear 500 →
Dropout 0.2 → ReLU → Linear 100 → Dropout 0.5 → ReLU → Linear 6. Input `mag[:, :500]` (`R/transforms.py:15-17`).
The batch is 128 in the code (`R/configs.py:34`) and 32 in P Table 4; copy the code.

**Allworth** (`R/modules/allworth.py:19-45`). Two blocks of Conv1d(2→64, then 64→64, kernel 3, padding 1,
no bias) + BatchNorm + ReLU + MaxPool(3, 2, 1). Flatten 64 × 300 = 19,200 → Linear 512 → Dropout 0.7 →
BatchNorm → ReLU → Linear 128 → Dropout 0.7 → BatchNorm → ReLU → Linear 6. Input (`R/transforms.py:4-13`):
the first 9,600 steps of both features reshaped to (1,200, 8); each run of 8 becomes the mean of its
non-zero values, or 0 if all 8 are zero. P says "initial 20 minutes"; the code takes 960 s. Copy the code.
The authors scale before pooling (`R/dataset.py:26-30`).

**Yao** (`R/modules/yao.py:21-43`). Three blocks of [Conv1d(→64, kernel 5, padding 2) + ReLU + Conv1d(64→64,
kernel 5, padding 2) + Dropout 0.2 + ReLU + MaxPool(3, 2, 1)]. Linear 1,600 → 500 → ReLU → 100 → ReLU → 6,
no dropout, no normalisation layers. Input (`R/transforms.py:23-40`): step = period / 200; each of the 10,000
grid indices i goes to bin round((i − step/2)/step) mod 200 (Python `round`, halves to even); each bin is its
sum divided by its count, where the count includes zero steps; a bin whose sum is 0 stays 0. The magnitude is
scaled before folding. The stored period is in grid steps of 0.1 s: folding at P grid steps beat folding at
10 × P on 190 of 200 curves (checker's phase-dispersion count), so the code's unit is right, and P's
"nanoseconds" is not.

**ResNet20** (`R/modules/resnet.py:54-103`, a 1-D copy of akamaster's CIFAR ResNet). Stem Conv1d(1→16,
kernel 3, padding 1, circular padding, no bias) + BatchNorm + ReLU. Three stages of 3 BasicBlocks, widths
16, 32, 64, stride 2 at the first block of stages 2 and 3; each block is two kernel-3 circular convolutions
with BatchNorm; the shortcut is 1×1 conv + BatchNorm when the shape changes. Global average pooling → Linear
64 → 6. Kaiming-normal initialisation on every Conv1d and Linear (`resnet.py:15-18, 68`). No dropout. Input:
magnitude, all 10,000 steps.

**Astroconformer** (`A/Astroconformer/Model/models.py`, configs read in the order experiment_config →
model_config["Astroconformer"] → default_config, and the first file to set a key wins,
`A/Astroconformer/utils.py:13-16`).
- Patch layer Conv1d(1→128, kernel 20, stride 20, bias) + BatchNorm + SiLU: 10,000 steps become 500 tokens.
- 5 blocks, each [rotary multi-head attention, conv, conv], width 128, 8 heads, rotary on 8 of each head's
  16 dimensions; each conv module is Conv1d(128→128, kernel 3, padding same, no bias) + BatchNorm + SiLU;
  each module is residual + LayerNorm after it (`experiment_config.yaml:19-23`; `model_config.yaml:57-65`;
  `cnn.py:7-14`; `conformer.py:27-40`). No layer inside the blocks applies the configured dropout 0.1.
- Xavier initialisation of the attention weights with gain 1 (`Model/utils.py:4-24`). DeepNorm is off below
  10 layers.
- Head: mean over the 500 tokens → Linear 128 → SiLU → Dropout 0.3 → Linear 6 (`models.py:25-30, 41`).
- No padding mask: zeros enter attention as values.
- AdamW, lr 2e-3 (`experiment_config.yaml:26`; the 3e-3 in `default_config.yaml` loses), eps 1e-5, weight
  decay 1e-4. Cyclic LambdaLR: 20,000 total steps in 3 cycles of 6,666 steps, linear warm-up over 10% of
  each cycle then linear decay, each peak half the previous, floor 1e-2 of the peak
  (`Train/lr_scheduler.py:26-36`), stepped every training batch (`R/lightning_module.py:36-38`). At batch 32,
  50 epochs is 8,900 steps, so training ends inside the second cycle.
- Batch 32 and 16-bit precision on one GPU (`R/configs.py:13, 41-44`). No gradient clipping. No pretrained
  weights: training starts from a fresh network.
- P says every model used Adam at 0.001; the code gives Astroconformer AdamW at 2e-3. Copy the code.

#### R1b. Her default and candidate lists, checked against RoBo6

Settings for each row are her table, `00:162-266` (networks) and `00:286-332` (interval models), with her
changes at `02:70-75`. Only FCN and QUANT exist in `src/kirby/models/`; every other row exists only in f41
(`f41_per_series_model_scores.py:377-484`), which is read for settings and never imported. Costs are CPU
smoke runs on 150 training curves (`/Volumes/seagate/grid_per_series_scores/smoke_20261203_*.jsonl`); the
"× 37.84" column scales them linearly to 5,676 curves and is arithmetic, not a measurement. No RoBo6 GPU
cost exists for any row.

One row is one model on her list.

| model | fits RoBo6? | smoke s per epoch, 150 curves | × 37.84, h at 50 epochs |
|---|---|---|---|
| DNN on the flattened grid (20,000 features) | yes | 0.15–4.13 | 0.08–2.2 |
| Wang 2017 MLP | yes | 0.34–1.41 | 0.18–0.74 |
| attention pooling, 1 and 4 heads | yes | 0.05–0.23 | 0.03–0.12 |
| FCN (in KIRBy, `ts_fcn.py`) | yes | 35.3–52.0 | 18.5–27.3 |
| ResNet (Wang 2017; not the authors' ResNet20, differs in 5 ways) | yes | 30.3–74.4 | 15.9–39.1 |
| Gohr ResNet, depth 1, 5, 10 | yes; memory at batch 5,000 not measured | 3.84–45.6 | 2.0–24.0 |
| Inception, one network | yes | 115.4–285.8 | 61–159 |
| InceptionTime, 5 networks | yes; full ensemble not timed | 168.7–173.4 per network | 444–450 |
| LITE / LITETime 5 / LITETime 7 | yes | 17.9 / 92.2 / 129.1 | 9.4 / 48.5 / 67.9 |
| LSTM, 8, 64, 128 cells | yes; reads the last step, which is 0 on all 7,080 curves | 1.74–96.0 | 0.9–50 |
| GRU, 8, 64, 128 cells | yes; same last-step problem | 8.88–68.3 | 4.7–36 |
| Transformer (Zerveas), widths 64, 128, 256 | **no at every listed setting**: 18 of 18 smoke configurations ran out of the 6 GB limit; attends over 10,000 steps | — | — |
| TSF, RISE, STSF (5 trees) | yes | 4.7–10.2 s per fit | not measured at 200 or 500 trees |
| R-STSF | yes | 127.6–150.3 s per fit | not measured |
| CIF | yes | killed at 600 s with 5 trees, 4 of 4 | not measured |
| DrCIF | yes | not reached | not measured |
| QUANT (in KIRBy, `ts_quant.py`) | yes; about 176,000 features at depth 6, divisor 4 (arithmetic) | not reached | not measured |

- The RoBo6 Transformer: `02` lists "leave the error lines, or drop the Transformer on RoBo6" with no answer
  found. Open.
- The LSTM and GRU read the hidden state at the last time step, and every RoBo6 curve has 0 at step 10,000.
  Copy her settings as they are; the result will show the effect.
- Her vector defaults (RF, LightGBM, DNN, XGBoost, SVM) run on the flag-on transformation views, each
  transformation its own view (`02:273`). Widths on RoBo6 for 2 features: tsfresh all 1,566; TSF set 42;
  catch22 44; signatures 1,800 (measured on the first 500 steps; independent of length); QUANT about
  176,000; tsfresh selected not measured. No transformation's seconds on 10,000 steps are measured.
- SVM: skipped above 10,000 training samples; RoBo6 folds train on about 5,664. A second cap of 5,000 under
  the 'uncapped' strategy (`find_best_hybrid.py:3928-3930`) would skip it; whether that strategy reaches
  RoBo6: not checked.
- None of her candidates, as listed, has a published RoBo6 score.

#### R1c. Models beyond both lists

Only the RoBo6 authors have published on this split (Semantic Scholar lists one citing paper, LCDC, by the
same group, with the same five models). The models below come from other space-object light-curve data,
with other classes and splits, so none of their scores compares with RoBo6. One line is one model.

- Tsaprailis et al., AMOS 2025 (MMT, spinning vs not, 5 folds by satellite): CNN with 3 blocks [Conv →
  BatchNorm → ReLU → MaxPool], kernels 7, 5, 3, filters 64, 128, 256, global average pooling, Dense 128;
  input 500 consecutive magnitudes. Accuracy 0.898. Her FCN row differs in filters and pooling. LSTM, 2
  layers × 96 cells, 0.874. Transformer, 4 encoder blocks, 0.822 (widths not stated).
- Trummer et al., arXiv 2411.18231 (IWF SPARC, 10-fold group folds): RF 200 trees, entropy, max_depth 10,
  log2 features, no bootstrap, on 342 tsfresh-selected features: 90.70% on 5 classes; XGBoost 200 trees, eta
  0.25, gamma 0.3, subsample 0.8: 89.89%; 1-NN DTW 80.32%; 1-NN Euclidean 53.75%; RF on the raw curve 68.62%.
- Furfaro, Linares, Reddy 2019 (MMT, 3 classes): dense 500-2000-1000-500-3 trained by MAML, 10 or 20
  examples per class: about 82% and 85%.
- Qashoa & Lee 2023 (340 LEO objects, 3 classes): SVM, degree-2 polynomial kernel, one-vs-one, on
  mean-pooled wavelet scattering features: 87%; LSTM on the scattering sequence: 92%.
- Kerr et al. 2021: frozen convolutional-autoencoder encoder (filters 8, 16, …, kernel 3) under a CNN or 2
  LSTM layers. No MMT classification score found.
- Named in a review only, papers not opened: ConvLSTM, TPCNN, mTAND (Liu & Schreiber 2021); CoBo-LSTM,
  RLNet, LC-VAE (Li 2025, SOLID-50); CoAtNet (Simon 2023); HRCNN (Bencivenga 2025); RNN autoencoder + balanced
  RF (Badura 2022); Barlow Twins + LSTM (Qashoa 2024); boosted trees on hand-made features (Shrive 2024).
- No paper runs ROCKET, MiniRocket, MultiRocket, HIVE-COTE, QUANT, catch22, InceptionTime or any interval
  forest on space-object light curves.

Recommendation for the initial sweep: the five authors' networks, every row of R1b that fits, and from R1c
only those with settings fully stated and code reachable: the Tsaprailis CNN and LSTM, and Trummer's RF and
XGBoost settings (on the tsfresh-selected view). The review-only models have no settings to copy.

### R2. Additional views

**Her research covers RoBo6 views, but only seven of the 26 entries have enough detail to implement.** All
of it is in `RoBo6.md` (catalogue lines 67-86, "same model, different input" table lines 95-106,
missing-value section lines 88-93, recommendations V1-V6 and the indicator channel lines 111-112).
`INTAKE_STEPS.md` has no RoBo6 views step. Each view below says whether it is a whole curve or a vector per
curve, what it computes, its width, and its source. Zeros are no-measurement or padding; 58.93% of steps
are zero, on the same steps in both features (measured).

Her rule for adding views, `02:125`, 2026-12-10: "I want you to wire in the single view first, and trust
that I'll go in and add the others later". Which views are "full views" and which are "augmented features"
(`INTAKE_STEPS.md:193-194, 449`): you have not said for RoBo6.

**Ready to implement (full detail from code or source):**

| view | computes | width | source | in KIRBy? |
|---|---|---|---|---|
| V1 raw magnitude | magnitude on the 10 Hz grid, zeros kept | 10,000 steps × 1 | RoBo6.md:71, 111; `R/transforms.py:19-21` | no: `raw` holds both features |
| V2 raw magnitude + phase angle | both features | 10,000 × 2 | RoBo6.md:79, 111 | yes, `raw` |
| first 500 steps | `mag[:, :500]` | 500 × 1 | `R/transforms.py:15-17` | benchmark script only |
| run-averaged | see Allworth, R1a | 1,200 × 2 | `R/transforms.py:4-13` | benchmark script only |
| V3 folded, 200 bins | see Yao, R1a | 200 × 1 | `R/transforms.py:23-40`; RoBo6.md:111 | benchmark script only |
| rotation period | the stored `period`, and its log (V4 uses log) | 1 per curve | RoBo6.md:63, 111; `meta.csv` | loaded, in no view |
| observed-step indicator | 1 where a step has a measurement, 0 where not; one channel covers both features | 10,000 × 1 | RoBo6.md:112 | no |

The first five are grid views; as S views they are cut, pooled or folded copies of the grid, so their
numbers of time steps differ. Whether the hybrid can join grid views with different numbers of time steps:
not checked (shared section, part 3).

**Named in her research, with a gap that blocks implementation.** One line is one view; the gap is what
Codex would have to choose, so each is open.

- Fourier series of the folded curve (LCDC `FourierSeries(order, fs, amplitude)`): f ≈ a₀/2 + Σ [aₙ cos(2πnt/P)
  + bₙ sin(2πnt/P)], amplitude = max f − min f; width 2N + 1 (+1). LCDC uses N = 6 in its own use case (LCDC
  §7). Gap: N for RoBo6, the meaning of `fs`, and how zero steps enter the fit. RoBo6.md:74.
- V4: Fourier coefficients at N = 6 + amplitude + mean phase angle + log period, width 16. Same gaps.
  RoBo6.md:111.
- Amplitude, MediumTime, MediumPhase (LCDC §5.8): max − min magnitude, mean time, mean phase angle; width 3.
  Gap: MediumTime needs time stamps, which are not on disk (`train.csv`'s `time` column names files that were
  never downloaded; the HF card says step i is i × 0.1 s). RoBo6.md:75.
- Continuous wavelet transform (LCDC `ContinousWaveletTransform(wavelet, step, length, scales)`, PyWavelets).
  Gap: no values for wavelet, step, length or scales. RoBo6.md:76.
- Wavelet scattering, mean-pooled (Qashoa & Lee 2023). Gap: no invariance scale, Q, order or library.
  RoBo6.md:77.
- Lomb–Scargle periodogram + phase dispersion minimisation. Gap: no frequency grid; needs times. Source task
  is attitude, not object type. RoBo6.md:78.
- Phase-function fit (LCDC §7 Eq. 4, diffuse/specular sphere), width 2-3. Gap: RoBo6 magnitudes are already
  reduced to a 90° phase angle (RoBo6.md:64); no fitting procedure given. RoBo6.md:80.
- FATS / feets, about 65 features. Gap: which features. RoBo6.md:81. Dao 2019 used slotted autocorrelation,
  Stetson indices and a continuous autoregressive model with a 500-tree RF.
- tsfresh, Trummer version: p-value selection to 342 features, then PCA to 42. KIRBy has tsfresh selected
  (`transform_base.py:405-422`) but no PCA step. Gap: selection threshold not stated. RoBo6.md:82, 99.
- `light-curve` package features. Gap: which features. RoBo6.md:83.
- Single rotation periods (LCDC `SplitByRotationalPeriod(multiple=1)`, rescaled per Kyselica 2022). Gap:
  output length, and it turns one curve into several samples. RoBo6.md:73.
- Frozen Astroconformer embedding, 128 wide. Gap: no pretrained space-object weights exist; the authors'
  network is trained from scratch, so the embedding would first need a network trained on each fold.
  RoBo6.md:85 says 200 patches; the code gives 500 on 10,000 steps. RoBo6.md:85, 111.
- Frozen Astromer embedding, 256 wide, pretrained on MACHO. Gap: how 10,000 steps become 200-observation
  windows, and which Astromer version. RoBo6.md:86, 111.
- Raw input at a lower rate (Trummer: flat from 1 Hz up; Shrive: 1 s gave chance). Gap: rate. RoBo6.md:99.
- Magnitude with the phase-angle trend removed (Kerr group). Gap: no method or parameters. RoBo6.md:102.
- DTW distance (Trummer). A distance between curves, not a view. RoBo6.md:99.
- Period + 6 summaries of measured brightness: an earlier chat's random forest (500 trees, 3 seeds,
  published split) scored 0.7602 accuracy / 0.7502 macro F1, above every published model
  (`INTAKE_STEPS.md:545-547`). Gap: the six summaries are not named and the script was not found.

**Found by the readers in the sources her file cites, not in her file:** Dao 2019's 10 stability features
(correlation of longitudinal phase angle with magnitude, R² of quadratic, cubic and spline fits, magnitude
mean, SD and range, largest peak, peaks per angle range), Dao's 12 SigML wavelet features, Dao's
spline-residual normality count, and per-curve min-max scaling (Kerr). All were built for longitudinal phase
angle on GEO satellites; RoBo6 stores the solar phase angle. Listed for completeness, not proposed.

**Diversity.** The readers sorted the views by the kind of information they carry: time-ordered shape (V1,
V2, first 500, run-averaged, decimated); shape over one rotation (fold, Fourier); frequency content
(Lomb–Scargle, FFT parts of tsfresh); distribution statistics (amplitude, tsfresh, FATS, the six summaries);
wavelets (CWT, scattering); phase-angle geometry (phase channel, MediumPhase, phase-function fit); the period
itself. Her generic S table (QUANT, tsfresh all, TSF set, tsfresh selected, catch22, signatures) already
covers statistics and frequency content. The kinds that only her RoBo6 research adds are the fold at the
period, the period itself, and the observed-step indicator, and all three are in the ready-to-implement table.

### R3. Wiring check

One row is one step. Authors: `R/`. KIRBy: `src/kirby/datasets/per_series.py` (`load_robo6`, `:414-472`) and
the per-fold rule in `src/kirby/timeseries/preprocess.py`.

| step | authors | KIRBy | same? |
|---|---|---|---|
| raw files | per-part `*_mag.txt`, `*_phase.txt` listed in train.csv / test.csv (`dataset.py:36-41`) | `arrays/mag.npy`, `phase.npy`, `meta.csv`, packed from the same files with `np.loadtxt` (`robo6_published.py:193-212`) | same values, same row order (label, id, period checked row by row) |
| curves kept | all 7,080 rows | all 7,080 | same; both keep 155 rows that repeat an earlier row exactly (6,925 distinct curves; 53 repeats touch the test set) |
| labels | sorted strings → 0..5 | `class_codes`, string sort | same |
| length | per model: 500, 1,200, 200, 10,000 | always 10,000 | differs for 3 of 5 models (R1a adds the inputs) |
| features | magnitude only, except Allworth | magnitude + phase angle always | differs for 4 of 5 models |
| zeros | 0 stays 0; only non-zero values scaled | the same | same |
| magnitude scaling | fixed 3.249606 / 0.733620 | per-fold non-zero mean and SD | differs; per-fold is her decision (R0) |
| phase scaling | (p − 90)/90 | per-fold, near 47.3 / 21.2 | differs; per-fold is her decision (R0) |
| period | Yao folds on it, in grid steps | returned, read by nothing | differs (R1a adds the reader) |
| split | fixed 5,676 / 1,404, by track `id`, stratified | 5 outer folds, StratifiedGroupKFold, shuffle, seed 42, groups = `id` | differs by design; the grouping copies the authors' (R0 item 2) |
| class weights | none | none | same |
| metric | accuracy and macro F1 (paper's main metric) | accuracy; `f1_macro` exists in `BUILTIN_METRICS` but is not RoBo6's scored metric | accuracy same; macro F1 open: register it as a second number or as the metric |

So the loading differs from the source in 7 ways: models, length, features, the two scaling rules, the
period, and the split. The split and the scaling are the two KIRBy changes on purpose; its scores are expected slightly
lower than the published ones because each fold trains on fewer curves.

**Published score each sweep result is checked against:** P Table 3 (R1a table), accuracy and macro F1. The
earlier port's laptop re-runs on the authors' split reproduce Yao and Furfaro within 0.02 and score Allworth
0.057 accuracy above the published value.

**Data on disk, measured.** `mag.npy` and `phase.npy`: (7,080, 10,000) float64, no NaN. Classes: Ariane 5
833, Atlas 5 Centaur 1,276, CZ-3B 2,814, Delta 4 303, Falcon 9 1,081, H-2A 773. Last measured step: 171 to
9,994, median 5,777. 9.4% of measured values fall in the first 500 steps (Furfaro's input drops most of
each curve). Stored period: 4.76 to 8,234.5 grid steps, median 749.5. Up to 8 parts share an `id`.

**Changes to KIRBy's text and code that Codex makes regardless of her decisions:**
- `per_series.py:119-121`: the macro-F1 values quoted (0.531 / 0.552 / 0.601 / 0.584 / 0.677) are the
  README's recall column. Replace with P Table 3: Allworth 0.478, Furfaro 0.552, Yao 0.604, ResNet20 0.600,
  Astroconformer 0.684. The same wrong values are in `PAPER_2_DATASET_SOURCES.md:304-308`.
- `per_series.py:37, 114, 466` and `dataset_policy.py:417`, `PAPER_2_DATASET_SOURCES.md:288`: the zero share
  is 58.93%, not 60.7%.
- `per_series.py:178, 185`: `mean_std.csv` was not computed over the whole dataset (whole-dataset non-zero
  mean is 3.251380; training-set is 3.249022; the file holds 3.249606). Say "the authors' file; how it was
  computed is not stated".
- `per_series.py:180, 187`: the scaling lines are `dataset.py:17-18`, not 18-20 or 19.
- `per_series.py:422-423` calls `id` "distinct rocket bodies". `id` is a track id; one physical rocket body
  can appear under several ids (RoBo6.md:13).
- `per_series.py:111-113, 440-441` say the arrays were built by lcdc; they were built by
  `robo6_published.py` `stage_pack`.
- `per_series.py:539`, `_shared.py:5054-5056, 5765-5767`, `dataset_policy.py:415-417`, `st_smoke.py:254-256`
  still say RoBo6 groups have no default; the loader defaults to `id` since commit e84cf5f5.

**Still not checked:** the RoBo6 paper's statement of what `id` identifies; how `mean_std.csv` and the stored
period were computed; whether arXiv has a version after v1; Lightning's behaviour on `trainer.test(module)`
and on a returned scheduler (no Lightning version is pinned in `R/`); the source of the earlier 372 s and 765 s
per-epoch figures; the lcdc clone at `/Volumes/seagate/benchmarks_protocol/robo6/clones/lcdc`.

## LSST

(being written)

## UCR Crop

(being written)

## RML22

(being written)

## BEANS bats

Written 2026-12-17 by the BEANS chat. Eight agents read the sources: four researched and four checked the four
reports against the sources again. Everything cited was opened by an agent or by the chat. A claim nobody
opened says "not checked". Nothing was run except the checks named in part 3.

Sources read:
- Her research output: `/Users/apunt/Downloads/BEANS.md` (201 lines), copied unchanged to
  `scratchpad/new_dataset_intake/research/BEANS.md`. Parts 1 and 2 cite its line numbers as `BEANS.md:<line>`.
- Old intake: `scratchpad/new_dataset_intake/INTAKE_STEPS.md` Part 4 (lines 466-512).
- The BEANS code: clone at `/Volumes/seagate/beans_intake/beans`, commit `b278b1d96b3fb7ad4d14eb7453fc61ab071bc897`.
- Published-model code downloaded for this section: `/Volumes/seagate/beans_intake/published_models_src/files/`
  (BioFoundation, avex, multiband-audio, perch-hoplite file lists in `.../trees/`), and
  `/Volumes/seagate/beans_intake/session_downloads_2026-12-16/` (`avexpkg/` = the avex 1.4.0 wheel unpacked,
  `mba/` = multiband-audio raw files).
- KIRBy: `src/kirby/datasets/per_series_beans_bats.py`, `src/kirby/datasets/per_series.py`,
  `tests/experiments/dataset_policy.py`, `src/kirby/timeseries/preprocess.py`,
  `tests/experiments/benchmarks/beans_bats_published.py`, `tests/experiments/benchmarks/beans_bats_views.py`,
  `tests/experiments/screen/datasets.py`, `tests/experiments/decided_grid.json`.

### 0. Category and wiring state

**Category S.** One label per sample (which of 10 bats made the call). The input is a grid of time steps by
features. `S_AND_T_IMPLEMENTATION/00_her_documentation_verbatim_2026-12-10.md` line 115 lists it under "S
datasets for local testing" as "BEANS bats: no per-time-step grid saved on disk". That line is now out of
date: the grid was built on 2026-12-16.

**Already wired:**

| what | where |
|---|---|
| registry entry `beans_bats`: classification, accuracy, bioacoustics, `per_series`, 10,000 samples | `tests/experiments/dataset_policy.py:403-409` |
| registry entry `beans_bats_tabular` (same samples, transformation flag on) | generated at `dataset_policy.py:558-569` |
| loader `load_beans_bats`, returns `{'raw': (10000, 500, 20) float32}` | `src/kirby/datasets/per_series.py:365-390` |
| grid builder `mfcc_grid` (one call) and `build_grid` (all calls) | `per_series_beans_bats.py:240-266`, `:300-349` |
| labels coded 0..9 by `class_codes` (111→0 … 231→9) | `per_series.py:382` |
| groups = `group_60s` column of `calls.csv`, 7,634 groups, largest 16 calls | `per_series.py:383` |
| preprocessing rule `beans_bats` (one mean and SD per feature, training samples, all time steps) | `src/kirby/timeseries/preprocess.py:306-311` |
| label rule `beans_bats`, labels unchanged | `preprocess.py:1669` |
| models in `decided_grid.json`: `beans_bats` quant, fcn; `beans_bats_tabular` dnn, lightgbm, rf, svm, xgboost | `tests/experiments/decided_grid.json` |
| screen-ledger entry `BeansBats`: one unit = one view × one model × the BEANS split | `tests/experiments/screen/datasets.py:747-842` |
| embedding-view builder (38 vector views) and BEANS classical-model port | `tests/experiments/benchmarks/beans_bats_views.py`, `beans_bats_published.py` |

**On disk (`/Volumes/seagate/benchmarks_protocol/beans_bats/`, checked 2026-12-16):** `calls.csv` (10,000 rows:
file, label, split, source_recording, recording_time, group_60s), `annotations.csv`, `audio/` (10,000 WAV),
`egyptian_fruit_bats.zip` (5,246,087,171 bytes), `prat_meta/`, `views/mfcc_grid.npy` (400,000,128 bytes,
shape (10000, 500, 20)). `views/mfcc_stats.npy` and every embedding view are not built.

**Server:** the fetch and grid build are `S_AND_T_IMPLEMENTATION/09_server_smoke_lines.md` section 2. The
folder is `KIRBY_BEANS_DIR=$GRID_DATA_ROOT/benchmarks_protocol/beans_bats`. This loader does not fall back to
`GRID_DATA_ROOT` (`per_series_beans_bats.py:106-113`).

**Folds (decided).** 5 folds of `StratifiedGroupKFold(shuffle=True, random_state=42)` over `group_60s`.
Her words, 2026-11-20, on calls at most 60 s apart forming one group: "That sounds good"
(`02_her_decisions.md:132`). Her words on the fold count: "it should always be 5" (2026-11-28, `02:130`).

**Not in any ledger.** Her words (`orchestrate/plan.py:199-201`): "these new datasets should not be run in
the experimental ledger quite yet". `beans_bats` and `beans_bats_tabular` are outside `dataset_roster`.

**Stale text for Codex to correct (no decision needed):**
- `per_series_beans_bats.py:7-14` and the `load_beans_bats` docstring (`per_series.py:368-371`) say the audio
  and grid are missing. Both are on disk.
- `beans_bats_views.py:7-8` and `screen/datasets.py:749-751` say the grouping is open. She approved it on
  2026-11-20.
- `S_AND_T_IMPLEMENTATION/03_repo_state.md:212` and `07_progress.md:81` say BEANS has no input on disk.

### Three code facts that shape parts 1 and 2

These are not BEANS-specific. Each one blocks some BEANS model or view.

1. **No ledger unit runs one model on one view.** The shared section, part 0, says the sweep's ledger is
   open. For BEANS there is one more fact: the screen ledger already has a `BeansBats` entry whose unit is
   one view × one model × one split (`screen/datasets.py:800`). It runs only the BEANS split and only the five
   BEANS classical models (`:764`).
2. **A 2-D view cannot sit beside the grid in the `beans_bats` row.** `check_input_kind`
   (`find_best_hybrid.py:150-191`) raises on a 2-D view when the flag is off. With the flag on, a 2-D view
   passes (`:179-180`). Every embedding view `beans_bats_views.py` builds today is 2-D (time-averaged).
3. **Two grid views with different numbers of time steps cannot be joined.** Grid views are concatenated on
   the feature axis (`find_best_hybrid.py:4460-4470`, `hybrid.py:1010`), so their time-step counts must
   match. `allocate_weighted_global` refuses more than one grid view by name (`hybrid.py:2598-2607`). The
   MFCC grid has 500 time steps. The embedding grids in part 2 have between 2 and 488.

Fact 3 makes one setting open for her: **how grid views with different time-step counts are joined.**
Candidate values, none measured:
- resample every grid view's time axis to one count (500, the MFCC grid's count, or the smallest view's);
- pool every grid view into a fixed number of time segments (count open);
- keep the embedding views as vectors only, so the grid row holds the MFCC grid alone and every embedding
  view goes into a vector row.

Recommendation: the third, for the first sweep only. It needs no new joining rule. The avex and Sarkar
linear-probe scores are on time-averaged vectors.

### 1. Models for the initial sweep

**What each result is checked against.** Every published number below is on the BEANS split (6,000 train /
2,000 validation / 2,000 test calls, seed 42). That split leaks: 46 source recordings have calls on both
sides, and 977 of the 7,634 groups straddle it (part 3). A score on her 5 grouped folds is a different
protocol. Open: whether the sweep also scores each model on the BEANS split, so it can be checked against the
published number. f41 ran each S dataset once on its published split for this purpose
(`f41_per_series_model_scores.py`). f41 has no BEANS loader (`:299-306`).

**Nothing below has been timed on BEANS.** Seconds come from f41's server run
(`/Volumes/seagate/papers_ledger_20261216/Server_model_scores_2026-12-16.xlsx`, sheet "Models", column "Best
fit + predict, seconds"; 48 h per job, minimum 6 minutes per fit, `F41_SERVER_RUN.md:31-35, 71`). The closest
f41 dataset in size is RoBo6, 141.6 M values. BEANS is 100 M values (10,000 × 500 × 20).

#### 1a. Her default and candidate lists, checked against BEANS

**Vector defaults.** One row is one model. These run on `beans_bats_tabular` and on any vector view (part 2).
They cannot read the 3-D grid.

| model | tier | where in src | settings | fits BEANS |
|---|---|---|---|---|
| RF | fast | `find_best_hybrid.py:3551-3557` | 100 trees, max_features sqrt, seed 42 | yes |
| LightGBM | fast | `find_best_hybrid.py:3571-3575` | 100 trees, seed 42 (`_get_lgbm_classifier` not opened) | yes |
| DNN | fast | `find_best_hybrid.py:3707-3719`; `models/dnn.py` | 256/128/64, dropout 0.2, Adam 0.001, ≤200 epochs, patience 20, batch 256, lr halved after 5 epochs flat (`dnn.py:111-112, 225-227`) | yes |
| XGBoost | full | `find_best_hybrid.py:3558-3562` | 100 trees, colsample_bytree 0.5, seed 42; classes renumbered 0..K-1 (`:3314-3323`) | yes |
| SVM | full | `find_best_hybrid.py:3619-3642` | `SVC(probability=True)`, sklearn defaults; skipped above 10,000 training samples (`:4144`) | yes; BEANS has 8,000 training samples per fold |

None of these five has a published BEANS score with these settings. BEANS's own SVM and XGBoost use
different settings (1b).

**S networks.** Her list is `00` lines 23-38, with her 2026-12-02 changes (`02_her_decisions.md:70-74`):
"LSTM - don't include 100 GRU - don't include 100", "Gohr ResNet - add depth 5", "Transformer - add 256",
"LITE and LITETime - sure add 7". Only FCN is in `src/`. Every other network is ported from f41
(`f41_per_series_model_scores.py`, line ranges below) into `src/kirby/models/` per the shared section part 2.
f41's hyperparameter options per model are the candidate values; the sweep covers every one.

| network | in src | f41 lines | reads BEANS 500 × 20 | seconds elsewhere: Crop / LSST / RoBo6 |
|---|---|---|---|---|
| DNN on the flattened grid | no | 378-379 | yes, 10,000 inputs | 61.5 / 47.9 / 34.3 |
| MLP (Wang 2017), flattened | no | 380-394 | yes | 735.7 / 67.7 / 380.5 (3 of 24 configs timed out) |
| Attention pooling, 1 and 4 heads | no | 395-399 | yes | 1,015.3 / 63.9 / 645.4 |
| FCN | yes, `models/ts_fcn.py` | 400-404 | yes | 1,062.2 / 115.8 / all 4 configs timed out |
| ResNet (Wang 2017, 1-D) | no | 405-410 | yes | 869.5 / 279.8 / 16 of 16 timed out |
| Gohr ResNet, depth 1, 5, 10 | no | 411-418 | yes | 3.9 / 4.4 / 6 errors |
| Inception, InceptionTime | no | 419-427 | yes, kernels 40/20/10 < 500 | 806.4 (36 of 64 timed out) / 2,218.8 / 64 of 64 timed out |
| LITE, LITETime (5 or 7) | no | 428-433 | yes | 1,400.2 / 115.4 / 3 of 3 timed out |
| LSTM, 8/64/128 cells | no (src `ts_lstm.py` is the T model) | 435-443 | yes, 500 recurrent steps | 606.6 / 8.5 / 2,330.2 (28 of 108 timed out) |
| GRU, 8/64/128 cells | no | 444 | yes | 617.2 / 8.1 / 704.5 (26 of 108 timed out) |
| Transformer, width 64/128/256 | no | 445-455 | yes, attention over 500 steps | 78.4 / 169.5 / 84 errors, 60 timeouts |

FCN epochs: `epochs` is a named input; unset, FCN trains 2,000 epochs (`ts_fcn.py:52`). Her words: "It's
dataset sepcific - there is no rule, it will have to be determined for each dataste we test" (`02:77`). Open
for BEANS, for every network.

Evidence that these networks work on MFCC-type sequences (not BEANS): on dl-4-tsc's ArabicDigits, ResNet
0.9955, FCN 0.9942, MLP 0.9691 mean accuracy over 10 runs (github.com/hfawaz/dl-4-tsc,
`results/results-mts.csv`, recomputed by an agent). That ArabicDigits holds MFCCs is not checked. No paper runs
any of these networks on BEANS bats.

**S interval models** (`00` line 41). Only QUANT is in `src/` (`models/ts_quant.py`). The rest are ported from
f41 per the shared section part 2. Tree count: the papers say 500, aeon says 200 (`00` line 335); open.

| model | in src | f41 lines | seconds elsewhere: Crop / LSST / RoBo6 |
|---|---|---|---|
| TSF | no | 456 | 738.5 / 923.5 / all timed out |
| RISE | no | 457 | 7,425.2 / 1,385.2 / all timed out |
| STSF | no | 458-459 | all timed out on all three |
| R-STSF | no | 460-466 | 5,634.9 / 9,648.6 / all timed out |
| CIF | no | 467-469 | all timed out on all three |
| DrCIF | no | 470 | all timed out on all three |
| QUANT | yes: 200 trees, 10% of features per split, depth 6, quantile divisor 4 (`ts_quant.py:38-42`) | 471-478 | 2.3 / 15.2 / 1,427.3 |

RISE is the one model on her lists designed for audio. The bake off redux says: "RISE was primarily designed
for use with audio problems, where spectral features are more likely to be discriminatory"
(`scratchpad/new_dataset_intake/grid_model_options_2026-12-02/dl_papers/redux_dmkd.txt:917-924`).

**S transformations into vectors** (`00` lines 43-56). All six are wired (`transform_per_series.py:63-70`) and
run on `beans_bats_tabular` with the fast-tier vector models (her words, 2026-12-03, `02:89`: "transform T and
S input into vector-based input and test with fast tier default models").

| transformation | features on BEANS (20 measurements) | seconds elsewhere, transform + RF: Crop / LSST / RoBo6 |
|---|---|---|
| QUANT | depends on series length | 2.7 / 2.5 / 48.0 |
| tsfresh, all | about 15,600 | 290.5 / 245.9 / timed out |
| TSF set (mean, SD, slope × 7 windows) | 420 | 0.6 / 0.4 / 3.4 |
| tsfresh, selected | about 15,600 before selection | 267.2 / 391.2 / 5,815.0 |
| catch22 | 440 | 1,400.6 / 671.7 / timed out |
| Signatures | not reported | 4.2 / 42.6 / 357.9 |

BEANS's own 80 features (mean, SD, minimum and maximum of each coefficient over 500 frames) are not one of the
six. Part 2 lists them as a view (`mfcc_stats`).

#### 1b. The models the external sources used, with settings from their code

One block per source. Each published accuracy is on the BEANS split.

**BEANS's classical models** (Hagiwara et al. 2022, arXiv 2210.12300, Table 2; code `run_benchmark.py:9-13`,
`scripts/evaluate.py:61-118`). Input: the 80 MFCC statistics (`mfcc_stats`, part 2). A StandardScaler is fitted
on the training calls (`evaluate.py:70`). Each grid value is fitted on train and chosen by validation accuracy,
strict `>` so a tie keeps the first value (`evaluate.py:108`). No sklearn seed. One run.

| model | constructor | grid | published accuracy |
|---|---|---|---|
| lr | `LogisticRegression(max_iter=1000)` | C ∈ {0.1, 1, 10} | 0.661 |
| svm | `SVC()` | C ∈ {0.1, 1, 10} | 0.720 |
| decisiontree | `DecisionTreeClassifier()` | max_depth ∈ {None, 5, 10, 20, 30} | 0.474 |
| gbdt | `GradientBoostingClassifier()` | n_estimators ∈ {10, 50, 100, 200} | 0.674 |
| xgboost | `XGBClassifier(n_jobs=4)` | n_estimators ∈ {10, 50, 100, 200} | 0.692 |

The port (`beans_bats_published.py`) reproduces these on the BEANS split, except gradient boosting, which
reruns 35 of 2,000 test calls below its published score (INTAKE_STEPS Part 4 step 1, cause not tested).
These five are vector models. Each one gets an entry in `DEFAULT_MODELS` with tier `extra` (run by name only,
shared section part 2), named so it does not collide with `svm`/`xgboost`: for example `beans_lr`. Open: how
the grid value is chosen on her folds, which have no validation calls (INTAKE_STEPS Part 4 step 4). Candidate
values: an inner split of each training fold; every grid value as its own model name; the BEANS split only.

**BEANS's ResNets** (same paper; `beans/models.py:8-37`, `evaluate.py:155-217, 265-270`). These read a grid,
so they are S models.
- Input: a power mel spectrogram at 250 kHz, `MelSpectrogram(n_mels=128, n_fft=12500, hop_length=2500,
  power=2.0)`, no log (`beans/datasets.py:45-50`). Cut or zero-padded to 500 frames like the MFCC grid. This is
  the view `mel_power_grid` in part 2, shape (500 time steps, 128 features).
- Network: torchvision `resnet18`, `resnet50`, `resnet152`; from scratch, or `*_Weights.DEFAULT` (ImageNet).
  The (128 × 500) input is repeated to 3 channels and divided by `x.max()` over the whole batch
  (`models.py:32-34`). The 1,000-output layer is kept and `Linear(1000, 10)` is added.
- Training: Adam with defaults, lr ∈ {1e-5, 5e-5, 1e-4}, 50 epochs, batch 32, shuffled, no weight decay, no
  early stopping. The best validation epoch over all learning rates is kept (`evaluate.py:155-217`).
- Published: resnet18 0.443, resnet50 0.548, resnet152 0.483; ImageNet resnet18 0.532, resnet50 0.560,
  resnet152 0.544.
- KIRBy: a new file `src/kirby/models/ts_resnet2d.py`, entry in `PER_SERIES_MODELS`, one name per depth ×
  initialisation. It needs the `mel_power_grid` view in the same row. The learning-rate choice without
  validation calls is open, as for the classical models.

**Fine-tuned encoders: points of comparison only.** VGGish 0.743, AVES-bio 0.748, BioLingual 0.766, CLAP-LAION
0.753. Each one trains the encoder's own weights on audio, so none can read a view. Her words, 2026-11-20, on
these models: "I agree with your proposal in 4" (INTAKE_STEPS Part 4 step 4, "Points of comparison only").
Settings, for the record: VGGish `torch.hub harritaylor/torchvggish`, 16 kHz, 0.96 s examples averaged then
`Linear(128, 10)`, Adam, lr ∈ {1e-5, 5e-5, 1e-4}, 50 epochs, batch 32 (`beans/models.py:50-52`); AVES and
BioLingual: lr ∈ {1e-5, 5e-5, 1e-4}, batch 32, 50 epochs, best on validation (AVES arXiv 2210.14493; BioLingual
arXiv 2308.04978).

**Probes on frozen embeddings.** These are the models behind every published score above 0.75 except the
fine-tunes. A probe is a downstream model on an embedding view, so each one is a KIRBy model. Each needs the
named view from part 2.

| probe | reads | settings (source) | published bats accuracy | KIRBy |
|---|---|---|---|---|
| avex linear probe (Miron et al., arXiv 2508.11845) | time-mean of the final layer (vector) | code `single_models_beans/*.yml`: AdamW, lr 1e-3, wd 0.01, 900 epochs, batch 32 (bird_aves_bio: 24), 5 warmup epochs then cosine to 0.01 × lr, best validation epoch reloaded (`finetune.py:55-56, 137-150, 238-253`), seed 42. Paper says lr 1e-4, wd 0.1 | Table 6 v3: Bird-MAE-Huge 0.733, NatureBEATs 0.720, BirdNET 0.706, sl-BEATs-bio 0.696 … EffNetB0-AudioSet 0.566 | vector model, new `DEFAULT_MODELS` entry tier `extra`. Paper against code lr/wd: open |
| Schwinger linear probe (arXiv 2508.01277; `BioFoundation/.../linearprobing_config.yaml`) | CLS token (transformers) or global average (CNNs) | lr 5e-3 (paper Table 8: 0.01), wd 5e-4, 50 epochs, batch 128, early stop on validation accuracy, patience 5, min delta 1e-3, seed 3, two seeds averaged | Table 12 v1: ConvNeXt-BS 0.6475, ProtoCLR 0.6362, BirdMAE 0.6003 … | vector model, tier `extra`. lr: open |
| Schwinger attentive probe (`attentive_config.yaml`; `modules/models/Pooling.py:5-23`) | last-layer patch tokens (grid) | lr 1.3e-3, wd 7e-3, 50 epochs, batch 128 with drop_last, same early stop, seed 3; AttentivePooling num_heads 12, num_queries 1 (BirdMAE override not checked); audio augmentation on during training | BirdMAE 0.7515, BEATs-NLM 0.7475, BEATs 0.7327, BirdAVES 0.6847, EAT 0.6782, AVES 0.6777, AudioMAE 0.6702, BioLingual 0.6653 | S model on a token grid. Training-time audio augmentation cannot run on a cached view, so the score is not reproduced exactly |
| Miron ICASSP 2026 attention probe (arXiv 2605.10494; avex `configs/evaluation_configs/icassp_birdmae.yml`) | tokens of the last layer, or of every layer | num_heads 8, attention_dim 64, num_layers 1, max_sequence_length 800, dropout 0.3, no positional encoding; 50 epochs, AdamW lr 1e-3, wd 0.01, batch 32, gradient clip 1.0, warmup 5, cosine | no per-task bats number published | S model on a token grid |
| Perch 2.0 prototypical probe (arXiv 2508.04665 Sec. 2.2, 2.5.2) | spatial embedding, (5, 3, 1536) per the paper | 4 prototypes per class, max over them. Optimiser, lr, steps, batch: not published. No code found in google-research/perch or perch-hoplite | peak-select 0.815, random window 0.804 | cannot be built from the source: settings missing |
| Perch 2.0 linear probe (same) | mean embedding, 1536 | not published | peak-select 0.774, random window 0.766, Phase I 0.764, Perch 1.0 0.718 | vector model; settings open |
| MetaPerch prototype probe (arXiv 2607.14072) | — | no probe settings; checkpoint not released (`chirp/projects/metaperch/README.md`) | 0.816 ± 0.003, 5 seeds (not re-checked) | cannot be built |
| Sarkar linear head (arXiv 2604.27936) | time-mean, final layer (vector) | "a linear head trained for 20 epochs"; nothing else stated | Table 3: TE 0.6055-0.7405, BB 0.5075-0.7020 | vector model; settings beyond 20 epochs open |
| Sarkar fusion modules MP, GP, MoE, HYB, SA (same) | per-band embeddings, 16 bands × width (grid) | not stated in the paper; no training script in multiband-audio | MoE best for 7 of 9 encoders, SA for BirdNET and EAT-Bio; TE beats every fusion module | cannot be built from the source: settings missing |
| Cauzinille time-weighted averaging (arXiv 2509.04166) | one layer's frames, 1024 per 20 ms (grid) | a learnable weight per frame, weighted average, then linear; Adam with weight decay (value not reported), lr ∈ {1e-5, 5e-5, 1e-4}, 100 epochs, batch not reported, best layer on validation (not reported), one run | HuBERT 0.74, WavLM 0.76, XEUS 0.77 | S model on a frame grid; wd and batch open |

Her S list has "Attention pooling over time steps, then a linear layer (1 head; 4 heads)". Whether that model
equals the Schwinger or Miron attentive probe is not checked.

#### 1c. Other models used on this kind of data, beyond both lists

- **GMM-UBM, 16 components, on frame-level MFCCs** (Prat, Taub & Yovel 2016, Sci. Rep. 6:39419, Methods, per
  `BEANS.md:107`): 64 MFCCs, 20 ms window, 1 ms hop, voiced frames only, per-channel mean subtracted. Balanced
  accuracy 0.71 for 7 females, 0.56 for 15 bats, not on the BEANS split. Needs the `prat_mfcc_grid` view
  (part 2). The voicing detector is not specified.
- **MiniROCKET features plus an MLP on bat calls**: one search snippet about a Forum Acusticum 2026 paper. Not
  checked. MiniROCKET is not on her lists.
- No agent searched further. The agents' scope was her lists, her research file and the sources it cites.

#### 1d. Open settings for the model sweep

One line per setting. Codex takes each as a named input with no default.
- Which ledger and unit kind carries the sweep (shared section part 0; for BEANS, the screen `BeansBats` entry
  already has the view × model unit, on the BEANS split only).
- Whether the sweep also scores the BEANS split, to check against the published numbers.
- Epochs for every network (her words above).
- Tree count for the interval models: 500 or 200.
- Grid-value choice without validation calls: BEANS classical models, BEANS ResNets, Cauzinille learning rate.
- Paper against code for the avex and Schwinger linear probes: lr 1e-4 or 1e-3 (avex), 0.01 or 5e-3
  (Schwinger).
- Per-fit time limit: KIRBy has none (shared section part 2). f41 used a minimum of 6 minutes per fit.

### 2. Additional views

**Her research covers the learned views and gives their settings. It does not cover hand-crafted acoustic
features, wavelets or scattering, intermediate layers, or per-time-step grids of any learned view.** Those gaps
are listed at the end. Her research names about 48 views. 38 are built by code today, all as time-averaged
vectors. Her rule on views, 2026-11-20: "views need to distinguish between full views and augmented features"
(INTAKE_STEPS lines 193-194). Her research does not mark which is which. You have not said.

**Where views are built.** `tests/experiments/benchmarks/beans_bats_views.py`, `stage_build` (`:241-285`),
writes `views/<view>.npy` under `KIRBY_BEANS_DIR`, one row per call in `calls.csv` order. It runs in the
interpreter named by `KIRBY_SCREEN_PY_BEANS_EMBED` (avex, multiband-audio, transformers 4.45). Every waveform
is cut or zero-padded to 5 s at 250 kHz first (`pad_5s`, `:235-238`). The encoder output is averaged over time
at `:195, 202, 204, 212, 216`.

**What Codex changes to feed these views to KIRBy:**
1. `load_beans_bats` (`per_series.py:365-390`) returns every built view in `'reps'` under its name, after the
   grid. A view's file is `views/<name>.npy`. A missing file raises with the build command.
2. Grid versions: `stage_build` takes `--keep-time`. With it, the encoder's per-time-step output is saved
   before the mean, shape (calls, time steps, width), as `views/<name>_grid.npy`. The time-step counts in the
   tables below are derived from the configs; none was run.
3. Which views enter the `beans_bats` row and which the vector row depends on the open joining rule above.

#### 2a. Views built from BEANS's own preprocessing (native 250 kHz, 0-125 kHz)

| view | settings | shape | source | published score | built |
|---|---|---|---|---|---|
| `mfcc_grid` | torchaudio `MFCC(sample_rate=250000, n_mfcc=20, melkwargs={'n_mels': 128, 'n_fft': 12500, 'hop_length': 2500, 'power': 2.0})`; dB with top_db 80, DCT ortho, HTK mel, center=True (torchaudio 2.2.2 defaults); waveform shorter than 12,500 samples zero-padded; frames cut or zero-padded to 500 | 500 × 20 | `beans/datasets.py:29-43, 53-58` | — | yes |
| `mfcc_stats` | `mfcc_grid` before the transpose, then mean, SD (unbiased), min and max over the 500 frames, padding frames included | 80 | `scripts/evaluate.py:34-40`; port `beans_bats_published.py:193-212` | svm 0.720 … decisiontree 0.474 | code yes, file not built |
| `mel_power_grid` | `MelSpectrogram(sample_rate=250000, n_mels=128, n_fft=12500, hop_length=2500, power=2.0)`, no log; frames cut or zero-padded to 500 | 500 × 128 | `beans/datasets.py:45-50` | ResNets 0.443-0.560 | no; new function beside `mfcc_grid` in `per_series_beans_bats.py` |
| `prat_mfcc_grid` | 64 MFCCs, 20 ms window, 1 ms hop (19 ms overlap), voiced frames only, per-channel mean subtracted | about 5,000 frames × 64 per 5 s | Prat 2016 Methods (not re-checked); filter-bank range, window function and voicing detector not reported | GMM-UBM 0.71 on 7 bats, not BEANS split | no; three settings missing |

#### 2b. Learned views: frozen pretrained encoders

Three ways to bring 250 kHz audio to an encoder (`beans_bats_views.py` header lines 11-24, `to_input` `:220-232`):
- `bb` (baseband): `torchaudio.functional.resample` to the encoder's rate. Everything above half that rate is
  lost.
- `te` (time-expansion): the 250 kHz samples read as if recorded at the encoder's rate. ×15.625 at 16 kHz, so
  0-125 kHz lands in 0-8 kHz and 5 s becomes 78.1 s. Sarkar Sec. 4.1: "15.6x time-expansion".
- `mb` (multi-band): `multiband_audio.MultibandTransform(sample_rate=250000, target_sr=<rate>)`, defaults
  band_width 8000, step 8000, max_freq 125,000, lowpass_factor 0.45. 16 bands: 15 of 8 kHz and 120-125 kHz.
  Each band above 0: biquad band-pass, Q = max(centre/width, 0.5), multiply by cos(2π·centre·t), biquad
  low-pass at 0.45 × target rate, librosa `kaiser_best` resample. Band 0 is only resampled
  (`heterodyne.py:122-170`, `configs.py:94-120`). Each band goes through the encoder and the band embeddings
  are concatenated, so width = 16 × encoder width.

One row is one encoder. Views are `<key>_bb`, `<key>_te`, `<key>_mb` where the mode column says so. Grid shape is
time steps × width at 5 s baseband.

| key | checkpoint (how loaded) | rate | front-end | layer, pooling | width | grid at 5 s (bb / te) | modes built | published bats accuracy |
|---|---|---|---|---|---|---|---|---|
| effnet_all, effnet_bio, effnet_as | avex `esp_aves2_effnetb0_{all,bio,audioset}`, `hf://EarthSpeciesProject/esp-aves2-effnetb0-*` | 16 kHz | n_fft 800, win 800, hop 160, hann, 128 mel, f_max 8 kHz | final conv map, mean over freq and time | 1280 | about 16 / 244 | bb, te, mb | Sarkar BB 0.6085 / 0.6075 / 0.5130; TE 0.7025 / 0.7095 / 0.6620; Miron 0.649 / 0.633 / 0.566 |
| beats_all, beats_bio | avex `esp_aves2_sl_beats_{all,bio}` | 16 kHz | Kaldi fbank 128 mel, 25 ms / 10 ms (her file cites Schwinger: n_fft 512, hop 160, 20 Hz-8 kHz; not reconciled) | final layer tokens, mean | 768 | about 31 / 488 (× 8 freq tokens) | bb, te, mb | Sarkar TE 0.7370 / 0.7335; Miron 0.681 / 0.696 |
| beats_nlm | avex `esp_aves2_naturelm_audio_v1_beats` | 16 kHz | as above | as above | 768 | as above | bb, te, mb | Sarkar TE 0.7405, BB 0.6545; Miron (NatureBEATs) 0.720; Schwinger attentive 0.7475 |
| eat_all, eat_bio | avex `esp_aves2_eat_{all,bio}` | 16 kHz | Kaldi fbank 128 mel, 10 ms shift, **padded or cut to 1,024 frames** (`avex/models/eat/audio_processor.py:26, 121-126`); normalised -5.553 / 4.606 | final layer tokens, mean | 768 | 64 × 8 patches | bb, te, mb | Sarkar TE 0.6055 / 0.7075; Miron 0.655 / 0.639 |
| sl_eat_all, sl_eat_bio | avex `esp_aves2_sl_eat_{all,bio}_ssl_all` | 16 kHz | as EAT | as EAT | 768 | 64 × 8 | bb | Miron v3 Table 6: 0.650 / 0.657 |
| birdnet | avex `birdnet` (ONNX export of BirdNET 2.4, `justinchuby/BirdNET-onnx`, not re-checked) | 48 kHz | dual mel 0-3 kHz and 0.5-15 kHz, 96 bins each | 1024 per 3 s chunk, chunk mean (`extract_embeddings(aggregation='mean')`) | 1024 | 2 / 9 chunks | bb, te, mb | Sarkar BB 0.702, TE 0.740; Miron 0.706 |
| perch2 | avex `perch2` (ONNX `justinchuby/Perch-onnx/perch_v2.onnx`; official checkpoint Kaggle `google/bird-vocalization-classifier/tensorFlow2/perch_v2`, not re-opened) | 32 kHz, zero-padded or centre-cropped to 160,000 samples (`perch2.py:53-57`) | log mel, 20 ms / 10 ms, FFT 1024, 128 bins, 60 Hz-16 kHz | output "embedding", 1536 mean | 1536 | spatial embedding: (16, 4, 1536) per avex docstring, (5, 3, 1536) per the paper; not resolved | bb | 0.766-0.815 (probe-dependent, 1b) |
| birdmae_large | HF `DBD-research-group/Bird-MAE-Large` | 32 kHz | Kaldi fbank 128 mel, 10 ms shift, 512 frames, mean -7.2 / std 4.43 (not re-checked) | `last_hidden_state`, mean | 1024 | 32 time × 8 freq tokens | bb | Schwinger attentive 0.7515, linear (CLS) 0.6003 |
| aves_bio | `storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio.pt` + `.model_config.json` | 16 kHz | raw waveform, HuBERT-base CNN | `extract_features(x)[0][-1]`, time mean | 768 | about 250 | bb | Schwinger attentive 0.6777, linear 0.4677; fine-tuned 0.748 |
| birdaves | avex `aves_bio` = `…/birdaves/birdaves-biox-base.torchaudio.pt` (`aves_model.py:88-90`), loaded `normalize=False` | 16 kHz | raw waveform | final layer, time mean | 768 | about 250 | bb | Miron Bird-AVES-biox-base 0.662 (the code's checkpoint); Schwinger BirdAVES 0.6847 / 0.4895 is a 316M model, a different checkpoint |
| biolingual | HF `davidrrobinson/BioLingual` | 48 kHz | CLAP: 64 mel, n_fft 1024, hop 480, 50 Hz-14 kHz, 10 s (not re-checked) | `get_audio_features`, 512 projection | 512 | no time output | bb | Schwinger attentive 0.6653, linear 0.542; fine-tuned 0.766 |
| hubert | HF `facebook/hubert-base-ls960` | 16 kHz | raw waveform | `last_hidden_state`, time mean | 768 | about 250 | bb | Cauzinille (HuBERT large) T-A 0.62, T-WA 0.74 |
| wavlm | HF `microsoft/wavlm-base-plus` | 16 kHz | raw waveform | as hubert | 768 | about 250 | bb | Cauzinille (WavLM large) T-A 0.68, T-WA 0.76 |
| vggish | `torch.hub harritaylor/torchvggish`, `preprocess=True`, `postprocess=False` | 16 kHz | 64 mel, 125-7,500 Hz, 25 ms / 10 ms, 0.96 s examples | 128 per example, mean | 128 | 5 | bb | fine-tuned 0.743; frozen not published |

Built count: 9 encoders × 3 modes = 27, plus 10 encoders × bb = 10, plus `mfcc_stats` = 38
(`beans_bats_views.py:107-111`).

#### 2c. Defects in the existing view code: the code against what it cites

Each is two things that disagree. None has been put to her.
1. **EAT at time-expansion.** The code feeds 78.1 s of expanded audio. The avex EAT processor cuts every input
   to 1,024 frames of 10 ms, which is 10.24 s. So `eat_all_te` and `eat_bio_te` see the first 0.655 s of
   the 5 s call. Sarkar does not say how long inputs are handled.
2. **BirdNET multi-band.** The code makes 16 bands of 8 kHz, each brought to 48 kHz. Sarkar's formula,
   B = ⌈fs/fm⌉ bands of width fm/2, gives 6 bands of 24 kHz at 48 kHz. Sarkar Table 1 lists B = 16 for bats.
   The paper disagrees with itself; the code matches Table 1.
3. **BirdNET time-expansion.** The code's factor is 250/48 = 5.21 (0-125 kHz into 0-24 kHz). Sarkar states
   15.6× only for the 16 kHz encoders and does not give BirdNET's factor.
4. **HuBERT and WavLM.** The code uses the base models (12 layers, 768), the final layer and the time mean.
   Cauzinille used the large models (24 layers, 1024), the best layer on validation and time-weighted
   averaging. Three differences at once.
5. **Perch 2.0.** The code takes the 1536 mean from a third-party ONNX export. The 0.815 and 0.804 scores read
   the spatial embedding through a prototype probe.
6. **Bird-MAE.** The code takes the mean over all tokens. The 0.7515 score reads patch tokens through an
   attentive probe; the 0.6003 score reads the CLS token. Whether the code's mean includes the CLS token is
   not checked.
7. **Resampling order.** The code pads to 5 s at 250 kHz, then resamples. BEANS `_get_waveform` resamples
   first, then pads (`datasets.py:73-80`). avex reads a pre-resampled copy. Effect not measured.
8. **Band 0 against baseband.** Band 0 of an `mb` view is resampled with librosa `kaiser_best`; a `bb` view
   with torchaudio. So band 0 of `effnet_all_mb` is not `effnet_all_bb`.
9. **BioLingual call.** `ClapProcessor(audios=...)` (`:207`). Whether transformers 4.45 accepts `audios=`:
   not checked.
10. **Evaluation in the view script.** `stage_evaluate` (`:293-323`) scores every view with the five BEANS
    sklearn models on the BEANS split. Every published embedding score uses a torch probe. No number from
    the script is comparable to a published number, and the split leaks (part 3).

#### 2d. Research views not built by any code

One row per view. "Buildable" means a primary source gives every setting.

| view | source in `BEANS.md` | published score | buildable | missing |
|---|---|---|---|---|
| Perch 2.0 spatial embedding (prototype-probe input) | lines 43-44, 111 | 0.815 / 0.804 | partly | shape conflict, (5, 3, 1536) or (16, 4, 1536); needs the ONNX second output `spatial_embedding` |
| Perch 1.0 | lines 62, 78 | 0.718 / 0.605 / 0.535 | checkpoint not checked | checkpoint |
| Perch 2.0 Phase I | line 49 | 0.764 | no | whether a separate checkpoint exists |
| MetaPerch, BioBaseline | lines 42, 45 | 0.816, 0.804 | no | checkpoint not released |
| SurfPerch | line 76 | 0.622 | checkpoint not checked | checkpoint |
| Bird-MAE-Huge | not in her file; Miron v3 Table 6 | 0.733 | checkpoint not checked | checkpoint |
| BEATs AudioSet SSL, BEATs SFT | lines 58, 64, 75, 79 | 0.7327 attentive, 0.705, 0.639 | yes: avex `api/configs/checkpoints/beats_iter3_plus_as2m_{ssl,finetuned_cpt2}.yml` | — |
| EAT base-pretrained, EAT SFT, EAT-AS | line 74 | 0.635 / 0.654 / 0.654 | no avex official config | checkpoint |
| AudioMAE | lines 68, 82 | 0.6702 attentive, 0.456 linear | partly: 16 kHz, n_fft 1024, hop 320, 128 mel (Schwinger Table 12, not re-checked) | checkpoint |
| ConvNeXt-BS | line 71 | 0.6475 | partly: 32 kHz, n_fft 1024, hop 320, 128 mel, 0-16 kHz | checkpoint |
| ProtoCLR | line 72 | 0.6402 / 0.6362 | partly: 128 mel, 50 Hz-8 kHz; rate 16 or 32 kHz (Schwinger tables disagree) | checkpoint, rate |
| ViT-INS | line 132 | none | no | everything but 22.05 kHz |
| CLAP-LAION | line 50 | 0.753 fine-tuned | no | checkpoint, settings |
| XEUS | lines 91-97 | 0.73 / 0.77 | partly: 18 E-Branchformer layers, 577M, 1024-d frames | checkpoint |
| HuBERT large, WavLM large, at a chosen layer | lines 91-97 | 0.62-0.76 | partly | best layer not reported; Sec. 4.3 uses layer 10; ranges HuBERT 3-11, WavLM 4-15, XEUS 2-6 |
| Multi-layer embeddings (last layer of each block) | lines 126, 162-164 | "+0.08 on BEANS" averaged; no bats number | yes for avex encoders via the ICASSP config | — |
| Band entropy and flux per band | line 116 | HYB gating only, worst fusion | partly: 250 kHz log-mel, n_fft 1024, hop 256, 128 mel (`MultibandTransform` defaults); `selectors_entropy.py`, `selectors_flux.py` | 2 per band × 16 = 32 features |
| Pitch-shifted input, factors 0.125 / 0.25 / 0.5 | lines 18, 146 | "lowers the probe's accuracy" | partly | resampling method not given |
| Time-stretched 250 kHz input | line 146 | "did not improve performance" | no | factors not given |
| vggish-s | line 59 | 0.723 | no | fine-tuned only |

#### 2e. What her research does not cover

Her words: "My research outputs SHOULD have this information. If they don't, please let me know."
1. **Hand-crafted acoustic features of the call.** F0, start, end, minimum and maximum frequency, slope,
   duration, inter-syllable interval, spectral centroid, bandwidth, flatness, roll-off, aperiodicity, RMS
   loudness, Wiener entropy. Her file marks them "Not found" for BEANS bats (line 117) and "untested"
   (Recommendation 4). Rose 2021 (line 120) names a set but gives no settings and no score. No settings
   exist anywhere the agents looked.
2. **Native-band MFCC or mel over 0-60 kHz** (Recommendation 2, line 174). No source gives settings. The
   built grid covers 0-125 kHz: 110 of its 128 mel filters have centres at or below 60 kHz (arithmetic,
   not run).
3. **Wavelets and scattering.** "Not found" (lines 88, 118). Nobody searched further.
4. **Per-time-step grids of the learned views.** No source builds one for BEANS bats. Every published grid
   (patch tokens, frames, bands) is pooled inside a probe.
5. **Intermediate layers.** Every built view uses the final layer. Her file says for bat ID "the lower layers
   are more important" (line 164) and gives no per-layer bats number.
6. **Full views against augmented features.** Not marked anywhere (see the start of part 2).

**Diversity.** One row is one kind of information. "Built" means a view exists in code.

| information | views | built |
|---|---|---|
| native 0-125 kHz, hand-built spectral | mfcc_grid, mfcc_stats, mel_power_grid, prat_mfcc_grid | MFCC only |
| native band through an encoder, time-expanded | 9 × `_te` | yes (EAT cut, defect 1) |
| native band through an encoder, multi-band | 9 × `_mb` | yes, concatenated |
| baseband 0-8 kHz | VGGish, BEATs × 3, EAT × 4, EffNet × 3, AVES, BirdAVES, HuBERT, WavLM | yes |
| baseband 0-16 kHz | Perch 2.0, Bird-MAE; Perch 1.0, ConvNeXt-BS, ProtoCLR, SurfPerch not built | 2 of 6 |
| baseband 0-24 kHz | BirdNET, BioLingual; CLAP-LAION not built | 2 of 3 |
| general audio pretraining | VGGish, EffNet-AS; BEATs AudioSet, AudioMAE, EAT-AS not built | 2 of 5 |
| speech pretraining | HuBERT, WavLM (base); XEUS not built | 2 of 3 |
| pooling other than the time mean | attentive tokens, prototype spatial, T-WA frames | none |
| intermediate layers | multi-layer | none |
| hand-crafted call acoustics | 2e item 1 | none; no settings |

### 3. Wiring check: the BEANS source against KIRBy

**Result.** The KIRBy grid is the array BEANS computes before its summary statistics. An agent recomputed three
calls (69809.wav, 71889.wav, 46690.wav, rows 0-2) with BEANS's own reader and `_get_spectrogram(return_mfcc=
True)`. Each matched its row of `mfcc_grid.npy` with maximum absolute difference 0.0. A second agent re-ran it:
same result. The BEANS split rebuilt from `annotations.csv` reproduces BEANS's md5 hashes for all three CSVs,
and the `split` column of `calls.csv` matches it on all 10,000 calls.

One row is one step. "Same" means checked equal.

| step | BEANS (file:line) | KIRBy (file:line) | same or differs |
|---|---|---|---|
| calls kept | `scripts/bats.py:9-10`: every row of `annotations.csv`, label = Emitter | `per_series_beans_bats.py:269-297` reads `calls.csv`, checks the 10 emitters | same: 10,000 calls, 1,000 per bat, same order |
| label set | `datasets.yml:40-41`: [111, 210, 211, 215, 216, 220, 226, 228, 230, 231] | `per_series_beans_bats.py:85` | same |
| label codes | `beans/datasets.py:116`, yml order | `per_series.py:221` sorted as integers | same: 111→0 … 231→9 |
| split | `bats.py:13-14`: `train_test_split(test_size=0.4, random_state=42, shuffle=True, stratify=label)`, then halved; 6,000 / 2,000 / 2,000 | grouped 5 folds (`per_series.py:383`; `find_best_hybrid.py:5249-5250`) | differs, approved |
| audio reader | `datasets.py:17-22` `torchaudio.load` | `per_series_beans_bats.py:220-235` `scipy.io.wavfile.read` | differs, approved; values equal |
| sample rate | `datasets.yml:42` 250,000; resample only if different | `:91`, raises on any other rate | same in effect |
| mono | `datasets.py:24` mean over channels | `:233-234` | same |
| short waveform | `datasets.py:32-33` zero-pad to 12,500 samples | `:259-260` | same |
| 5 s limit | `datasets.py:53-58`: cut to 500 frames after the MFCC, zero frames after | `:262-264` | same |
| MFCC | `datasets.py:35-43` | `:251-257` | same constructor; torchaudio 2.2.2 against 0.12.1, approved |
| grid kept | (20, 500) into `spec2feats` | `:266` transposed to (500, 20) | same values |
| summary statistics | `evaluate.py:34-40` mean, SD, min, max → 80 | grid row: none; port `beans_bats_published.py:193-212` | grid row differs (uses the grid); port same |
| scaling | `evaluate.py:70` StandardScaler on the 80 statistics, training calls | `preprocess.py:306-311`: one mean and SD per coefficient, training calls, all 500 time steps | differs |
| model choice | `evaluate.py:61-118` best validation accuracy | nested search, no validation calls | differs, open |
| ResNet input | `datasets.py:45-50` mel power, no log; `models.py:32-34` 3 channels, ÷ batch max | not built | differs (part 1b) |
| VGGish input | `datasets.py:63-90` resample to 16 kHz, then cut or pad to 5 s | `beans_bats_views.py` pads at 250 kHz, then resamples | differs, order (2c item 7) |
| tabular row | — | `beans_bats_tabular`: her six transformations of the scaled grid | differs: none of the six is the 80 statistics |
| metric | accuracy | `dataset_policy.py:403-404` accuracy | same |

**Groups.** Calls whose recording times are at most 60 s apart are chained into one group: 7,634 groups,
largest 16 calls, every source recording inside one group. 607 groups hold calls from more than one bat.
Re-measured 2026-12-16.

**Every difference, as two things that disagree:**
1. **Split.** BEANS scores one stratified random split. KIRBy scores 5 grouped folds. In the BEANS split, 46
   source recordings have calls on both sides and 977 groups straddle it. Approved: "That sounds good"
   (2026-11-20).
2. **Validation calls.** BEANS chooses every grid value on 2,000 validation calls. KIRBy's folds have none.
   Open (part 1d).
3. **What is scaled.** BEANS scales the 80 statistics. KIRBy scales the 20 grid features, pooled over 500
   time steps. Her rule: "Scaling, one mean and SD per feature from the training data only: 'yes'"
   (2026-12-14, `02:230`). Also: "Feature scaling - yea try both. And make it clear in documentation that this
   should be a decision" (2026-12-04, `02:92`).
4. **Padding frames after scaling.** In BEANS the padding frames stay 0. KIRBy's scaling maps each padding
   frame to −mean/SD of its coefficient, and the padding frames enter the mean and SD. In the three calls
   checked, 263, 368 and 312 of 500 frames are padding. RoBo6 has a rule that keeps 0 at 0
   (`SCALING_NON_ZERO_MEAN_SD`, `preprocess.py:312-320`); the `beans_bats` rule does not. Not put to her.
   Candidate values: keep the current rule; use the RoBo6 rule; compute mean and SD on non-padding frames only
   and leave padding at 0.
5. **Padding inside the transformations.** BEANS's statistics read padding as zeros. KIRBy's six
   transformations read the scaled grid, so a padded call ends in a run of constant non-zero values. For a
   1.3 s call the last quarters (125 time steps each) are almost all padding. Not put to her. Follows from
   item 4.
6. **The 80 statistics as a view.** BEANS's feature set is mean, SD, min and max. `beans_bats_tabular` builds
   six other transformations. Her words: "Transformations into vectors - see description - I'll need to
   actually test which transformations work" (2026-12-10, `02:93`). You have not said whether `mfcc_stats` is a
   view.
7. **Audio reader, library versions, seeds, float64.** Approved as changes 1-4, "1 and 2 - all seem good"
   (2026-11-20, INTAKE_STEPS Part 4 step 1). The seeds and float64 apply to the port only. The view script
   passes `seed=42` to the port's decision tree, GBDT and XGBoost (`beans_bats_published.py:269, 272, 275`);
   BEANS sets none.
8. **Gradient boosting rerun.** The port scores 35 of 2,000 test calls below the published 0.674. Cause not
   tested.
9. **Colony set-up.** Bats 226 and 228 were recorded in one set-up only (INTAKE_STEPS Part 4 step 2). Neither
   the BEANS split nor `group_60s` separates set-up from bat. Not discussed.
10. **View script split.** `beans_bats_views.py` ranks views on the BEANS split, which leaks (item 1). The
    framework uses the grouped folds.

**Leakage check: nothing is fitted on all 10,000 calls before the split.** Each call's MFCC uses that call
alone; the top_db clip is relative to the call's own maximum. Grid scaling is fitted on each fold's training
calls (`preprocess.py:61-62`; `PerFoldPreprocessing.fit`, `preprocess.py:866-894`, not re-opened). The
tabular views are built per fold (`find_best_hybrid.py:10436-10439`); `VectorView._compute` was not read. The
groups come from recording times, not labels (not re-checked). Frozen encoders fit nothing.

### 4. Open items for her, in one list

Each is decided by her; Codex takes it as a named input with no default.
1. How grid views with different time-step counts are joined (three facts, above).
2. Which ledger and unit kind carries the sweep, and whether it also scores the BEANS split (1d).
3. Epochs per network; interval tree count; grid-value choice without validation calls; probe learning rates
   where paper and code disagree (1d).
4. Which views are full views and which augmented features (2).
5. Whether to fix the view-code defects in 2c, and how (EAT cut, BirdNET bands and factor, HuBERT/WavLM size
   and layer).
6. Padding frames under scaling and inside the transformations (3, items 4-5).
7. Whether `mfcc_stats` and `mel_power_grid` are views (3, item 6; 1b ResNets).
8. The colony set-up confound (3, item 9).
