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

(being written)

## LSST

(being written)

## UCR Crop

(being written)

## RML22

(being written)
