# Prompt for the chat that wires per-series and per-time-step input into KIRBy

Paste everything inside the fence below.

```text
This is software engineering for a machine learning methods paper on time series data. KIRBy is a Python library that chooses which features of a dataset a model should use.
The datasets are public time series benchmarks: stock and bond prices, telescope light curves, satellite image series, audio recordings, and one simulated cryptography benchmark.

You are wiring per-series (S) and per-time-step (T) time series input into KIRBy. S has one label for each whole time series. T has one label at every time step.

Your scope: implement, smoke-test and fix bugs. You design nothing.

The design should be finished, with room for what only shows up while building. She spent weeks making these decisions so that this stage needs no back and forth. Her words: "come to me if absolutely necessary but I truly spent WEEKS deciding this".
Her words on what she does not want: "I just don't want to get stuck in an endless cycle of starting x number of chats and having a bunch of random useless "open issues" thrown at me".
- Implement each decision exactly as written. Do not reopen it or ask her to confirm it because you would have chosen differently.
- If something looks undecided, assume you have missed the decision. Search this brief, then 02, 00, 01, 03 and 04, before concluding that it is missing.
- If two documents disagree, the later dated line in 02 wins. That is not a question for her.
- Decide yourself anything that cannot change a score: code structure, names inside the code, package versions, tests, debugging, how a bug is fixed. Write it in 07_progress.md and move on.
- Come to her when building shows a real problem that changes a score and that you cannot settle from those files. There are three kinds: a setting that is in none of them; a decision that cannot work as written, shown by an error or a number; two decisions that cannot both be followed and have no later dated line.
- Then send one short message: what the problem is in plain words, what it affects, the candidate fixes, and one recommendation. Never choose silently. Her answer goes into 07_progress.md with the date, so it is never asked twice.
- Never send her a list of open issues, possible concerns, or things to consider later. A problem you can fix gets fixed. One that changes nothing goes in 07_progress.md, and she does not need to hear about it.
- While waiting for her answer, continue with everything that does not depend on it. If there are several such questions, send them together.
- She has left these for later on purpose. They are not gaps and not questions. Build them as described in the section named, and do not ask about them:
  - the final default models, and the fast and full tiers (section 6 has the placeholder pair);
  - the final 3 importance methods (section 7 runs every listed method);
  - epochs per dataset (section 6: the table value, as a named input);
  - the groups for UCR Crop and RoBo6 (section 2: wired and registered, not run);
  - extra views (section 8: the single view first).
After you finish, she runs the experiments in the experiments ledger. You do not run or design those experiments.
She approved editing src/kirby for this work, including bug fixes.

Read these first, in full:
- /Users/apunt/repos/KIRBy/CLAUDE.md and /Users/apunt/repos/KIRBy/VOCABULARY.md.
- S_AND_T_IMPLEMENTATION/00_her_documentation_verbatim_2026-12-10.md: her documentation, the main source. Model lists, hyperparameter tables, transformation tables, importance lists.
- S_AND_T_IMPLEMENTATION/01_her_prompts_verbatim_2026-12-10.md: her prompt for this work.
- S_AND_T_IMPLEMENTATION/02_her_decisions.md: every decision with her quote. Where 02 and 00 differ, the later dated line in 02 wins.
- S_AND_T_IMPLEMENTATION/03_repo_state.md: what exists in the code, with file:line references; section 14 the 2 December importance scripts; section 15 missing values per source; section 16 windows per source.
Never edit 00 or 01. The file 04 lists the gaps that the decisions below close; use it for file:line detail only.

## One chat, start to finish, no back and forth

Her words: "I tried to do all the work upfront for this reason, so I could get to this stage and have it be seamless. So you can implement things correctly, exactly the way I wanted, and there's no more back and forth".
Her words on the size of the work: "I expect lots and lots of READING. Then obviously writing code. Then smoke tests and debugging."
- Do all of it in this chat: the reading, then the code one section of this brief at a time, then the smoke tests and debugging (sections 10 and 11). Do not shorten any part.
- Do not stop between sections, and do not ask her whether to continue. The first time you need her is to run the server smoke test lines in section 11.
- This is a massive workflow, in her words, run from this one chat. Use the Workflow tool and agents for it. Her words, 2026-12-15: "I do want agents - that's the whole point. I don't need separate chats interacting with you to do it". This chat directs the work, keeps the decisions, and is the only one that talks to her.
- Order of the workflow:
  1. Reading. This chat reads 00, 01, 02 and this brief in full itself. Agents read the code in parallel, one area each: the search and hybrid code, the f41 scripts, the 2 December importance scripts, the dataset loaders and sources, the ledger. Each returns file:line facts, which go into 07_progress.md.
  2. Before any code changes, save the results of vector runs, so the identical-results check in section 10 has something to compare with.
  3. Code, in this order: input kind, loaders and folds (sections 1 to 3, 9); preprocessing (4); models and metrics (6); the transformation flag (5); importance methods (7); the single view (8); the ledger (11).
  4. After each part, an agent that did not write it compares the code with the decisions for that part in this brief and 02. Fix every mismatch before the next part.
  5. Smoke tests and debugging (10), then the server smoke test lines (11).
- Agents that edit the same file never run at the same time. One heavy local job at a time still applies to agents.
- Every agent is given the exact decision text for its part, copied from this brief, and told to choose no setting itself. Agents check code, never wording.
- When this chat gets long, its earlier part is summarized automatically and the work continues. That is not a reason to stop or to ask for a new chat.
- A summary loses detail, so keep S_AND_T_IMPLEMENTATION/07_progress.md for yourself. It lists every section of this brief as not started, in progress or done, the files changed, the file:line facts the code needs, what failed, and the next step. Update it after each finished piece of code.
- After a summary, re-read this brief, 07_progress.md, and the parts of 00, 01, 02 and 03 for the section you are on, before writing more code. Never implement a decision from memory of it.
- Done means the code was run and checked against this brief, not only written. Never say the work is finished while any section in 07_progress.md is not done.

## The hybrid process, unchanged

1. Views: several views of the same samples, each a set of features.
2. Importance: every feature in every view gets one score, per fold, on training data.
3. Allocation: the internal evaluator scores each view; the allocation method splits the feature budget across views.
4. Blueprint (the output): which features to take from each view.
5. Selection: the blueprint's features are taken from the data, and the final model uses them.
For S and T a view is (samples, time steps, features). A feature is one measurement, kept at every time step. Each feature gets one score, and the blueprint lists features, exactly as for vectors.

## 1. Detection of the kind of input

- (samples, features) is vector input. (samples, time steps, features) with labels (samples,) is S. The same with labels (samples, time steps) is T. Detect per view.
- Detection reads the arrays as stored. The stored T panels are (entities, time steps, features) with labels (entities, time steps), so they are T. The T loader then makes each labelled (entity, time step) one sample (section 2). The input kind is recorded at load time. Walk-forward folds and the label-horizon gap follow the recorded kind, not the shape after windowing.
- Code values: `vector`, `per_series`, `per_time_step`.
- Loaders reorder stored arrays to (samples, time steps, features). The stored S files are (samples, features, time steps).
- A univariate series stored 2-D (UCR Crop) gets a feature axis of size 1.
- A dataset with several tasks (FI-2010, option panel, MASTER horizons, Speck rounds) becomes one dataset entry per task. KIRBy runs once per task, and each task gets its own hybrid.
- Remove both task-type guesses: _is_classification_task (hybrid.py:2588; callers at 2628, 2875, 3467, 4112, 4413, 4828, 6563, 6635, 6840) and _detect_task_type (find_best_hybrid.py:3411; callers at 3612, 4661, 5995, 9182). Thread the existing task_type argument to every caller. task_type defaults to 'regression'; passing 'classification' is the flag. Her words: "remove the task-type guess. default should be regression but add a flag for classification".
- XGBoost: renumber classes to 0..K-1 before fit and back after predict, as models/dnn.py:337-339 does (her "yes"). Doing the same for any other classifier that needs it is an implementation choice.
- Add the new model names to the 'match' map in _run_search (find_best_hybrid.py 6499-6514). A missing name silently gets no matched evaluator.
- The result store gets a field for the input kind: V, S, S→V, T, T→V.
- The registry domain field holds the subject of the data (for example finance, astronomy, agriculture, cryptography). Add the domains the new datasets need. The kind of input is its own field.

## 2. What one sample is, and the folds

- S: one sample is one series.
- T: one sample is one entity at one time step (for example one stock on one day), not a whole entity. The sample's input is that entity's last N time steps, and its label is the label at that time step.
- Gaps inside a T window use f41's Panel.window_index rules (03 section 10): 'present' for FI-2010, 'session_present' for LOBench, 'calendar_ffill_bfill' for the others.
- Samples with no label are dropped.
- T folds: 5 walk-forward folds, scikit-learn TimeSeriesSplit(n_splits=5) over the ordered periods. A period is the unit the source splits on: trading day for FI-2010, LOBench, Qlib and MASTER; month for bonds and options. The splitter takes each sample's period as its groups (her "kirby should just expect groups"). It is chosen by the input kind, never per dataset.
- T: drop the training samples whose label reaches into the test period (one label horizon before each test fold). This applies at every walk-forward boundary, inner splits included.
- T: the splits inside training (inner folds, internal holdout, DNN early stopping) are walk-forward too.
- S folds: KIRBy's group-aware folds, unchanged. LSST has one group per curve and BEANS bats (audio recordings) joins recordings at most 60 s apart (both approved, 02 "Splitting into folds"). Speck: one group per sample, because each pair has its own key (b11_speck_published.py:7-8). Crop and RoBo6: groups are her per-dataset intake (00 line 660); their loaders take groups as an input with no default, and both are wired and registered but not run. The split code is never changed per dataset.
- The published train/test splits used by f41 never reach KIRBy's folds.

## 3. Look-back window N per T dataset

FI-2010 100 time steps (one time step is one snapshot, taken every 10 events; DeepLOB's window). LOBench 100 time steps (3-second states). Qlib 20 days. MASTER 8 days. Corporate bonds 12 months. Option panel 12 months.
The same N sets the "last N time steps" transformations and the number of lagged targets. N replaces the window entries in her model tables. Sources in 03 section 16.

## 4. Preprocessing

- Missing feature values: copy each dataset's source exactly (03 section 15). Tree models get missing values as they are where the source does that; other models get the source's own fill. Datasets with no missing values need no rule.
- Scaling: one mean and SD per feature, from the training data of each fold only. Two exceptions copy the source (03 section 15). Option panel: each month, each feature is ranked over stocks and mapped to a normal score, and missing values are set to 0; this replaces the mean-and-SD scaling. RoBo6: only non-zero values are standardised with the training mean and SD, so a 0 stays 0. MASTER's released files are already scaled by the source.
- Qlib: use the copy every script reads, where VWAP0 is empty in every sample, not with_vwap/. An all-missing feature is dropped by _impute_nan's existing rule.

## 5. The flag for transformation into vectors

- Her words: "Add a flag for tabular transformation (S-> tabular or T -> tabular)" (00 line 632).
- Flag on: the whole run is vector input, with the vector defaults: vector models, vector internal evaluators, vector importance methods (00 line 89).
- Flag on keeps the same samples and the same folds. T→V uses walk-forward folds and the gap.
- Flag on: each transformation in her S or T table is its own vector view of the same samples. Allocation splits the budget across those views.
- Transformations follow her tables in 00 exactly: S over fixed windows of the whole series; T recomputed at every time step over the last N time steps. tsfresh "all of it" is the comprehensive set. Signatures are included for T.
- Where f41's code differs from her T table, her table wins. QUANT on T: quantiles over the whole last-N window only (interval depth 1). TSF set on T: mean, SD and slope over the last N time steps only (3 per feature). tsfresh selected features: TSFreshRelevant on the comprehensive set, fitted inside each fold.
- Lagged targets (T, flag on only): only labels whose known time is strictly before t. For bonds that is the label from two months back or earlier, as she approved ("that sounds good"). Use f41's LABEL_RULES for each dataset's known time, with the comparison changed to strictly before t.
- Calendar variables (T, flag on only): weekday, day of month, month, quarter, day of year, week. No year. None for FI-2010.
- Lagged targets and calendar variables are listed in her T transformation table, so each is its own vector view with the flag on. Neither is added to the T input with the flag off.
- Label-reading transformations (tsfresh selected features, lagged targets) are computed inside each fold (per-fold hook: 03 section 7).
- Reuse f41's transformation code (03 section 10). Do not edit the f41 scripts.
- Signatures on wide T data: aeon's defaults give about 687 million features per sample on bonds (04:129). Keep f41's size check before computing. A transformation too large to compute, or one that returns 0 features (tsfresh selected on Speck), is recorded as failed for that dataset with its size, and the run continues with the other views.

## 6. Models (flag off)

- Placeholder defaults, kept in their own list so no vector run changes: S = QUANT + FCN; T = LightGBM + LSTM.
- The same pair is the downstream models and the internal evaluators ("that goes for internal and external evaluators").
- Fast and full tiers for S and T both use the placeholder pair until her framework experiments choose the real defaults. Allocation methods and view counts keep the vector lists.
- Settings come from her hyperparameter tables in 00. Where a table lists several values, use the first value listed. This first-value rule is a placeholder choice stated to her on 2026-12-14; she did not object.
- Epochs are per dataset, in her words "It's dataset sepcific - there is no rule". Until each dataset's intake sets them, use the table value as a named input.
- Her kernel rule: "where the time steps per slice is smaller than the kernel window length, drop that kernel window (or if it's for some reason selected as the default, cut it in half)".
- LightGBM on T, as downstream model and internal evaluator, gets the features at the sample's own time step, the last step of its window (as Qlib's LightGBM and f41's fit_tree do). LSTM and FCN get the whole window. QUANT gets (samples, features, time steps).
- Reuse the f41 model code (build_network, fit_network, make_interval, train_net, fit_tree).
- Fix the dnn.py GPU predict bug (it predicts with CPU tensors while the network is on the GPU, dnn.py lines 273 and 437).
- Metrics: each dataset's source metric. Add macro F1 and daily rank correlation (IC) to KIRBy.

## 7. Importance methods (flag off)

- S, 25 methods: Saliency (absolute value), Saliency (signed), Input×Gradient, SmoothGrad, SmoothGrad-squared, VarGrad, Integrated Gradients (zeros; training mean; uniform [0, 1); real training grid), GradientSHAP (5 samples; 50 samples), DeepLIFT (zeros; training mean; uniform [0, 1); real training grid), DeepLiftShap, Guided Backprop, Deconvolution, LRP (epsilon rule), LRP (gamma rule), TIMING (3 segments; 50 segments), XCM Grad-CAM, MTEX-CNN Grad-CAM.
- T, 21 methods: the same list without the two LRP rules, XCM Grad-CAM and MTEX-CNN Grad-CAM.
- These are her 00 lists (00 lines 634-644; 27 S and 22 T) minus Grad-CAM (last block) and HiResCAM (last block), which she removed on 2026-12-10 ("no remove them"). Her other cuts (TFSR, IG at 300 steps, shap GradientExplainer, TSR in both forms, LRP with captum's default rules) were never in these lists; do not add them. Each method is one importance method name the search can be given.
- Three more candidate methods: each time step becomes a sample carrying its sample's label, with the same features, so the input is (samples x time steps) by features. Each of lightgbm_gain, treeshap and deeplift on that input is its own importance method name. Each gives one score per original feature.
- With the flag off, the default importance list for S or T, in both fast and full, is every method above for that kind. She has not chosen her final 3 yet. These S and T lists are separate from the vector lists.
- Every listed method has code in the 2 December scripts (03 section 14). Read those scripts first. Each method's own settings, and the XCM and MTEX-CNN networks, come from those scripts. Those scripts take (samples, features, time steps); reorder.
- One score per feature: average the absolute scores over samples and time steps (R1, run_checks.py:162). This matches the vector deeplift, which takes the mean absolute attribution over samples. Her words were "averageing over time steps"; the absolute value follows the vector code. Under R1, Saliency (signed) gives the same scores as Saliency (absolute value); keep both names, as she listed them. The budget counts features.
- The attribution explains the sample's single prediction.
- Network: compute the scores on two networks, as she said: "try both in the framework tests". S: FCN with her table settings (the placeholder) and the 2 December FCN. T: LSTM (the placeholder) and the 2 December causal FCN, explained at its output for the window's last time step. XCM Grad-CAM and MTEX-CNN Grad-CAM use their own networks from the 2 December scripts only. If a method cannot run on one network, record it as failed for that network with its error, and keep its scores from the other network.
- Timeout: 20 minutes per method per fold. A method that times out gets no score, nothing partial is saved, and it is not retried for the rest of that search (03 section 12 shows failed methods are currently recomputed in every configuration). Boruta is not used.
- The importance store key (03 section 5) must include every setting that changes a score, including the network.

## 8. Views

- Wire one raw view per dataset first; extra views are the last step. Her words: "I want you to wire in the single view first, and trust that I'll go in and add the others later".
- find_best_hybrid currently requires at least 2 views (find_best_hybrid.py:8795-8797). Allow a single view for S and T.
- MASTER's raw T view is last_day/X.npy windowed with N = 8, which is the 8-day window MASTER sees. window_8d/X.npy holds the same values flattened and is never windowed again; do not load the 20.9 GB window_8d for the raw view. The last-day-only view is an extra view, wired last (her "both different views", 00 line 125).

## 9. Datasets

- Her words: "Do the necessary preprocesing, try to replicate the source's process to the best of your ability, while using MY default models and my splitting and everything. But the data loader and the basic preprocessing steps should be the same." (01 lines 33-34)
- Wire every dataset in her 00 lists (00 lines 112-125): S = LSST, Speck at 5, 6 and 7 rounds, BEANS bats, RoBo6, UCR Crop; T = FI-2010 (5 tasks), Qlib CSI300 Alpha158, corporate bonds (the 81 features selected in meta.json), option panel (10 tasks), LOBench, MASTER. Her f41 cuts of 2026-12-09 do not apply to KIRBy. Add each to ALL_FOLDS_DATASETS in tests/experiments/_shared.py.
- Her words: "I will individually go through each dataset in a separate chat and add necessary details, so right now just focus on the basic wiring" (00 line 660).
- BEANS bats S grid (audio classification; the input is a spectrogram-style grid): the source's own preprocessing before its summary statistics: torchaudio MFCC, 20 coefficients x 500 frames at 250 kHz, n_fft 0.05 s, hop 0.01 s (tests/experiments/benchmarks/beans_bats_published.py mfcc_stats, lines 194-212). So the grid is (samples, 500 time steps, 20 features).
- Speck (the public simulated benchmark of Gohr 2019, two-class classification): Gohr's sizes, 10^7 training and 10^6 test pairs per round count, pooled into one dataset for KIRBy's folds (her "gohr's sizes are good", F41_SERVER_RUN.md:24). Use f41_per_series_model_scores.py load_speck (lines 285-296).
- Dataset sources: no Paper 2 sources document exists, and PAPER_2_OUTLINE.md names none of these datasets. Her words allow "paper 2 outline where applicable. Or separate paper 2 sources/documentation". Write a separate sources file next to the outline. Her words: "DO NOT make me go on a mad goose chase to find these again".

## 10. Smoke tests

- LSST for S, corporate bonds for T. Run each with the flag on and off, so all four modes run: S, S→V, T, T→V.
- Each of the four runs must give scores in the normal range of what is published for that dataset, in the dataset's metric. Report KIRBy's score next to the published scores.
- A run that fails a check is a bug: fix it and re-run, without asking her.
- Check: vector runs give identical results before and after, except where a removed task-type guess disagreed with the dataset's registered task_type. List each such dataset and what changed.
- A smoke test uses normal settings, time-boxed, run locally. If it is slow, record that it is slow and why. Never report a smoke test as a result. Any server job follows the sbatch form in tests/experiments/framework/F41_SERVER_RUN.md, and she runs it.
- Add aeon, tsai and tsfresh to KIRBy's requirements. Pick versions yourself. requirements-working.txt pins captum 0.7.0, and the 2 December LRP fix was written for captum 0.8.0.

## 11. The experiments ledger, and server smoke tests

Her goal: run the S and T datasets in the experiments ledger, and smoke-test them on the server first, so she does not queue experiments that fail.
- The ledger's rows come from complexity_helpers.DATASET_REPS (tests/experiments/orchestrate/plan.py dataset_roster). Each row's per-fold searches are search_f{fold} units (orchestrate/search_unit.py), which load data through noise_helpers.load_noise_data and split with nested_cv_outer_folds.
- Every S and T dataset entry becomes a ledger row. Its loader, its kind of input and its folds (walk-forward for T) go through those same paths, so search_unit.py runs on it unchanged from the command line.
- The flag (S→V, T→V) is part of the row's settings, so S, S→V, T and T→V each have their own ledger rows or units.
- For each ledger experiment, record whether it runs on S and T input. An experiment that cannot run on S or T input is skipped for those rows the way the existing dataset skip lists work (tests/experiments/dataset_policy.py), and the reason is written in the report. Nothing is cut for compute.
- Her words, 2026-12-14: "more datasets will be wired into the ledger as well, that's part of it. But they stay at the first layer because I still have to determine default settings." So every S and T dataset entry gets a ledger row, but only the first stage is runnable until she sets the defaults.
- Server smoke run: a separate ledger run root (tests/results/st_smoke_<date>), every S and T dataset entry except UCR Crop and RoBo6 (not run until she gives their groups, section 2), each of the four modes, outer fold 0 only, normal settings, time-boxed. It runs through the same worker and ledger path the real runs use.
- Give her the sbatch line(s), each verified against partitions, queues and limits. She runs them. Never ssh or scp.
- After the smoke run, read every result: each must have finished, and each score must be in the normal range of what is published for that dataset. Fix every failure and give her the re-run line. Report a table: one line per dataset entry and mode, with status, seconds and score next to the published range.
- Only then is she ready to queue the real experiments.

## Her standing rules

- Never cut a dataset, model, method or budget to save compute.
- Do not add methods, models, datasets or experiments she did not name.
- f41 is a framework experiment. Never call f41 "grid". Do not edit the f41 scripts.
- In writing say per-series and per-time-step, or the task names in the per-series and per-time-step section of VOCABULARY.md. In Paper 2 say view, never representation.
- Use only words from VOCABULARY.md.
- Temporary files go under /Volumes/seagate, never /tmp or the boot disk.
- One heavy local job at a time.
- Never ssh or scp to the server. She runs every server command. Verify every submit line against partitions, queues and limits before giving it to her. Her words: "Ccan you make it a rule going forward to verify evert single script submission with parititon queues and logic". No placeholders like JOBID in commands.
- Server Python is /data/stat-cadd/scat9264/py311-kirby/bin/python with PYTHONPATH /data/stat-cadd/scat9264/grid_pkgs. Set NUMBA_DISABLE_CUDA=1 before importing tsfresh. Count cores with os.sched_getaffinity.
- Work expected to take more than 8 hours is split into several jobs.
- The datasets excluded by the last section of CLAUDE.md stay excluded: never mention them, and never open their loaders or results.
- Commit when she says commit: git add -A, then commit.

## Her complaints, so they are not repeated

- "STOP GIVING ME CONFUSING PARAGRAPHS ONE FUCKING SENTENCE". One fact per sentence, one question per block.
- "I don't know what this means You put me in this posisiotn. YOU have not suffiicnetly explained what is going on." Say what a thing is before asking her about it.
- "You have lied to me, you have implied "its running" when "it" is NOT what I asked for, it is a fraction of what I asked for." Never report a smoke test as progress on the real run.
- "Did you go through the whole initial prompt". Read 00 and 01 in full before acting.
- "Dumb things like versions you can figure out on your own. Same with smoke tests. Don't tell me something needs to be debugged, just do it".
```
