# Her decisions on per-series and per-time-step input

The main sources are `00_her_documentation_verbatim_2026-12-10.md` and `01_her_prompts_verbatim_2026-12-10.md`.
The 00 and 01 files hold her original text. Where a dated decision in this file is later than 00 or 01, the later decision wins.

One line is one decision. Each line gives her words in quotes, then the date, then the source.
A decision is listed only where she wrote the value herself.
Where she answered "yes" or "sure" to a proposal, the line gives the proposal and her reply, both quoted.
Where a later message of hers replaces an earlier one, the earlier line is marked superseded.
The chat log files are under `~/.claude/projects/-Users-apunt-repos-KIRBy/`. Text copies split into parts are under `/Volumes/seagate/claude_tmp/st_logs/`.
In this file, "log eba4a98f" means the chat that ran the default-model framework experiment (f41).
"log 72933281" means the chat that screened the importance methods.
"log 84989a48" means the chat that wrote the model lists.
"log be255c56" means the activity-cliff chat.

Paths used below, from the repository root:
- INTAKE_STEPS.md is `scratchpad/new_dataset_intake/INTAKE_STEPS.md`.
- final_lists_2026-12-02.md is `scratchpad/new_dataset_intake/grid_model_options_2026-12-02/final_lists_2026-12-02.md`.
- T_models_options_with_sources.md is `scratchpad/new_dataset_intake/grid_model_options_2026-12-02/T_models_options_with_sources.md`.
- F41_SERVER_RUN.md is `tests/experiments/framework/F41_SERVER_RUN.md`.

## Purpose and scope

- "I want to be able to pick the best features on classical vector-based classifers as well as grid-based predictions. ... I want it to be just as easy to run as the standard vector case." 2026-12-01, quoted in a brief in log eba4a98f part 00 line 23 (her sentence inside a brief, not a direct message).
- "What's the point of all of this: implementing the new flag + associated data processing for S and T data". 2026-12-02T18:12, log eba4a98f part 00 line 1760, inside the documentation she pasted in that message.
- The same message, lines 1761-1771, gives her key and her flags: "V = vector-based modelling", "S = grid-based modelling, one label per sample", "T = grid-based modelling, one label per time step", and "Flags: (TODO: rename these, should describe the input you have and how you want to model it, unsure if one or two flags) - V (default) - S - S -> V - T - T -> V".
- "So i actually don't want this chat to do it, since I want you to focus your energy on getting those default models set". 2026-12-10, 01 file line 52.
- "Again I'm not asking you to implement anything, I am asking you to get all the documentation together to prepare anoher chat to implement S and T pipelines in the KIRBy framework". 2026-12-10, 01 file line 65.
- "Make sure to save my initial prompt as the main source of documentation". 01 file line 18, inside her planned importance-method prompt. Her planned importance-method prompt is saved in 01 section 1.
- "I need you to record my documentation, I've been creating it manually because I was unhappy with how you were handling things, but I think it's time to pass it off. FIRST STEP should be to copy it directly". 2026-12-10, 01 file line 63. The 00 file is that copy.
- Superseded by the line above: "Change of pace, I'm keeping the documentation, not you. You just respond to my questions so I can change the documentation as I like". 2026-12-02T17:20, log eba4a98f part 00 line 847.
- "make sure to reference vocabulary and claude.md". 01 file line 16.
- "But the settings documentation is the agreeed upon source of truth right?  So shouldn't this be fixed". 2026-12-04T02:47, log eba4a98f part 03 lines 875-876. She asked the quoted question about a gap between her settings documentation and the code.

## Detection of the kind of input

- "Okay let's do this, and then a tabular_transformation flag for S and T when applicable (ignore if its already tabular)". 2026-12-02T20:35, log eba4a98f part 01 lines 963-972. She wrote the quoted sentence in reply to the three shape rules an assistant had proposed.
- The three shape rules, in her 00 file. "Features of shape (samples, features) mean vector input." "Features of shape (samples, time steps, features) with labels of shape (samples,) mean one label per sample: S." "The same features with labels of shape (samples, time steps) mean one label per time step: T". 00 file lines 628-631.
- "Automatic detection of datatype and classification internally into T, S, or V (vector-based, tabular, yes that is confusing with T but we live)". 01 file line 22.

## The flag for transformation into vectors

- "Add a flag for tabular transformation (S-> tabular or T -> tabular)". 00 file line 632.
- "For transformations into vector-based modelling, default to the vector-based modelling section, the hybrid search will proceed like it's that". 00 file line 89.
- "those don't need defaults they will use the vector-based defaults". 2026-12-09T20:30, log eba4a98f part 04; also F41_SERVER_RUN.md lines 55-56.
- "Predictions then need a new step that turns the per-time-step predictions into one per sample (average the probabilities, or vote). KIRBy has no such step.- this will need to be implemented". 2026-12-02T13:18, log eba4a98f part 00 lines 260-261. The text before the dash is an assistant's; "this will need to be implemented" is hers. Averaging against voting is not decided. The 00 file does not carry this line. Closed 2026-12-14: one T sample is one entity at one time step, so each sample has one prediction and no combining step is needed.

## Vocabulary

- "But I will need to define S and T in the vocabulary per-series and per-time step (whatever the correct grammar is) Make it clear in vocab this should be used in writing, but I'm colloqually using S and T behind the scenes because it's easier". 2026-12-02T20:35, log eba4a98f part 01. VOCABULARY.md lines 124-140 hold the result.
- "Those are terrible names. sequences in my case are time series". 2026-12-02T20:33, log eba4a98f part 01. Superseded 2026-12-14: she chose "sequence classification and sequence labelling", and "Remove the no sequence rule, that's okay language now that i've made that decision. Make sure to update vocab do as well". VOCABULARY.md updated.
- "do not call it "grid" that term is used elsewhere. This is a framework experiment. Rename it and all uses of "grid" with this experiment". 2026-12-03T13:28, log eba4a98f part 02 line 1600.
- "NOISE GRID IS SEPARATE / This is why I hate when you overuse the same word". 2026-12-09T20:24, log eba4a98f part 03 lines 2713-2714.
- "Views in the context of molecular data is molecular representations, so for a paper talking only about molecules its appropriate to use reps. But for a paper talking about ML more generally, it's views." VOCABULARY.md.

## Default models and evaluators

- The vector tiers: "Fast: RF, LightGBM, DNN" and "Full: RF, LightGBM, DNN, XGBoost, SVM". 00 file lines 9-11; line 13 adds "XGBoost is in the full set only, not the fast set."
- Per-series tiers: "Fast: TBD after testing" and "Full: TBD after testing". 00 file lines 15-17.
- Per-time-step tiers: "Fast: TBD after testing" and "Full: TBD after testing". 00 file lines 19-21.
- "So whatever this default set is - that goes for internal and external evaluators (I may be need some fast settings for these)". 2026-12-02T13:18, log eba4a98f part 00 line 258.
- "I was going to wait for default models to be set, but I don't really have time for that, and I might as well use some placeholders that I plan to change later once I actually define the defaults, and then wire everything else in in the meantime". 2026-12-10, 01 file line 61.
- "I have marked full and fast tier in my documentation, so again, it should be ready to go". 01 file line 38.
- "yes that is correct, and do the experiments you queued up give me the results necessary to make those decisions". 2026-12-09T20:29, log eba4a98f part 04. She wrote the quoted sentence in reply to the statement that four defaults are being set: per-series fast, per-series full, per-time-step fast, per-time-step full.
- "test everything in the final lists with the appropriate datasets, and from those results I'll define default fast and full tier models. So I need to keep track of timing as well as performance". 2026-12-02, final_lists_2026-12-02.md lines 12-13.
- "TODO: fast tier settings and full tier, also to be used by importance search". 00 file line 659.

## Per-series models (her changes of 2026-12-02T23:56 to 23:58, log eba4a98f part 02 lines 288-299)

- "LSTM - don't include 100 GRU - don't include 100". The LSTM and GRU sizes stay at 8, 64 and 128.
- "Gohr ResNet - add depth 5".
- "Transformer - add 256".
- "LITE and LITETime - sure add 7". An assistant had proposed an ensemble of 7 networks.
- "Attention pooling - 1 and 4 is fine". An assistant had proposed 1 and 4 heads; no source publishes a value.
- "Attention pooling - sure copy FCN". 2026-12-04T02:43, log eba4a98f part 03 line 809. An assistant had proposed copying FCN's training settings. She wrote the quoted sentence for framework experiment f41.
- "TODO: these were supposed to be options, not one picked, unless you could only find one". 2026-12-02, log eba4a98f part 00 lines 1705, 1735. Hyperparameter tables list options from sources, not one picked value.
- "It's dataset sepcific - there is no rule, it will have to be determined for each dataste we test." 2026-12-02T17:20, log eba4a98f part 00 line 842. She wrote the quoted sentence about the number of training epochs for networks.
- "Note: In cases like LSST where the time steps per slice is smaller than the kernel window length, drop that kernel window (or if it's for some reason selected as the default, cut it in half)". 2026-12-02T18:12, log eba4a98f part 00 line 1733. The 00 file does not carry this line.

## Per-time-step models

- "no catboost but LightGBM, XGBoost and random forest, DoubleEnsemble, and IPCA should all be included". 2026-12-02T23:56, log eba4a98f part 02 line 299.
- "I need rows for this:  DNN at each time step". 2026-12-02T23:56, log eba4a98f part 02 lines 296-297. final_lists_2026-12-02.md lines 169-174 hold the settings an assistant then wrote; she did not choose between them.
- "same for what you have for S, a list of models ot test and a range of hyperparemeters (it shouldn't be a MASSIVE set, just try to find good default sets to test)". 2026-12-02, log eba4a98f part 00 line 1895.

## Transformations into vectors

- "I need another prompt to test the S models, including all the interval models, network models, and transformations into vector-based models (let's cap that at RF testing)." 00 file line 655.
- "And while you're already in workflow mode, might as well prep for the transformation tests (transform T and S input into vector-based input and test with fast tier default models)." 2026-12-03T00:11, log eba4a98f part 02 line 577. The 2026-12-03 sentence widens the random forest cap; see the Mismatches section of 04.
- "Transformations + models can be filtered without the full framework". 00 file line 650.
- "sure do efficient for now, this is a basic test. make note that this has to be expanded for actual kirby". 2026-12-04T02:12, log eba4a98f part 03 line 560. She wrote the quoted sentence about tsfresh feature selection in f41.
- "Feature scaling - yea try both. And make it clear in documentation that this should be a decision - whther to use feature scaling and if so, which (potentially both)". 2026-12-04T02:24, log eba4a98f part 03 line 743.
- "Transformations into vectors - see description - I'll need to actually test which transformations work." 2026-12-10, 01 file line 69.

## Importance methods

- The per-series list of 27 methods and the per-time-step list of 22 methods. 00 file lines 634-644. She set them in log 72933281 on 2026-12-02 between 19:22 and 20:37.
- "I have three categories, one is already decided - vector-based importance methods (what's in place now) - Grid-based models, one label per sample - what importance methods belong here? - Grid-based models, one label per time step - what importance methods belong here?" 2026-12-02T15:09, log 72933281.
- "I'm hoping to cut it down to 3 like vector-based input (3 for S and 3 for T)". 2026-12-10, 01 file line 68. She calls the count of 3 a hope, not a fixed count.
- "I need ot figure out which importance methods to keep, ideally only 2-4. I mean hell if I found 1 that was the best across the board that would be the best case scenario." 01 file lines 41-42.
- "Wire everything in, I'll have to do a hybrid search (on the server, we'll queue up a job), we'll have to limit the number of models to the fast tier." 01 file lines 40-41.
- "I am a bit worried about runningt he importance scoring full scale. So include a timeout if something is taking too long". 01 file line 44. She gave no value.
- "it is VITAL that this gets tested properlly." 2026-12-02T13:18, log eba4a98f part 00 line 264.
- "for lightgbm_gain and treeshap lets test two things: - Each time step becomes a sample carrying its sample's label. The input is (samples x time steps) by features, and the output is one score per feature. - what I said above about reframing temporal data into tabular". 2026-12-02T13:18, log eba4a98f part 00 lines 265-267.
  - The first variant's description, "Each time step becomes a sample carrying its sample's label. The input is (samples x time steps) by features, and the output is one score per feature.", was written by an assistant at 2026-12-02T12:41 (log eba4a98f part 00 line 240). She pasted that text into her message.
  - Her own words in the line are "for lightgbm_gain and treeshap lets test two things" and "what I said above about reframing temporal data into tabular".
  - Log 72933281 lines 166-170 hold a later copy, pasted at 2026-12-02T15:04. The 00 file does not carry these two variants.
- "DO NOT even think about HOW you're testing them. I hvae my own criteria." 2026-12-02T15:09, log 72933281.
- "Okay let's just run it on a single model, once for a S data, once for a T data  This is just a filtering step to make sure it's viable (if there's an error, debug it or drop it)". 2026-12-02T19:51, log 72933281.

## Datasets and wiring

- The per-series datasets for local testing: LSST, Speck at 5, 6 and 7 rounds, BEANS bats, RoBo6, UCR Crop. 00 file lines 112-117, headed "S datasets for local testing (not the final set)".
- The per-time-step datasets for local testing: FI-2010, Qlib CSI300 Alpha158, corporate bonds, option panel, LOBench, MASTER. 00 file lines 119-125, headed "T datasets for local testing (not the final set)".
- "Corporate bonds (you'll need to pull up metadata first to select the relevant 81 features)". 00 file line 122.
- "Option panel (10 separate tasks)". 00 file line 123.
- "MASTER (last days 221 features and full 8-day window of 1768 are both different views)". 00 file line 125.
- "For now, proof-of-concpet, pick the most straightforward dataset from S and from T and use that for smoke tests and such." 01 file lines 25-26.
- "Do the necessary preprocesing, try to replicate the source's process to the best of your ability, while using MY default models and my splitting and everything. But the data loader and the basic preprocessing steps should be the same." 01 file lines 33-34.
- "I expect to get sligly worse than the benchmark (if I used the same models) because of my extra folds. That's fine. But only slightly worse." 01 file lines 34-35.
- "TODO: initial S and T datasets for intake - you have the code for the default model tests - those should fall in line. I will individually go through each dataset in a separate chat and add necessary details, so right now just focus on the basic wiring". 00 file line 660.
- "sources that are used for datasets need to go in paper 2 outline where applicable. Or separate paper 2 sources/documentation. DO NOT make me go on a mad goose chase to find these again". 2026-12-02, log eba4a98f part 00 line 861.
- LSST: "How LSST becomes KIRBy input. Approved by Adelaide 2026-11-28 ("sounds good")", with "Metric: accuracy, higher is better". INTAKE_STEPS.md lines 365-370. The record is an assistant's text with her "sounds good".

- "yeaaaa some of this is handled in intake steps but that will be a per-dataset basis. I want you to wire in the single view first, and trust that I'll go in and add the others later, but you can leave the extra views as a last step or something". 2026-12-10, this chat, in reply to the gap that the search needs at least 2 views and every per-series smoke dataset has one grid view.

## Splitting into folds

- "No dataset should modify the split code. The question is how the groups for the split are made." 2026-11-30, INTAKE_STEPS.md lines 67-70.
- "it should always be 5". 2026-11-28, INTAKE_STEPS.md lines 57-62. She wrote the quoted sentence about the number of outer folds.
- LSST groups: "Groups: one group per curve. Approved by Adelaide 2026-11-30 ("Then yes"), on condition the framework handles it." (INTAKE_STEPS.md lines 402-403). The same record says KIRBy's split functions ran with 4,925 groups on 2026-11-30.
- BEANS bats groups. Proposal recorded in INTAKE_STEPS.md lines 487-489: calls whose recording times are at most 60 s apart go into one group, 7,634 groups. Her reply, 2026-11-20: "That sounds good".
- "make a note in the file that this is a standalone, not connected to my framework + fold structure. I don't want you to do this and then force no folds later on in my framework." 2026-12-03T13:25, log eba4a98f part 02 line 1529.
- "these are standalone scripts meant to mimic the authors" and "USE THEIR SPLITS". 2026-12-03T13:24, log eba4a98f part 02 lines 1483-1489. Both sentences apply to f41 only.

## Time limits and compute

- Proposal, an assistant, 2026-12-04T02:49 (log eba4a98f part 03 line 905): "give every job a 48-hour budget instead of a fixed limit per fit." Her reply, 2026-12-04T02:50 (part 03 line 923): "sure, get rid of per fit time limits". F41_SERVER_RUN.md lines 31-35 record the reply. The 48-hour budget is for f41.
- "hopefully this shouldn't happen. Either it does just run too long and shouldn't be considered or the scripts are broken up enough that it works". 2026-12-09T20:30, log eba4a98f part 04. She wrote the quoted sentence about a network in f41 that runs past its time share.
- "6 min per fit". 2026-12-09T23:55, log eba4a98f part 04. 6 minutes is the minimum time per fit in f41.
- An assistant's line, quoted back by her: "Seconds per fit: not measured for any model." Her reply, 2026-12-02T17:20 (log eba4a98f part 00 line 858): "this is key".
- "you need to do some math based on your estimated runtimes + the number of stuff running. You can spread stuff out over multiple jobs. But I can't begin to just give you a number off the top of my head that's insane". 2026-12-04T02:12, log eba4a98f part 03 line 558. She wrote the quoted sentence about splitting the f41 jobs.
- "But listen, if it's expected to take >8 hours (2 sessions) it needs to be broken up". 2026-12-01T13:40, log be255c56 line 1783. She wrote the quoted sentence in the activity-cliff chat, about activity-cliff jobs.

## Server jobs

- "Ccan you make it a rule going forward to verify evert single script submission with parititon queues and logic". 2026-12-09T15:12, log eba4a98f part 03 line 1948.
- "I need to see a normal view of the squeue, not weirdlt filtered". 2026-12-09T15:14, log eba4a98f part 03 line 1964.
- "Instead of interactive sessions, can you help me queue up all of these on ARC? Help me use the where_to_submit to decide that". 2026-12-03T00:00, log be255c56 line 2324. She wrote the quoted sentence in the activity-cliff chat, about activity-cliff jobs. The f41 jobs for these inputs are queued with sbatch (F41_SERVER_RUN.md).
- Superseded by the line above: "any long compute stuff should be done on an interactive session on the server". 2026-12-02T19:21, log 72933281 line 500.

## Framework experiments after the wiring

- "For the framework experiments, likely based on the results of the default model search, I'll select a set of datasets, endpoints, and views that I can test (1) and (2) with. I don't need to test everything". 2026-12-10, 01 file line 71.
- "There are a few other important things that need to be further testeed, but I need the framework in place to test them". 01 file line 67.
- "Yea so these are just testing if these types of models work. They are not connected to kirby The PLAN is to get them in kirby The default model testing I'm doing will determine what the default models will be". 2026-12-09T20:25, log eba4a98f part 03 lines 2751-2753.

## Cut or rejected by her

- "Okay cut those". 2026-12-02T20:31, log 72933281. She cut TFSR in both forms from both importance lists.
- "Okay for the next level of testing cut the following:  Integrated Gradients, 300 steps shap GradientExplainer TSR, as the authors' code does it". 2026-12-02T19:48, log 72933281.
- "So this is off the table:   │ TSR, as the paper describes it             │ 432                  │ stopped at 15           │ / Everything else looks reasonable, right?" 2026-12-02T20:10, log 72933281 lines 816-817. She pasted a table row; the numbers are that row's timing entries.
- "NO do not add it in". 2026-12-02T20:32, log 72933281. She wrote the quoted sentence about adding LRP to the per-time-step list.
- LRP with captum's default rules was dropped under her rule "if there's an error, debug it or drop it". 2026-12-02T19:51, log 72933281.
- "Those are terrible names." 2026-12-02T20:33, log eba4a98f part 01. She rejected these flag names: label_per, prediction_level, task_shape, time_axis, grid_input, model_input, data_type.
- "Oh honey, that's yours". 2026-12-02T20:15, log eba4a98f part 01. The first list of per-time-step models was the assistant's, not hers.
- "It's dataset sepcific - there is no rule". 2026-12-02, log eba4a98f part 00 line 842. She rejected one training rule for every network.
- "Ah no that makes sense Except I have a much simpler solution - break it up into more scripts and give each fit more than 6 min". 2026-12-09T13:11, log eba4a98f part 03 lines 1427-1431. She rejected training only each source's own complete setting.
- "NO / the cross still needs to happen." 2026-12-09T23:45, log eba4a98f part 04. She rejected switching from every combination of settings to one setting changed at a time.
- "It really shouldn't take 80 jobs, I wanted them split, not into 80." and "318 is too many. It will never leave the queue." 2026-12-09, log eba4a98f part 04.
- Her cuts of 2026-12-09 for f41 only: "I just need to get a sense of a handfulof tasks across different datasets to see what default models/settings work best. this is not publication level results". F41_SERVER_RUN.md lines 63-73. The cuts are as follows.
  - Speck at 5 and 7 rounds only. She first wrote "maybe just 2 of them".
  - FI-2010 at endpoints of 10 and 100 events only ("yes that all looks good").
  - FI-2010 at 40 features only, and train_zscore only ("the rest of the cuts look good").
  - Option panel: ret_daily only ("ret_daily only").
  - MASTER: last-day view and 5-day horizon only ("the rest of the cuts look good").
  None of these cuts applies to KIRBy. The 00 file still lists every value these cuts removed.
- "TODO: test rotation forests" was in her documentation on 2026-12-02 and is not in the 00 file. Whether she dropped the TODO on purpose: she has not said.

## Proposed by an assistant, never decided by her

Closed 2026-12-14: every line below now has a decision in the sections "Her answers of 2026-12-10" and "Her answers of 2026-12-14", or in 06. The list is kept as history.

Each line below is an assistant's proposal. She did not write a value for the setting.

- Axis order of stored per-series arrays: transpose (samples, features, time steps) into her order at load time, or detect both orders.
- How per-time-step labels are read when they carry a third axis of tasks (FI-2010, option panel).
- The code value for vector input. VOCABULARY.md gives per_series and per_time_step only.
- How a score per (time step, feature) pair becomes one score per feature, or per time step. Ten reductions (R1-R10) are in `/Volumes/seagate/kirby_grid_importance_research/minitests/captum_backprop_x_categoryB_networks/run_checks.py` lines 159-186 (03 section 14).
- Which output time step a per-time-step attribution explains. The filter in log 72933281 used the sum of all outputs.
- Which network the importance methods are computed on. The filter used FCN and a causal FCN; she said FCN "is a good place to start" for the filter only.
- The length of the importance timeout and what happens to a method that hits it. In log 72933281 an assistant used 600 s per method.
- Ranking signed methods by value or by magnitude.
- Epochs per per-series dataset: the published count, or a stopping point measured on a validation split.
- Interval-model tree count: 200 (aeon) or 500 (papers).
- Window length N for per-time-step transformations in KIRBy. For f41 she said "yes" to 6, 12 and 36 months for bonds and options only.
- Number of lagged targets. f41 requires --target-lags for per-time-step datasets and has no value.
- Whether calendar variables include the year.
- Whether tree models on per-time-step data use the table values or KIRBy's vector defaults. For f41 she chose "Tree model values - table".
- DoubleEnsemble labels: raw, or z-scored within each day as Qlib does.
- Training on the training period only, or on training plus validation, where a validation period is published.
- Qlib with VWAP0 filled from another source, instead of the copy where VWAP0 is empty.
- RoBo6 Transformer, which ran out of GPU memory: leave the error lines, or drop the Transformer on RoBo6.
- Pinning jobs to the L40S GPU.
- Writing the per-series networks in PyTorch inside src/kirby/models/, because aeon's networks are TensorFlow and failed to import.
- Each transformation as its own view, with the hybrid search choosing among them.
- Where the transformation sits: before the hybrid search, or inside the model.
- Groups for the folds of every per-series and per-time-step dataset except LSST and BEANS bats. LSST has one group per curve (INTAKE_STEPS.md line 402, "Approved by Adelaide 2026-11-30 ("Then yes")"). BEANS bats has the grouping she approved on 2026-11-20 (see "Splitting into folds").

## Her answers of 2026-12-10, in this chat (after the folder was written)

These answers replace the matching open settings in 04.
- Folds: "as with V, the splits should follow the logic of the original - kirby should just expect groups, is this not possible?" She asked the quoted question; the answer is in the chat of 2026-12-10 and is not yet decided.
- Network for the importance methods: "try both in the framework tests". The two candidates were the network in the default set and a separate small network trained only for importance.
- Placeholder defaults: she quoted the proposal back, "I recommend QUANT + FCN for S and LightGBM + LSTM for T." So the per-series placeholders are QUANT and FCN, and the per-time-step placeholders are LightGBM and LSTM. The real defaults come from f41.
- Task type: "remove the task-type guess. default should be regression but add a flag for classification". This is a change in src/kirby (hybrid.py:2588 _is_classification_task and its callers), approved by her.
- XGBoost labels: "I don't know how to fix the xgboost crash - it feels like there's a solution if you look into it". The fix is not decided.
- Per-feature score: "averageing over time steps make sense - please remember the purpose of this - its to feed into allocation methods. I need a per-feature score at the end". So each importance method's (time step, feature) scores are averaged over time steps (absolute values, as R1 in run_checks.py:161) to give one score per feature. Grad-CAM (last block) and HiResCAM (last block) on FCN-type networks give one score per time step only, so they cannot give a per-feature score; this is not yet put to her.
- Lagged targets: "i'm leaning towards 1 but I don't entirely understand the problem". Candidate 1 is: use only labels already known at time t. Not decided.
- T sample: "one sample is currently a whole stock - I don't think that's how it shoudl be structured..". So a whole stock is not one sample. What one sample is instead: proposed as one stock at one time step, not yet confirmed.
- Grad-CAM (last block) and HiResCAM (last block): "no remove them". Removed from the per-series list (both) and the per-time-step list (HiResCAM). They give one score per time step and no per-feature score. The 00 file is left as she wrote it; this line wins over it. XCM Grad-CAM and MTEX-CNN Grad-CAM are not affected.
- XGBoost labels: "yes" to renumbering classes to 0..K-1 before fitting and back after predicting, as models/dnn.py:336-339 does.
- Lagged targets: "that sounds good" to option 1: use only labels old enough to be known at time t (for bonds, the label from two months back or earlier).
- T folds: "walk forward". Each fold trains on every period before a cut and tests on the periods right after it (expanding window, scikit-learn TimeSeriesSplit). One sample is one entity at one time step; periods (days, months) are the time order. This needs a new splitter in KIRBy's split code, which she approved by choosing walk-forward. Still open: number of outer folds (her rule for V is 5), whether inner folds, the internal holdout and the DNN early-stopping split also go walk-forward, and whether a gap of one label horizon is left between training and test.

## Her answers of 2026-12-14, to the 30-item list (this chat)

- Walk-forward folds, 5 folds: "yes".
- Samples with no label are dropped: "yes".
- Scaling, one mean and SD per feature from the training data only: "yes".
- A field in the result store for the input kind (V, S, S→V, T, T→V): "yes".
- Metrics, each dataset's source metric, plus macro F1 and daily rank correlation (IC) added: "sure".
- One run per task: "I envision it as KIRBy being run for each task individually. like there would be a different hybrid per task."
- Missing feature values: "I feel like this is a dataset dependent question. Should default to what is typically done for that data. If you need default behavior I guess this is fine, depends on what is typically done (this requires checking external protocols)". The fallback she accepted is each feature's training median.
- Domain names: "I think we need to talk about "domain" names. S and T and not necessarily time series, despite being called that. it's a particular data type. What are proper ways to name these domains?" Open.
- Left to the assistant: "Dumb things like versions you can figure out on your own. Same with smoke tests. Don't tell me something needs to be debugged, just do it", and for packages and names, "figure it out."
- "we are NOT ready for implementation until all decisions have been made."
- Correction (2026-12-14): RoBo6 is rocket-body light curves (mag, phase), not radio (lcdc source). Missing-value handling per source is in 03 section 15.

## Her answers of 2026-12-14, second message (this chat)

- Missing feature values: "copy each source exactly" (handling per source in 03 section 15).
- Names for the two kinds of input: "sequence classification and sequence labelling". S = sequence classification, T = sequence labelling. The registry domain stays the subject of the data.
- Gap between training and test (drop training samples whose label reaches into the test period): "yes that fix is good".
- Splits inside training for T: "yes walk forward".
- Look-back window N: "these look good, this should be a per-dataset decision, double check these are reasonable based on other work thats been done on those datasets". Check running 2026-12-14.
- Importance timeout: "20 mins for the general one". Boruta: "cut that one" (Boruta is in no S or T list; it appears only in f30_scorers.py).
- Her two tree-based variants: "I am so so so confused. I don't know the context well enough". Open.
- Year as a calendar variable: "again, I've never worked with this data. What is standard?" Check running 2026-12-14.

## Her answers of 2026-12-14, third message (this chat)

"Yes all of that sounds okay, record it", to:
- Look-back window N: FI-2010 100 time steps (100 snapshots, each snapshot every 10 events, as DeepLOB); LOBench 100 time steps (3-second states, about 5 minutes); Qlib 20 days; MASTER 8 days; bonds 12 months; options 12 months. Sources in 03 section 16.
- Calendar variables: no year. Weekday, day of month, month, quarter, day of year and week stay as in her T table. None for FI-2010.
- Her two tree-based variants: "for 6 no ignore that, that suggestion was poor. Unless its easy - transform into vector based and use that". The each-time-step-as-a-row variant is dropped. The vector-transformed version is what the transformation flag already does: after S→V or T→V, the vector importance methods (lightgbm_gain, treeshap, deeplift) run on the vectors.

## Her answer of 2026-12-14, fourth message: importance through a transformation into vectors

"For now, with the flag off, the importance method calculation is separate / So with the flag on, the entire proess is treated like vector based input and the fetaure importance methods should default to the existing ones / With the flag off, those will be tested alongside the others, unsure if they acctaully make the final cut of importance methods. But let's take T for instance, we treat T as T, not as vector based input EXCEPT for feature importance scoring, then it becomes T -> V and it's scored and those scores are used in the rest of the process"
- Flag on: the whole run is vector input; vector importance methods as they are.
- Flag off: an extra candidate importance method for S and T. The input is transformed into vectors for scoring only, the vector importance methods score the transformed features, and the scores are used for the S or T features. Models still see S or T input. Tested alongside the network methods in the importance framework experiment.
- Supersedes the 2026-12-14 third-message line that dropped this variant.

## Her answer of 2026-12-14, fifth message: how importance scores S and T views with the flag off

- Asked which conversion into vectors makes more sense for importance scoring (each time step as a row, or a transformation from her table with scores combined per feature), and recommended each time step as a row: "yes let's try that then".
- So with the flag off, one candidate importance method for S and T makes each time step a row carrying its sample's label (her 2026-12-02 wording), with the same features. lightgbm_gain, treeshap or deeplift then gives one score per original feature. Tested alongside the network methods in the importance framework experiment.
- Supersedes the third-message line that dropped this variant.

## Her answer of 2026-12-14, sixth message: views with the flag on

- "Each transformation is its own view". With the flag on, each transformation in her S or T table (QUANT, tsfresh, TSF statistics, catch22, Signatures and the others) gives its own vector view of the same samples. Allocation splits the budget across those views, as for molecular representations.
- Ledger (2026-12-14): "more datasets will be wired into the ledger as well, that's part of it. But they stay at the first layer because I still have to determine default settings."
