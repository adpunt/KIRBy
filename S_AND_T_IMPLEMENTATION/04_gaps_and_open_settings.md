# Mismatches, gaps and open settings for per-series and per-time-step input

**Closed 2026-12-14.** Every open setting in this file is decided. The decisions are in 06_brief_for_the_implementing_chat.md and 02_her_decisions.md, which win over this file. This file is kept for file:line detail only.


The main sources are `00_her_documentation_verbatim_2026-12-10.md` and `01_her_prompts_verbatim_2026-12-10.md`.
This file names faults and open settings. This file gives no fixes and chooses no values.
File and line references for the code are in `03_repo_state.md`.
Paths used below, from the repository root:
- INTAKE_STEPS.md is `scratchpad/new_dataset_intake/INTAKE_STEPS.md`.
- final_lists_2026-12-02.md is `scratchpad/new_dataset_intake/grid_model_options_2026-12-02/final_lists_2026-12-02.md`.
- T_models_options_with_sources.md is `scratchpad/new_dataset_intake/grid_model_options_2026-12-02/T_models_options_with_sources.md`.

Her answers of 2026-12-10 are at the end of 02. Where they settle a setting below, 02 wins.

## Mismatches

Each entry names two things, says what each does, and counts how many ways they differ.

### Axis order of stored per-series arrays

Her detection rule reads features of shape (samples, time steps, features) (00 line 630).
The per-series files store (samples, features, time steps): LSST is (4,925, 6, 36) and Crop is loaded as (n, 1, 46).
The f41 loaders build RoBo6 and Speck in the same order.
The per-time-step panels store (entities, time steps, features), which is her order.
So her rule and the per-series files differ in one way: the last two axes are swapped.
A detector that reads LSST as stored would see 6 time steps and 36 features.

Her rule reads any 2-D feature array as vector input (00 line 629).
A univariate series stored as (samples, time steps) is therefore detected as vector input, with time steps as features.
The UCR Crop raw files are (n, 46). Crop becomes per-series input only because the f41 loader adds a feature axis of size 1.
No file says that loaders must add that axis.

### Labels with a third axis

Her rule for per-time-step input is labels of shape (samples, time steps) (00 line 631).
FI-2010 y is (5, 147,155, 5 tasks). Option panel y is (7,862, 323, 10 tasks).
So the rule and these two files differ in one way: the files carry a task axis.
LOBench, Qlib, MASTER and bonds store y as (entities, time steps) and match the rule.
Two more datasets carry several tasks outside the label array.
- MASTER has a 5-day label plus separate label files y_h2, y_h7 and y_h10.
- Speck has 3 round counts (5, 6 and 7), each generated separately.
KIRBy already registers one dataset per task: `tests/experiments/dataset_policy.py` lines 367-370 hold cdr_flexibility_h3 and cdr_flexibility_l3 under a parent entry.
The candidates for her are listed under "Several tasks in one dataset" in the open settings.

### How published per-time-step networks predict

Her rule treats a per-time-step dataset as one label at every time step of each sample.
Every published network found on the six per-time-step datasets predicts from a sliding window, with one output at the window's last step (T_models_options_with_sources.md lines 6-9).
The same source says DeepLOB's paper reads "at each time step", and DeepLOB's code was not checked (line 8).
A window with one label has the shape of a per-series sample.
So her rule and the published setups differ in two ways at once: the unit that is one sample, and the number of labels per sample.

### What one sample is in the per-time-step panels

Under her detection rule the first axis is the sample.
In the per-time-step panels the first axis is the entity (a stock, a bond, an asset).
First-axis counts: FI-2010 5, LOBench 50, Qlib 682, MASTER 808, corporate bonds 1,207, option panel 7,862.
KIRBy's folds assign whole first-axis samples (03 section 6). Her rule is that split code never changes, only groups (02 "Splitting into folds").
So FI-2010 would give 5 outer folds of one stock each, each training on all 10 days of the other 4 stocks.
Groups act on the first axis, and time is the second axis. No group rule can make a time-ordered fold on the stored shape.
The published splits are all time-ordered (FI-2010 days 1-7 against days 8-10, and so on).
So her fold rule and the published setups differ in two ways at once.
- KIRBy's folds hold out entities, and the published splits hold out periods.
- KIRBy's training and held-out samples share calendar dates, and the published ones do not.
The entity-as-sample fault must go to her before any fold code is written.

### Her 00 per-series model list against her 00 hyperparameter table

The 00 list reads "Gohr ResNet (depth 1; depth 10)", "LITETime (five LITE networks)" and "Transformer (width 128; width 64)" (00 lines 31, 35, 38).
The 00 table gives Gohr depth 1 / 5 / 10 (line 199) and LITE networks in ensemble 1 / 5 / 7 (line 233).
The 00 table gives Transformer width 128 / 64 / 256 (line 249).
So the 00 list and the 00 table differ in three ways: Gohr depth 5, LITETime 7 and Transformer 256.
The 00 table matches her changes of 2026-12-02T23:56 (02 "Per-series models").

### Her 00 LSTM and GRU table entry against her 2026-12-02 change

The 00 table entry for LSTM and GRU cells reads "8 / 64 / 128 (K18, K19) / 100 (tsai) / 64 (aeon, regression only)" (00 line 239).
She wrote "LSTM - don't include 100 GRU - don't include 100" (2026-12-02T23:56).
So the 00 table and her change differ in one way: 100 cells is still listed.
final_lists_2026-12-02.md and the f41 code follow her change.

### Her 00 per-time-step tree table against her 2026-12-02 change

The 00 table "T: potential tree and vector models" has a CatBoost entry.
She wrote "no catboost but LightGBM, XGBoost and random forest, DoubleEnsemble, and IPCA should all be included".
The 00 "Potential T models" list names no tree models at all.
So the 00 file and her change differ in two ways: CatBoost is present, and the five tree models are missing from the list.

### Tiers marked in her 00 file against "TBD"

Her 01 prompt says "I have marked full and fast tier in my documentation, so again, it should be ready to go" (01 line 38).
Her 00 file says "Fast: TBD after testing" and "Full: TBD after testing" for both per-series and per-time-step input (00 lines 15-21).
Her 00 file ends "TODO: fast tier settings and full tier, also to be used by importance search" (00 line 659).
So the 01 prompt and the 00 file differ in one way: whether per-series and per-time-step tiers exist.
Her 2026-12-10 sentence governs: "I might as well use some placeholders that I plan to change later once I actually define the defaults" (01 line 61).
Which models are the placeholders: she has not said.

### DNN at each time step

The 00 list names "DNN at each time step, on that time step's features" and gives the model no hyperparameter entry.
final_lists_2026-12-02.md and the f41 code give the model six settings, each with a KIRBy option and a Qlib option.
So the 00 file and the code differ in one way: the 00 file has no settings for this model.

### Random forest cap against the transform script

Her 00 file says transformations into vectors are tested with "let's cap that at RF testing".
f41_per_series_model_scores.py fits a random forest after each transformation.
f41_transform_to_vector_scores.py fits rf, lightgbm and dnn, through KIRBy's FeatureScaler and _impute_nan.
On 2026-12-03 she wrote "test with fast tier default models", and on 2026-12-09 "they will use the vector-based defaults".
So the two scripts differ in two ways at once: which models are fitted, and which preprocessing runs.

### QUANT on per-time-step windows

Her T table says the last N time steps replace "QUANT's halves, quarters and so on".
The transform script runs aeon's QUANTTransformer with its defaults on the window, so QUANT still cuts its own intervals inside the window.
So her table and the code differ in one way: the intervals inside the window.

### TSF set on per-time-step windows

Her T table gives "3 per measurement per window".
The code calls the per-series tsf_set on the window, which computes the 3 statistics over the window, its halves and its quarters.
So her table gives 3 features per measurement, and the code gives 21.

### Signatures on per-time-step windows

Her T table says Signatures are "not computed".
The transform script computes Signatures on per-time-step windows with window depth 3.
On bonds, aeon's default settings gave about 687 million features per sample, recorded as memory failures.
So her table and the code differ in one way: the code computes a set her table leaves out.

### Lagged targets against the label horizons

Her T table says lagged targets are "the labels of the last N time steps" (00 line 84).
Every per-time-step label looks ahead: FI-2010 10 to 100 events, LOBench 5 states, Qlib 2 days, MASTER 5 days, bonds 1 month.
When the horizon is above 1 time step, the label at time t-1 is not known at time t.
Taken literally, the table puts future prices into the features.
f41's lagged_targets takes only labels "fully observed at each query time step", by a rule per dataset (03 section 10, LABEL_RULES).
So her table and f41 differ in one way: which past labels count.
The same horizon rule applies to any per-time-step network or transformation that reads labels.

### Calendar variables against FI-2010

Her T table lists calendar variables, "one per calendar field (for example weekday, month)", with no exception (00 lines 86-87).
f41 gives FI-2010 no calendar variables: "time stamps are slot numbers within a day, not clock times" (03 section 10).
f41 gives LOBench seconds since midnight, and the other four datasets six date fields.
So her table and FI-2010 differ in one way: FI-2010 has no clock time.

### The MLP optimizer labelled "Adam 0.001 (tsai)"

Her table says "Adam 0.001 (tsai)".
The code builds torch.optim.AdamW with weight decay 0.01, under the label "Adam 0.001 (tsai)".
So her table and the code differ in two ways: the optimizer, and the weight decay.

### Where the networks and interval models sit

INTAKE_STEPS.md step 4 question 3 says networks fed raw data and interval models "run as themselves on the raw data", as comparisons outside the hybrid.
For Speck she wrote "It won't be used with the hybrids, but it'll be used as a comparison score." (2026-11-20, INTAKE_STEPS.md lines 311-313).
Her 00 file makes the same networks and interval models candidates for the per-series and per-time-step tiers.
The per-series and per-time-step tiers serve as downstream models and internal evaluators.
So the two documents differ in one way: outside the hybrid as comparisons, or inside the hybrid.

### Importance methods against the evaluators that would run them

Every method in her two importance lists needs gradients of a trained network on the time-step input. The CAM methods also need a convolution block.
Half of the f41 candidates for the tiers are interval models and tree models, which have no gradients.
The vector network methods in src train their own small 2-D network ([64, 32]) rather than using an evaluator.
So her lists and a tier of interval or tree models differ in one way: the methods cannot run on those models.

### XCM Grad-CAM and MTEX-CNN Grad-CAM against her model lists

Her per-series importance list names "XCM Grad-CAM" and "MTEX-CNN Grad-CAM" (00 line 639).
Her per-series and per-time-step model lists contain no XCM and no MTEX-CNN (00 lines 23-41 and 91-109).
Each of these two methods needs its own XCM or MTEX-CNN network trained first.
The vector deeplift does the same, training its own [64, 32] network.
The 2026-12-02 filter script `cam_family.py` builds tsai XCM and an MTEX-CNN for per-series input (03 section 14). Whether each run finished: not checked.
So her importance list and her model lists differ in one way: which network the score comes from.
The XCM and MTEX-CNN settings are open (see the open settings).

### Her tree-based importance variants against the 00 lists

On 2026-12-02 she named two variants of lightgbm_gain and treeshap for time-step input.
The first variant makes each time step a sample carrying its sample's label; the second variant reframes the input into tabular form.
The 00 importance lists hold only gradient, attribution and CAM methods.
So her 2026-12-02 message and the 00 file differ in two ways: two named variants are missing.

### Signed scores against the selection rule

The selection keeps only features with a score above zero (hybrid.py:5630-5645), unless KIRBY_FILL_ZERO_GAIN=1.
"Saliency (signed)" and other raw attributions can be negative.
Ranked by raw value, every negatively scored feature is dropped and the hybrid is narrower than its budget.
So the selection rule and a signed method differ in one way: the sign of the score.

### The f41 split against KIRBy folds

f41 scores every dataset once on its authors' published split. The option panel refits every month.
KIRBy uses 5 group-aware outer folds, 5 inner folds and an internal holdout, and raises without groups.
She said f41's split must never reach KIRBy's folds.
So the f41 split and KIRBy's folds differ in three ways: number of folds, how samples are assigned, and the time order.

### Intake: her two texts

Her 01 prompt says "Take a look at the intake steps, there's a LOT more at play".
Her 00 TODO says "initial S and T datasets for intake".
On 2026-12-09 she said "this has nothing to do with intake steps", about the default-model framework experiment.
So the texts differ on one point: whether the wiring follows INTAKE_STEPS.md. The 2026-12-09 sentence was said about f41, not about the wiring.

### Interactive sessions and queued jobs

On 2026-12-02 she wrote "any long compute stuff should be done on an interactive session on the server".
On 2026-12-03 she wrote "Instead of interactive sessions, can you help me queue up all of these on ARC?" (log be255c56 line 2324).
The 2026-12-03 sentence was written in the activity-cliff chat, about activity-cliff jobs.
The f41 jobs for per-series and per-time-step input are queued with sbatch (F41_SERVER_RUN.md).
Whether the implementing chat queues jobs or uses interactive sessions: she has not said.
On 2026-12-09 she asked for every submission to be checked: "verify evert single script submission with parititon queues and logic".
The memory rule "srun only, never sbatch" is older than both messages.

### Configuration counts

One log reader counted 620 per-series configurations per dataset under cross; another counted 622.
The code was not opened to settle the count (not checked).

### Stale shapes in the 00 file

The 00 file says "RoBo6: arrays on disk, shape not checked" and Crop "from memory, not checked".
The files opened on 2026-12-10 give RoBo6 as 7,080 samples x 2 features x 10,000 time steps and Crop as 24,000 samples x 1 feature x 46 time steps.
So the 00 file and the files differ in one way: the 00 file has no measured shapes.

### Comments against code in find_best_hybrid.py

Comments at lines 3047-3048 and 3330 put dnn in the full tier. The code puts dnn in the fast tier, which matches her 00 file.
The docstring at 8695-8696 says the internal evaluator default is ['match']. The code default has four names.
The docstring at 8660 says groups=None uses random KFold. The code raises.
So the comments and the code differ in three places.

## Gaps

One line is one thing that is missing. Each line says where the thing was looked for.

Views, budget and detection:
- No document says what a view is on per-series or per-time-step input. MASTER's two views have different widths (221 and 1,768 features). PAPER_2_OUTLINE.md defines the method on 2-D feature matrices only.
- find_best_hybrid needs at least 2 views, or 1 view plus augmentation features (03 section 2). Every per-series smoke candidate has one grid view, so a hybrid search on any of them raises before starting.
  - Her answer, 2026-12-10: "yeaaaa some of this is handled in intake steps but that will be a per-dataset basis. I want you to wire in the single view first, and trust that I'll go in and add the others later, but you can leave the extra views as a last step or something". So the wiring starts with one grid view per dataset, and extra views come last. How the search runs on one view (it raises today) is for the implementing chat to propose to her.
- Vector views of LSST, Crop and BEANS bats exist in earlier screen scripts (03 section 11). Using the vector views puts 2-D views beside a 3-D grid in one search.
- Her detection rule is written per dataset. No file says whether detection runs per view or per dataset when a dataset mixes 2-D and 3-D views.
- No document says whether the budget counts features, time steps or single (feature, time step) values on time-step input.

Importance methods:
- No document says how a score per (time step, feature) pair becomes one score per budget unit.
- No document says which output time step a per-time-step attribution explains.
- No document says which network the importance methods are computed on.
- Her method names fix only some parameters: GradientSHAP 5 or 50 samples, TIMING 3 or 50 segments, four baselines for Integrated Gradients and DeepLIFT. Every other parameter is open (see the open settings).
- The baseline "uniform [0, 1)" assumes features lie in [0, 1). Whether the features lie in [0, 1) depends on the open feature-scaling setting.

Time order and leakage:
- No document says that a per-time-step prediction at time t may use features only up to t.
  - A network that is not causal reads features after t. Examples: "same"-padded convolutions, an unmasked Transformer, a bidirectional layer, attention pooling, and the per-series networks.
  - Each label looks ahead by its horizon, so features at t+1 to t+h carry the label itself.
  - f41 avoids the leak by building windows that end at t (Panel.window_index). The 2026-12-02 filter avoided the leak with a causal FCN and a causal XCM (03 section 14).
- No document says whether a gap is needed between training and held-out periods when a label looks ahead by a horizon.

Labels, tasks and metrics:
- No document says what the step that combines per-time-step predictions into one per sample does. She said "this will need to be implemented" (2026-12-02); averaging or voting is open. The 00 file does not carry this line.
- No document says whether that combining step applies to transformed input, to native per-time-step models, or to both.
- _is_classification_task reads LSST (14 classes) and Crop (24 classes) as regression, and FI-2010's float labels as regression while they hold NaN (03 section 2). The internal evaluator and the importance code use this guess. Fixing src/ needs her approval.
- FI-2010 labels are coded 1, 2, 3 and LOBench labels -1, 0, 1. KIRBy's XGBoost classifier has no label encoder, and xgboost 2.x refuses labels that are not 0 to K-1. Transformed input uses the vector defaults, whose full tier includes XGBoost. So FI-2010 and LOBench would fail at the XGBoost fit (not run).
- No document says how per-time-step labels map onto bonds and options. Both have one label per entity per month.
- Many entity-months have no label. Measured 2026-12-10 on the option panel: 18.3% of stock-month pairs hold a label, and 65.3% hold at least one feature value.
- The metric per dataset is decided for LSST only: accuracy (INTAKE_STEPS.md line 370). For every other per-series and per-time-step dataset the metric is not said.
- BUILTIN_METRICS has no macro F1, no daily cross-sectional IC and no out-of-sample R2 against zero (03 section 2). A source's own metric may not be registrable without editing src/. The published metric per source: not checked.

Transformed per-time-step input:
- A transformation of per-time-step input into vectors changes one sample from one entity to one (entity, time step) pair.
- The counts become FI-2010 5 x 147,155 = 735,775, MASTER 808 x 3,649 = 2,948,392 and options 7,862 x 323 = 2,539,426, before samples with missing labels are dropped.
- The vector search then runs on that many samples. SVM is skipped above 10,000 training samples.
- No file says what one sample is after this transformation, how groups carry over, or that samples with a missing label are dropped.

Folds and groups:
- No group rule for KIRBy folds exists for any per-time-step dataset. INTAKE_STEPS.md has only an assistant's flag for FI-2010: groups by days, or days and stocks. Groups by days cannot be expressed on the stored shape, where the first axis is the stock (see the mismatch "What one sample is in the per-time-step panels").
- No group rule exists for Speck, RoBo6 or UCR Crop. LSST has one group per curve. BEANS bats has calls whose recording times are at most 60 s apart joined into one group (7,634 groups).

Datasets and registry:
- No per-series or per-time-step dataset is registered in KIRBy, and no loader exists in src/kirby/datasets/.
- registry.py accepts 6 domains, and none fits time series.
- The result-store identity has no field for the kind of input or the transformation.
- BEANS bats cannot be wired as per-series input until a grid is built. What the grid is (spectrogram frames, raw audio, or something else): not said by her. `tests/experiments/benchmarks/beans_bats_views.py` holds the existing vector views.
- NEW_DATASETS.md has no section for Speck, RoBo6, FI-2010, LOBench, Qlib, MASTER, bonds or the option panel. PAPER_2_OUTLINE.md names none of the per-series or per-time-step datasets.

Models, compute and memory:
- No model in src/kirby/models/ reads time-step input. aeon's networks are TensorFlow and failed to import locally.
- No compute timeout exists in src/kirby. A failed importance method is recomputed inside every configuration.
- _hash_array copies each view in memory before hashing (03 section 2). MASTER window_8d is a 20.9 GB float array, so hashing it makes a second 20.9 GB copy.
- The KIRBy loader convention holds every view in memory as a dict. f41 jobs ran with 64G. Whether MASTER window_8d and Qlib (1.30 GB) pass through the search on the Mac or in a 64G server job: memory use not measured.
- aeon, tsai and tsfresh are not declared in setup.py, requirements-working.txt or setup.sh. requirements-working.txt pins captum 0.7.0; the Mac has 0.8.0 (03 section 13).

Her documents and earlier results:
- The 00 file does not carry the kernel-window rule of 2026-12-02 ("drop that kernel window (or if it's for some reason selected as the default, cut it in half)"). Whether she dropped the rule: she has not said.
- The 00 file does not carry "TODO: test rotation forests". Whether a rotation-forest run finished was not checked.
- The vector importance methods kept in src carry a code comment "USER DECISION 2026-09-06". No sentence of hers was found for the comment's decision.
- tsfresh selected features kept 0 features on Speck, so the random forest had nothing to fit. No rule says what a transformation that returns 0 features does.
- The Transformer on RoBo6 asked for 280 GiB of GPU memory on a 44 GB L40S in every configuration.
- Gohr ResNet on Crop scored 0.053 to 0.129 accuracy, against 0.61 to 0.76 for other networks. Nobody investigated the gap.
- DoubleEnsemble predicted a constant on raw labels. STSF and R-STSF raised a minimum-interval error on short FI-2010 windows.
- Whether aeon 1.3.0's defaults equal her values for TSF intervals, RISE lags, CIF and DrCIF statistics per tree, and DrCIF maximum interval: not checked.
- Whether the f41 transform jobs were submitted: not checked. F41_SERVER_RUN.md's queue of 2026-12-09 lists none.
- The contents of `/Volumes/seagate/kirby_grid_importance_research/CANDIDATE_METHODS.md` (the importance research file) and of `/Volumes/seagate/grid_s_timing/`: not opened.

## Open settings

Each setting below lists its candidate values, one per line, with a number and unit or "not measured".
A recommendation sentence appears only where a reader's material supports one. None is chosen.

### Per-series and per-time-step fast and full tiers (placeholders until f41 reports)

Her 00 file says "TBD after testing". She asked for placeholders.
Measured on the server GPU on Crop, pasted by her 2026-12-09T22:20 (log eba4a98f part 04 lines 405-411).
One line is one model: configurations finished and stopped at their time share, then median hours per configuration.
- DNN flattened: 1 finished, 0 stopped; 0.0287 h.
- Gohr ResNet: 6 finished, 0 stopped; 0.00121 h.
- Attention pooling: 2 finished, 2 stopped; 0.0951 h.
- FCN: 2 finished, 2 stopped; 0.177 h.
- MLP (Wang 2017): 6 finished, 18 stopped; 0.167 h, a lower bound.
- ResNet: 0 finished, 16 stopped; 0.304 h, a lower bound.
- Inception / InceptionTime: 0 finished, 36 stopped; 0.877 h, a lower bound.
For Attention pooling and FCN, half the medians come from stopped configurations, so those two medians are also lower bounds.
Crop test accuracy: DNN flattened 0.6957 in 103.5 s; FCN 0.7618 in about 255 s; MLP 0.6085 to 0.6575 in 178 to 199 s.
- Per-time-step candidates: not measured on the server.
- Internal evaluators for these inputs: no value; not measured.

### What speed='fast' sets, for per-series and per-time-step input

Her 01 prompt limits the importance search to the fast tier ("we'll have to limit the number of models to the fast tier").
In code, speed='fast' sets five vector lists unless each is passed explicitly (03 section 5). Each list is in the search cache key.
Whether each vector list carries over to per-series and per-time-step input is open. One line is one list.
- Allocation methods: performance_weighted, power_2, rank_exp_d0.3.
- Representation counts: 3 and None (all).
- Internal evaluators: rf, match, dnn, lightgbm.
- Importance methods: lightgbm_gain.
- Models: tier "fast".
Passing importance_methods explicitly is the existing way to run every listed importance method under the fast tier.

### Code value for vector input

- "V", her shorthand (01 line 22).
- "vector", the word in her 00 file.
- "tabular", the word in her flag sentence.
Cost of each: 0 hours, a name only. VOCABULARY.md has no entry.

### Axis order handling

- Transpose stored (samples, features, time steps) to her order at load time: not measured.
- Detect both orders: not measured.

### Several tasks in one dataset (FI-2010, option panel, MASTER, Speck)

- One registry entry per task, as KIRBy does for cdr_flexibility_h3 and cdr_flexibility_l3: not measured.
- A task axis inside one dataset: not measured.

### Detection per view or per dataset

- Per dataset, as her rule is written: not measured.
- Per view: not measured.

### Sample unit for per-time-step input

- One entity, as stored (first-axis counts 5 to 7,862): not measured.
- One window per entity and time step, as f41 and the published setups use: not measured.

### Gap between training and held-out periods

- No gap: not measured.
- A gap of one label horizon: not measured.

### How a per-time-step prediction is kept to features up to t

- Causal padding, as in `fcn_filter/run_T.py` CausalBlock: not measured.
- A causal mask (for attention models): not measured.
- Windows that end at t, as in f41 Panel.window_index: measured in f41 only.

### Where class labels are recoded to 0..K-1

- In each loader: not measured.
- In the model factory: not measured.

### Groups and missing labels for transformed per-time-step samples

- Groups for (entity, time step) samples: no candidate proposed.
- Samples whose label is missing: dropped, or kept with no label. Neither measured.

### Where the combining step of 2026-12-02 applies

- Transformed input only: not measured.
- Native per-time-step models only: not measured.
- Both: not measured.

### Step that combines per-time-step predictions into one per sample

- Average the probabilities: not measured.
- Vote: not measured.

### Unit the budget counts on time-step input

- One score per feature, aggregated over time steps: not measured.
- One score per time step: not measured.
- One score per (time step, feature) pair, on a flattened input: not measured.

### Reduction from a score per (time step, feature) pair

- R1-R10 and three published reductions in `run_checks.py` lines 159-186 (03 section 14): not measured as a choice.
- R9 is TFSR's own feature-relevance vector, and she cut TFSR on 2026-12-02 ("Okay cut those").

### Output that a per-time-step attribution explains

- The sum of all outputs of a sample, used in the 2026-12-02 filter: measured seconds in log 72933281.
- The output at the last time step: not measured.
- One map per output time step, then reduced: not measured.

### Network that the importance methods are computed on

- FCN for per-series and causal FCN for per-time-step (`fcn_filter/run_T.py`), used in the 2026-12-02 filter. Seconds per method on 200 samples x 8 features x 128 time steps, from log 72933281:
  - Saliency 0.7 to 0.9 s.
  - SmoothGrad 2.8 to 4.5 s.
  - Integrated Gradients 31.7 to 57.9 s.
  - GradientSHAP 2.1 to 3.8 s at 5 samples and 20.8 to 32.8 s at 50 samples.
  - DeepLIFT 1.8 to 4.1 s.
- The placeholder per-series or per-time-step model in each tier: not measured.
- A fixed small network, as the vector methods use ([64, 32], 100 epochs): not measured.

### Parameters of the importance methods that her method names leave open

Each line gives the value the 2026-12-02 filter used, from `run_checks.py` (03 section 14). Each value is an assistant's, not hers. Other values: not measured.
- SmoothGrad, SmoothGrad-squared and VarGrad noise: stdevs 1.0, nt_samples 5 noisy copies (lines 345-346).
- Integrated Gradients: n_steps 50, gausslegendre integration (line 351).
- DeepLIFT: eps 1e-10 (line 373).
- DeepLiftShap: 8 training grids as baselines (line 379).
- GradientSHAP: 8 training grids at 5 samples and 50 training grids at 50 samples as baselines; stdevs 0.0 (line 365).
- TIMING: n_samples 50; 3 segments with minimum length 1 and maximum T; 50 segments with minimum length 1 and maximum 48 (lines 418-419).
- "Real training grid" baseline: one training grid (single_base, lines 333-335).
- LRP gamma rule: GammaRule(0.25) on Conv and Linear layers, EpsilonRule(1e-9) elsewhere, IdentityRule on BatchNorm (`filter_group1_fixes/RESULTS.md`).
- LRP epsilon rule: EpsilonRule(1e-9) everywhere, IdentityRule on BatchNorm.
- The "uniform [0, 1)" baseline interacts with the feature-scaling setting below.

### XCM and MTEX-CNN networks for XCM Grad-CAM and MTEX-CNN Grad-CAM

- XCM, filter value: tsai XCM, nf 128, window_perc 1 (per-series).
- Causal XCM, filter value: left padding and a 1x1 head per time step (per-time-step; her per-time-step list has no XCM method).
- MTEX-CNN, filter value: the dCAM repository's ConvNetMTEX (per-series).
Each is an assistant's value from `cam_family.py`. Other values: not measured.

### Ranking of signed scores

- By raw value: 0 hours; drops negatively scored features.
- By magnitude: 0 hours.

### Importance timeout length

She gave no value.
- 600 s per method, used in the 2026-12-02 filter by an assistant.
- f40's cap per hybrid, clamped between 300 s and 1,800 s.
- A share of a job budget, as in f41 (job hours divided by fits left, at least 6 minutes per fit in f41).

### What happens to a method that hits the timeout

- No score, as for a network past its share in f41: 0 hours.
- The score from the samples reached, as f40 returns: 0 hours.
The per-fold importance store key holds only dataset, fold, method name and input hash (03 section 5).
A partial score stored under that key would later be reused as a full score.

### Unit the timeout applies to

- Per (fold, method) in the per-fold importance step: not measured.
- Per configuration: not measured.
- Per job: not measured.

### Window length N for per-time-step transformations in KIRBy

- 5 or 20 time steps, her examples (00 line 63).
- FI-2010: 100 events; also 5, 10, 15, 40, 50, 128, 300, 384 events (published).
- LOBench: 100 snapshots (published).
- Qlib: 20 or 60 days (published).
- MASTER: 8 days; also 4 and 16 days (published).
- Bonds and options: 6, 12, 36 months, which she accepted for f41 only.
- catch22 on 9-time-step windows of LSST gave 72 of 528 features missing or constant on 500 samples.

### Number of lagged targets

- 1, used in f41 smoke runs only so they could start.
- No other value proposed. f41's per-time-step transform jobs wait on this setting.

### Calendar variables

- With year: not measured.
- Without year (f41 uses weekday, day of month, month, quarter, day of year, ISO week): not measured.
- FI-2010: none, as in f41, because FI-2010 has no clock time.

### Feature scaling for per-series and per-time-step input

She wrote that feature scaling "should be a decision".
- None: not measured.
- train_zscore (training mean and standard deviation): run in f41.
- train_robust_zscore_clip3 (median and 1.4826 x median absolute deviation, clipped at 3): planned for f41 per-time-step runs, then cut on 2026-12-09.
- Both: not measured.
FeatureScaler raises on 3-D input (03 section 2). On a (samples, time steps, features) array the statistics can be taken over three sets of axes:
- One mean and SD per feature, over training samples and time steps: not measured.
- One mean and SD per (time step, feature) pair: not measured.
- One mean and SD per sample: not measured.
Missing values in the panels must be skipped in each case.

### Filling missing values in 3-D input

_impute_nan takes medians along axis 0, which on 3-D input is per (time step, feature) pair (03 section 2).
- Median per feature, over training samples and time steps: not measured.
- Median per (time step, feature) pair: not measured.
- Per sample: not measured.

### tsfresh selected features feature set in KIRBy

- efficient: chosen for f41 only. On LSST the efficient set gave about 4,700 features and did not finish 500 samples in 600 s.
- comprehensive: not measured.
She wrote that KIRBy must go beyond efficient.

### Tree model values on per-time-step data

- Her T table values (Qlib and the bond paper, for example LightGBM 1,000 boosting iterations): chosen for f41 only.
- KIRBy vector defaults (for example LightGBM 100 trees): not measured.

### Interval-model tree count

- 200 trees (aeon default). TSF on LSST took 107 s per fit at 200 trees.
- 500 trees (papers): estimated at about 2.5 times the fit time of 200 trees, not measured.

### Epochs for per-series networks

She said "It's dataset sepcific - there is no rule".
- Published counts: Crop 1,500, Speck 200, RoBo6 50, LSST none published.
- A stopping point measured on a validation split: not measured.

### Training period where a validation period is published

- Training period only, which an agent chose in f41: not measured separately.
- Training plus validation: not measured.

### DoubleEnsemble labels

- Raw labels: predicted a constant.
- Z-scored within each day (Qlib CSZScoreNorm): not measured.

### Qlib VWAP0

- Empty in every sample, the copy every script reads.
- Filled in 96.59% of stock-days, in `with_vwap/`.
An assistant recommended the filled copy; she has not answered.

### Whether src/kirby may import aeon, tsai and tsfresh

- Yes, declared in setup.py and requirements: not measured.
- No, with the needed code written in plain torch and numpy, as f41 does for networks: not measured.

### Smoke-test datasets for the wiring

One line is one candidate dataset.
- LSST (per-series): 4,925 samples, 6 features x 36 time steps, 14 classes, one 8.6 MB file, 0.11 s to load, 0 missing values. Read as regression by _is_classification_task.
- Crop (per-series): 24,000 samples, 1 feature x 46 time steps, 24 classes, 18.1 MB, 0.74 s to load. Read as regression by _is_classification_task. Stored 2-D.
- RoBo6 (per-series): 7,080 samples, 2 features x 10,000 time steps, two 566 MB files, load not measured.
- Speck (per-series): generated, 4 x 16 bits, generation time not measured.
- FI-2010 (per-time-step): 5 stocks x 147,155 time steps x 144 features, 424 MB, load not measured. Labels coded 1, 2, 3.
- LOBench (per-time-step): 50 x 47,410 x 40, 379 MB, load not measured. Labels coded -1, 0, 1.
- Corporate bonds (per-time-step): 1,207 x 218 x 81, 85 MB, load not measured.
- Qlib (per-time-step): 682 x 3,011 x 158, 1.30 GB, load not measured.
- MASTER last_day (per-time-step): 808 x 3,649 x 221, 2.61 GB, load not measured.
- Option panel (per-time-step): 7,862 x 323 x 46, 467 MB, 162 monthly refits per fit, load not measured.
LSST and FI-2010 are the datasets the existing f41 smoke and server checks already use, and LSST has a recorded group rule.
Every per-series candidate has one grid view, and the search needs at least 2 views (see Gaps).

### Groups for KIRBy folds on each dataset

- LSST: one group per curve, approved 2026-11-30 (INTAKE_STEPS.md line 402).
- BEANS bats: calls whose recording times are at most 60 s apart joined into one group, 7,634 groups, approved 2026-11-20 (INTAKE_STEPS.md lines 487-489).
- FI-2010: by days, or by days and stocks, an assistant's flag; not measured. Groups by days need the sample unit changed first.
- All other per-series and per-time-step datasets: no candidate proposed.
