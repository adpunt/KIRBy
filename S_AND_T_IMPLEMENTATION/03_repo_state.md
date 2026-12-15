# What exists in the repository for per-series and per-time-step input (2026-12-10)

The main sources are `00_her_documentation_verbatim_2026-12-10.md` and `01_her_prompts_verbatim_2026-12-10.md`.
This file only says what is in the code. It makes no decisions.
Line numbers are from the working tree on 2026-12-10.
`src/kirby/find_best_hybrid.py` carries 27 uncommitted added lines that print timing to the log.
So find_best_hybrid.py line numbers after 4893 are offset from HEAD.
"Not checked" marks every claim that no reader opened the code for.
INTAKE_STEPS.md below means `scratchpad/new_dataset_intake/INTAKE_STEPS.md`.

## 1. Nothing in src/kirby handles per-series or per-time-step input

A grep of src/ for per_series, per_time_step, LSST, FI-2010 and 3-D branches found nothing relevant.
src/kirby has no detection, no flag, no loader, no model and no importance method for these inputs.

## 2. Places in src/kirby that assume 2-D features or 1-D labels

One line is one place, given as file:line and what the code there does.

- `find_best_hybrid.py:8658-8659`: the docstring says base_reps are feature matrices and labels are (n_samples,).
- `find_best_hybrid.py:8789`: labels are flattened with `np.asarray(labels).ravel()`.
- `find_best_hybrid.py:8804-8805`: the search raises unless len(labels) == n_samples. Per-time-step labels of shape (samples, time steps) flatten and then fail this check.
- `find_best_hybrid.py:8799-8802`: the n_samples check reads only shape[0], so 3-D features pass the check.
- `find_best_hybrid.py:8793-8797`: the search raises unless there are at least 2 views, or 1 view plus augmentation features.
- `scaling.py:27-36`: binary_feature_mask raises ValueError('expected a 2-D matrix'). FeatureScaler.fit calls binary_feature_mask (`scaling.py:45-49`).
- FeatureScaler runs before the internal evaluator (`hybrid.py:2779-2781`), the single-view baselines (`find_best_hybrid.py:4692-4694`), the hybrid fit (`find_best_hybrid.py:5319`) and the importance branches (for example `hybrid.py:5302, 5374`). Whether each caller catches the error was not checked at every place.
- `find_best_hybrid.py:1394-1441`: _impute_nan takes medians along axis 0 and drops features with X[:, keep]. On a 3-D array, axis 0 medians are per (time step, feature) pair, and X[:, keep] indexes time steps.
- `find_best_hybrid.py:4650-4690`: a filter fires when X.shape[1] > 5000. On a 3-D array, shape[1] is not the feature count.
- `find_best_hybrid.py:5763`: the baseline records 'dimension': X.shape[1].
- `find_best_hybrid.py:2685`: WidthScaledGPR reads shape[1] only when the array is 2-D.
- `find_best_hybrid.py:6134-6154`: _rep_pool_key reads shape[1] as each view's width.
- `models/dnn.py:112-122, 185, 356`: the first layer is Linear(X.shape[1], ...). y is flattened at lines 132 and 328.
- `models/cnn.py:17-55`: the CNN treats one feature vector as a signal of length n_features. The CNN does not convolve over time steps.
- `screen.py:36-148`: screen_reps uses StandardScaler and records X.shape[1]. find_best_hybrid does not call screen_reps.
- `hybrid.py:2588-2606`: _is_classification_task guesses the task from the labels. The guess returns False when the labels hold 10 or more unique values. For float labels the guess returns np.allclose(labels, labels.astype(int)), which is False when the labels hold NaN.
  - Callers: `hybrid.py` 2628, 2875 (_evaluate_allocation, the internal evaluator), 3467, 4112, 4413, 4828 (compute_feature_importance), 6563, 6635, 6840 (fold importance and evaluator code). These callers use the guess, not the task_type passed to find_best_hybrid (`find_best_hybrid.py:8989-8994`).
  - LSST (14 classes) and Crop (24 classes) are read as regression by this guess. FI-2010's float labels are read as regression while they still hold NaN. Not run on these datasets.
- `registry.py:30-44, 159-163`: DatasetInfo has no field for the kind of input. verify_registry accepts 6 named domains (`registry.py:29-31`), and none is a time-series domain. A time-series domain would fail.
- `registry.py:163-167`: a registered metric must be in BUILTIN_METRICS (`find_best_hybrid.py:1819-1840`). BUILTIN_METRICS holds r2, rmse, mae, accuracy, auc, spearman, pearson, ci, f1_weighted, mcc and weighted_pearson_clip2, plus three metrics for the nearest-neighbor objective. BUILTIN_METRICS has no macro F1, no daily cross-sectional IC and no out-of-sample R2 against zero.
- `result_cache.py:45-112`: IDENTITY_COLS has no field for the kind of input or the transformation used.
- `find_best_hybrid.py:517-523`: _hash_array includes shape and dtype, so arrays of different shapes hash differently. _hash_array calls `np.ascontiguousarray(arr).tobytes()`, which makes a full copy of the array in memory. `_hash_rep_dict` (`526-528`) hashes every view for the search's cache metadata.

## 3. Default models and their tiers

- DEFAULT_MODELS starts at `find_best_hybrid.py:2790`. Each entry has a regressor factory, a classifier factory and a tier.
- Tier "fast": rf (`2791-2795`, 100 trees, max_features sqrt, seed 42), lightgbm (`2572-2591`, 100 trees), dnn (`2958`).
- Tier "full": xgboost (`2550-2569`, 100 trees, colsample_bytree 0.5), svm (`2859-2882`, with '_max_samples': 10000).
- Tier "extra": knn, linear, gp, dnn_small, dnn_wide, ngboost, lightgbm_huber, rf_l1 (tier lines 2808, 2929, 2934, 2968, 2973, 2990, 3007, 3017).
- Tier "off": mlp, catboost, cnn, bnn, ridge (tier lines 2857, 2945, 2978, 2983, 3039).
- AUTO_SELECTED_TIERS = {'fast', 'full'} at `3063`. FAST_MODEL_TIER at `3146`. _norm_models (`8953-8976`) is the cache-key copy and must match _resolve_models.
- _resolve_models (`3288-3360`): with models=None, the loop at `3327-3335` takes every DEFAULT_MODELS entry whose tier is in AUTO_SELECTED_TIERS. The loop reads the tier and nothing else, so any entry with tier "fast" or "full" is fitted on every dataset.
- The dnn settings are (256, 128, 64), dropout 0.2, learning rate 0.001, 200 epochs, batch 256, patience 20 (`models/dnn.py:95-96`).
- The rf, lightgbm and dnn entries in tier "fast" and the xgboost and svm entries in tier "full" match her vector tiers (00 lines 9-13).
- `_get_xgb_classifier` (`2561-2569`) builds XGBClassifier with no label encoder. `_fit_model` (`1371-1392`) passes y to fit unchanged. xgboost 2.1.4 is installed on the Mac; xgboost 2.x refuses class labels that are not 0 to K-1 (not run here). The KIRBy DNN maps classes to 0..K-1 itself (`models/dnn.py:336-338`).
- Three comments disagree with the code. `find_best_hybrid.py:3047-3048` puts dnn in "full". `3330` says the fast tier keeps rf and lightgbm. The docstring at `8660` says groups=None uses random KFold, but the code raises (`4175-4183`).

## 4. Internal evaluators

- DEFAULT_INTERNAL_EVALUATORS = ['match', 'rf', 'lightgbm', 'dnn'] at `find_best_hybrid.py:3798`.
- FAST_INTERNAL_EVALUATORS = ['rf', 'match', 'dnn', 'lightgbm'] at `3148`.
- 'match' is resolved through a fixed name map in _run_search (`6499-6514`). A downstream model whose name is missing from the map gets no matched evaluator. The model is then scored only by the other evaluators in the list, and by ['rf'] alone when the list is otherwise empty (`6514`). Nothing is printed.
- The fit is in hybrid._evaluate_allocation (`hybrid.py:2735-3263`): clip, FeatureScaler, then one if-branch per evaluator name (`2878-3232`).
- One branch accepts any callable that returns a model with fit and predict (`hybrid.py:3217-3222`).
- The score is r2 for regression and accuracy for classification (`hybrid.py:3234-3243`).
- The internal 'rf' is 50 trees at depth 10 (`hybrid.py:2902-2910`), not the downstream random forest.
- Evaluator scores are precomputed per (fold, evaluator) on the internal split (`find_best_hybrid.py:6752-6841`).
- The docstring at `8695-8696` says the default is ['match']. The code default is the four-name list.

## 5. Importance methods and the length contract

- compute_feature_importance(base_reps, labels, method, model=None, groups=None, **kwargs) is at `hybrid.py:4758`. compute_feature_importance takes {view name: 2-D matrix} and returns {view name: 1-D array of length X.shape[1]}.
- compute_feature_importance implements 11 methods: information_coefficient, ic_ratio, clustered_permutation, permutation, treeshap, integrated_gradients, kernelshap, xgboost_gain, lightgbm_gain, deeplift, gradientshap.
- The three network methods each train their own network: hidden layers [64, 32], 100 full-batch epochs, Adam 0.001.
  - deeplift is at `hybrid.py:5345-5446`, with a zeros baseline at `5430`.
  - integrated_gradients is at `5003-5126`, with a zeros baseline and 50 steps.
  - gradientshap is at `5449-5550`, with 50 background samples, n_samples 50 and stdevs 0.
  - Each of the three takes the mean absolute attribution over samples.
- DEFAULT_IMPORTANCE_METHODS = ['deeplift', 'lightgbm_gain', 'treeshap'] and FAST_IMPORTANCE_METHODS = ['lightgbm_gain'] at `find_best_hybrid.py:3761-3762`.
- The length check: concatenate_features raises when len(scores) != X.shape[1] (`hybrid.py:5600-5604`).
- The selection: np.argsort(scores)[-n_select:][::-1] (`hybrid.py:5646`). Other argsort consumers are at `hybrid.py:810, 2431, 2468, 2665, 3365`.
- Only features with a score above zero are selected (`hybrid.py:5630-5645` and `2428-2466`). The environment variable KIRBY_FILL_ZERO_GAIN=1 lifts this rule.
- Every vector method returns scores of zero or above. Her lists include "Saliency (signed)", whose scores can be negative.
- The budget is counted in features: shape[1] in allocate_performance_weighted (`hybrid.py:1910`), min_floor (`1830, 1843`), create_hybrid (`6400`) and weighted_global (`2393`).
- The memory file project_f30_importance_methods.md cites hybrid.py:1981, 4048, 4054, 1760, 1777. The memory file's line numbers are out of date.
- `src/kirby/importance/` (`__init__.py`, `hybrid.py`, `molecular.py`, `feature_names.py`) explains a finished hybrid. The search does not call `src/kirby/importance/`.

Where the search computes importance:

- _run_search (`find_best_hybrid.py:6571-6706`) computes importance once per (fold, method) on the internal training part (`6593-6643`).
- The result is stored on disk per (dataset, fold, method, input hash) (`6659-6676`; path from _fold_score_cache_path at `252-273`).
- The store key is (dataset, kind, fold, method name, input hash), plus a noise ID when one is set. The method name in the key is `_imp_key` (`6655-6657`): the method name, or the name with "_batch" added. Any importance setting not folded into the method name is not in the key.
- The scores reach create_hybrid as precomputed_importance (`5025-5028`, `5204`).
- The allocation method wglobal_power2 calls compute_feature_importance again inside every configuration (`hybrid.py:2442-2444`).

What speed='fast' sets in find_best_hybrid (`find_best_hybrid.py:8895-8921`, lists at `3146-3159`):

- allocation methods: FAST_ALLOCATION_METHODS = ['performance_weighted', 'power_2', 'rank_exp_d0.3'].
- importance methods: FAST_IMPORTANCE_METHODS = ['lightgbm_gain'].
- internal evaluators: FAST_INTERNAL_EVALUATORS = ['rf', 'match', 'dnn', 'lightgbm'].
- representation counts: FAST_REP_COUNTS = [3, None].
- models: tier "fast" only (`3331`).
- Each list applies only when the caller does not pass the matching argument. The comment at `3143` reads "EVERY ONE OF THESE IS IN THE SEARCH CACHE KEY".

## 6. Folds and caching

- _make_cv_splitter (`find_best_hybrid.py:4129-4183`) gives GroupKFold for regression and StratifiedGroupKFold(shuffle=True) for classification.
- With n_folds == 1, _make_cv_splitter gives a GroupShuffleSplit 80/20.
- _make_cv_splitter raises when groups is None or has one value. No random fallback exists.
- Every splitter here assigns whole first-axis samples to folds. n_samples is read from shape[0] (`find_best_hybrid.py:8799-8801`).
- DEFAULT_N_FOLDS = 5 at `3799`.
- A cv_splitter passed by the caller is used unchanged (`4142-4143`). A cached search with a passed splitter needs cv_splitter_id (`8530`).
- _load_or_compute_folds (`1325-1368`) caches folds and gives the splitter a dummy X of shape (n, 1).
- nested_cv_outer_folds (`10653-10676`) takes no splitter argument. nested_cv_outer_folds always calls _make_cv_splitter (called at `11027-11028`).
- internal_holdout_split (`hybrid.py:5860-5887`) takes the first fold of GroupKFold, or a seed-42 random permutation without groups.
- The dnn early-stopping holdout is GroupShuffleSplit with groups, or a seeded random permutation without (`models/dnn.py:148-172`; `models/_es_split.py:35-81`).
- No split in src/kirby is ordered by time. There is no TimeSeriesSplit, purge or embargo.
- The experiment layer has its own make_cv_splitter (`tests/experiments/_shared.py:2704-2740`), which also raises without groups.
- Every dataset must be added to ALL_FOLDS_DATASETS (`tests/experiments/_shared.py:4004`). Otherwise the experiments in OUTER_FOLDS_RUN (`3997`) run outer folds 0 to 2 only.
- INTAKE_STEPS.md lines 44-66 record 5 outer folds at 80/20, 5 inner folds, an 80/20 internal holdout and a 20% dnn early-stopping split. The INTAKE_STEPS.md record was read from code on 2026-11-27 and not re-checked.

## 7. Hooks that already exist for building features inside each fold

- rep_factories (`find_best_hybrid.py:8506`): each factory is called with (train_idx, val_idx, train_labels) and returns (train_embeddings, val_embeddings) (docstring `8732-8735`).
- nested_cv_evaluate takes outer_rep_builders (`find_best_hybrid.py:10838`).
- Two of her per-time-step transformations read labels: tsfresh selected features and lagged targets. Computing either on the whole dataset before splitting would let held-out labels reach training.

## 8. The vector importance framework experiments (f30, f33, f34)

- `tests/experiments/framework/f30_importance_methods.py:1-83`: one task is one importance method. Fixed settings: budget 100, 3 group-aware folds with 2 inner folds, allocation rank_exp_d0.3 and power_2, internal evaluator rf only, downstream models lightgbm and rf. f30 does not call find_best_hybrid.
- `f30_scorers.py:1-28`: every importance function returns an array of shape (X.shape[1],), higher means keep.
- `f30_analyse.py`: per dataset, the paired per-fold difference against the best single view, agreement between methods, and seconds per method. The cut is at Spearman 0.95 between two methods' scores (`f30_analyse.py:176-181`). The cheaper of the two methods is kept (`f30_analyse.py:28-29`).
- The comment at `find_best_hybrid.py:3725-3758` dates the FAST/FULL importance split "USER DECISION 2026-09-06, from the f30 bake-off". No sentence of hers was found for the comment's decision.
- The same comment gives measured values on caco2: 3 scaffold-grouped folds, budget 100, difference against the best single representation, positive = hybrid better. The caco2 metric is not named in the comment (not checked).
  - deeplift: +0.0144, 271 s.
  - lightgbm_gain: +0.0100, 42 s.
  - treeshap: +0.0067, 542 s.
- deeplift left the fast tier on 2026-09-12, "owner's decision, on the f33 record" (`find_best_hybrid.py:3747`). The f33 scripts (`f33_pruning_recalibration.py`, `f33_schedule_calibration.py`) record pruning; their contents beyond the header of f33_pruning_recalibration.py were not opened (not checked).
- `f34_importance_sweep.py:1-45` weights features for a nearest-neighbor distance. f34 does not choose importance methods.
- f30 has no time cap per method. The memory file project_f30_importance_methods.md (2026-09-05, not re-checked) records conditional_permutation at 3 h 31 min on fold 0 and Boruta unfinished after 9 h 50 min.

## 9. f40 and its time box

- `tests/experiments/framework/f40_attribution_methods.py:12-28, 302-359` compares grouped permutation, SHAP as c22 runs SHAP, and shap.GradientExplainer on dnn. All three work on 2-D vector hybrids.
- _kernel_timeboxed (`f40_attribution_methods.py:81-188`) explains 5 held-out molecules at a time. _kernel_timeboxed stops when the cap runs out and returns the mean over the molecules reached, plus counts.
- The f40 cap is the time left before the deadline, minus STOP_MARGIN_S (600 s), divided by the hybrids still to come. The cap is clamped between 300 s and 1,800 s.

## 10. Framework experiment f41 (default models for per-series and per-time-step input)

f41 uses each dataset's published train/test split once. The f41 headers say the published split is not a decision about KIRBy folds. --folds raises.

Scripts in `tests/experiments/framework/`:

- `f41_per_series_model_scores.py`: 24 MODELS entries (`377-483`).
  - KIRBy's DNN on the flattened grid.
  - 10 network entries in plain torch. Inception/InceptionTime is one entry, and LITE/LITETime is one entry.
  - 7 aeon interval models.
  - 6 transformations, each followed by a random forest.
  - Classification only (`349, 532-551`). Reusable functions: build_network, fit_network, make_interval, make_transform (`575-828, 880-997, 1060-1146`).
- `f41_per_time_step_model_scores.py`: T_MODELS (`553-723`).
  - Networks: DNN at each time step, DeepLOB, TransLOB, TLOB, MLPLOB, BINCTABL, LSTM, GRU, TCN, Transformer, MASTER.
  - The per-series networks on each window.
  - Trees: LightGBM, XGBoost, random forest, DoubleEnsemble, IPCA.
  - Interval models.
  - Reusable code: the Panel class with window_index, published_split and labels (`329-507`), plus train_net, fit_tree, run_master and run_ipca.
- `f41_transform_to_vector_scores.py`: the 6 transformations, followed by every fast-tier vector model (rf, lightgbm, dnn) through KIRBy's FeatureScaler, _impute_nan and _fit_model (`732-786`). The script also adds lagged targets (`476-510`) and calendar variables (`513-525`) on per-time-step datasets.
  - The argument --target-lags is at line 1129.
  - needs() lists a missing --target-lags as an error for per-time-step datasets (`905-906`).
  - When only per-series datasets run and --target-lags is not given, args.target_lags falls back to [0] (`1177-1178`).
- `f41_measured_times.py` prints measured full-fit hours from every result file except smoke files.
- `f41_server_check.py` checks a machine in 8 steps.
- `f41_server_files.txt` lists 66 files (27.5 GB) to copy.
- `F41_SERVER_RUN.md` holds her f41 decisions.
- Job files: `f41_score_job.sh`, `f41_score_job_time_step.sh`, `f41_transform_job.sh`, `f41_smoke_one.sh`.

Panel.window_index (`f41_per_time_step_model_scores.py:467-507`) builds each sample's window of the last N time steps with three rules:
- 'present' (FI-2010) takes the last N present states of the entity.
- 'session_present' (LOBench) does the same within one session.
- 'calendar_ffill_bfill' (Qlib, MASTER, bonds, options) takes N calendar steps and fills gaps forward, then backward.

Label rules for lagged targets, copied from `f41_transform_to_vector_scores.py:164-181`.
lagged_targets (`476-510`) takes "the L most recent labels of the same entity and task that were fully observed at each query time step".
One line is one dataset: LABEL_RULES value, then LABEL_RULE_TEXT.

- fi2010: ('rank', 'meta horizon_samples'); "label at sample t known horizon_samples samples later in the same stock stream".
- lobench: ('rank', 5); "label known 5 present states later in the same asset stream (mean of next 5 states)".
- qlib_csi300_alpha158: ('grid', 2); "label = close(t+2)/close(t+1)-1, known 2 trading days later".
- master_last_day: ('grid', 5); "label = close(t+5)/close(t+1)-1, known 5 trading days later".
- corporate_bonds: ('grid', 1); "label = next-month return, known 1 month later".
- option_panel: ('dates', None); "label known at the first time step whose start date >= the label end date (time_end.npy)".

Calendar variables, copied from `f41_transform_to_vector_scores.py:182-190`. f41 uses three rules.
- Date fields for qlib_csi300_alpha158, master_last_day, corporate_bonds and option_panel: weekday, day_of_month, month, quarter, day_of_year, iso_week (DATE_VARS).
- 'time_of_day' for lobench.
- None for fi2010. NO_CALENDAR_REASON: "time stamps are slot numbers within a day, not clock times (meta.json time_layout: "the source has no timestamps"); the day-to-date map is assumed, not given per day (meta.json dates_note)".

The transformation code (`f41_per_series_model_scores.py:1151-1252`; `f41_transform_to_vector_scores.py:253-368`):
- tsf_set computes mean, standard deviation and slope over the whole series, its halves and its quarters: 21 features per measurement.
- signatures_numpy is a numpy port of aeon's SignatureTransformer, used when esig does not import. signatures_numpy has never been compared against aeon's own transformer.
- make_transform covers QUANTTransformer, Catch22, TSFresh 'comprehensive' and TSFreshRelevant.
- The transform script works in 256 MiB chunks and checks the feature-matrix size before computing the matrix.

## 11. Data on disk

Per-series datasets. One line is one dataset. Shapes were loaded by the "code" reader on 2026-12-10, except where marked.

- LSST: `/Volumes/seagate/benchmarks_protocol/lsst/lsst.npz`. X (4,925, 6, 36) float64, stored as (samples, features, time steps). 14 classes, 0 missing values. is_train gives 2,459 training and 2,466 test samples (UEA split). Loads in 0.11 s on the Mac.
- UCR Crop: `/Volumes/seagate/benchmarks_protocol/ucr_crop/raw/Crop/Crop_TRAIN.txt` and `Crop_TEST.txt`. 7,200 and 16,800 samples, each with 1 label and 46 time steps, 1 feature. 24 classes. The raw files are 2-D, (n, 46). The f41 loader adds a feature axis of size 1 and stores (n, 1, 46). Loads in 0.74 s.
- RoBo6: `/Volumes/seagate/benchmarks_protocol/robo6/arrays/mag.npy` and `phase.npy`, each (7,080, 10,000) float64, stacked into 2 features x 10,000 time steps. Load time not measured.
  - `meta.csv` fields: split, label, id, part, period. 6 classes. Split: 5,676 training and 1,404 test samples (opened 2026-12-10).
  - The id field has 5,393 distinct values over 7,080 samples. Whether id identifies the rocket body: not checked. INTAKE_STEPS.md says the released files carry no object ID.
- Speck: no file. `tests/experiments/benchmarks/b11_speck_published.py:99-125` generates pairs in Gohr's layout of 4 words x 16 bit positions, binary labels. The training seed is the number of cipher rounds; the test seed is 1000 plus that number.
- BEANS bats: no per-time-step grid on disk. No f41 script loads BEANS bats. INTAKE_STEPS.md lines 487-489 record a grouped split: calls whose recording times are at most 60 s apart are joined into one group, 7,634 groups.

Existing vector views of the per-series datasets, in `tests/experiments/benchmarks/`:
- `b12_lsst_views.py` lines 19-36 list one vector per curve. Examples: raw 216 features, band_stats 54, catch24 144, tsfresh about 4,700.
- `b11_ucr_crop_views.py` and `beans_bats_views.py` hold the views for Crop and BEANS bats (contents not opened this session).

Per-time-step datasets, all under `/Volumes/seagate/grid_t_data/<folder>/` with load.py, meta.json, X.npy, y.npy and time.npy.
The per-time-step panels are stored as (entities, time steps, features). Every panel has missing values where an entity has no sample at a time step.
One line is one dataset.

- fi2010: X (5 stocks, 147,155, 144); y (5, 147,155, 5 tasks). Labels: mid-price direction at 10, 20, 30, 50 and 100 events. 3 classes coded 1, 2, 3, float32 with NaN where missing (load.py docstring). Published split: days 1-7 training, days 8-10 test. 424 MB X.
- lobench: X (50, 47,410, 40); y (50, 47,410); 1 task, 3 classes coded -1, 0, 1; plus session.npy. Split: days 1-7 training, day 8 validation, days 9-10 test. 379 MB X.
- qlib_csi300_alpha158: X (682, 3,011, 158); 1 regression task, LABEL0. Split: training 2008-2014, validation 2015-2016, test 2017 to 2020-08-01. VWAP0 is empty in every sample. A copy with VWAP0 filled sits in `with_vwap/`, and no script loads the copy. 1.30 GB X.
- master/last_day: X (808, 3,649, 221), 2.61 GB. master/window_8d: X (808, 3,649, 1,768), 20.9 GB. Both views have a 5-day return label plus separate label files y_h2, y_h7 and y_h10. Split from split.npy: training 2008 to 2020-03, validation 2020-04 to 2020-06, test 2020-07 to 2022-12.
- corporate_bonds: X (1,207, 218 months, 81); 1 regression task, nextretexcwins. Split: training 2002-07 to 2010-06, validation 2010-07 to 2011-06, test 2011-07 to 2020-08. The 81 features are already selected by the source's rule (meta.json feature_selection). The source's StandardScaler and NaN filling are not applied. 85 MB X.
- option_panel: X (7,862, 323 months, 46); y (7,862, 323, 10 regression tasks); plus time_end.npy. Split: expanding window refitted monthly, 162 test months, no validation set in the source. 467 MB X.
  - Measured 2026-12-10: 18.3% of stock-month pairs hold a label, the same share for each of the 10 tasks. 65.3% of stock-month pairs hold at least one feature value.

Server paths: `/data/stat-ecr/scat9264/grid_data/` holds the same layout (GRID_DATA_ROOT). f41 writes under GRID_OUT_ROOT.

Registered datasets: none of these is in `tests/experiments/_shared.py`, `tests/experiments/dataset_policy.py` or `src/kirby/datasets/`.
- The KIRBy loader convention is a dict with 'reps' {name: 2-D matrix}, 'labels', 'task_type', 'groups' and so on (`src/kirby/datasets/multiview.py:115-127`). The multiview loader is registered through `dataset_policy.py:375`.
- One registry entry per task already exists as a convention: `dataset_policy.py:367-370` registers cdr_flexibility_h3 and cdr_flexibility_l3 under a parent entry whose note reads "Use condition_suffix={cdr_types}".
- The sample-count check in load_data (`_shared.py:4626-4639`) reads only len(labels) and arr.shape[0].
- Other scripts that load these datasets (not opened this session): `tests/experiments/benchmarks/b12_lsst_published.py`, `beans_bats_published.py`, `grid_s_seconds_per_fit.py`. Screen specs for LSST and UCRCrop are in `tests/experiments/screen/datasets.py`.

## 12. Time limits that exist

- src/kirby has no compute timeout. A grep for timeout, deadline and alarm found only download timeouts and the sqlite busy timeout (`result_cache.py:222-240`).
- If an importance method fails, the search prints FAILED and stores nothing (`find_best_hybrid.py:6698-6702`).
- _evaluate_hybrid_config then passes fold_importance=None (`5026-5028`).
- create_hybrid then recomputes importance with the same method inside every configuration (`hybrid.py:6346-6350, 6388-6392`).
- So a time limit on the per-fold importance step alone does not stop the cost.
- f40: _kernel_timeboxed, described in section 9.
- f41, all three scripts: --job-hours H gives a deadline of start + H x 3,600 s - 1,800 s.
  - Each fit gets (deadline - now) / fits left.
  - Networks check the clock after each epoch and raise TimeBox. The per-series crash check also checks after each batch.
  - The parent kills a worker at its share + 300 s and writes killed_at_time_box (`f41_per_series_model_scores.py:145-146, 983-987, 1443-1536`).
  - The per-series worker also polls memory every 0.2 s and kills past --rss-limit-gb.
  - The per-time-step script starts a fresh worker process for every model.
- `tests/experiments/benchmarks/grid_s_seconds_per_fit.py` runs each fit in a child process with a time limit. Only lines 1-120 were read.

## 13. Server facts and packages that any new code meets

- Set NUMBA_DISABLE_CUDA=1 before importing tsfresh on htc GPU nodes. Without the setting, stumpy segfaults (commit 8dbc83cc).
- Count cores with len(os.sched_getaffinity(0)), not os.cpu_count(). The RoBo6 smoke had 2,447 out-of-memory kills before this fix (commit 98bb9e72).
- `src/kirby/models/dnn.py` predicts with CPU tensors while the network is on the GPU. f41 works around the fault by moving model_ to the CPU (commit 5824daaa). src/ is not fixed.
- esig does not install on the server. The numpy Signatures port is used instead.
- On macOS, a multi-threaded LightGBM fit after torch has started segfaults. f41 runs torch and tree models in separate processes.
- Python: `/data/stat-cadd/scat9264/py311-kirby/bin/python`. PYTHONPATH: `/data/stat-cadd/scat9264/grid_pkgs`. Plain `python` on the server is Python 3.9 and cannot import these packages.
- htc partitions: short 12 h, medium 2 days, long 30 days. f41 jobs use medium, 1 GPU, 8 CPUs, 64G, 48 hours.
- The Mac has no CUDA. The timings in 04 for placeholder networks were measured on the server GPU.
- Not checked: whether roughpy has a Python 3.11 wheel on the server, free space under /data/stat-cadd and /data/stat-ecr, and the effect of NUMBA_NUM_THREADS=1 in setup.sh (F41_SERVER_RUN.md lines 236-243).

Packages, checked 2026-12-10:
- Installed on the Mac (`/Users/apunt/anaconda3/bin/python3`): captum 0.8.0, tsai 0.4.0, aeon 1.3.0, xgboost 2.1.4.
- `requirements-working.txt` line 62 pins captum==0.7.0. `setup.py` line 145 asks for captum>=0.6.0. `setup.sh` line 204 installs captum with no version.
- aeon, tsai and tsfresh appear in none of setup.py, requirements-working.txt and setup.sh.
- On the server these packages come from the grid_pkgs folder on PYTHONPATH, which setup.sh does not install (not checked beyond setup.sh).

## 14. Code that already ran every method in her two importance lists (outside the repository)

The 2026-12-02 filter (log 72933281) ran her methods in scripts under `/Volumes/seagate/kirby_grid_importance_research/`.
None of these scripts is in the repository. All of them take arrays as (samples, features, time steps), the torch order. Her detection rule reads (samples, time steps, features).

- `/Volumes/seagate/kirby_grid_importance_research/minitests/captum_backprop_x_categoryB_networks/run_checks.py`:
  - captum calls at lines 341-423: Saliency (abs True and False), InputXGradient, NoiseTunnel (smoothgrad, smoothgrad_sq, vargrad), IntegratedGradients, GradientShap, DeepLift, DeepLiftShap, GuidedBackprop, Deconvolution, LRP.
  - The four single baselines (zeros, train_mean, uniform01, real_series) are built by single_base (lines 333-335), used at lines 348 and 370. real_series is one training grid.
  - The TIMING port at lines 267-300, with the docstring "copied from drumpt/TIMING attribution/explainers.py".
  - Reductions R1-R10 and three published reductions at lines 159-186, docstring "A: numpy (n, F, T)".
  - Line 493 records "R9 TFSR feature-relevance vector". R9 is TFSR's own vector. She cut TFSR: "Okay cut those" (2026-12-02T20:31, log 72933281).
- `/Volumes/seagate/kirby_grid_importance_research/minitests/fcn_filter/run_T.py`: CausalBlock (left padding k-1), CausalFCNPerStep with output (N, 1, T), and SumOverSteps, the sum of the T outputs used as the attribution target (lines 15-27).
- `/Volumes/seagate/kirby_grid_importance_research/minitests/filter_network_intrinsic/cam_family.py`: Grad-CAM, HiResCAM, XCM, causal XCM and MTEX-CNN (usage line 2: "PART: fcn | xcm | ccam | dcam_dcnn | dcam_dresnet | dcam_dinception | mtex").
  - tsai XCM is imported at line 8. CausalXCM is at lines 115-130 ("every convolution padded on the left only").
  - The per-series XCM was "tsai XCM(8,2,seq_len=128) nf=128 window_perc=1" (line 134).
  - MTEX-CNN is per-series only (line 236).
- `/Volumes/seagate/kirby_grid_importance_research/minitests/filter_group1_fixes/run_fixes.py` and `RESULTS.md`: LRP rules set by hand, and the fix for captum 0.8.0 removing the rules after every attribute call.
- `/Volumes/seagate/kirby_grid_importance_research/CANDIDATE_METHODS.md`: the importance research file (contents not opened this session).
- `/Volumes/seagate/kirby_grid_importance_research/src_ts_explainers/TIMING`: the TIMING authors' code.

## 15. Missing feature values: each source's handling (checked 2026-12-14 from source code and local files)

"Missing" means a missing feature value inside an existing sample, not a missing label.
- LSST: 0 missing (`@missing false` in LSST_TRAIN.ts). No rule needed.
- Crop: 0 missing (UCR README "Missing value: No"). No rule needed.
- Speck 5 and 7 rounds: generated bits, 0 missing. No rule needed.
- FI-2010: 0 missing in the feature values. The 46.4% empty cells are padding in the local grid. DeepLOB's notebook has no NaN step.
- LOBench: 0 missing. Before release, the source forward-fills at most 30 s and drops any state still holding a NaN (data_pipeline.py:117-118, 160).
- RoBo6: 0 NaN. 0.0 marks "no observation" in 58.93% of time steps (lcdc track_to_grid). The source standardises only non-zero values, using the training mean and SD, so a 0 stays 0 (RoBo6_Model_Comparison dataset.py:39-40). RoBo6 is rocket-body light curves (mag, phase), not radio.
- MASTER: 0 missing in the released pickles. The source already applied a training median and MAD scaling, clipped at ±3, then filled with 0 (MASTER README:84).
- Qlib Alpha158: VWAP0 is 100% missing. The other 157 features are 1.92% missing (sample of 120 of 682 stocks). Tree models (LightGBM, XGBoost, CatBoost): NaN goes to the model as is. Networks (LSTM, GRU and the others): training median and MAD scaling, clipped at ±3, then NaN filled with 0, which equals the training median. MLP: rows with NaN dropped in training; test NaN filled with that day's mean over stocks. Sources: pyqlib 0.9.7 processor.py, workflow yamls.
- Corporate bonds: 5.41% missing. The source drops rows with missing `me`, then fits StandardScaler on training months. Trees (EBM, RF, XGBoost) get NaN as is. OLS and LASSO get that month's median over firms, then 0 (Main.ipynb cells 6, 9, 42).
- Option panel: 14.9% missing among the authors' sample cells. Each month, each feature is ranked over stocks and mapped to a normal score. Missing values are then set to 0, which is that month's median (package_data_all_greeks.m:57-80).

## 16. Look-back window N and calendar variables in published work (checked 2026-12-14)

Window N, in each dataset's own time step:
- FI-2010: one time step is one snapshot taken every 10 events (meta.json). Ntakaris 2018: 1 snapshot. DeepLOB (arXiv 1808.03668): 100 snapshots. TABL (arXiv 1712.00975): 10 snapshots. LOBCAST (arXiv 2308.01915, Table 1): 5 to 300 snapshots, 100 for 7 of 15 models. TLOB (arXiv 2502.15757): 128, chosen from 64-512.
- LOBench: one time step is a 3-second state. Source: 100 states, about 5 minutes (arXiv 2505.02139 Sec. 3.2.4; raw/README.md:44).
- Qlib Alpha158: 20 days in every Qlib sequence baseline (step_len: 20 in the LSTM, GRU, ALSTM, Transformer, TCN and GATs yamls). TRA uses 60. LightGBM uses the current day only.
- MASTER: 8 days (arXiv 2312.15235; build_master.py:111).
- Corporate bonds: source uses the current month only (Main.ipynb cells 6, 15). No sequence model on monthly bond data found.
- Option panel: source uses the previous month only (Table4.m:31). Bali et al. 2023 RFS: current month only. No sequence model on monthly option data found.
- Monthly stock panels: Cong et al. (arXiv 2108.08999) use features lagged up to 12 months.

Calendar variables: none of the six T sources uses any. Bonds source excludes `dates` from features (Main.ipynb cell 15). M5 winning LightGBM includes year (tm_y). FPP3 Sec. 7.8: "Forecasts will be unreliable if the values of the future predictors are outside the range". No source states a rule on year when test periods follow all training periods.
