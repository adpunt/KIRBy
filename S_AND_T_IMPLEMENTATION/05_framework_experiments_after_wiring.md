# The framework experiments that come after the wiring

**Updated 2026-12-14.** Feature scaling, window N, lagged targets, tsfresh feature set and the tree-based importance variant are decided (06 and 02). What remains here is hers to choose after the wiring: datasets, endpoints and views for the framework experiments, and how many importance methods she keeps.


The main sources are `00_her_documentation_verbatim_2026-12-10.md` and `01_her_prompts_verbatim_2026-12-10.md`.
This file records her words on two later framework experiments, the vector precedent, and the open settings.
This file does not design either experiment. She wrote "DO NOT even think about HOW you're testing them. I hvae my own criteria." (2026-12-02T15:09, log 72933281).

## Her words

- "There are a few other important things that need to be further testeed, but I need the framework in place to test them" (01 line 67).
- "1. Importance methods - I did this for vector-based KIRBy. It's in some framework experiments ... But I need new importance scoring methods for S and T models (since it has to process the input differently) and subsequently, I'll need to test which I want. In a perfect world, one would be superior across all datasets. We live in reality, so I'm hoping to cut it down to 3 like vector-based input (3 for S and 3 for T)" (01 line 68).
- "2. Transformations into vectors - see description - I'll need to actually test which transformations work. Same as (1), I'll need a set of framework experiments" (01 line 69).
- "For the framework experiments, likely based on the results of the default model search, I'll select a set of datasets, endpoints, and views that I can test (1) and (2) with. I don't need to test everything, but that should give me a sense of which methods work overall." (01 line 71).
- "Wire everything in, I'll have to do a hybrid search (on the server, we'll queue up a job), we'll have to limit the number of models to the fast tier. I need ot figure out which importance methods to keep, ideally only 2-4." (01 lines 40-41).
- "I am a bit worried about runningt he importance scoring full scale. So include a timeout if something is taking too long" (01 line 44).
- "TODO: fast tier settings and full tier, also to be used by importance search" (00 line 659).
- "Transformations + models can be filtered without the full framework" (00 line 650).
- "it is VITAL that this gets tested properlly." (2026-12-02T13:18, log eba4a98f part 00 line 264).

## What she has already done for these experiments

The importance-method lists in the 00 file are the result of a filter step she ran on 2026-12-02 (log 72933281).
Her words on the filter's scope: "This is just a filtering step to make sure it's viable (if there's an error, debug it or drop it) and then I'll do real full-fledged testing later".
The filter ran each method on FCN for per-series labels and on a causal FCN for per-time-step labels, with 200 samples x 8 features x 128 time steps.
The filter scripts are listed with paths in `03_repo_state.md` section 14.
Her cuts from the filter are listed in `02_her_decisions.md` under "Cut or rejected by her".

The transformations into vectors are already being run in framework experiment f41.
`tests/experiments/framework/f41_transform_to_vector_scores.py` fits the 6 transformations, then the vector fast-tier models.
The per-time-step part of f41_transform_to_vector_scores.py waits on the number of lagged targets. Whether the per-time-step transform jobs were submitted: not checked.

## The vector precedent

One line is one framework experiment that set a vector setting.

- f30 (`tests/experiments/framework/f30_importance_methods.py`, `f30_scorers.py`, `f30_analyse.py`) compared importance methods.
  - Fixed: budget 100; 3 group-aware folds, 2 inner folds; allocation rank_exp_d0.3 and power_2; internal evaluator rf only; downstream models lightgbm and rf.
  - Every importance function returns one score per feature, higher means keep.
  - Output per dataset: the paired per-fold difference against the best single view, agreement between methods, and seconds per method.
  - Methods that agree above Spearman 0.95 collapse to the cheaper one.
  - Measured on caco2, as the difference against the best single representation (3 scaffold-grouped folds, budget 100, positive = hybrid better). The caco2 metric is not named in the code comment (not checked).
    - deeplift: +0.0144, 271 s.
    - lightgbm_gain: +0.0100, 42 s.
    - treeshap: +0.0067, 542 s.
  - f30 had no time cap per method. Boruta did not finish fold 0 in 9 h 50 min (memory file, not re-checked).
- The FAST/FULL importance split is dated 2026-09-06, from f30, in the code comment at find_best_hybrid.py:3725-3730.
  deeplift left the fast tier on 2026-09-12, on the f33 record of five datasets at five folds (find_best_hybrid.py:3747). The f33 scripts record pruning; their contents were not opened (not checked).
- f34 (`f34_importance_sweep.py`) weights features by importance inside a nearest-neighbor distance. f34 does not choose importance methods.
- The kept vector methods are deeplift, lightgbm_gain and treeshap (full tier) and lightgbm_gain (fast tier). The code comment says "USER DECISION 2026-09-06"; no sentence of hers was found for the comment's decision.

## Open settings for these experiments

Each setting lists candidate values with a number and unit, or "not measured". None is chosen.

### Number of importance methods kept per kind of input

- 1, her "best case scenario".
- 2 to 4, her "ideally".
- 3 for per-series and 3 for per-time-step, her "hoping".

### Datasets, endpoints and views

She wrote that she will choose the datasets, endpoints and views, "likely based on the results of the default model search".
- f41 per-series LSST and Crop: queued 2026-12-09, 40 jobs (`tests/experiments/framework/F41_SERVER_RUN.md`). Results not read in this documentation.
- f41 per-series RoBo6, Speck 5 and Speck 7: 39 jobs agreed 2026-12-09 (F41_SERVER_RUN.md). Whether submitted: not checked.
- f41 per-time-step FI-2010, LOBench, Qlib, MASTER last-day, bonds and option panel: 46 jobs agreed 2026-12-09 (F41_SERVER_RUN.md). Whether submitted: not checked.

### Fast-tier and full-tier settings used by the importance search

- The vector fast tier as it stands in code: models rf, lightgbm, dnn; internal evaluators rf, match, dnn, lightgbm; importance lightgbm_gain; allocations performance_weighted, power_2, rank_exp_d0.3; representation counts 3 and None. FRAMEWORK_FINALIZATION.md §7.2 gives 162 configurations at three budgets (not re-derived).
- Per-series and per-time-step fast tier: "TBD after testing" in her 00 file.

### Importance timeout

The candidates are in `04_gaps_and_open_settings.md` under "Importance timeout length".

### Feature scaling, window length N, lagged targets, tsfresh feature set

The candidates are in `04_gaps_and_open_settings.md`.
Each of the four settings changes the transformations into vectors, so each changes what the transformation experiment measures.

### Her two tree-based importance variants of 2026-12-02

- lightgbm_gain and treeshap with each time step as a sample carrying its sample's label: not measured.
- lightgbm_gain and treeshap on the input reframed into tabular form: not measured.
The 00 lists do not carry the two variants. Whether the two variants belong in the experiment: she has not said.
