# 03. What the code does today

Read on 2026-12-16, branch `similarity-metrics-study`, by four sessions reading the files in full.
Facts only. No line numbers, on her standing instruction. Nothing here is a decision.

---

# 1. The experiments ledger

## 1.1 The steps, in order

`plan.STEPS`: `reps`, `search_pruned`, `search_fast`, `search_full`, `search_reps_excluded`,
`paper2`, `pretraining`, `paper3`, `paper3_noise_rest`.

39 dataset rows (`PAPER2_DATASETS`). 30 of them carry Paper 3 work (`PAPER3_DATASETS`), 9 are
Paper 2 only.

Paper 3's 30: molecular 14 — qm9, qm9_mu, qm9_alpha, herg_ki, herg_ic50, caco2, logd, adme_rlm,
adme_hlm, adme_mdr1, herg, chembl_qsar_d2, chembl_qsar_fxa, chembl_qsar_mpro. Antibody 16 —
flab_expression_koenig, flab_binding_koenig, flab_expression_adams, flab_binding_adams,
ddg_combined, abagym_EGFR, abagym_Ang2, ginkgo_titer, ginkgo_acsins, ginkgo_colloidal, ginkgo_hic,
cdr_flexibility_h3, cdr_flexibility_l3, abcov_kd, tz_her2_binary, tz_her2_multiclass. Six of the 30
are classification; 24 are regression.

## 1.2 What the `paper3` step runs, per dataset

| category | per dataset | names | datasets |
|---|---|---|---|
| similarity | 5 | s01, s02, s05, s08, s10 | all 30 |
| noise | 26 regression, 31 classification | n43 to n47 across the conditions, plus one conditionless n46 | all 30 |
| cliffs | 4 | cliff_sets, definition_agreement, error_by_cliff_status, cliff_aware_cleanup | the 14 molecular datasets |

Totals in that step: 1,016 — similarity 150, noise 810, cliffs 56. Per dataset: molecular
regression 35, herg 40, antibody regression 31, antibody classification 36.

`paper3_noise_rest` holds the same noise keys again for folds 1 to 4: 26 per regression dataset, 31
per classification dataset, 810 in total, written to `noise_rest/` rather than `noise/`.

The `pretraining` step is 4 objectives by 5 folds on 11 datasets, 220 in total.

## 1.3 Which environment variables each kind of work gets

Everything starts from `orchestrate.runner.common_env`, which sets `KIRBY_LEDGER_MANAGED=1`,
`KIRBY_SKIP_INSTALLS=1`, `KIRBY_NO_PULL=1`, `KIRBY_NO_COLD_SEARCH=1`, `KIRBY_LGBM_THREADS=1`,
`KIRBY_START_DELAY=0`, `PYTHONUNBUFFERED=1`, `PYTHONWARNINGS=ignore`, and **deletes** any inherited
`KIRBY_NOISE_PROMOTE` and `KIRBY_NOISE_ONLY_FOLDS`. The papers worker then deletes `KIRBY_RUN` and
sets `KIRBY_PAPERS_RUN`.

`ledger.settings_env` then adds `KIRBY_CACHE_DIR` and `KIRBY_SEARCH_AUG` to everything, and
`KIRBY_SEARCH_SPACE`, `KIRBY_SEARCH_PRUNING`, `KIRBY_SEARCH_REPS_EXCLUDE` where the step has a
search.

| work | search | extra variables |
|---|---|---|
| `reps` | none | cache dir and augmentation only |
| `search_pruned` | pruned | SPACE=full, PRUNING=calibrated |
| `search_fast` | fast | SPACE=fast, PRUNING=none |
| `search_full` | full | SPACE=full, PRUNING=none |
| `search_reps_excluded` | reps_excluded | SPACE=full, PRUNING=none, REPS_EXCLUDE=mordred,graph_kernel,dimenetpp |
| `paper2` | `experiments_search`; raises if it is unset | none noise-related |
| `pretraining` | forced to reps_excluded whatever `experiments_search` says | REPS_EXCLUDE |
| `paper3` similarity and cliffs | `experiments_search` | none noise-related |
| `paper3` n43 to n47 | `experiments_search` | KIRBY_NOISE_PROMOTE=<experiment>, KIRBY_NOISE_ONLY_FOLDS=0 |
| `paper3_noise_rest` | `experiments_search` | KIRBY_NOISE_PROMOTE=<experiment>, KIRBY_NOISE_ONLY_FOLDS=1,2,3,4 |

`KIRBY_NOISE_PROMOTE` makes `promoted_run()` true, so the one-fold screen stops forcing fold 0, the
decided levels replace the screen's two, and the screen-dropped conditions stay.
`KIRBY_NOISE_ONLY_FOLDS` runs only the named folds of the same split and copies them into the
result's fingerprint; it wins over promotion.

The ledger never sets `KIRBY_N44_SECOND_RUN`, `KIRBY_NOISE_N_FOLDS` or `KIRBY_SEARCH_BUDGETS`. If a
job exports `KIRBY_N44_SECOND_RUN`, every n44 piece of work that job runs becomes a variant cleanups
run.

## 1.4 The fold-0 ordering

Three files. `plan.py` sets `NOISE_FIRST_FOLDS = (0,)`, `NOISE_REST_STEP = 'paper3_noise_rest'`,
`noise_rest_folds(5) = (1,2,3,4)`, `BACK_OF_QUEUE = (paper3_noise_rest, search_reps_excluded,
pretraining)`, and `CATEGORY_DIR['noise_rest'] = 'noise_rest'` so folds 1 to 4 never overwrite fold
0's files. `worker.py` sets the fold variable and the output folder per step. `ledger.py` holds any
back-of-queue step while `front_of_queue_left()` is true, which walks every row and returns true as
soon as one piece of work in front could start now. Because `runnable_units` also calls the hold,
a back-of-queue piece of work cannot be forced with `--unit`.

There is no gate and no priority involved: it is a queue order, released automatically when nothing
in front can start. Two tests cover it.

The experiments ledger has no equivalent of the thesis ledger's `default_priority`, which is what
her 2026-12-16 instruction asks for.

## 1.5 Commands, in the order a person runs them

1. `bash tests/slurm_scripts/where_to_submit.sh --fits 8 64G` — read-only, her standing rule before
   any submit.
2. `ledger.py init --run <path>` — writes `RUN_SETTINGS.json` if absent, `ledger.json`, `PAPERS.md`,
   the folders, the four search caches, and overwrites `tests/results/CURRENT_PAPERS` unless
   `--no-pointer`.
3. The open-a-step heredocs in `RUN_BOTH_LEDGERS.md`, each of which rewrites `RUN_SETTINGS.json`
   wholesale. No ledger command edits the gate.
4. `ledger.py extend --datasets NAME` or `extend --all` — adds rows, steps and pieces of work,
   changes no finished one, and adds only absent keys to `RUN_SETTINGS.json`.
5. `queue_ledgers.py check`, then `estimate`, then `submit 20` or `submit 60 --long`. The submit
   shape is 8 CPUs, 64G, `--job-name=kl`, split between arc and htc, `--exclude=htc-g011` on htc,
   never `--account`.
6. `worker.py`, `ledger.py progress | status | show | settings | reset | release-claim | sync |
   set-priority`.

Rewrite a settings file: `init`, `extend`, the open-a-step heredocs, and `replan`. **`replan`
rewrites `RUN_SETTINGS.json` from the defaults, closes every step past reps and clears
`experiments_search`.** Both the runbook and the handoff say not to use it; `extend --all` is the
command.

On the server as of 2026-12-15: `experiments_search` is null, which holds every paper2, paper3 and
paper3_noise_rest piece of work, and `open.paper2` and `open.paper3` are both false.

## 1.6 The ledger against the outline's run list

The outline names nine. Five have ledger entries: s01, s02, s05, s08, s10. Thirteen names
disagree, in three groups.

Named by the outline, no entry (4): `opig_activity_cliff_qsar`, `s09`,
`opig_moleculeace_cliff_check`, the hybrid comparison across the metrics. The first, third and
fourth read several datasets to make one comparison and the ledger's entry is one dataset; `s09`
runs on one dataset and has simply never run.

Planned by the ledger, not named in the run list — noise (5): n43 to n47, which is 810 plus 810
pieces of work, the large majority of Paper 3. They come from `PAPER_3_NOISE_EXPERIMENTS.md`, and
the outline's inventory carries a TODO saying the noise list is still to be written there.

Planned by the ledger, not named in the run list — cliffs (4): `cliff_sets`,
`definition_agreement`, `error_by_cliff_status`, `cliff_aware_cleanup`, 56 pieces of work on the 14
molecular datasets. The outline refers to "the two cliff experiments" and names none of the four.

Inside the agreeing five, the ledger's command cannot express the outline's conditions: the worker
builds the same `run_dataset.py <category> <ds> --experiments <exp>` line for all of them, with no
flag carrying "the single representation chosen by the correlation being reported", "both
readings", "both sides swept over the same budgets" or "the Gaussian process not reported".

The dataset lists now agree, at 30, after the uncommitted `plan.py` edit. The handoff's section on
that disagreement is stale relative to the working tree.

## 1.7 Uncommitted, in the ledger files

Clean: `ledger.py`, `worker.py`, `pretraining.py`, both meta-learner files, `queue_ledgers.py`.

`plan.py`, four changes: the two Adams scans move into `PAPER3_DATASETS` (30, not 28);
`PAPER3_EXPERIMENTS['noise']` becomes the explicit five and `PAPER3_FULL_GRID_NOISE` aliases it;
`hetero_seen` is removed from `PAPER3_KIND_ORDER`; `dataset_info` imports `dataset_policy` before
asking, because without it a fresh process recorded all 14 antibody datasets as molecular, which
made the cliff assignment depend on call order.

`tests/test_papers_ledger.py`: the n20 assertions are gone, `__hetero_seen` is asserted absent
rather than present, and the Paper 3 noise check is now that every one of them is one of the five.

Both runbook files describe the **earlier** pretraining design and contradict the committed code:
they name `pretraining_f0` to `pretraining_f4` and a hold on `pretraining.objective`, while the code
plans 20 pieces of work named `<objective>__f<fold>`, holds only on `molecule_list`, has no
`objective` key, and has a test asserting `pretraining_f0` is not one of them. The heredoc writes a
key nothing reads. `pretraining.model` is likewise unread, because the worker never passes
`--model-name`.

---

# 2. The five noise experiments

## 2.1 The shared axes, all in `noise_helpers.py`

`DECIDED_REGRESSION_CONDITIONS` = gaussian, outlier_p05, grouped_shifted, censoring,
shift_only_p10, sparse_dprime_up_p10.
`DECIDED_LEVELS` = full_knn 0, 0.5, 1.0, 1.5; fast_knn 0, 1.0.
`DECIDED_CENSORING_LEVELS` = full_knn 0, 0.10, 0.25, 0.40; fast_knn 0, 0.25.
`SCREEN_LEVELS` = 0, 1.0. `SCREEN_DROPPED_CONDITIONS` = sparse_dprime_up_p10.
`PAPER3_CUT_CONDITIONS` = dense_oofmse, hetero_hidden, sparse_dprime_up_p10, **hetero_seen**
(the fourth uncommitted, added 2026-12-16).
`CONFIGURATION_SPACES` = base_1, base_2, hybrid, hybrid__general2.
`CLEAN_BASE_DATASETS` = qm9, qm9_mu, qm9_alpha. `REP_LIST_FROM` = herg_ic50 from herg_ki.
Draws: 3 per non-zero level, 1 under censoring, level 0 once. Folds: all five unless the screen
restricts to fold 0.

The shared neighbour axes, in `similarity_space.py`: neighbour counts 5, 10, 20; schemes rank and
inverse_square; feature distances manhattan, cosine, minkowski_p0.5; `WEIGHTINGS = ('none',)`;
augmentation swept at `uncapped` only; `HYBRID_SPACES` = hybrid, hybrid__general2,
hybrid_similarity, hybrid__distance1; the full-knn cutoff is 5,000 molecules and eleven datasets are
hand-listed as fast_knn.

## 2.2 What one stored result is, per experiment

- **n43, noise-aware training.** D is the plain model on the training fold's labels as that pass
  holds them; D' is one noise-aware training method on the same labels, features and molecules;
  both scored on the same held-out fold against untouched labels, beside the plain model on the
  clean training labels. `method` is `<source>/<name>`, source being lnl, n33 or n40.
  `LNL_METHODS` is the nine. Feature spaces: base_1, hybrid, hybrid__general2, weighted_hybrid.
- **n44, detect and clean.** The configuration's own model fitted on D (the training fold with
  injected labels) and on D' (D after one detector's scores went through one cleanup). `method` is
  `<detector>/<cleanup>`; `method_setting` carries the detector's space, the cleanup's own setting
  and the kept neighbour setting. 28 cleanups, each declaring what it reads and which settings list
  supplies its values. `MODEL_INPUTS` = base_1, hybrid, hybrid__general2.
- **n45, detector grading.** Parts (a), (d) and the realised precisions go in one checkpoint line
  and the summary; parts (b) and (c) go in a `real_noise` file with scores in an npz; part (e)
  writes rows whose `method` is `oracle@precision=<p>/<operation>`.
- **n46, structure-specific fixes.** Rows through `n07.dprime_rows`, with `method` as
  `<family>/<fix>`. Three structure passes: sources, repeat measurements, real censoring. Where the
  structure a fix reads does not exist it writes "not applicable" with a reason. On herg_ic50 every
  pass runs on the molecule-mean data and files its per-fold searches under their own suffix.
- **n47, measurements.** Two files per dataset: the labels as delivered, and one per condition.
  Several parts also write rows. Its configuration spaces are the shared list minus base_2.

## 2.3 Where a single value stands in for a swept list

`ROUNDS = (3,)` in n44. `CONFORMAL_FLAG_SETTINGS = ()` in n44, so that arm runs at no setting at
all. `MODEL_ERROR_CONDITIONS = ()` in n43 and n44 while both still carry the `hetero_seen` branch.
A literal strength triple in n44 as a fallback. Literal neighbour axes as signature defaults in
n43's `run_unit`, which its own caller overrides. One seed in n47 beside a three-draw list.
`WEIGHTINGS = ('none',)` and the single swept augmentation strategy in `similarity_space.py`. Three
hard-coded dataset names and their censoring side in n46, and three hard-coded model pairs. Two
hand-listed name tuples in n45 where the rest of the axis comes from elsewhere. In `cliff_rules.py`,
every similarity and gap cutoff is a fixed number: 0.55, 0.90, 0.85, 2.0, a 1-to-2 band, twice the
median absolute deviation, 15 per cent, 0.54, two percentiles, k=10, and about forty pre-bound
criteria; only the top-pair percentiles and the edit-distance sweep are lists, and the file itself
says the edit sweep "is the only similarity axis anywhere in the suite that was already swept over
more than one point".

## 2.4 Fourteen disagreements inside the noise code

1. `hetero_seen` is on the cut list and `MODEL_ERROR_CONDITIONS` is empty, while n43 and n44 still
   carry it in their docstrings and both still have a live branch for it.
2. The n44 smoke expects five default conditions and four cut ones; `DECIDED_REGRESSION_CONDITIONS`
   still carries `sparse_dprime_up_p10` as a sixth entry.
3. `GROUPED_STRATEGIES` in `noise_spec.py` now means three strategies where it used to mean two; the
   old meaning is `GROUPED_REGRESSION_STRATEGIES`.
4. `grouped_flip` is built end to end and is in no run list. The file says so itself.
5. `hybrid__general2` counts as a base input in n45 and as a hybrid in n44.
6. n46's docstring says its model inputs are base_1 and hybrid; its own constant says three.
7. n44's result layout is named "three_chains" while the file enumerates four model and detector
   pairings, the fourth added 2026-12-01 with the second hybrid.
8. The conformal flag arm is cut in n44 and still graded in n45.
9. `sparse_dprime_up_p10` is on the decided list, the cut list and the screen-dropped list at once,
   and n44 and n45 reach their conditions by different routes, so the two files see different sets
   from the same constants.
10. `base_2` is in the shared space list and removed by every one of the five.
11. `weighted_hybrid` is a space in n43 and absent from the other four.
12. `hybrid__distance1` and `hybrid_similarity` are hybrid spaces that no experiment names as a
    model input.
13. Two different cliff rules inside n47 both write a field named `n_cliff_compounds` into the same
    file. `cliff_rules.py` also registers one pair of criteria under two names, and carries two
    different quantities both equal to 2.0.
14. The rule named for a 15 per cent share does not reach it: on QM9 it reaches 19 of 7,982
    training molecules, and the file says every caller must report the achieved share and never the
    target.

## 2.5 Uncommitted, in the noise files

`src/kirby/noise_spec.py`, 205 lines: the whole `grouped_flip` classification condition, the
renamed grouped tuples, a check that raises when the installed injector lacks the selection state a
grouped strategy needs, a flip-rate ceiling, and the grouping plumbed through to the held-out side.

`noise_helpers.py`, 70 lines, four changes: a guard that skips the missing-value check for a lazy or
three-dimensional view, saying the rule is the source's own; the augmentation width printed from the
last axis rather than the second; `hetero_seen` added to the cut list with her 2026-12-16 sentence;
and the outer folds passing the kind of input and the label horizon through, with a note that the
fold function has 59 callers passing positionally.

n43 and n44: `MODEL_ERROR_CONDITIONS` becomes empty, with her sentence "so then don't run it".
`_smoke_n44.py`: five default conditions, four cut ones.

Not modified: n45, n46, n47, `similarity_space.py`, `cliff_rules.py`, `noise_timing.py`. Two
untracked smoke scripts for `grouped_flip` sit beside them.

## 2.6 The open comments in that code, in its own words

- Which labels the per-fold searches see: they see the clean training labels, as the whole-dataset
  precompute did. Marked open.
- The oracle head start was measured where corruption is mildest and left open where it is worst.
- MentorNet DD and Meta-Weight-Net take their trusted molecules from the method's own carve.
  Marked open.
- `weighted_hybrid` is marked still open in n43, and whether `hybrid__general2` stays is marked
  open in n47. Both are now closed by her: `weighted_hybrid` stays, the second hybrid is in.
- In `cliff_rules.py`: which rule an experiment uses is hers; one cutoff is the Geometry preprint's
  and swept; two combined roughness numbers return `verified: False` and the file says to read the
  paper first; one roughness implementation is this file's reading and the published package is not
  installed; which share is called RMODI is recorded as unsettled because two sources define it
  oppositely; one threshold is second-hand with no paper read; one gap rule is attributed to a
  group and marked unverified; whether mmpdb can run in this environment is not checked.

---

# 3. The similarity experiments

## 3.1 Shared setup

Outer folds from `sim_outer_folds` with seed 42. Every neighbour axis from `knn_axes`: distances
manhattan, cosine, minkowski_p0.5 (manhattan and cosine above 5,000 molecules), counts 5, 10, 20,
schemes rank and inverse_square. Scaling fitted on the fold's training rows, 0/1 features
untouched, held-out values clipped to the training range. None of the six reads
`KIRBY_DISTANCE_METRIC`.

## 3.2 Per experiment: what it computes, and whether the outline's change is in

**s01** — per fold, per representation, per distance, on the held-out molecules: the correlation
between a sampled pair's distance and its activity difference, with the spread over 200 shuffles;
the violation rate at every neighbour setting; and the structure-activity landscape index. No model
fitted.
- The correlation with its fold spread: **present**. s01 prints a ranked table but writes no "best"
  field.
- Leaving out the violation rate and the landscape index: **absent**. Both are still computed,
  printed and stored, and nothing marks them as not for the paper.
- The hERG Ki gap the outline records: s01 **cannot** produce the higher number. Its own docstring
  says weighting is not its question and no path weights features. Importance-weighted correlation
  on a single representation exists only in s02 and s08, both at `lightgbm_gain`.

**s02** — the same correlation on selected spaces, per fold, each scored unweighted and weighted,
repeated at every budget of the general and the distance searches from the same memoised searches.
- Choosing the single representation by this same correlation: **absent**. Each model's hybrid is
  paired with rank 1 of the per-fold general prediction search, and the distance and similarity
  hybrids with rank 1 of the per-fold distance search, which is a nearest-neighbour score. The
  correlation is only measured afterwards. In the budget sweep the pairing is frozen to the main
  selection's rank 1.
- Weighted compared only with weighted: **present**.
- The feature-count and search asymmetry: stored as data, not written as prose.

**s05** — prediction of each held-out molecule's label from its nearest training molecules, in the
dataset's own metric, over every neighbour setting, unweighted and importance-weighted. Six hybrid
arms, two single-representation arms. No budget axis, decided 2026-10-06.
- Both readings: **present** — the pre-registered cell is distance manhattan, 5 neighbours, rank,
  unweighted, and the per-fold re-pick is stored beside it, with a third, explicitly optimistic
  reading.
- The option imbalance fixed: **absent**. The per-fold re-pick still chooses from the other folds'
  held-out scores. The imbalance is larger than the outline says: the hybrid pool is every hybrid
  cell in both conditions and the baseline pool is single-representation cells in the unweighted
  condition only, which at 18 settings is 216 against 36, not 6 against 2.
- The option counts: **present** as data.

**s08** — both sides of the best number of features, per fold, plus the neighbour block on every
hybrid built.
- Both sides over the same budgets: **absent**, and deliberately. Its docstring records "DECIDED
  2026-10-06 (Adelaide delegated): budgets unchanged", and `--budgets` is accepted and ignored with
  a printed line. What it does instead is record the mismatch: the two budget grids and their
  intersection, and the comparison left unset unless each side scored at least three distinct
  budgets.
- Ties as ties: **absent** as a label. A tie breaks silently toward the smaller budget; the means
  are stored, so a tie is recoverable but never named.

**s09** — fits nothing; assembles the per-fold hybrid-minus-representation rows from s02, s04, s05,
s06 and s08, each in its own quantity, labelling how each row was selected, and checking the inputs
agree on fold counts, axes, metric, models and per-fold selection.
- s04 and s06 optional: no change was needed to the control flow — an absent input is skipped and
  the refusal fires only when no dataset produced any metric field. What still treats them as
  expected: the dependency line in the docstring, their four metric fields in the two metric lists,
  which make the missing-metric report name them, and a printed "Missing s04" line.
- The s02 pairing: **absent**, as a consequence of s02. s09 reads the pairing out of s02's stored
  file and re-pairs nothing.
- Its folder holds one file, written 2026-09-05 and renamed 2026-09-11 to say it asserts Manhattan
  inputs and is unstamped. No current result. The outline's "no folder exists" is out of date by
  that much.

**s10** — four distance-reading tasks per arm per budget, each fitted on the scaled features and on
the same features multiplied by the importance weights: nearest-neighbour prediction, a Gaussian
process, a support vector regressor, and the two models given four neighbour features.
- The Gaussian process not reported: **absent as a code change**. Every fit still runs and is
  stored. What the code does instead is make the count reportable: per cell, how many folds had
  both arms fitted, how many had either arm at a length-scale bound or predicting one number, and a
  delta over all folds beside a delta over only the clean folds.
- The exponent and the rescaling written down: **present**. Both are named open in the code and
  stamped into the result: the exponent through `KIRBY_IMPORTANCE_EXPONENT` (0.5 unset), the
  convention through `KIRBY_S10_WEIGHT_CONVENTION` ('mean1' default).
- The outline's "q-RASAR needs a citation; refs.bib has none" is out of date: `refs.bib` now carries
  a q-RASAR entry.

## 3.3 `simeval.py`

Nine metrics, in its own order: the nearest-neighbour correlation and its negative RMSE from the
same predictions; MODI; Patterson; cliff AUROC; the negative violation rate; BEDROC at alpha 20
over the top quarter; the detection AUROC; and the recovery correlation. Three further fields are
returned and are not in that list: the agreement with ECFP4 Tanimoto, whether recovery was defined,
and the cliff count. The agreement field's own docstring says it is a diagnostic and never enters
the ranking.

`EVAL_IS_ACTIVITY_GROUNDED` marks eight of the nine true and one false — cliff AUROC, because its
target reads ECFP4 Tanimoto. Her decision of 2026-12-03 is a four-ranking, three-diagnostic split,
which also moves the two noise metrics and the ECFP4 agreement into the diagnostic half. The file
does not carry her split.

The fixed detector and cleanup pair built into it, both at 5 neighbours: the detector is each
molecule's noisy label against the median label of its 5 nearest neighbours in that space; the
correction is the inverse-distance-weighted mean of the same 5 neighbours' noisy labels,
leave-one-out, with the implied correction correlated against the injected error on the corrupted
molecules.

Also fixed inside it: the cliff definition (ECFP4 Tanimoto at or above 0.55 and a label difference
above twice the median absolute deviation), the default injection, and a sweep grid of three noise
sizes, three rates and three seeds that the hybrid comparison does not call.

Its coefficient tables: binary — tanimoto, dice, cosine, tversky, euclidean (soergel left out
because it equals Tanimoto distance exactly on 0/1 features); count — tanimoto, dice, cosine,
soergel, euclidean; anything else — cosine, euclidean.

## 3.4 `hybrid_metric_scores.py`

Twelve candidates per fold with two decided models: four general hybrids, two shared ones (the
distance search's and the similarity objective's), and six from the restricted searches, which are
two input kinds by (one per model under the predictive objective, plus one under the similarity
objective). Its docstring says the number is not fixed at eight. **No single representation is
among them**; ECFP4 appears only as the cliff target and the agreement reference.

Passed in: the datasets, the fold count (required, no default, "not decided"), the repetition count
(required, no default), the output folder, optionally which folds, the noise conditions (default
outliers and gaussian) and one noise level (default 1.0, a fraction of the clean training label
spread).

Hard-coded: the metric list, taken from simeval rather than retyped; the seven condition names and
their strategies; **which coefficients run, read from the assembled matrix's feature kind, so the
caller cannot choose**; the ECFP reference search order; every threshold inside simeval; the
injection seed and its units; the corrupted-mask rule; one noise level per invocation; the output
file names; and the resume key.

What stops it, in the order it would bite:
- A dataset with no ECFP4, ECFP or Morgan representation raises outside the try that records a
  refusal, so the whole run stops. Her four datasets all carry ecfp4; adme_hlm and the antibody
  sets do not.
- A dataset with no scaffold groups raises the same way.
- A dataset with no 0/1 representation loses the six restricted candidates silently, and the
  paper's twelve rows become six.
- The grouped conditions are given the fold and scaffold grouping, where `noise_spec` says they
  need the grouping built from the molecules themselves, "NOT the fold-geometry grouping, which
  merges every acyclic molecule into one group and would let a single draw move all of them at
  once". The check is only for a missing grouping, so numbers come out rather than an error. Her
  default conditions do not reach it.
- Under gaussian every training label is damaged, so the detection AUROC has no negative class and
  is undefined. The row records that.

## 3.5 The bug that costs three experiments their similarity hybrid

`fold_similarity_selection` passes `require_full` twice, through `top_hybrids_across_models` into
`top_hybrids`, and raises `TypeError`. The shared selection therefore returns no similarity hybrid
on every fold. s02 works around it in its own file by re-reading the top similarity hybrid from the
same memoised search. s05, s08 and s10 call the same helper and have no workaround, so on all three
that arm is recorded as missing on every fold with that error as its reason.

## 3.6 `distance_config`

The file is `src/kirby/similarity/distance_config.py`; there is no copy under the similarity
experiments. `DISTANCE_METRICS` = manhattan, euclidean, cosine, minkowski_p0.5, tanimoto_minmax,
dice_minmax. The two overlap forms were added 2026-11-02; the default is manhattan; the environment
variable is `KIRBY_DISTANCE_METRIC`. The scipy and scikit-learn lookups cover only the four
non-overlap names and raise on the two overlap names rather than quietly computing something else.
The module's prose still discusses four names beside the six-name tuple.

The neighbour axes the similarity experiments actually sweep are manhattan, cosine and
minkowski_p0.5 only. `tanimoto_minmax` and `dice_minmax` are never swept by any of the six, and
simeval's coefficient names are a separate, non-overlapping set. s01 raises on any distance outside
manhattan, minkowski_p0.5 and cosine, so adding either overlap form to a neighbour group would break
s01 on the first fold.

---

# 4. The cliffs folder

30 tracked files, all committed and clean. No README and no document of any kind in the folder.
Eight library modules, four pieces of ledger work, nine standalone scripts, eight smoke tests.

## 4.1 The four pieces of ledger work

Order and dependencies in `cliffs_helpers.SINGLE_DATASET_EXPERIMENTS`: cliff_sets,
definition_agreement, error_by_cliff_status, cliff_aware_cleanup.

- **cliff_sets** is the producer. One row is one definition on one fold: coefficient, representation,
  cutoff or share, gap rule, with the similar-pair count, the cliff-pair count, the cliff-molecule
  count and share, the gap in label units, the grouping, the scope, and the gap over that dataset's
  own repeat spread. It writes the dataset's JSON, the bit-packed per-molecule flags, the cliff
  pairs, and a timing log. It refuses above 12,000 molecules; none of the 14 Paper 3 molecular
  datasets is over that.
- **definition_agreement** scores every definition against a cliff set it did not produce. One row
  is one definition against one comparison set on one fold, with the overlap counts, the recall of
  their cliffs, the Matthews correlation and the Jaccard. It reads cliff_sets' flags and refuses by
  name if they are absent.
- **error_by_cliff_status** gives held-out prediction error on cliff molecules against non-cliff
  molecules. One row is one definition, model, feature space, fold and held-out rule, with the three
  scores and the three molecule counts. It recomputes the definitions itself rather than reading
  cliff_sets' flags. It needs at least 10 molecules to score a side.
- **cliff_aware_cleanup** is D, D' and D''. One row is one cliff definition, one detector, one
  label-handling method and its setting, one neighbour setting, one model, one feature space and one
  fold, with the four scores, the four gains, how many cliff molecules the cleanup would have
  touched, and two cross-checks. No clean reference and no injected noise. It has no ceiling on how
  many fits it will do: one was removed on 2026-11-06 because refusing above a guessed number is
  pruning the search space on an estimate.

## 4.2 What has ever produced a real output on this machine

- cliff_sets: hERG Ki only, written 2026-12-16 by this session's own run — fold 0 of five, scope
  per fold, 7,980 rows, 0 that did not run, 2,567.6 s, six hybrids built (`hybrid_bits__svm`,
  `__dnn`, `__similarity` and the three count forms). Caco-2 has a timing log and no result file
  yet.
- moleculeace_agreement: all 30 targets, 6,629.9 s, 7,344 pooled definitions, **hybrids refused on
  every target**; plus three smaller runs.
- moleculeace_cliff_model: one target, 35 rows, 151.2 s, stamped by the file itself as a crash check
  and not a result.
- cliff_classifier_sweep: four one-target crash checks.
- definition_agreement, error_by_cliff_status, cliff_aware_cleanup: made-up-dataset smoke output
  only. cliff_aware_cleanup also has a stale skip marker from 4 November saying it was waiting for
  its settings.
- hybrid_metric_scores: **nothing**. No `scores.jsonl` exists anywhere on this machine. The one
  local attempt printed "fold 0 of 5: 1129 training molecules" and ended on a leaked-semaphore
  warning with no rows and no refusal file.
- whole_dataset_definition_counts: never produced output, which its own docstring says.

## 4.3 The settings file

23 settings, none unset, so no piece of work refuses for a missing setting any more. Current
values: coefficients her five; representations `"all"`; similarity cutoffs `"all"` (14 values 0.30
to 0.95); pair shares `"all"` (7 values 0.1 to 10 per cent); cutoff scope `"all"` and **read by
nothing**; MoleculeACE cutoffs `"all"` (6); hybrid overlap cutoffs `"all"` (the same 14); target
cliff shares 25, 35 and 45; train a cliff model on MoleculeACE true; the detector
`neighbor_residual`; the three label-handling methods; outlier shares `"all"`; definition scope per
fold; held-out cliff rule same as training; hybrid feature kinds `"all"`; both model-input settings
base_1, hybrid, hybrid__general2; the six pair axes `"all"`; and `pair_training_scope` `"all"`,
**read once and then never used**, so the pooled half of her classifier sweep has never run.

## 4.4 How many definitions a coefficient makes

`COEFFICIENT_ROUTES` has 13 entries. Eight plain distances route unbounded and get shares of pairs
only. Cosine, dice, tanimoto, tversky and soergel route bounded and get the fixed cutoffs as well as
the shares. Per representation, under the stored settings: a plain distance 28 definitions, a
bounded coefficient 84, and tanimoto 168 on a hybrid because the MoleculeACE-shape route adds the
same cutoffs and shares again. Tversky runs on 0/1 features only and soergel on count features only,
so neither can ever reach the other hybrid. A coefficient asked for on a kind it does not cover is
skipped silently, not reported.

`SIMILARITY_CRITERIA` has 44 named entries: 8 absolute fingerprint thresholds, 4 distribution-relative
fingerprint forms, 6 on the glued representations, 7 on the 0/1 hybrid, 5 on the count hybrid, 3
learned embeddings, 2 pair-and-structure forms, and 9 sequence edit distances. The count hybrid has
one fewer share form than the 0/1 one, because the count Dice share has no entry. None of the 44 is
itself swept; the cliffs work reaches cutoffs through the coefficient route instead, and the only
four used by name are the reference definitions hu2015, n01, calibrated and moleculeace.

## 4.5 What blocks a cliffs script

All 20 non-smoke modules import cleanly.

1. No published model's cliff flag exists on this machine. The folder the three are read from does
   not exist and no file for any of them is on the drive. Each is recorded as absent with its reason
   and no row is written against it.
2. definition_agreement refuses by name on every dataset but hERG Ki, because cliff_sets has written
   flags for hERG Ki only.
3. **No hybrid can build on a MoleculeACE target.** `decided_grid.json` has no `moleculeace_*` row,
   so the per-fold search raises that the target's two models and cuts are undecided. It is caught,
   so the run finishes with the hybrids refused on all 30 targets.
4. A per-fold run on their targets raises that it needs the representations and the scaffold groups
   and says to run `build_moleculeace.py`.
5. hybrid_metric_scores has four required arguments with no default, and two uncaught raises: no
   ECFP-style representation, and no scaffold groups.
6. Three table and progress scripts default to server paths that do not exist here; one of them
   raises a missing-file error rather than reporting it.
7. `pair_training_scope` never reaches the work.
8. cliff_sets and the whole-dataset census refuse above 12,000 molecules.
9. error_by_cliff_status and cliff_aware_cleanup record a failure, not a crash, when a dataset has no
   decided-grid row.
10. Two smoke tests need the Seagate drive mounted.
11. Not a blocker: cliff_aware_cleanup still branches on the cut conformal detector, and the branch
    is unreachable because that detector is no longer in the known list.

## 4.6 The open comments in that code, in its own words

- M and L: "Both are the best of the noise experiments' own results, so there is no list of values
  that covers the question and no value is written in the code." The three pairs in the settings file
  carry her sentence that they are for testing only.
- The cutoff on one hybrid overlap: closed by her "as a form of test, not as a number", both lists
  stay at "all", and "neither list is narrowed without her".
- What the two units fit: "the noise suite cut base_2 and she has not said what this unit fits."
- The held-out cliff rule is her own open item in `THESIS_OUTLINE.md`; both rules are runnable and
  every row says which it used.
- The whole-dataset census: whether it is kept now that cliff_sets builds the hybrid per fold is
  hers, and it has never produced output.
- mmpdb: not installed on the laptop or the server, checked 2026-11-28, and the literature's limit
  on how much of a molecule may change is a parameter of its generation step, so it cannot be
  recovered from a shipped pair list.
- The pair work records three things no source read settles: how to compare two unordered pairs of
  substituents, the regularisation grid, and which training scope the published work uses.
- cliff_sets on the counts: "Her outline says of the per-molecule cliff counts scattered through the
  old experiments: 'I want to get rid of these numbers'. They are here because a cutoff cannot be
  chosen without them ... and they are not a result."

# 5. Files named in older documents that no longer exist

Checked 2026-12-16: `HANDOFF_PAPER3_NOISE_IMPLEMENTATION.md`, `HANDOFF_AC_STUDY.md`,
`HANDOFF_NOISE_RESTRUCTURE.md`, `HANDOFF_WHAT_WORKED.md`, `HANDOFF_NOISE_CODE_FIXES.md`,
`tests/experiments/noise/ROBUSTNESS_CHECKS.md`, `tests/slurm_scripts/runbook/WORKERS.md`. The
runbook now carries `PAPERS.md`. `HANDOFF_NOISE_RESTRUCTURE.md` is the document the ledger's own
comment named as the second source of n15, n20 and n36, and it survives only in the git history.
