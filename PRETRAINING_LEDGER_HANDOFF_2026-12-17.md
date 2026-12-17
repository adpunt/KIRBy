# Handoff: put the pretraining step into the live papers run

Written 2026-12-17. For the chat that does the ledger wiring. The server test is
being done separately and is not part of this.

## What this step is

One network pretrained per prediction task, per outer fold, per objective, then
scored on that fold's held-out molecules both as it comes off pretraining and
after further training on the task's own molecules.

11 prediction tasks x 4 objectives x 5 outer folds = 220 units.
`tests/slurm_scripts/runbook/PAPERS.md` lines 197-237 describe the step in full.

## What is already written

All of it is in the working tree. Nothing is committed; the files are on disk.

| File | State |
|---|---|
| `tests/experiments/papers/pretraining.py` | modified, the unit itself |
| `tests/experiments/papers/pretraining_inputs.py` | modified, the input and result checks |
| `tests/experiments/papers/pretraining_features.py` | untracked, builds the features on the pretraining molecules |
| `tests/experiments/papers/pretraining_targets_disk.py` | untracked, the RDKit targets |
| `tests/experiments/papers/pretraining_artifacts.py` | untracked, the stored networks and feature choice |
| `tests/experiments/papers/pretraining_scale.py` | untracked, the feature scaler |
| `tests/experiments/papers/pretraining_smited.py` | untracked, the SMI-TED batches |
| `tests/experiments/papers/plan.py` | modified, lines 111-161: the step, its units, its queue position |
| `tests/experiments/papers/ledger.py` | modified, lines 124-131, 648-649, 707-709: the settings block, the hold and the result check |

The step's wiring in `plan.py`:

- `PRETRAINING_STEP = 'pretraining'` (line 111), unit name `{objective}__f{fold}` (line 112)
- `BACK_OF_QUEUE` (line 148) holds it behind every other runnable piece of work,
  alongside the noise grid's folds 1-4 and `search_reps_excluded`
- `STEP_SEARCH` (line 162) makes it wait for `search_reps_excluded` on its own
  task and fold, whatever `experiments_search` says
- it is in `GATED_STEPS` (line 152), so it is closed until the `open` block says
  otherwise, and in `RESULT_STEPS` (line 154), so every unit's result file is
  checked

## What is verified and what is not

Verified by tests, locally, 2026-12-17. 172 pass across
`tests/test_pretrain*.py` and `tests/test_papers_ledger.py`, including:

- `tests/test_pretraining_worker_flow.py` — the whole unit for all four
  objectives, its result file, a restart, and the result checks rejecting a
  changed field. The loader, the search, the blueprint, the feature builder and
  the optimizer step are stand-ins.
- `tests/test_pretraining_train_network.py` (new) — the real training loop on 64
  synthetic molecules, all four objectives.
- `tests/test_pretraining_features_real_build.py` (new) — real SMILES through
  the real representation builder, 20 molecules, `ecfp4` and `top_torsion`.

Not verified: the unit has never run on real data. No real blueprint from a real
`search_reps_excluded` store has ever reached it, on any task or fold. That is
the server test, running separately.

## What the ledger wiring needs

### 1. `ledger.py extend --all` on the live run

The step and its 220 units are in `plan.py` but not in the existing plan file.
`PAPERS.md:31` — `extend --all` is what adds them. Nothing in the plan is
rewritten; the queue position keeps them behind everything else.

### 2. Four settings values, which are hers and are null

`plan.py:117` — `PRETRAINING_SETTINGS_UNDECIDED`. While any is null the affected
units are held, not failed (`ledger.py:648-649`):

| Setting | What it needs | Her value |
|---|---|---|
| `pretraining.molecule_lists` | a path for `chembl` and for `chembl_zinc15` | not written |
| `pretraining.losses` | one loss per objective except `hidden_features` | not written |
| `pretraining.standardize_features` | `true` or `false` | not written |
| `pretraining.further_training` | `learning_rate`, `batch_size`, `patience` | not written |

`pretraining_inputs.options` (line 52) is what checks them. `losses` accepts
`mean_squared_error` for every objective, and `binary_cross_entropy` as well for
`rdkit_functional_groups`.

### 3. The gate

`pretraining` is in `GATED_STEPS`. The `open` block of `RUN_SETTINGS.json` is
hers alone to edit. Nothing starts until she opens it.

### 4. The two molecule lists

Neither exists.

| Field | Objectives |
|---|---|
| `chembl` | `chembl_activity`, `hidden_features` |
| `chembl_zinc15` | `rdkit_descriptors`, `rdkit_functional_groups` |

Neither has a fixed length. Until 2026-12-17 the input check compared a list's
post-exclusion length against 2,084,472 and 11,000,000 -- SELFormer's and
ChemBERTa's published counts. No build here can produce those numbers, because
the exclusions are her eleven datasets and the download is a later ChEMBL, so
the check could only have passed by coincidence. It now compares the list
against the count its own builder recorded, which is what catches a truncated,
reordered or half-written file.

`scripts/build_pretraining_molecule_list.py` builds one. It needs the exclusion
list across all 11 tasks, which needs `eleven_datasets.record.json` and one
`<task>.inchikeys.txt` per task beside it (`pretraining_inputs.exclusions`, line
31). `write_molecule_list` refuses to overwrite a list that exists.

`pretraining_inputs.manifest` checks the list against the length its build file
recorded, together with the exclusion list's hash and the list's own hash. A
list of any length is accepted; one that changed after its build is not.

## Two things that will bite

**Disk.** Each active worker holds one temporary feature matrix. At a 2,000
feature budget that is 16.68 GB for the ChEMBL list and 88 GB for the combined
one, before representations, targets and checkpoints. `PAPERS.md:225-227`.

**The result cache.** Every `result_db/*.db` written before 2026-12-16 is
refused, because commit `56693826` added `input_kind` as a key column and there
is no migration. The 1,710 databases on the server were moved to
`_stale_input_kind_2026_12_16/` on 2026-12-16. They are not deleted. Every
search a pretraining unit waits for has to be run again.

## One rename, 2026-12-17

`pretraining_inputs.COUNTS` is gone. It was `{'chembl': 2_084_472,
'chembl_zinc15': 11_000_000}` and it is now `CORPORA = ('chembl',
'chembl_zinc15')`, a tuple of the two field names with no length in it. Anything
reading `inputs.COUNTS` has to read `inputs.CORPORA` instead; the two files in
the tree that did (`pretraining_files.py` and
`scripts/build_pretraining_molecule_list.py`) are updated.

`pretraining_files.py` and `pretraining_ready.py` were untracked when this was
written, so the change to `pretraining_files.py` is on disk and not in a commit.

## Update, late 2026-12-17: what the server test found

Four things the wiring needs to know. Nothing here changes the four items above.

**1. Neither step is in the live plan.** `ledger.py progress` on the server prints
columns `reps`, `search_pruned`, `search_fast`, `search_full`, `paper2`, `paper3`,
`paper3_noise_rest`. There is no `search_reps_excluded` column and no `pretraining`
column. Confirms item 1: `extend --all` has not been run.

**2. About 49 stale worker claims.** The `running` column of that same table shows
1, 2, 5 or 9 claimed units on most datasets, and `squeue` shows no job matching any
of them. Every papers job in the queue is `JobHeldUser`. Those claims block their
units until released, so releasing them comes before anything else runs.

**3. Two commits changed shared search code.**

- `6057e2f5` — `from __future__ import annotations` in
  `tests/experiments/reduced_search.py`. Its `Score` dataclass used `float | None`,
  which needs Python 3.10, and the import failed outright on 3.9.
- `925630b3` — `reduction_record.standard_search` gained an optional
  `filters=None` keyword, passed through to `reduced_search.read_search`, and
  `papers/saved_search.read_search` now names the representation pool it wants.
  One result database holds every search run on a dataset, fold and seed, because
  the representation list is not part of the namespace, so the fourth search and a
  search over a different list sit in the same file and differ on `rep_pool`.
  Before this, `read_search` refused the file as a mixed search. On the server,
  `logd__ocv5f0s42.db` holds 725 rows under nine representations and 50 under ten.
  The four other callers of `standard_search` are unchanged and still pass no
  filter. `tests/test_papers_saved_search.py::test_a_second_search_in_the_same_database_is_not_read`
  covers it and fails without the change.

**4. One fourth search is running outside the ledger.** No `search_reps_excluded`
is finished on any dataset or fold: `logd` fold 0 is the only one started, at 725
of the 1,824 configurations its two models need, and `caco2` and `herg_ki` hold the
ten-representation search only. Because the pretraining unit cannot run without a
finished one, `logd` fold 0 was submitted on its own as htc job 9699619 on
2026-12-17, with `KIRBY_SEARCH_SPACE=full`, `KIRBY_SEARCH_PRUNING=none` and
`KIRBY_SEARCH_REPS_EXCLUDE=mordred,graph_kernel,dimenetpp`. It writes into
`$KIRBY_CACHE_DIR/result_db/logd__ocv5f0s42.db`, the same namespace the ledger's own
unit reads, so after `extend --all` that unit may find its work already done. At
12.2 seconds per configuration for `dnn` and 14.8 for `svm` it is about 8 hours.

**On the molecule lists.** `pretraining_lists/smoke_api_1000.list` is 979 molecules
fetched from the public ChEMBL API for the server test alone. It is not a corpus and
must not become `molecule_lists.chembl`. Item 4 above is unchanged: both real lists
wait on the ChEMBL download. Two things were learned building it. Every molecule
file already on the server belongs to one of the eleven prediction tasks, so each
one is removed in full by the exclusion list — `herg_ic50`'s raw file lost all
12,008 of its molecules, and the older `smoke_1000.smiles.txt` all 1,000. And the
builder refuses a source file in which any row has an empty SMILES field, which the
`herg_ic50` file has two of.
