# Handoff: pretraining on a hybrid input, and the job that unblocks it

Written 2026-12-21 for whoever picks this up next. Everything below was checked
on the server or in this repository on the date given. Where something was not
checked, it says so.

Branch: `similarity-metrics-study`. The ledger wiring is a separate piece of work
described in `PRETRAINING_LEDGER_HANDOFF_2026-12-17.md`, including its own update
section at the end; read that file too.

---

## 1. How to work on this at all

**Adelaide runs every server command herself.** Never ssh or scp. You write one
command, she pastes it, she pastes back what it printed. Keep each command short
enough that her terminal cannot wrap it, because a wrapped line has already
destroyed two jobs (section 5).

Other hard rules, all hers:

- Never `du`, never `find` on the server, never open an editor or a pager.
- Never `rm` inside a block she will paste, because she re-pastes blocks.
- Never `git add -A`. Other chats have files in this working tree, some untracked.
  Add files by name.
- Patient data (TCGA, ANNITIA, NHANES) must not appear anywhere, in any form, and
  its files must not be opened.
- Before any `sbatch` or `srun`, she runs
  `bash tests/slurm_scripts/where_to_submit.sh --fits <cores> <mem>` and you read
  the output before giving the submit line.
- Interactive work is one `srun ... --pty /bin/bash` line, then plain commands
  inside it.
- **Nothing is submitted to the queue until that exact command has run on the
  server, interactively, far enough to show real work starting.** One test per
  launch path, not per job: two hundred jobs differing only in dataset or fold are
  covered by one test; a changed script file, command shape, environment,
  partition or resource request needs its own. This rule exists because it was
  broken twice and cost her a week of queue time (section 5).

**Python.** `python -V` in her shell is 3.9.12, the base conda, and the repository
does not import on it. The project interpreter is 3.11.3 in the venv at
`/data/stat-cadd/scat9264/py311-kirby`, and `setup.sh` is what activates it:

```
cd /data/stat-ecr/scat9264/KIRBy && KIRBY_SKIP_INSTALLS=1 . ./setup.sh && python -V
```

`. ./setup.sh`, not `. setup.sh` — the second searches `PATH` and fails. Every
script in `tests/slurm_scripts/` writes `. ./setup.sh`.

**Paths.** Repository `/data/stat-ecr/scat9264/KIRBy`.
`KIRBY_CACHE_DIR=/data/stat-ecr/scat9264/.cache/kirby`. Molecule lists in
`/data/stat-ecr/scat9264/papers/pretraining_lists`.

---

## 2. What the step is

One network pretrained per prediction task, per outer fold, per objective, scored
on that fold's held-out molecules both as it comes off pretraining and after
further training on the task's own molecules.

11 prediction tasks x 4 objectives x 5 outer folds = 220 units. The unit's name is
`{objective}__f{fold}`. The four objectives are `chembl_activity`,
`rdkit_descriptors`, `rdkit_functional_groups` and `hidden_features`; a fifth
GraphMVP objective was dropped by Adelaide on 2026-12-16.
`tests/slurm_scripts/runbook/PAPERS.md` lines 197-237 describe the step.

Each unit reads the DNN blueprint that the **fourth search** chose for its own
task and fold. The fourth search, `search_reps_excluded`, is the full search
space with no pruning and with `mordred`, `graph_kernel` and `dimenetpp` left out
of the candidate representations. `pretraining.py` refuses to run unless the
environment says `KIRBY_SEARCH_SPACE=full`, `KIRBY_SEARCH_PRUNING=none` and
`KIRBY_SEARCH_REPS_EXCLUDE=mordred,graph_kernel,dimenetpp`.

The unit script is `tests/experiments/papers/pretraining.py`. Its arguments are a
positional dataset plus `--fold --objective --pretraining-molecules
--training-options --output --fractions-hidden --hidden-sizes --model-name
--n-folds`.

---

## 3. What is verified and what is not

**Verified, locally, 2026-12-21: 233 tests pass** across `tests/test_pretrain*.py`,
`tests/test_papers_pretraining_files.py`, `tests/test_papers_saved_search.py`,
`tests/test_reduced_search.py`, `tests/test_papers_audit.py`,
`tests/test_papers_pruned_winners.py`, `tests/test_clean_reduction_audit.py`,
`tests/test_papers_reduced_nested.py` and
`tests/test_calibrated_reduction_replay.py`. The ones that matter:

- `tests/test_pretraining_worker_flow.py` — the whole unit for all four
  objectives, its result file, a restart, and the result checks rejecting a
  changed field. The loader, the search, the blueprint, the feature builder and
  the optimizer step are stand-ins.
- `tests/test_pretraining_train_network.py` — the real training loop, no fakes, on
  64 synthetic molecules for all four objectives: the loss falls, the weights
  returned are the best holdout epoch's, two seeded runs agree exactly, early
  stopping leaves exactly `patience` epochs after the best, and
  `fraction_hidden=0.0` leaves every flag at 0.
- `tests/test_pretraining_features_real_build.py` — 20 real SMILES through the
  real `get_representations` for `ecfp4` and `top_torsion`, checking the features
  this path writes equal what `get_representations` returns on its own, that a
  second build reads the stored files rather than rebuilding, and that the scaler
  is fitted on the training rows.

**Not verified: the unit has never run to completion on real data.** No real
blueprint from a real `search_reps_excluded` store has ever reached it, on any
task or fold. A run on 2026-12-17 got as far as loading logd fold 0, reading the
saved search's identity and selecting the representation pool, then stopped
because the search is unfinished. Everything after the blueprint is untested on
real data: applying it to real representations, building features for the
pretraining molecules, the training loop on them, the score, the result file.

---

## 4. The one thing blocking it

**No `search_reps_excluded` is finished on any dataset or fold.** Checked
2026-12-17 across every database in `$KIRBY_CACHE_DIR/result_db`:

| database | representations | rows |
|---|---|---|
| `logd__ocv5f0s42.db` | 9 (the fourth search) | 725 |
| `logd__ocv5f0s42.db` | 10 (includes mordred) | 50 |
| `caco2__ocv5f0s42.db` | 10 | 564 |
| `herg_ki__ocv5f0s42.db` | 10 | 472 |
| four `*__cliff_bits*` files | 3 to 5 | 224 to 252 |

`logd` fold 0 is the only start on the nine representations: 341 configurations
for `dnn` and 384 for `svm`, out of 1,440 each. Mean seconds per configuration,
from the `time_seconds` column of those rows: `dnn` 12.2, `svm` 14.8. The
remaining 2,155 configurations are therefore about 8 hours on one core.

Finishing it is not throwaway work. Those rows go into the same result cache,
keyed by dataset, fold, seed and representation pool, that the ledger's own
`search_reps_excluded` unit reads, so the unit will find the work done. A rerun
after a wall timeout resumes; nothing already scored is recomputed.

**The job script to run it:** `tests/slurm_scripts/reps_excluded_search.sh`,
committed 2026-12-21. It takes `<dataset> <fold> [n_folds]`, sources `./setup.sh`,
exports the three search settings itself, prints its commit and its settings in
its first five lines, and runs
`tests/experiments/orchestrate/search_unit.py`.

**It has not been run yet, so it must be run interactively before it is queued.**

```
srun --clusters=htc -p interactive --cpus-per-task=8 --mem=64G --time=01:00:00 --pty /bin/bash
```

then inside:

```
cd /data/stat-ecr/scat9264/KIRBy
git pull
timeout 600 bash tests/slurm_scripts/reps_excluded_search.sh logd 0
```

Ten minutes is enough to see configurations being scored. Whatever it scores stays
in the result cache. Only after that, and only after
`bash tests/slurm_scripts/where_to_submit.sh --fits 8 64G`:

```
sbatch --clusters=htc -p short,medium,long --time=11:59:00 --cpus-per-task=8 --mem=64G -J logd_f0_reps_excl -o /data/stat-ecr/scat9264/papers/logd_f0_%j.out tests/slurm_scripts/reps_excluded_search.sh logd 0
```

A shorter wall time matters: an earlier 23:59:00 request sat in the queue with no
predicted start, because it was ineligible for the `short` partition and for
backfill. `sprio` showed fairshare 439 against a total priority of 1466.

---

## 5. The two failed jobs, and why the testing rule exists

Both were the same search, both submitted with `sbatch --wrap` and a long
single-quoted script, both sat in the htc queue for days and then died in under
twenty seconds.

- **9699619**, died at `. setup.sh: file not found`. A sourced relative name is
  looked up on `PATH`, not in the current directory. It needed `. ./setup.sh`.
- **9706693**, died at
  `tests/experiments/orchestrate/search_unit.py: Permission denied`. When the
  `--wrap` string was pasted into her terminal it picked up a newline between
  `python -u` and the script path, so the shell tried to execute the `.py` file
  directly. An earlier paste of the same line had broken the `export` of the
  left-out representations in the same way, which would have run the search on the
  wrong representation list for eleven hours.
- **9703292** was cancelled deliberately; it was a duplicate with a longer wall
  time, and two jobs must never run at once because the result database takes one
  writer.

Both failures were visible in one minute of running the command interactively.
Neither was. That is why section 1 ends with the rule it does.

`--wrap` with a long quoted script should not be used again. The job script file
exists so the submit line is short.

---

## 6. State of the live papers run

From `ledger.py progress` on 2026-12-17:

- Its columns are `reps`, `search_pruned`, `search_fast`, `search_full`, `paper2`,
  `paper3`, `paper3_noise_rest`. **There is no `search_reps_excluded` column and no
  `pretraining` column** — both steps are written into
  `tests/experiments/papers/plan.py` but have never been added to the live plan
  file. `ledger.py extend --all` is what adds them.
- The `running` column shows about 49 claimed units across the datasets, and
  `squeue` shows no job matching any of them. Those are claims left by workers
  that died, and they block their units until released.
- Every papers job in the queue is `JobHeldUser`. Adelaide held them. The only
  live jobs are two `cliffs_*` jobs.

The step's wiring in `plan.py`: `PRETRAINING_STEP` at line 111, `BACK_OF_QUEUE` at
148 (it starts only when no dataset has other runnable work), `STEP_SEARCH` at 162
(it waits for `search_reps_excluded` on its own task and fold), `GATED_STEPS` at
152 (closed until the `open` block of `RUN_SETTINGS.json` says otherwise, and that
block is Adelaide's alone to edit), `RESULT_STEPS` at 154.

---

## 7. Settings that are hers and are not written

While any of these is null the affected units are held, not failed
(`ledger.py:648-649`). **Do not fill them in. Propose values with numbers and let
her choose.**

| Setting | What it needs |
|---|---|
| `pretraining.molecule_lists` | a path for `chembl` and for `chembl_zinc15` |
| `pretraining.losses` | one loss per objective except `hidden_features` |
| `pretraining.standardize_features` | `true` or `false` |
| `pretraining.further_training` | `learning_rate`, `batch_size`, `patience` |

`pretraining_inputs.options` checks them. `losses` accepts `mean_squared_error`
for every objective, and `binary_cross_entropy` as well for
`rdkit_functional_groups`.

---

## 8. The molecule lists

Two corpora, by the field name they sit under in `RUN_SETTINGS.json`: `chembl`
feeds `chembl_activity` and `hidden_features`; `chembl_zinc15` feeds
`rdkit_descriptors` and `rdkit_functional_groups`. **Neither is downloaded.**

Neither has a fixed length. Until 2026-12-17 the input check compared a list's
post-exclusion length against 2,084,472 and 11,000,000, SELFormer's and
ChemBERTa's published counts, which no build here can produce because the
exclusions are her eleven datasets and the download is a later ChEMBL. It now
compares the list against the count its own builder recorded, together with the
exclusion list's hash and the list's own hash, which is what catches a truncated,
reordered or half-written file. `pretraining_inputs.CORPORA` replaced the old
`COUNTS` constant.

`scripts/build_pretraining_molecule_list.py` builds one. Arguments:
`--corpus --activity-field --molecules --smiles-field --sep --has-header
--exclude --out --source --processes`. It refuses to overwrite an existing list,
because reordering a list rebuilds every cached representation. Two things learned
building one on 2026-12-17:

- **Every molecule file already on the server belongs to one of the eleven
  prediction tasks, so the exclusion list removes all of it.** The raw
  `herg_ic50` file lost all 12,008 of its molecules; the older
  `smoke_1000.smiles.txt` lost all 1,000. `herg_ic50` is one of the eleven, so
  this is the check working, not a fault.
- **The builder refuses a source file in which any row has an empty SMILES
  field.** The `herg_ic50` file has two such rows out of 12,010. Build from a
  filtered copy rather than loosening the builder; the copy is what the build
  record names as the source.

**A smoke list exists and is not a corpus.**
`pretraining_lists/smoke_api_1000.list` is 979 molecules, fetched as 1,000 from
the public ChEMBL API on 2026-12-17 and reduced by 21 that are in her eleven
datasets. It exists so the unit can be run end to end on something real. It must
never become `molecule_lists.chembl`.

**Disk, for the real lists.** Each active worker holds one temporary feature
matrix. At a 2,000 feature budget that is 16.68 GB for the ChEMBL list and 88 GB
for the combined one, before representations, targets and checkpoints.
`PAPERS.md:225-227`.

---

## 9. The smoke run, once the search finishes

```
export LISTS=/data/stat-ecr/scat9264/papers/pretraining_lists
export KIRBY_SEARCH_SPACE=full
export KIRBY_SEARCH_PRUNING=none
export KIRBY_SEARCH_REPS_EXCLUDE=mordred,graph_kernel,dimenetpp
python -u tests/experiments/papers/pretraining.py logd --fold 0 --objective hidden_features --pretraining-molecules $LISTS/smoke_api_1000.list --training-options '{"further_training": {"batch_size": 1024, "learning_rate": 0.001, "patience": 30}, "loss": "hidden_entries_only", "standardize_features": true}' --output /data/stat-ecr/scat9264/papers/try_pretraining_2026_12_16
```

The four values inside `--training-options` are placeholders so the argument
parses; they are section 7's undecided settings and they are written into the
result file. **That run is a check that the code runs. It is not a result.**

---

## 10. Commits made while this was being done

On `similarity-metrics-study`, all pushed:

- `101ec6eb` — a pretraining molecule list is as long as its own build produced.
  Replaced `pretraining_inputs.COUNTS` with `CORPORA`; `manifest` now checks the
  list against the builder's recorded count. Added
  `tests/test_pretraining_train_network.py` and
  `tests/test_pretraining_features_real_build.py`.
- `6057e2f5` — `from __future__ import annotations` in
  `tests/experiments/reduced_search.py`. Its `Score` dataclass annotates
  `seconds: float | None`, which is evaluated when the class body runs and needs
  Python 3.10. On 3.9 the import failed outright. The underlying cause was the
  wrong interpreter (section 1), so other 3.10-only syntax may still surface
  elsewhere in the repository.
- `925630b3` — a saved search read names the representation pool it wants. One
  result database holds every search run on a dataset, fold and seed, because the
  representation list is not part of the namespace, so the fourth search and a
  search over a different list sit in the same file and differ on `rep_pool`;
  `reduced_search.read_search` refused the file as a mixed search.
  `reduction_record.standard_search` gained an optional `filters=None` keyword
  passed through to it, and `papers/saved_search.read_search` now names its pool.
  The four other callers are unchanged and pass no filter. Covered by
  `tests/test_papers_saved_search.py::test_a_second_search_in_the_same_database_is_not_read`,
  which fails without the change.
- the update section appended to `PRETRAINING_LEDGER_HANDOFF_2026-12-17.md`.
- `tests/slurm_scripts/reps_excluded_search.sh`, the job script in section 4.

One edit is on disk and in no commit: `tests/experiments/papers/pretraining_files.py`
line reading `code in inputs.COUNTS` became `code in inputs.CORPORA`. That file is
untracked and belongs to another chat's work, so it was not added.

---

## 11. One more thing about the result cache

Every `result_db/*.db` written before 2026-12-16 is refused, because commit
`56693826` added `input_kind` as a key column and there is no migration by design;
a stale column list raises `StaleResultDB`. The 1,710 such databases were moved to
`_stale_input_kind_2026_12_16/` on 2026-12-16 and then removed by Adelaide on
2026-12-17, after she established they are a search cache and not where any thesis
result comes from. Every search a pretraining unit waits for has to be run again.

---

## 12. The order of work

1. Run `tests/slurm_scripts/reps_excluded_search.sh logd 0` interactively for ten
   minutes and read the output. Nothing else until that passes.
2. Check the partitions, then queue it with a wall time under twelve hours.
3. When it finishes, confirm the search is complete: `dnn` and `svm` each need
   1,440 configurations under the nine-representation pool.
4. Run the smoke run in section 9 and read the result file.
5. The ledger wiring — `extend --all`, the stale claims, the four settings, the
   gate, the real molecule lists — is the separate piece of work in
   `PRETRAINING_LEDGER_HANDOFF_2026-12-17.md`.
