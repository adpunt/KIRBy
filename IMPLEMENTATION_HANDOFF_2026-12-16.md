# Implementation handoff, 2026-12-16

For the chat that builds. **Nothing here is yours to decide.** Every setting below carries
Adelaide's own sentence and its date. Where a setting is still open, it says so and says what it
waits on; build the code so the open setting is a named input with no default and stop there.

Her instruction to the chat before this one, 2026-12-16: "NO NO NO THE IMPLEMENTING CHAT SHOULD BE
IMPLEMENTING THIS IS YOUR JOB". The decisions are made. Do not reopen one, do not propose an
alternative, do not widen the scope.

Read first, in this order, and in full:

1. `CLAUDE.md` in the repo root, and `VOCABULARY.md`. Every word you write to her comes from them.
2. `PAPER_3_OUTLINE.md` and `PAPER_2_OUTLINE.md`. **The outlines are the source of truth.** Her
   words, 2026-12-16: "many experiments were cut - if they're not mentioned in the outline DO NOT
   run them", and "The outline is closer to the source of truth than the code."
3. `OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md`, section "Decisions as she makes them".
4. `OPEN_ITEMS_5_TO_14_DECISIONS.md` (items 5, 11, 12, closed by a second chat).
5. `HANDOFF_PAPER3_LEDGER_2026-12-15.md` (the ledger itself, the server, the run).
6. `PAPER_3_NOISE_EXPERIMENTS.md` and `NOISE_GRID_CUT_WALKTHROUGH.md` (the noise grid and its
   pause).

---

## The workflow to run

Her instruction, 2026-12-16: "remember to specify a workflow, this is going to need to be a careful
change. everything must be smoke tested and debugged. i'll need additional smoke testing on the
server at the end before I formally queue up all the paper 3 experiments in the experiments ledger",
and then "I WANTED IT TO START A WORKFLOW".

So the implementation chat runs this as a Workflow, not as a sequence of hand edits. Load the
`workflow-authoring` skill first. Three phases, each build item carried through all three before the
next item is reported done.

```javascript
export const meta = {
  name: 'paper3-implementation',
  description: 'Apply each decided build item, smoke test it, verify it against her sentence',
  phases: [{ title: 'Implement' }, { title: 'Smoke' }, { title: 'Verify' }],
}

// One entry per build item of IMPLEMENTATION_HANDOFF_2026-12-16.md. `files` names
// what it edits; `test` names the unit tests that cover it; `smoke` is the thing
// actually run, on normal settings, time-boxed.
const ITEMS = [
  { key: 'adams_datasets',    files: ['tests/experiments/papers/plan.py'] },
  { key: 'hetero_seen_out',   files: ['tests/experiments/papers/plan.py',
                                      'tests/experiments/noise/n43_noise_aware_training.py',
                                      'tests/experiments/noise/n44_detect_and_clean.py',
                                      'tests/test_papers_ledger.py'] },
  { key: 'base_2_out',        files: ['tests/experiments/noise/similarity_space.py'] },
  { key: 'conformal_bh_out',  files: ['tests/experiments/noise/n45_detector_grading.py'] },
  { key: 'outlier_only_in',   files: ['tests/experiments/papers/plan.py'] },
  { key: 'cross_dataset_rows',files: ['tests/experiments/papers/plan.py'] },
  { key: 'priority_rule',     files: ['tests/experiments/papers/plan.py'] },
  { key: 'binary_search_reuse', files: ['tests/experiments/cliffs/binary_hybrid.py'] },
  { key: 'cliff_settings',    files: ['tests/experiments/cliffs/CLIFF_SETTINGS.json'] },
  { key: 'paper3_crash_check', files: ['tests/slurm_scripts/see_every_kind.py'] },
]

const results = await pipeline(
  ITEMS,
  it => agent(IMPLEMENT_PROMPT(it), { label: `implement:${it.key}`, phase: 'Implement',
                                      schema: CHANGE_SCHEMA }),
  change => agent(SMOKE_PROMPT(change), { label: `smoke:${change.key}`, phase: 'Smoke',
                                          schema: SMOKE_SCHEMA })
    .then(sm => agent(VERIFY_PROMPT(change, sm), { label: `verify:${change.key}`,
                                                   phase: 'Verify', schema: VERDICT_SCHEMA })
      .then(v => ({ ...change, smoke: sm, verdict: v })))
)
return { applied: results.flat().filter(r => r.verdict?.matches_her_sentence) }
```

**What each phase does.**

- **Implement.** One agent per build item. Its prompt carries her sentence for that item verbatim,
  the files it may touch, and nothing else. It may not touch a file outside its list, may not change
  a setting the item does not name, and may not decide anything. If the item cannot be done as
  written, it reports why and changes nothing.
- **Smoke.** The thing actually run, on normal settings, **time-boxed**. Her rule: a crash check is
  normal settings with a time box, never shrunk settings and never waiting for it to finish. Slow is
  recorded as slow, with why. A local run is debug, not a result — do not audit the numbers.
- **Verify.** A separate agent reads the change against her quoted sentence and the outline, with no
  knowledge of the implementing agent's reasoning. It answers one thing: does the change do what her
  sentence says, and does it do anything her sentence does not say.

**Independent items run in parallel; items touching the same file do not.** Four of the list edit
`tests/experiments/papers/plan.py`, so those four are sequential within the pipeline and the rest
fan out.

**Unit tests, per item.** `tests/test_papers_ledger.py` for the ledger changes,
`tests/test_noise_alignment.py` for the noise changes. One test in `tests/test_papers_ledger.py`,
the meta-learner one, segfaults inside LightGBM on her machine on its own as well: deselect it and
say so, rather than reporting it as a failure of the change.

**Where smoke tests run.** Locally where the thing fits locally — one heavy local job at a time, and
everything on `/Volumes/seagate`, never `/tmp`. `~/.cache/kirby` is a link to that drive, so the
drive has to be mounted. Drive drops last seconds: retry, do not stop and do not ask.

**Known defect to expect.** `tests/experiments/cliffs/cliff_sets.py` run from the command line passes
an empty config, so `--folds` on its own raises `KeyError: 'n_splits'`. `KIRBY_NOISE_N_FOLDS=5` with
`--folds 0` works around it and uses her five-fold split. Found 2026-12-16.
`cliff_aware_cleanup.py` takes the same arguments and is likely the same.

**The server pass at the end, before she queues anything.** After the workflow finishes and every
item verifies, one more pass runs on the server. It covers one piece of work of each kind on one
dataset, because none of these have ever been started by the crash-check tool: a noise one, a cliff
one, a similarity one, and one of the rows that reads several datasets. Her words on why: "that the
experiments running in the ledger actually work and I'm not wasting precious queue spots". **She runs
it; give her the commands.** She will not formally queue the Paper 3 experiments until that pass is
clean.

**Before any submit line reaches her**, check it against the partitions, the limits and the queues,
and run `where_to_submit --fits <cores> <mem>`. She runs that script, then decides. Never pass
`--account`; add `--clusters=htc` where the job belongs there.

---

## The build list

Each entry is one change. The quoted sentence is hers. Where a file and symbol are named, they were
read on 2026-12-16 and were as described then; re-read before editing.

### 1. Every search runs the complete space with calibrated pruning

Her words: "yea I need pruned".

`experiments_search` becomes `pruned` in the run's `RUN_SETTINGS.json`. The searches run **inside**
the noise experiments must also run the complete space with the calibrated pruning schedule. Today
neither `KIRBY_SEARCH_SPACE` nor `KIRBY_SEARCH_PRUNING` is set inside those experiments, so
`search_space_mode()` returns `'decided'` and they fall back to the per-dataset grid in
`tests/experiments/decided_grid.json` with pruning off. Her words on that fallback: "well this was a
quick patch for the thesis NOT the papers".

Still open and hers alone: the count of searches inside the noise experiments. At roughly 16
searches per arm per fold, pruned is about 280 hours per dataset against fast's 29. Build it so the
setting is explicit; do not pick a number.

Two things only she can do, which the ledger needs before anything runs: keep all three search steps
open in `RUN_SETTINGS.json`, and run `ledger.py extend --all` so every dataset's units exist. Never
run `replan`; it rewrites `RUN_SETTINGS.json`.

### 2. Jobs reach the queue through sbatch, with srun on top

Her words: "rely mainly on sbatch, but if I want to manually speed things up i'll use srun", and
"there is no rule this or the other."

`tests/slurm_scripts/queue_ledgers.py submit` is the normal route. Both routes run the same
`ledgers_worker.sh` and record into the same `ledger.json`.

What she wants it to achieve: "Failproof way to get all my results in, with as many sbatches and
sruns as I can manage"; "once the expeirmental ledger is ready to go, I'm just going to
continuosuly add jobs to it, I want to be able to have lots of jobs queued up so it'll just keep
going through it"; "If something fails, then the ledger moves the worker onto the next thing".

Open under it, and hers: the wall time. `queue_ledgers.py` asks only three shapes per cluster today
(`medium,long` at 47:59:00 and 23:59:00, `short` at 11:59:00) and takes the full wall unless a
shorter one starts more than 6 hours sooner (`PREFER_LONG_H`). Her words: "48 hours is not necessary
either, you need to do more research into long partition and queue times. Don't limit yourself
here." The maximum wall on `short`, `medium` and `long` has to be read off the clusters themselves;
Oxford ARC's user guide publishes none.

### 3. A Paper 3 crash check she runs by hand

Her words: "its a good thing to build and have me run manually, but it doesn't need to be formally
queued."

`tests/slurm_scripts/see_every_kind.py` gains a `paper3` word beside `screen`, `searches` and
`paper2`. It becomes **no step in the ledger**. Its `cmd_paper2` filters to complexity and
similarity, so noise and cliffs have never been started by the tool; on hERG Ki those two are 39 of
the dataset's 44 planned Paper 3 units. A unit whose job dies gets 4 attempts
(`MAX_ATTEMPTS_STALE`) before the ledger calls it stale.

### 4. The two Adams scans are Paper 3 datasets

Her words: "why would you limit it to small molecule only?"

`flab_expression_adams` and `flab_binding_adams` move from `PAPER2_ONLY` into `PAPER3_DATASETS` in
`tests/experiments/papers/plan.py`. Paper 3 then runs on 30 datasets, not 28. `paper_units(3, ds)`
already returns a full unit list for both, so only the dataset tuple changes.

### 5. `hetero_seen` runs nowhere

Her words: "so then don't run it".

It currently reaches the ledger through `PAPER3_KIND_ORDER` in `tests/experiments/papers/plan.py`,
and through `MODEL_ERROR_CONDITIONS = ('hetero_seen',)` in both `n43_noise_aware_training.py` and
`n44_detect_and_clean.py`. `tests/test_papers_ledger.py` asserts the `__hetero_seen` unit exists for
n43 and n44; that assertion goes too.

The "Keep hetero_seen" line in `PAPER_3_NOISE_EXPERIMENTS.md` and `AC_GRID_TEST_PLAN.md` sits in a
column headed "Her words" and is not hers. Her words, 2026-12-16: "I didn't write anything, that was
an internal note from you". **The other quotes in those two tables have not been checked against her
messages. Do not rely on them.**

### 6. The second base representation is not a place neighbors are looked up

Her words: "cut it".

`base_2` and `base_2_aug_uncapped` come out of `similarity_space.GROUP_SPACES['full_knn']`.
`GROUP_SPACES['fast_knn']` already has neither. What stays on both: `base_1`,
`base_1_aug_uncapped`, `hybrid`, `hybrid__general2`, `hybrid_similarity`, `hybrid__distance1`,
`forest_proximity`, plus `tanimoto_ecfp4` on datasets of 5,000 molecules or fewer.

### 7. `conformal_bh` is graded nowhere

Her words: "cut it properly, this should not be an open item. I said cut it, so the impolementation
should cut it."

`n44_detect_and_clean.py` records the cut. `n45_detector_grading.py` still grades it. Remove it
there.

### 8. The classification grid: build for every classification noise type

Her instruction, 2026-12-16: "Open item 7 will take some time, but it can be implemented as if all
the classification noise types will be there."

Build for the full set. Do not wait on item 7 and do not narrow the set.

### 9. n15, n20 and n36 are out of the experiments ledger

Her words: "okay then delete them from the ledger."

**Already done on 2026-12-16**, listed here so you do not undo it.
`PAPER3_EXPERIMENTS['noise']` in `tests/experiments/papers/plan.py` is now
`('n43', 'n44', 'n45', 'n46', 'n47')` instead of `None`, and `PAPER3_FULL_GRID_NOISE` reads that
entry. `tests/test_papers_ledger.py::test_noise_grid_pauses_after_fold_0` used n20 as its example of
an unpromoted noise unit and now checks that every Paper 3 noise unit is one of the five.

Why: the ledger's Paper 3 list was the outline's "Experiments to run" **plus** the noise experiments
of HANDOFF_NOISE_RESTRUCTURE.md (in git history), which carried all three. They came from that
handoff, not from her. The outline asks for nothing any of the three produces. Its one bullet in
that area, "Repeat measurements on hERG IC$_{50}$", is produced by n43, n45, n46 and n47, which
build that dataset's replicate groups themselves. All three stay in
`noise_helpers.SINGLE_DATASET_EXPERIMENTS` and can still be run by hand.

### 9b. Add the outlier-only condition

Her words: "okay then test it only with that condition, whats the problem?"

`outlier_only_p05` becomes a Paper 3 regression condition in `PAPER3_KIND_ORDER`
(`tests/experiments/papers/plan.py`), so the ledger runs it. `outlier_p05` moves every training
label and moves a 5 per cent share much further; `outlier_only_p05` moves only that 5 per cent and
leaves every other label exactly as delivered.

It is needed for one thing and runs for that thing only: `predicted_auroc_wider`, recorded by
`n45_detector_grading.py`, predicts from the size of the injected noise alone how well a detector
should score, and the measured score is compared against it. The formula assumes the molecules
outside the damaged share kept their original labels, which is true under no other condition. n45 ran
this condition by hand because it had no place in the ledger.

### 10. `weighted_hybrid` stays

Her words: "yes it should be tested."

It stays as one of the five feature spaces n43 fits the nine noise-aware training methods on. No
change; recorded so it is not cut.

### 11. Experiments that read several datasets get ledger rows

Her words: "the structure of the ledger sohuld be roughly copied - just running the proper set of
expeirments, defined in the outline", and "SO WRITE IT DOWN AND MAKE SURE ITS IMPLEMENTED CORRECTLY
BY THE IMPLEMENTATION CHAT".

Her `PAPER_3_OUTLINE.md` "Experiments to run" names nine: `opig_activity_cliff_qsar`, `s01`, `s02`,
`s05`, `s08`, `s09`, `s10`, `opig_moleculeace_cliff_check`, and the hybrid comparison across the ten
metrics. The experiments ledger gives units to five: `s01`, `s02`, `s05`, `s08`, `s10`.

Four have none, for two different reasons:

- `opig_activity_cliff_qsar`, `opig_moleculeace_cliff_check` and
  `tests/experiments/cliffs/hybrid_metric_scores.py` each read several datasets to make one
  comparison, and the ledger's unit is one dataset.
- `s09` runs on one dataset and could be a unit. It has never run. It fits no model: it subtracts
  each single representation's score from the hybrid's, per fold, from the results of `s02`, `s04`,
  `s05`, `s06` and `s08`. Two changes it needs, both named in her outline: `s04` and `s06` are not
  in this paper, so those inputs become optional rather than required; and `s02`'s change of which
  single representation it reports has to land before `s09` reads it.

**What to copy, and from where.** The thesis ledger, `tests/experiments/orchestrate/plan.py`,
already runs experiments that read several datasets, through `build_cross_rows` and `opig_table`.
Its `build_cross_rows` makes one row per experiment rather than per dataset, with
`'kind': 'cross'`, the list of datasets it reads, and a stage that waits on each of those datasets
finishing its own stage. `opig_table` reads `OPIG_JOBS` from
`tests/slurm_scripts/submit_everything.sh`. `mem_class` and `dataset_info` branch on the `opig:`
and `cross:` prefixes. Copy that part across; do not invent a different shape.

### 12. A priority rule, and the fold-0 checkpoint

Her words, replacing the 60-per-cent measure entirely: "I don't fucking know / Better yet - choose
some representative datasets, make sure they're prioritised higher in the queue (again, the thesis
ledger did a GREAT job of this) / make sure those are filled for fold 0 before all else, then I'll
make the cuts. The rest of the experiments can keep going, it's more of a checkpoint of telling me
to make the cuts and until they are made, prioritise other datasets mkaing progress (especially ones
low on the queue, this killed me in the thesis) while you wait for me to manually decide ont he
cuts".

So: **no percentage is counted.** Three things instead.

- A named set of representative datasets runs fold 0 ahead of everything else. The set she has
  agreed for this pause is the four of the similarity comparison: hERG Ki, Caco-2, QM9 and LogD
  (2026-12-14, "sure I like this", recorded in `NOISE_GRID_CUT_WALKTHROUGH.md`).
- When fold 0 of those four is in, the ledger tells her to make the cuts. **A checkpoint, not a
  gate**: nothing stops and no unit is held waiting for her.
- While she decides, the queue favours the datasets that have made least progress.

The thesis ledger already does the priority part, in `default_priority` in
`tests/experiments/orchestrate/plan.py`: a dataset on its small-first list gets 10 plus its place on
that list, one on its large-last list gets 300 plus its place, everything else 100 plus its molecule
count over 100, lower running first. The experiments ledger has no equivalent; `ledger.py
set-priority` sets one by hand. **Nothing today favours the least-progressed dataset.**

⛔ The thesis ledger's small-first list contains a patient dataset name. Copy the mechanism, never
the list, and never quote it to her. TCGA, ANNITIA and NHANES must not appear in the thesis, any
outline, figure, table, count or handoff, in any form, and their files must not be opened.

### 13. The cut review recommends; it never cuts

Her words: "i mean... it can be cut but it should be flagged. I'm making the final cut decisions not
a script. the script is making recommendations."

An entry that once rose above the untreated score is not protected from being cut, but every
recommendation to cut one carries that fact beside it. The two tests in
`PAPER_3_NOISE_EXPERIMENTS.md` (consistently poor, and similar to another entry) rank and explain;
they do not decide.

### 14. The refit spread is a comparison point, not a cutoff

Her words: "that means something like a non-significant gain ... I am looking for significant gains,
if possible / however, on some small datasets the refit spread may be really high / again, nuance",
then "it's not a hard rule, its a point of discussion if there's on nonsignificant gains / that is a
good comparison point / but again, stop trying to mathify everything".

No gain is accepted or rejected by it, and no test is run on it — her standing rule against
significance testing holds. Where a method's gain is smaller than the spread of refitting the same
model on the same data, say so and discuss it. Compare against the dataset's own spread, not one
number for everything: the figures on record, 2.66 per cent for the DNN and 1.61 per cent for
LightGBM, are medians across datasets and hide the small-dataset case she names.

### 15. No more-data list in the pause

Her words: "this is not a valid question / after the cutoff point where I make decisions, it should
have suffiicent data."

The cutoff of 3 Paper 3 datasets is not hers. `NOISE_GRID_MORE_DATA_NEEDED.md` was built on
2026-12-14 from the old results. It is not carried into the pause.

### 16. The cut review reads new results only

Her words: "yea so it should only look at new results at this point, it's really concerning this is
even coming up."

Fold 0 of today's code, from the current run, and nothing else. The old results are not read, not
even where the code has not changed. Anything a previous chat concluded from them is not evidence.
Her own cuts stand regardless of which results they were made on: asked whether `conformal_bh`, cut
on the old results, returns to be judged on new numbers, she said "I said cut it, keep it cut".

### 17. The outline says nine noise-aware training methods

Her words: "yes", to changing the outline's number to nine. Already changed in
`PAPER_3_OUTLINE.md`; `LNL_METHODS` in `n43_noise_aware_training.py` holds nine. No code change.

### 18. Five methods under clipping, and winsorising is not one of them

Closed with no code change and no cut. Her sentence: "HOW MANY TIMES MUST I SAY THE OUTLINE IS THE
SOURCE OF TRUTH IN MOST CASES". The five, from her own audit page's list 2: constant lift,
truncated-normal mean, censored EM, own lift, delete clipped. Winsorising is the sixth thing `n46`
runs under clipping and belongs to her list 1. Already named in `PAPER_3_OUTLINE.md`.

### 19. Reuse the binary search's result when the two restricted searches are the same

Her words: "So there should be an automatic check to see if by chance, the search already has a
binary result, or a binary search was done?" Her name for the search over the 0/1 representations
only: "binary search. call it that."

`RESTRICTIONS` in `tests/experiments/cliffs/binary_hybrid.py` is `('bits', 'bits+counts')`, and
`restricted_pool` keeps the binary representations for the first and the binary plus count ones for
the second. `representation_kinds` decides each representation's kind from its values, never its
name. On QM9 and LogD no representation in the pool has count values, so both restrictions keep the
same list and the two searches return the same hybrid, stored under `hybrid_bits` and
`hybrid_counts`. Nothing notices today. Compare the two representation lists before the second
search runs, and reuse the binary search's result when they match.

### 20 to 26. The cliff settings file

Decided by her on 2026-12-15 and recorded in `OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md`
under those numbers, with her sentence for each. Read them there and apply them to
`tests/experiments/cliffs/CLIFF_SETTINGS.json` and the files each entry names. In short: her top two
base representations; the activity gap computed over the training molecules only; the SVM added
untuned to the model list that fits MoleculeACE's flags; her rule one for held-out cliffs; 456 for
the potency difference of exactly 2.000; and all 30 MoleculeACE targets in the comparison.

---

## Still open. Do not close these yourself.

**Items 13 and 14, the coefficients.** These wait on a framework experiment that was still running on
2026-12-16. Read `OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md`, entry "14 and the coefficient
lists", in full before touching anything that reads a coefficient. The short form:

- The list used to find a molecule's nearest neighbors — manhattan, cosine, minkowski p=0.5, and
  only the first two on datasets over 5,000 molecules — is **settled**. Her word, 2026-12-16:
  "SETTLED". Tanimoto enters only through the fixed ECFP4 bit space.
- The similarity experiments' six keep euclidean. Her words: "euclidean should stay in list 3".
- The cliff coefficients are **not settled**. They were signed off without the candidate table she
  asked for, and they carry two errors: the dataset-size rule is gone, and Tanimoto and Dice apply
  to any 0/1 or count representation rather than only the fixed ECFP4 bits. Her words on that: "that
  was a mistake".
- The hybrid comparison must read the cliff coefficients rather than the similarity-metrics code's
  own per-feature-kind lists. Her words: "okay so this needs to be the same as list 2". It re-runs
  once they are decided, and **her five hybrids were chosen from its numbers, so the choice of
  hybrids may change.**

**Item 7, the classification grid**, is a second chat's. Build as if every classification noise type
will be there (see build item 8).

**Four cliff units against two named.** The ledger plans four activity-cliff units on every
molecular dataset — `cliff_sets`, `definition_agreement`, `error_by_cliff_status` and
`cliff_aware_cleanup` — and not one of those four names appears in `PAPER_3_OUTLINE.md`, which
refers instead to "the two cliff experiments". Four planned against two named, and which two is not
stated. Raise it with her; do not pick two.

---

## Standing rules, in force for every message and every command

- **No results exist.** Caches are wiped. Never mention re-running cost or cache cost as a reason.
  Every number in Paper 3 is provisional until she says real results exist.
- **Never prune the search space for compute.** Cutting an axis, arm, budget or dataset needs a
  stated reason: degenerate, broken, or undefined. A theory about why something will lose is not a
  reason.
- **She decides.** Propose options with the numbers attached. Never design alone and present it as
  settled. Never move a setting from open to decided.
- **Her sentence or it does not appear.** Any claim about what she wants, decided or already has
  quotes her sentence. With no quote, write "you have not said".
- **No claim without having just read the thing.** Repo documents and memory files are dated
  claims, not facts. Several have been wrong.
- **Never write an AI verdict into her documents.** Later it is indistinguishable from a measured
  result.
- **No significance tests** across her five folds or across datasets.
- **One number per cell** in a results table, one axis, pairings named, at most four bold entries.
- **No patient data.** TCGA, ANNITIA and NHANES: never in the thesis, an outline, a figure, a table,
  a count or a handoff, and never opened.
- **Never open vim, any editor, or any pager.**
- **Never ssh or scp.** Server work she runs is one `srun ... --pty /bin/bash` line with plain
  commands inside, or `queue_ledgers.py submit`.
- **Never `rm` inside a run block** she will re-paste.
- Large files, logs and temp files go on `/Volumes/seagate`, never `/tmp`.
- Commit when she asks; `git add -A` then commit, untracked files included. Never ask which files.
