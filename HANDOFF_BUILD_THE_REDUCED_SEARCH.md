# Build the reduced search, and the experiment that sets its cutoff

Written 2026-12-16 for the Codex chat. Moved out of
`PAPER3_IMPLEMENTATION/10_check_these_against_the_code.md` section E2, which now points here.

---

## 0. Why this is first

Every noise pass and every cliff pass searches in a per-dataset reduced space. That space is
defined by one number nobody has chosen. Until the number exists, none of those experiments can
start.

The count that makes it unavoidable: across the five noise experiments a regression dataset
carries 226 damaged-label versions (49 + 49 + 40 + 44 + 44, from
`scratchpad/paper3_grid_counts/paper3_counts.csv`), and 369 for hERG. Each pass searches on its
own damaged labels. At `herg_ki`'s measured rate -- 9.58 hours for one pruned search on one fold
-- a pruned search is not affordable 226 times over.

So this is not a side study. It is the gate in front of Paper 3's whole run.

---

## 1. Her words, so the brief is not invented

2026-12-16, on what she wants built:

> "based on a set of input hybrid searches (I'll input the search results across budgets for the
> top two models) / Run some kind of pruning step (inspired by the pruning I already have) - I'll
> need framework experiments to define this (that's how I determine the cutoffs and the criteria
> for pruning, trial and error with an external framework experiment that makes sure what I'm
> cutting isn't loosing valuable information. I have SO much code for this already that you can
> use as inspiration) / Create a custom fast search for that dataset for these additional
> searches"

> "I need a way to define this clearly that is okay for publication / I did this manually with my
> thesis / But I want to be able to look at the results like pruning and say hey, these things
> dont need to be searched, let's not search them for this dataset bc it's a waste of time"

2026-12-16, on the ordering:

> "it's blocking every single experiment right now"

**The cutoff is hers to choose.** This brief builds the experiment that puts the candidate values
in front of her with a number beside each. It does not pick one. Do not write a default.

---

## 2. What a reduced space is, concretely

The search has four axes inside it. Their full-space values, read from
`src/kirby/find_best_hybrid.py` on 2026-12-16:

| axis | full values | count |
|---|---|---|
| importance method | `deeplift`, `lightgbm_gain`, `treeshap` (line 4591) | 3 |
| allocation method | `performance_weighted`, `power_2`, `softmax_T1`, `rank_exp_d0.3`, `wglobal_power2` (line 4602) | 5 |
| internal evaluator | `match`, `rf`, `lightgbm`, `dnn` (line 4627) | 4 |
| representation count | 2, 3, 5, all (line 3874) | 4 |

3 x 5 x 4 x 4 = 240 configurations, times 8 budgets = 1,920 per model per fold.

The engine's own `fast` tier cuts those same four lists to one global narrower set
(`FAST_IMPORTANCE_METHODS` at line 4590 is a single method; `FAST_REP_COUNTS` at 3875 is two
values), and it also cuts the downstream model list to `rf` and `lightgbm` (line 4128). That set
is the same for every dataset and was never derived from any dataset's results.

**The reduced space is per dataset and derived from that dataset's own finished search.** It is
four shorter lists, one per axis, and nothing else changes.

**It is delivered with no new engine plumbing.** `find_best_hybrid` already takes
`importance_methods=`, `allocation_methods=`, `internal_evaluators=` and `rep_counts=` as explicit
lists and only falls back to the full or fast constants when the caller passes `None`
(lines 10539-10583). The reduced space is a per-dataset record of four lists, and the noise and
cliff call sites pass them. It does not cut models: the two models per dataset are already fixed
by `tests/experiments/decided_grid.json`.

---

## 3. What it reads. Nothing is refitted.

Every configuration a finished search evaluated is already stored, one row each, in a SQLite
table: `<cache>/result_db/<dataset>.db` (`src/kirby/result_cache.py:212`).

The columns this experiment needs, all of them already present:

- the four axis values -- `importance_method`, `allocation_method`, `internal_evaluator`,
  `rep_count` -- and `budget` and `model` (`CONFIG_COLS`, line 134)
- `score_mean`, `fold_scores_json`, `time_seconds` (`RESULT_COLS`, line 168)

Each search has its own result store. `result_db` is in `FRESH_CACHE_ENTRIES`
(`tests/experiments/papers/ledger.py:61`), so it starts empty in each search's cache and no
search reads another's rows. The cache path per search is `<cache_dir>_<search>`
(`ledger.py:228`), so the full search's store is `<cache_dir>_full/result_db/<dataset>.db`.

This is why the experiment is free. It is a `SELECT` over work already paid for.

---

## 4. ⛔ A fault to settle before any code: which search's store it reads

Her sentence says "that dataset's own full search". Two things disagree with each other here and
the disagreement has to reach her, not be resolved in the code.

**What full's store holds.** Every one of the 1,920 configurations per model per fold, each with
a score. Nothing was deleted mid-search.

**What pruned's store holds.** Fewer rows. Pruning deletes allocation and importance pairs after
fold 0 and at checkpoints, so those configurations are never evaluated at the higher budgets
(`find_best_hybrid.py:6083` and `:3265`, described in
`tests/experiments/framework/f33_analyse.py` lines 10-25). A row that is absent because pruning
deleted it looks exactly like a row that is absent because it was never run.

**The consequence.** Reducing off pruned's store would read "never evaluated" as "scored badly"
and delete an axis value that may never have had a chance. Reducing off full's store does not
have that problem.

**Why it is still a question.** Full is no longer a production search. Her decision of
2026-12-16, recorded in section E1 of
`PAPER3_IMPLEMENTATION/10_check_these_against_the_code.md`, keeps full to the Paper 2 comparison
table and runs pruned everywhere else. The comparison table covers 15 datasets on fold 0, 13 of
them on all five folds. Every other dataset in the run has a pruned search and no full one.

So on those datasets the reduction has only pruned's incomplete store to read from. That is three
options -- read full where it exists and pruned elsewhere, run full on the rest, or reduce off
pruned's store with absences handled explicitly -- and the choice is hers.

**State this to her before building. Do not choose.**

---

## 5. What the experiment computes

It follows `tests/experiments/framework/F33_PRUNING_PROCEDURE.md`, the procedure that established
her existing pruning schedule, with one difference: F33's step 1 is the only step that costs
compute, and the finished search IS step 1. Steps 2 to 5 replay stored results and refit nothing.

The nearest existing code is `tests/experiments/framework/f33_analyse.py` (1,157 lines), which
replays pruning rules off a stored per-fold record at any setting. Read its module docstring
before writing anything: its definitions of safe, trivial and the raw-score-pair report are the
ones to reuse. **It is a framework experiment, so do not edit f33_analyse.py itself.** Write a new
file beside it.

### Step 2 -- what an unpruned search returns

Per model and per budget, the winning configuration on the mean of its fold scores. These are
what any cutoff has to keep reachable.

### Step 3 -- the sweep

For each candidate cutoff: delete the axis values that cutoff deletes, re-rank the stored
configurations inside what survives, and report per dataset

- which axis values it deletes, by name
- how many of the step-2 winners are no longer reachable
- for each winner lost, that winner's fold mean and the best survivor's fold mean, in that
  dataset's own metric, with the difference

Never a mean across datasets.

### Step 4 -- per model

The same sweep one model at a time, because a per-model setting needs per-model evidence. Mark a
cell trivial when the model's unpruned best already sat inside the surviving space; that cell
proves nothing.

### Step 5 -- read the answer off the sweep

The largest cutoff that passes on every non-trivial dataset, ordered by what it saves. "Fails at
every value" and "never had a chance to fail" print the same and mean the opposite, so they must
print differently here.

### The reduction rule itself

Per axis separately: drop the values that never reach within the cutoff of the best score at any
budget. What survives is that dataset's reduced space.

---

## 6. What it has to end in

One table. Its rows are candidate cutoffs. Its columns are the two numbers the Paper 2 search
table already uses:

- the drop against full's best, in the dataset's own metric
- the share of full's gain over the best single representation that the reduced space keeps

Plus, per row, how many configurations the reduced space has left out of 1,920, and how many of
the step-2 winners it loses.

**A line above the table saying what one row is.** Whatever decides the answer gets its own
sentence outside the table.

F33's own swept ranges, for a sense of scale, not as the values to use: N in 1 to 4, threshold
in 0.05 to 0.50, with the shipped schedule at top-3 and 0.15
(`f33_analyse.py:60-67`). The cutoff here is a different quantity -- a score shortfall, not a
vote threshold -- so its candidate range is part of what this experiment proposes.

---

## 7. Rules carried over from F33. Not optional.

- Every dataset with a complete representation pool goes in. Cutting one needs a stated reason:
  degenerate, broken, or undefined. A theory about why it will lose is not a reason.
- Never a mean across datasets.
- Always print the raw pair of scores in the dataset's own metric before any percentage.
- Count how many groups the ranking fold can actually separate. A fold whose scores are nearly all
  tied ranks by list order, and that looks identical to a rule being safe.
- `time_seconds` is the whole configuration across all its folds, not one fold, so a per-fold
  saving is that number divided by the fold count.

---

## 8. What not to do

- Do not choose the cutoff. The experiment ends in the table; she picks the row.
- Do not add an axis, a dataset, a model or a budget. The point of this work is to cut the grid,
  not to grow it.
- Do not refit anything. If the work needs a fit, something has been misread -- say so and stop.
- Do not edit `f33_analyse.py` or any other `f00`-`f15` framework experiment.
- Do not write a reduced space into `RUN_SETTINGS.json` or any settings file until she has chosen
  the cutoff.

---

## 9. Where the paper says this

One paragraph in Paper 2's Methods, pointing back at the search-setting table. Full and pruned
ran once per dataset as the comparison; every search after that -- the noise conditions and the
cliff work -- ran in a per-dataset reduced space derived from that dataset's own search, with
the reduction rule fixed by this experiment and reported with the same two numbers as the other
searches.

The table in `PAPER_2_OUTLINE.md` has already gained three columns for the reduced search beside
fast's and pruned's -- its compute as a percentage of full's, its drop, and its keeps -- and they
are empty because the cutoff is unchosen.

⛔ Both outlines are being restructured while this work happens
(`HANDOFF_RESTORE_THE_OUTLINES.md`). Cite the finding, never a line number into either outline.
