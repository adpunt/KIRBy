# The workflow the implementation follows, 2026-12-16

Your instruction: "remember to specify a workflow, this is going to need to be a careful change.
everything must be smoke tested and debugged. i'll need additional smoke testing on the server at
the end before I formally queue up all the paper 3 experiments in the experiments ledger".

This file is that workflow, and the running record of it. The build list itself is
`IMPLEMENTATION_HANDOFF_2026-12-16.md`; nothing in it is reopened here.

## The rule for every change

One change at a time. Two build items are never in one edit.

Each change gets four things before the next one starts.

1. **The unit tests that cover it, run.** `tests/test_papers_ledger.py` for the ledger changes,
   `tests/test_noise_alignment.py` for the noise changes, each experiment's own smoke script where
   it has one.
2. **A smoke test: the thing actually run, at normal settings, time-boxed.** Never shrunk
   settings, never waiting for it to finish. If it is slow, the time and the reason are recorded
   here. A local run is debug, not a result: no number it produces is audited.
3. **Any defect the smoke test finds, fixed, and the smoke test run again.** Not noted for later.
4. **One line to you**: what changed and that it ran.

Two tests on this machine segfault inside LightGBM on their own, before any change of mine:
`tests/test_papers_ledger.py::test_every_meta_learner_runs_on_both_tasks_without_a_choice_being_made`
and `tests/test_noise_alignment.py::test_decided_grid`. Both crash at
`lightgbm/basic.py:2319 __init_from_np2d`. They are deselected and said, not counted as a failure
of a change. Checked 2026-12-16 by reverting the change and crashing in the same place.

Smoke tests run locally where the thing fits locally, one heavy local job at a time, with
everything on `/Volumes/seagate` and nothing in `/tmp`. `~/.cache/kirby` is a link to that drive,
so the drive has to be mounted; a drop lasting seconds is retried, not reported.

## The order of the build

Cheap structural changes first, so nothing that touches a run moves until the lists are right.

| Group | Items | What they touch |
|---|---|---|
| Lists and tuples | 4, 5, 6, 7, 8, 9, 10 | the dataset tuple, `hetero_seen`, `base_2` as a space where neighbors are found, `conformal_bh` grading, the classification set |
| The ledger copy | 11, 12 | `build_cross_rows` and `opig_table` copied from the thesis ledger; the representative-dataset priority and the fold-0 checkpoint |
| The cliff code | 19, 20 to 26 | reusing the binary search's result, `CLIFF_SETTINGS.json` and the files each entry names |
| The settings and the tools you run | 1, 2, 3 | `experiments_search`, the wall time, `see_every_kind.py paper3` |

## What happens at the end, before you queue anything

One server pass, covering one unit of each kind on one dataset: a noise unit, a cliff unit, a
similarity unit, and one of the rows that reads several datasets. None of those four has ever been
started by the crash-check tool. You run it; I give you the commands. Every submit line is checked
against the partitions, the limits and the queues, with
`bash tests/slurm_scripts/where_to_submit.sh --fits <cores> <mem>` first, never `--account`, and
`--clusters=htc` where the job belongs there.

## What I do not do

- No setting moves from open to decided. Where one is still open the code takes it as a named
  input with no default and the work stops there. Open today: the count of searches inside the
  noise experiments, the wall time, the cliff coefficients, item 6's outlier-only condition, and
  which two of the four activity-cliff units your outline means by "the two cliff experiments".
- No experiment that `PAPER_3_OUTLINE.md` does not name.
- No new axis, dataset, method or literature search.
- No checker agents on wording.

## Record of the changes, as they land

One line per change: what changed, the tests, the smoke test, and anything found.

**Item 4, the two Adams scans are Paper 3 datasets.** `flab_expression_adams` and
`flab_binding_adams` moved out of `PAPER2_ONLY` into `PAPER3_DATASETS` in
`tests/experiments/papers/plan.py`, so Paper 3 runs on 30 datasets. 49 ledger tests pass, 1
deselected. Smoke test: both rows planned, 37 Paper 3 units on the expression scan and 36 on the
binding scan, and all 39 rows built.
*Defect found and fixed:* `dataset_info` read the dataset registry before anything had filled it,
so a row built on its own recorded domain `molecular` for all 14 antibody datasets, and whether a
dataset was given the four activity-cliff units depended on which function of the plan was called
first — in one order `flab_expression_adams` was given them. `plan.dataset_info` now imports
`experiments.dataset_policy`, which fills the registry at import. Planning all 39 rows produces
exactly the same units as before the fix.

**Item 5, `hetero_seen` runs nowhere.** Your words: "so then don't run it". It joined
`noise_helpers.PAPER3_CUT_CONDITIONS`, so all five noise experiments skip it with a reason even
when a job names it; `MODEL_ERROR_CONDITIONS` is now empty in `n43_noise_aware_training.py` and
`n44_detect_and_clean.py`; it is out of `PAPER3_KIND_ORDER`, so no dataset gets an
`__hetero_seen` unit. The ledger test that asserted that unit exists now asserts it does not. 49
ledger tests pass; 5 of the 6 noise-alignment tests pass and the sixth is the LightGBM segfault
above. Smoke test: `tests/experiments/noise/_smoke_n44.py`.
